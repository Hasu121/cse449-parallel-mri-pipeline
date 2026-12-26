"""Shared L1 CPU MRI preprocessing and parallel execution backends (Serial, Threads, Processes).

Enforces:
- Single-threaded native backends inside every worker (`cv2.setNumThreads(1)`, OpenCL off)
- Native Windows `spawn` multiprocessing safety (top-level picklable functions, lightweight descriptors)
- Verified Intel i7-13700H P-core vs. hybrid affinity pinning
- True cold-disk unbuffered Win32 NVMe reader (`FILE_FLAG_NO_BUFFERING`) alongside OS page cache & RAM arena
"""

from __future__ import annotations

import atexit
import concurrent.futures as cf
import ctypes
import ctypes.wintypes as wt
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import sys
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import psutil

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

# Stage 0 locked normalization constants (clean train N=5,505 after 224x224 brain-contour crop)
CROP_SIZE: int = 224
CLEAN_TRAIN_MEAN: float = 0.2515
CLEAN_TRAIN_STD: float = 0.1931

# Verified i7-13700H logical CPU topology (Windows GetSystemCpuSetInformation)
P_CORE_PRIMARIES: list[int] = [0, 2, 4, 6, 8, 10]      # 6 physical P-cores (1 thread/core, no HT contention)
P_CORE_ALL: list[int] = list(range(0, 12))             # 6 physical P-cores + 6 HT siblings
E_CORE_ALL: list[int] = list(range(12, 20))            # 8 physical E-cores
ALL_LOGICAL_CPUS: list[int] = list(range(0, 20))       # Full 20-thread hybrid pool


def enforce_single_thread() -> None:
    """Disable internal thread pools in OpenCV (and PyTorch if loaded) to prevent oversubscription."""
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass


def resolve_affinity_cpus(affinity_mode: str, n_workers: int) -> list[int]:
    """Return exact logical CPU list for `affinity_mode` ('unpinned' or 'p_cores_only').

    Always returns an explicit CPU list so calling `apply_process_affinity` resets any prior mask.
    """
    if affinity_mode == "unpinned":
        return list(ALL_LOGICAL_CPUS)
    if affinity_mode == "p_cores_only":
        if n_workers <= len(P_CORE_PRIMARIES):
            return list(P_CORE_PRIMARIES)
        return list(P_CORE_ALL)
    if affinity_mode == "e_cores_only":
        return list(E_CORE_ALL)
    raise ValueError(f"Unknown affinity_mode: {affinity_mode!r}")


def apply_process_affinity(cpus: Sequence[int]) -> None:
    """Pin current OS process to `cpus` via psutil."""
    psutil.Process().cpu_affinity(list(cpus))


def read_file_unbuffered_win32(path_str: str) -> bytes:
    """Read file directly from physical disk on Windows using `FILE_FLAG_NO_BUFFERING`.

    Bypasses the Windows NTFS RAM standby/page cache cleanly without requiring Administrator privileges.
    Sector-aligns the VirtualAlloc read buffer to 4096 bytes and trims to exact file size.
    """
    if os.name != "nt":
        return Path(path_str).read_bytes()

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    MEM_COMMIT_RESERVE = 0x3000
    MEM_RELEASE = 0x8000
    PAGE_READWRITE = 0x04

    kernel32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
    kernel32.CreateFileW.restype = wt.HANDLE
    kernel32.GetFileSizeEx.argtypes = [wt.HANDLE, ctypes.POINTER( ctypes.c_int64 )]
    kernel32.GetFileSizeEx.restype = wt.BOOL
    kernel32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD]
    kernel32.VirtualFree.restype = wt.BOOL
    kernel32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
    kernel32.ReadFile.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = [wt.HANDLE]
    kernel32.CloseHandle.restype = wt.BOOL

    handle = kernel32.CreateFileW(
        path_str,
        GENERIC_READ,
        FILE_SHARE_READ,
        None,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
        None,
    )
    if handle == INVALID_HANDLE_VALUE or handle is None:
        err = ctypes.get_last_error()
        raise OSError(err, f"CreateFileW(FILE_FLAG_NO_BUFFERING) failed for {path_str}")

    buf_ptr = None
    try:
        fsize = ctypes.c_int64(0)
        if not kernel32.GetFileSizeEx(handle, ctypes.byref(fsize)):
            raise OSError(ctypes.get_last_error(), "GetFileSizeEx failed")
        exact_len = int(fsize.value)
        if exact_len == 0:
            return b""
        aligned_len = ((exact_len + 4095) // 4096) * 4096
        buf_ptr = kernel32.VirtualAlloc(None, aligned_len, MEM_COMMIT_RESERVE, PAGE_READWRITE)
        if not buf_ptr:
            raise MemoryError("VirtualAlloc failed for unbuffered read")
        bytes_read = wt.DWORD(0)
        if not kernel32.ReadFile(handle, buf_ptr, aligned_len, ctypes.byref(bytes_read), None):
            raise OSError(ctypes.get_last_error(), f"Unbuffered ReadFile failed for {path_str}")
        return ctypes.string_at(buf_ptr, exact_len)
    finally:
        if buf_ptr:
            kernel32.VirtualFree(buf_ptr, 0, MEM_RELEASE)
        kernel32.CloseHandle(handle)


def decode_jpeg_bytes_to_rgb(raw_bytes: bytes | memoryview | np.ndarray) -> np.ndarray:
    """Decode compressed image bytes to contiguous `(H, W, 3)` `uint8` RGB."""
    if isinstance(raw_bytes, np.ndarray):
        buf = raw_bytes
    else:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("OpenCV imdecode returned None")
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported decoded shape: {arr.shape}")


def brain_contour_crop_rgb(rgb: np.ndarray, out_size: int = CROP_SIZE) -> np.ndarray:
    """Deterministic OpenCV brain-contour crop + resize to `(out_size, out_size, 3)` `uint8` RGB."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    min_area = 0.01 * float(h * w)

    cropped = rgb
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= min_area:
            x, y, bw, bh = cv2.boundingRect(largest)
            cropped = rgb[y : y + bh, x : x + bw]

    ch, cw = cropped.shape[:2]
    interp = cv2.INTER_AREA if (ch >= out_size and cw >= out_size) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (out_size, out_size), interpolation=interp)


def normalize_rgb_to_chw(
    cropped_rgb: np.ndarray,
    mean: float = CLEAN_TRAIN_MEAN,
    std: float = CLEAN_TRAIN_STD,
) -> np.ndarray:
    """Normalize `(H, W, 3)` `uint8` RGB into contiguous `(3, H, W)` `float32` tensor."""
    scale = np.float32(1.0 / (255.0 * std))
    shift = np.float32(-mean / std)
    hwc_f32 = cropped_rgb.astype(np.float32) * scale + shift
    return np.ascontiguousarray(hwc_f32.transpose(2, 0, 1))


def preprocess_raw_rgb_array(rgb: np.ndarray) -> np.ndarray:
    """Pure-compute kernel (no JPEG decode): contour crop + resize + float32 CHW normalize."""
    cropped = brain_contour_crop_rgb(rgb, out_size=CROP_SIZE)
    return normalize_rgb_to_chw(cropped)


def preprocess_jpeg_bytes(raw_bytes: bytes | memoryview | np.ndarray) -> np.ndarray:
    """End-to-end preprocessing from compressed JPEG bytes to `(3, 224, 224)` `float32`."""
    rgb = decode_jpeg_bytes_to_rgb(raw_bytes)
    cropped = brain_contour_crop_rgb(rgb, out_size=CROP_SIZE)
    return normalize_rgb_to_chw(cropped)


def preprocess_file_path(path_str: str, *, unbuffered: bool = False) -> np.ndarray:
    """End-to-end preprocessing from file path (`os_page_cache` or Win32 `cold_disk`)."""
    raw_bytes = read_file_unbuffered_win32(path_str) if unbuffered else Path(path_str).read_bytes()
    return preprocess_jpeg_bytes(raw_bytes)


# ---------------------------------------------------------------------------
# Read-only SharedMemory JPEG Arena for zero-copy `ram_cached` multiprocessing
# ---------------------------------------------------------------------------
_WORKER_SHM: shared_memory.SharedMemory | None = None
_WORKER_OFFSETS: np.ndarray | None = None
_WORKER_LENGTHS: np.ndarray | None = None


def _close_worker_shm() -> None:
    global _WORKER_SHM
    if _WORKER_SHM is not None:
        try:
            _WORKER_SHM.close()
        except Exception:
            pass
        _WORKER_SHM = None


def _process_worker_init(
    cpus: list[int],
    shm_name: str | None = None,
    offsets: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
) -> None:
    """Top-level Windows `spawn` initializer: single-thread lock + CPU affinity + optional shm attach."""
    global _WORKER_SHM, _WORKER_OFFSETS, _WORKER_LENGTHS
    enforce_single_thread()
    apply_process_affinity(cpus)
    if shm_name is not None:
        _WORKER_SHM = shared_memory.SharedMemory(name=shm_name, create=False)
        _WORKER_OFFSETS = offsets
        _WORKER_LENGTHS = lengths
        atexit.register(_close_worker_shm)


def _process_arena_index_checksum(idx: int) -> float:
    assert _WORKER_SHM is not None and _WORKER_OFFSETS is not None and _WORKER_LENGTHS is not None
    off = int(_WORKER_OFFSETS[idx])
    ln = int(_WORKER_LENGTHS[idx])
    view = np.ndarray((ln,), dtype=np.uint8, buffer=_WORKER_SHM.buf, offset=off)
    tensor = preprocess_jpeg_bytes(view)
    return float(tensor.sum(dtype=np.float64))


def _process_arena_index_tensor(idx: int) -> np.ndarray:
    assert _WORKER_SHM is not None and _WORKER_OFFSETS is not None and _WORKER_LENGTHS is not None
    off = int(_WORKER_OFFSETS[idx])
    ln = int(_WORKER_LENGTHS[idx])
    view = np.ndarray((ln,), dtype=np.uint8, buffer=_WORKER_SHM.buf, offset=off)
    return preprocess_jpeg_bytes(view)


def _process_path_checksum(path_str: str) -> float:
    return float(preprocess_file_path(path_str, unbuffered=False).sum(dtype=np.float64))


def _process_path_unbuffered_checksum(path_str: str) -> float:
    return float(preprocess_file_path(path_str, unbuffered=True).sum(dtype=np.float64))


class JpegSharedArena:
    """Contiguous read-only SharedMemory arena holding all unique JPEG byte blobs in RAM."""

    def __init__(self, file_paths: Sequence[Path | str]) -> None:
        blobs = [Path(p).read_bytes() for p in file_paths]
        self.count = len(blobs)
        self.lengths = np.array([len(b) for b in blobs], dtype=np.int64)
        self.offsets = np.zeros(self.count, dtype=np.int64)
        if self.count > 1:
            np.cumsum(self.lengths[:-1], out=self.offsets[1:])
        self.total_bytes = int(self.lengths.sum())
        self.shm = shared_memory.SharedMemory(create=True, size=max(self.total_bytes, 1))
        dst = np.ndarray((self.total_bytes,), dtype=np.uint8, buffer=self.shm.buf)
        pos = 0
        self.views: list[memoryview] = []
        base_mv = memoryview(self.shm.buf)
        for b in blobs:
            n = len(b)
            dst[pos : pos + n] = np.frombuffer(b, dtype=np.uint8)
            self.views.append(base_mv[pos : pos + n])
            pos += n

    def get_view(self, idx: int) -> memoryview:
        return self.views[idx]

    def close_and_unlink(self) -> None:
        self.views.clear()
        if self.shm is not None:
            try:
                self.shm.close()
            finally:
                try:
                    self.shm.unlink()
                except FileNotFoundError:
                    pass
                self.shm = None


def run_serial_ram(
    arena: JpegSharedArena,
    indices: Sequence[int],
    affinity_mode: str = "unpinned",
    *,
    return_tensors: bool = False,
) -> dict:
    """Execute serial L1 preprocessing from in-RAM JPEG arena."""
    enforce_single_thread()
    cpus = resolve_affinity_cpus(affinity_mode, 1)
    apply_process_affinity(cpus)

    t0 = time.perf_counter()
    startup_s = time.perf_counter() - t0

    t_run = time.perf_counter()
    if return_tensors:
        tensors = [preprocess_jpeg_bytes(arena.get_view(i)) for i in indices]
        steady_s = time.perf_counter() - t_run
        checksum = float(sum(float(t.sum(dtype=np.float64)) for t in tensors))
        apply_process_affinity(ALL_LOGICAL_CPUS)
        return {"startup_s": startup_s, "steady_state_s": steady_s, "teardown_s": 0.0, "checksum": checksum, "tensors": tensors}

    checksum = 0.0
    for i in indices:
        t = preprocess_jpeg_bytes(arena.get_view(i))
        checksum += float(t.sum(dtype=np.float64))
    steady_s = time.perf_counter() - t_run
    apply_process_affinity(ALL_LOGICAL_CPUS)
    return {"startup_s": startup_s, "steady_state_s": steady_s, "teardown_s": 0.0, "checksum": checksum}


def run_threads_ram(
    arena: JpegSharedArena,
    indices: Sequence[int],
    n_workers: int,
    affinity_mode: str = "unpinned",
    *,
    warmup_indices: Sequence[int] = (),
    return_tensors: bool = False,
) -> dict:
    """Execute multi-threaded L1 preprocessing (`ThreadPoolExecutor`) from in-RAM JPEG arena."""
    enforce_single_thread()
    cpus = resolve_affinity_cpus(affinity_mode, n_workers)
    apply_process_affinity(cpus)

    def _thread_init() -> None:
        enforce_single_thread()

    views = arena.views

    def _work_chunk_checksum(chunk: Sequence[int]) -> float:
        acc = 0.0
        for i in chunk:
            acc += float(preprocess_jpeg_bytes(views[i]).sum(dtype=np.float64))
        return acc

    def _work_tensor(i: int) -> np.ndarray:
        return preprocess_jpeg_bytes(views[i])

    chunk_sz = 32
    idx_chunks = [indices[pos : pos + chunk_sz] for pos in range(0, len(indices), chunk_sz)]
    warm_chunks = [warmup_indices[pos : pos + chunk_sz] for pos in range(0, len(warmup_indices), chunk_sz)] if warmup_indices else []

    t0 = time.perf_counter()
    ex = cf.ThreadPoolExecutor(max_workers=n_workers, initializer=_thread_init)
    # Touch all worker threads during startup/warmup so pool spin-up is cleanly isolated
    list(ex.map(lambda x: x, range(n_workers)))
    startup_s = time.perf_counter() - t0

    try:
        if warm_chunks:
            _ = sum(ex.map(_work_chunk_checksum, warm_chunks))

        t_run = time.perf_counter()
        if return_tensors:
            tensors = list(ex.map(_work_tensor, indices))
            steady_s = time.perf_counter() - t_run
            checksum = float(sum(float(t.sum(dtype=np.float64)) for t in tensors))
        else:
            checksum = float(sum(ex.map(_work_chunk_checksum, idx_chunks)))
            steady_s = time.perf_counter() - t_run
            tensors = None
    finally:
        t_td = time.perf_counter()
        ex.shutdown(wait=True)
        teardown_s = time.perf_counter() - t_td
        apply_process_affinity(ALL_LOGICAL_CPUS)

    out = {"startup_s": startup_s, "steady_state_s": steady_s, "teardown_s": teardown_s, "checksum": checksum}
    if return_tensors:
        out["tensors"] = tensors
    return out


def _noop_pid(_: int) -> int:
    return os.getpid()


def run_processes_ram(
    arena: JpegSharedArena,
    indices: Sequence[int],
    n_workers: int,
    chunksize: int = 32,
    affinity_mode: str = "unpinned",
    *,
    warmup_indices: Sequence[int] = (),
    return_tensors: bool = False,
) -> dict:
    """Execute multi-process L1 preprocessing (`ProcessPoolExecutor`, Windows `spawn`) via SharedMemory arena."""
    enforce_single_thread()
    cpus = resolve_affinity_cpus(affinity_mode, n_workers)
    ctx = mp.get_context("spawn")

    t0 = time.perf_counter()
    ex = cf.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_process_worker_init,
        initargs=(cpus, arena.shm.name, arena.offsets, arena.lengths),
    )
    # Force eager spawn + module import + shm attachment of all N workers inside startup_s
    _ = list(ex.map(_noop_pid, range(n_workers), chunksize=1))
    startup_s = time.perf_counter() - t0

    try:
        if warmup_indices:
            _ = sum(ex.map(_process_arena_index_checksum, warmup_indices, chunksize=max(1, min(chunksize, len(warmup_indices)))))

        t_run = time.perf_counter()
        if return_tensors:
            tensors = list(ex.map(_process_arena_index_tensor, indices, chunksize=max(1, min(chunksize, len(indices)))))
            steady_s = time.perf_counter() - t_run
            checksum = float(sum(float(t.sum(dtype=np.float64)) for t in tensors))
        else:
            checksum = float(sum(ex.map(_process_arena_index_checksum, indices, chunksize=chunksize)))
            steady_s = time.perf_counter() - t_run
            tensors = None
    finally:
        t_td = time.perf_counter()
        ex.shutdown(wait=True)
        teardown_s = time.perf_counter() - t_td
        apply_process_affinity(ALL_LOGICAL_CPUS)

    out = {"startup_s": startup_s, "steady_state_s": steady_s, "teardown_s": teardown_s, "checksum": checksum}
    if return_tensors:
        out["tensors"] = tensors
    return out


def run_storage_mode_pass(
    file_paths: Sequence[str],
    backend: str,
    n_workers: int,
    storage_mode: str,
    chunksize: int = 32,
    affinity_mode: str = "unpinned",
) -> dict:
    """Execute single-pass storage comparison (`cold_disk` via Win32 NO_BUFFERING vs `os_page_cache`)."""
    enforce_single_thread()
    cpus = resolve_affinity_cpus(affinity_mode, n_workers)
    unbuffered = storage_mode == "cold_disk"

    if backend == "serial":
        apply_process_affinity(cpus)
        t_run = time.perf_counter()
        checksum = 0.0
        for p in file_paths:
            checksum += float(preprocess_file_path(p, unbuffered=unbuffered).sum(dtype=np.float64))
        steady_s = time.perf_counter() - t_run
        apply_process_affinity(ALL_LOGICAL_CPUS)
        return {"startup_s": 0.0, "steady_state_s": steady_s, "teardown_s": 0.0, "checksum": checksum}

    if backend == "threads":
        apply_process_affinity(cpus)
        t0 = time.perf_counter()
        ex = cf.ThreadPoolExecutor(max_workers=n_workers, initializer=enforce_single_thread)
        list(ex.map(lambda x: x, range(n_workers)))
        startup_s = time.perf_counter() - t0
        try:
            chunk_sz = 32
            path_chunks = [file_paths[pos : pos + chunk_sz] for pos in range(0, len(file_paths), chunk_sz)]

            def _chunk_fn(p_chunk: Sequence[str]) -> float:
                acc = 0.0
                for p in p_chunk:
                    acc += float(preprocess_file_path(p, unbuffered=unbuffered).sum(dtype=np.float64))
                return acc

            t_run = time.perf_counter()
            checksum = float(sum(ex.map(_chunk_fn, path_chunks)))
            steady_s = time.perf_counter() - t_run
        finally:
            t_td = time.perf_counter()
            ex.shutdown(wait=True)
            teardown_s = time.perf_counter() - t_td
            apply_process_affinity(ALL_LOGICAL_CPUS)
        return {"startup_s": startup_s, "steady_state_s": steady_s, "teardown_s": teardown_s, "checksum": checksum}

    if backend == "processes":
        ctx = mp.get_context("spawn")
        t0 = time.perf_counter()
        ex = cf.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_process_worker_init,
            initargs=(cpus, None, None, None),
        )
        _ = list(ex.map(_noop_pid, range(n_workers), chunksize=1))
        startup_s = time.perf_counter() - t0
        try:
            fn = _process_path_unbuffered_checksum if unbuffered else _process_path_checksum
            t_run = time.perf_counter()
            checksum = float(sum(ex.map(fn, file_paths, chunksize=chunksize)))
            steady_s = time.perf_counter() - t_run
        finally:
            t_td = time.perf_counter()
            ex.shutdown(wait=True)
            teardown_s = time.perf_counter() - t_td
            apply_process_affinity(ALL_LOGICAL_CPUS)
        return {"startup_s": startup_s, "steady_state_s": steady_s, "teardown_s": teardown_s, "checksum": checksum}

    raise ValueError(f"Unsupported backend for storage_mode pass: {backend!r}")

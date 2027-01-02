"""Stage 2 (L2 Producer-Consumer Pipeline Parallelism): Three Pipeline Architectures.

Architectures:
1. `sequential` (`N=0`): Main thread CPU decode/crop/normalize -> H2D -> FP16 GPU forward.
2. `pytorch_dataloader`: `torch.utils.data.DataLoader` (`num_workers=N`, `pin_memory`,
   `prefetch_factor`, `persistent_workers`, single-thread worker init + affinity).
3. `custom_shm_ring`: Bounded `multiprocessing.shared_memory` ring buffer (`K` pre-allocated
   batch slots pre-faulted during startup, bounded `free_q`/`ready_q` with `10s` timeouts,
   pure-CPU spawned producers via `src.shm_worker`, `None` sentinel + `stop_event` shutdown,
   and reusable consumer pinned-memory double-buffer staging).
"""

from __future__ import annotations

import gc
import multiprocessing as mp
from multiprocessing import shared_memory
import queue
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models import forward_fp16
from src.preprocess import (
    ALL_LOGICAL_CPUS,
    CROP_SIZE,
    apply_process_affinity,
    enforce_single_thread,
    preprocess_file_path,
    resolve_affinity_cpus,
)
from src.shm_worker import shm_ring_producer_loop


class MriPathDataset(Dataset):
    """Top-level picklable PyTorch Dataset returning `(item_id, chw_float32_tensor)`."""

    def __init__(self, items: Sequence[tuple[int, str]], *, unbuffered: bool = False) -> None:
        self.items = list(items)
        self.unbuffered = unbuffered

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        item_id, path_str = self.items[idx]
        arr = preprocess_file_path(path_str, unbuffered=self.unbuffered)
        return int(item_id), torch.from_numpy(arr)


class _DlWorkerInit:
    """Top-level picklable `worker_init_fn` enforcing single-thread OpenCV/PyTorch + CPU affinity."""

    def __init__(self, cpus: list[int]) -> None:
        self.cpus = list(cpus)

    def __call__(self, worker_id: int) -> None:
        enforce_single_thread()
        torch.set_num_threads(1)
        apply_process_affinity(self.cpus)


def _prewarm_tail_kernel(model: nn.Module, batch_size: int, n_target: int, device: torch.device) -> None:
    """Pre-compile CUDA/cuDNN kernels for full batch `B` and any partial tail batch before timing."""
    sizes = {batch_size}
    rem = n_target % batch_size
    if rem > 0:
        sizes.add(rem)
    for b_sz in sorted(sizes):
        dummy = torch.zeros((b_sz, 3, CROP_SIZE, CROP_SIZE), dtype=torch.float32, device=device)
        _ = forward_fp16(model, dummy)
    torch.cuda.synchronize(device)


def _drain_queue_nowait(q: Any) -> None:
    while True:
        try:
            q.get_nowait()
        except Exception:
            break


def _summarize_batch_timings(
    *,
    startup_s: float,
    steady_state_s: float,
    teardown_s: float,
    n_target_expected: int,
    seen_ids: list[int],
    batch_e2e_ms_full: list[float],
    batch_e2e_ms_all: list[float],
    queue_wait_ms_all: list[float],
    h2d_ms_all: list[float],
    gpu_ms_all: list[float],
    checksum: float,
    logits_by_id: dict[int, np.ndarray] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if len(seen_ids) != n_target_expected:
        raise RuntimeError(f"Accounting failure: expected {n_target_expected} target items, got {len(seen_ids)}")
    if len(set(seen_ids)) != n_target_expected:
        raise RuntimeError(f"Duplicate item IDs detected: {len(seen_ids)} total vs {len(set(seen_ids))} unique")

    lat_ref = np.asarray(batch_e2e_ms_full if batch_e2e_ms_full else batch_e2e_ms_all, dtype=np.float64)
    p50, p95, p99 = np.percentile(lat_ref, [50.0, 95.0, 99.0]) if lat_ref.size > 0 else (0.0, 0.0, 0.0)

    total_wall_ms = steady_state_s * 1000.0
    sum_q_wait = float(np.sum(queue_wait_ms_all))
    sum_h2d = float(np.sum(h2d_ms_all))
    sum_gpu = float(np.sum(gpu_ms_all))
    gpu_busy_ms = sum_h2d + sum_gpu

    gpu_active_pct = min(100.0, 100.0 * gpu_busy_ms / total_wall_ms) if total_wall_ms > 0 else 0.0
    gpu_idle_pct = max(0.0, 100.0 - gpu_active_pct)
    queue_stall_pct = min(100.0, 100.0 * sum_q_wait / total_wall_ms) if total_wall_ms > 0 else 0.0

    n_batches = max(len(batch_e2e_ms_all), 1)
    out: dict[str, Any] = {
        "startup_s": startup_s,
        "steady_state_s": steady_state_s,
        "teardown_s": teardown_s,
        "n_items": len(seen_ids),
        "n_batches": len(batch_e2e_ms_all),
        "p50_batch_ms": round(float(p50), 3),
        "p95_batch_ms": round(float(p95), 3),
        "p99_batch_ms": round(float(p99), 3),
        "mean_queue_wait_ms": round(sum_q_wait / n_batches, 3),
        "mean_h2d_ms": round(sum_h2d / n_batches, 3),
        "mean_gpu_ms": round(sum_gpu / n_batches, 3),
        "gpu_idle_pct": round(float(gpu_idle_pct), 2),
        "queue_stall_pct": round(float(queue_stall_pct), 2),
        "checksum": checksum,
    }
    if extra:
        out.update(extra)
    if logits_by_id is not None:
        out["seen_ids"] = seen_ids
        out["logits_by_id"] = logits_by_id
    return out


def run_sequential_l2(
    model: nn.Module,
    target_items: Sequence[tuple[int, str]],
    *,
    warmup_items: Sequence[tuple[int, str]] = (),
    batch_size: int = 32,
    pin_memory: bool = False,
    storage_mode: str = "os_page_cache",
    affinity_mode: str = "unpinned",
    device_str: str = "cuda",
    collect_outputs: bool = False,
    max_batches: int | None = None,
    sampler: Any = None,
) -> dict[str, Any]:
    """L2 Baseline 1 (`N=0`): Synchronous main-thread CPU prep -> H2D -> FP16 GPU inference."""
    enforce_single_thread()
    torch.set_num_threads(1)
    device = torch.device(device_str)
    cpus = resolve_affinity_cpus(affinity_mode, 1)
    apply_process_affinity(cpus)
    unbuffered = storage_mode == "cold_disk"

    t_init0 = time.perf_counter()
    _prewarm_tail_kernel(model, batch_size, len(target_items), device)
    host_buf = torch.empty(
        (batch_size, 3, CROP_SIZE, CROP_SIZE),
        dtype=torch.float32,
        pin_memory=(pin_memory and device.type == "cuda"),
    )
    host_np = host_buf.numpy()

    # Warmup batches (excluded from steady-state timer)
    if warmup_items:
        for pos in range(0, len(warmup_items), batch_size):
            chunk = warmup_items[pos : pos + batch_size]
            vb = len(chunk)
            for i, (_, p_str) in enumerate(chunk):
                host_np[i] = preprocess_file_path(p_str, unbuffered=unbuffered)
            x_gpu = host_buf[:vb].to(device, non_blocking=pin_memory)
            _ = forward_fp16(model, x_gpu)
        torch.cuda.synchronize(device)

    startup_s = time.perf_counter() - t_init0

    seen_ids: list[int] = []
    logits_by_id: dict[int, np.ndarray] | None = {} if collect_outputs else None
    batch_e2e_ms_full: list[float] = []
    batch_e2e_ms_all: list[float] = []
    queue_wait_ms_all: list[float] = []
    h2d_ms_all: list[float] = []
    gpu_ms_all: list[float] = []
    checksum = 0.0

    ev_h2d_0 = torch.cuda.Event(enable_timing=True)
    ev_gpu_0 = torch.cuda.Event(enable_timing=True)
    ev_gpu_1 = torch.cuda.Event(enable_timing=True)

    try:
        torch.cuda.synchronize(device)
        if sampler is not None and hasattr(sampler, "mark_steady_start"):
            sampler.mark_steady_start()
        t_steady0 = time.perf_counter()
        t_step0 = t_steady0

        b_count = 0
        for pos in range(0, len(target_items), batch_size):
            if max_batches is not None and b_count >= max_batches:
                break
            chunk = target_items[pos : pos + batch_size]
            vb = len(chunk)
            for i, (item_id, p_str) in enumerate(chunk):
                host_np[i] = preprocess_file_path(p_str, unbuffered=unbuffered)
                seen_ids.append(int(item_id))
            t_ready = time.perf_counter()

            ev_h2d_0.record()
            x_gpu = host_buf[:vb].to(device, non_blocking=pin_memory)
            ev_gpu_0.record()
            logits = forward_fp16(model, x_gpu)
            ev_gpu_1.record()
            torch.cuda.synchronize(device)
            t_step1 = time.perf_counter()

            q_ms = (t_ready - t_step0) * 1000.0
            e2e_ms = (t_step1 - t_step0) * 1000.0
            h2d_ms = float(ev_h2d_0.elapsed_time(ev_gpu_0))
            gpu_ms = float(ev_gpu_0.elapsed_time(ev_gpu_1))

            queue_wait_ms_all.append(q_ms)
            batch_e2e_ms_all.append(e2e_ms)
            if vb == batch_size:
                batch_e2e_ms_full.append(e2e_ms)
            h2d_ms_all.append(h2d_ms)
            gpu_ms_all.append(gpu_ms)

            logits_f32 = logits.float().cpu().numpy()
            checksum += float(logits_f32.sum(dtype=np.float64))
            if logits_by_id is not None:
                for i, (item_id, _) in enumerate(chunk):
                    logits_by_id[int(item_id)] = logits_f32[i]

            b_count += 1
            t_step0 = time.perf_counter()

        steady_state_s = time.perf_counter() - t_steady0
    finally:
        apply_process_affinity(ALL_LOGICAL_CPUS)

    expected = len(seen_ids) if max_batches is not None else len(target_items)
    return _summarize_batch_timings(
        startup_s=startup_s,
        steady_state_s=steady_state_s,
        teardown_s=0.0,
        n_target_expected=expected,
        seen_ids=seen_ids,
        batch_e2e_ms_full=batch_e2e_ms_full,
        batch_e2e_ms_all=batch_e2e_ms_all,
        queue_wait_ms_all=queue_wait_ms_all,
        h2d_ms_all=h2d_ms_all,
        gpu_ms_all=gpu_ms_all,
        checksum=checksum,
        logits_by_id=logits_by_id,
    )


def run_pytorch_dataloader_l2(
    model: nn.Module,
    target_items: Sequence[tuple[int, str]],
    *,
    warmup_items: Sequence[tuple[int, str]] = (),
    n_workers: int = 2,
    batch_size: int = 32,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    storage_mode: str = "os_page_cache",
    affinity_mode: str = "unpinned",
    device_str: str = "cuda",
    collect_outputs: bool = False,
    max_batches: int | None = None,
    sampler: Any = None,
) -> dict[str, Any]:
    """L2 Architecture 2: Standard `torch.utils.data.DataLoader` producer-consumer pipeline."""
    enforce_single_thread()
    torch.set_num_threads(1)
    device = torch.device(device_str)
    cpus = resolve_affinity_cpus(affinity_mode, max(1, n_workers))
    if n_workers == 0:
        apply_process_affinity(cpus)

    unbuffered = storage_mode == "cold_disk"
    n_warm_batches = 0
    stream_items: list[tuple[int, str]] = []
    if warmup_items:
        # Pad/trim warmup_items to an exact multiple of batch_size so target batches align cleanly
        rem = len(warmup_items) % batch_size
        usable_warm = list(warmup_items[: len(warmup_items) - rem]) if len(warmup_items) >= batch_size else []
        n_warm_batches = len(usable_warm) // batch_size
        stream_items.extend([(-100000 - i, p) for i, (_, p) in enumerate(usable_warm)])
    stream_items.extend(target_items)

    dataset = MriPathDataset(stream_items, unbuffered=unbuffered)
    dl_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": n_workers,
        "pin_memory": (pin_memory and device.type == "cuda"),
        "drop_last": False,
    }
    if n_workers > 0:
        dl_kwargs["prefetch_factor"] = prefetch_factor
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["worker_init_fn"] = _DlWorkerInit(cpus)
        dl_kwargs["multiprocessing_context"] = "spawn"
        dl_kwargs["timeout"] = 60.0

    t_init0 = time.perf_counter()
    _prewarm_tail_kernel(model, batch_size, len(target_items), device)
    loader = DataLoader(dataset, **dl_kwargs)
    dl_iter = iter(loader)

    seen_ids: list[int] = []
    logits_by_id: dict[int, np.ndarray] | None = {} if collect_outputs else None
    batch_e2e_ms_full: list[float] = []
    batch_e2e_ms_all: list[float] = []
    queue_wait_ms_all: list[float] = []
    h2d_ms_all: list[float] = []
    gpu_ms_all: list[float] = []
    checksum = 0.0

    ev_h2d_0 = torch.cuda.Event(enable_timing=True)
    ev_gpu_0 = torch.cuda.Event(enable_timing=True)
    ev_gpu_1 = torch.cuda.Event(enable_timing=True)

    startup_s: float | None = None
    steady_state_s = 0.0
    try:
        # Pull warmup batches inside startup/warmup window so Windows `spawn` cost is isolated in startup_s
        for wb in range(n_warm_batches):
            _, x_cpu = next(dl_iter)
            x_gpu = x_cpu.to(device, non_blocking=pin_memory)
            _ = forward_fp16(model, x_gpu)
            if wb == 0:
                torch.cuda.synchronize(device)
                startup_s = time.perf_counter() - t_init0

        torch.cuda.synchronize(device)
        if startup_s is None:
            startup_s = time.perf_counter() - t_init0

        if sampler is not None and hasattr(sampler, "mark_steady_start"):
            sampler.mark_steady_start()
        t_steady0 = time.perf_counter()
        t_step0 = t_steady0
        b_count = 0

        while True:
            if max_batches is not None and b_count >= max_batches:
                break
            try:
                b_ids, x_cpu = next(dl_iter)
            except StopIteration:
                break
            t_ready = time.perf_counter()
            vb = int(x_cpu.shape[0])

            ev_h2d_0.record()
            x_gpu = x_cpu.to(device, non_blocking=pin_memory)
            ev_gpu_0.record()
            logits = forward_fp16(model, x_gpu)
            ev_gpu_1.record()
            torch.cuda.synchronize(device)
            t_step1 = time.perf_counter()

            q_ms = (t_ready - t_step0) * 1000.0
            e2e_ms = (t_step1 - t_step0) * 1000.0
            h2d_ms = float(ev_h2d_0.elapsed_time(ev_gpu_0))
            gpu_ms = float(ev_gpu_0.elapsed_time(ev_gpu_1))

            queue_wait_ms_all.append(q_ms)
            batch_e2e_ms_all.append(e2e_ms)
            if vb == batch_size:
                batch_e2e_ms_full.append(e2e_ms)
            h2d_ms_all.append(h2d_ms)
            gpu_ms_all.append(gpu_ms)

            ids_list = [int(v) for v in b_ids.tolist()]
            seen_ids.extend(ids_list)

            logits_f32 = logits.float().cpu().numpy()
            checksum += float(logits_f32.sum(dtype=np.float64))
            if logits_by_id is not None:
                for i, item_id in enumerate(ids_list):
                    logits_by_id[item_id] = logits_f32[i]

            b_count += 1
            t_step0 = time.perf_counter()

        steady_state_s = time.perf_counter() - t_steady0
    finally:
        t_td0 = time.perf_counter()
        if hasattr(dl_iter, "_shutdown_workers"):
            dl_iter._shutdown_workers()  # type: ignore[attr-defined]
        del dl_iter
        del loader
        gc.collect()
        teardown_s = time.perf_counter() - t_td0
        apply_process_affinity(ALL_LOGICAL_CPUS)

    expected = len(seen_ids) if max_batches is not None else len(target_items)
    return _summarize_batch_timings(
        startup_s=startup_s,
        steady_state_s=steady_state_s,
        teardown_s=teardown_s,
        n_target_expected=expected,
        seen_ids=seen_ids,
        batch_e2e_ms_full=batch_e2e_ms_full,
        batch_e2e_ms_all=batch_e2e_ms_all,
        queue_wait_ms_all=queue_wait_ms_all,
        h2d_ms_all=h2d_ms_all,
        gpu_ms_all=gpu_ms_all,
        checksum=checksum,
        logits_by_id=logits_by_id,
    )


def run_custom_shm_ring_l2(
    model: nn.Module,
    target_items: Sequence[tuple[int, str]],
    *,
    warmup_items: Sequence[tuple[int, str]] = (),
    n_workers: int = 2,
    ring_slots: int = 4,
    batch_size: int = 32,
    pin_memory: bool = True,
    storage_mode: str = "os_page_cache",
    affinity_mode: str = "unpinned",
    device_str: str = "cuda",
    queue_timeout_s: float = 10.0,
    collect_outputs: bool = False,
    max_batches: int | None = None,
    worker_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """L2 Architecture 3: Custom bounded `SharedMemory` ring-buffer producer-consumer pipeline.

    `worker_modes` gives each worker its own mode, e.g. CPU and integrated-GPU workers pulling
    from the same queue, and makes all workers start together.
    """
    if worker_modes is not None and len(worker_modes) != n_workers:
        raise ValueError("worker_modes needs one entry per worker")
    if n_workers < 1:
        raise ValueError("custom_shm_ring requires n_workers >= 1")
    if ring_slots < 2:
        raise ValueError("custom_shm_ring requires ring_slots (K) >= 2")

    enforce_single_thread()
    torch.set_num_threads(1)
    device = torch.device(device_str)
    cpus = resolve_affinity_cpus(affinity_mode, n_workers)
    ctx = mp.get_context("spawn")

    # Build warmup batches (negative batch_seq_idx; >= n_workers batches so every worker warms & faults shm)
    warmup_batches: list[tuple[int, list[tuple[int, str]]]] = []
    if warmup_items and len(warmup_items) >= batch_size:
        n_wb = max(len(warmup_items) // batch_size, n_workers)
        for w_idx in range(n_wb):
            chunk = [
                (-100000 - (w_idx * batch_size + j), warmup_items[(w_idx * batch_size + j) % len(warmup_items)][1])
                for j in range(batch_size)
            ]
            warmup_batches.append((-1 - w_idx, chunk))

    target_batches: list[tuple[int, list[tuple[int, str]]]] = []
    for b_idx, pos in enumerate(range(0, len(target_items), batch_size)):
        target_batches.append((b_idx, list(target_items[pos : pos + batch_size])))

    t_init0 = time.perf_counter()
    _prewarm_tail_kernel(model, batch_size, len(target_items), device)

    data_bytes = ring_slots * batch_size * 3 * CROP_SIZE * CROP_SIZE * 4
    ids_bytes = ring_slots * batch_size * 8

    data_shm = shared_memory.SharedMemory(create=True, size=data_bytes)
    ids_shm = shared_memory.SharedMemory(create=True, size=ids_bytes)
    data_shm_name = data_shm.name
    ids_shm_name = ids_shm.name

    # Pre-fault SharedMemory pages in parent before timing steady-state
    ring_data = np.ndarray(
        (ring_slots, batch_size, 3, CROP_SIZE, CROP_SIZE),
        dtype=np.float32,
        buffer=data_shm.buf,
    )
    ring_ids = np.ndarray(
        (ring_slots, batch_size),
        dtype=np.int64,
        buffer=ids_shm.buf,
    )
    ring_data.fill(0.0)
    ring_ids.fill(-1)

    # Reusable consumer pinned-memory staging buffer (avoids per-batch cudaHostAlloc churn)
    pinned_stage = torch.empty(
        (batch_size, 3, CROP_SIZE, CROP_SIZE),
        dtype=torch.float32,
        pin_memory=(pin_memory and device.type == "cuda"),
    )

    task_q = ctx.Queue()
    free_q = ctx.Queue(maxsize=ring_slots)
    ready_q = ctx.Queue(maxsize=ring_slots + n_workers + 2)
    steady_gate_event = ctx.Event()
    stop_event = ctx.Event()
    if not warmup_batches:
        steady_gate_event.set()

    for s_id in range(ring_slots):
        free_q.put(s_id)

    for wb in warmup_batches:
        task_q.put(wb)
    for tb in target_batches:
        task_q.put(tb)
    for _ in range(n_workers):
        task_q.put(None)  # Deterministic sentinel per worker

    start_barrier = ctx.Barrier(n_workers) if worker_modes is not None else None
    workers: list[mp.Process] = []
    for wid in range(n_workers):
        p = ctx.Process(
            target=shm_ring_producer_loop,
            args=(
                wid,
                cpus,
                data_shm_name,
                ids_shm_name,
                ring_slots,
                batch_size,
                worker_modes[wid] if worker_modes is not None else storage_mode,
                task_q,
                free_q,
                ready_q,
                steady_gate_event,
                stop_event,
                queue_timeout_s,
                start_barrier,
                target_items[0][1],
            ),
        )
        p.start()
        workers.append(p)

    seen_ids: list[int] = []
    logits_by_id: dict[int, np.ndarray] | None = {} if collect_outputs else None
    batch_e2e_ms_full: list[float] = []
    batch_e2e_ms_all: list[float] = []
    queue_wait_ms_all: list[float] = []
    h2d_ms_all: list[float] = []
    gpu_ms_all: list[float] = []
    checksum = 0.0
    startup_s: float | None = None
    steady_state_s = 0.0
    forced_terminations = 0

    ev_h2d_0 = torch.cuda.Event(enable_timing=True)
    ev_gpu_0 = torch.cuda.Event(enable_timing=True)
    ev_gpu_1 = torch.cuda.Event(enable_timing=True)

    try:
        done_workers = 0
        warm_consumed = 0
        n_warm_expected = len(warmup_batches)

        # 1. Consume warmup batches first (first warmup batch locks startup_s!)
        while warm_consumed < n_warm_expected:
            msg_type, a, b, c = ready_q.get(timeout=queue_timeout_s)
            if msg_type == "ERROR":
                raise RuntimeError(f"Ring worker {a} error during warmup: {b}")
            if msg_type == "DONE":
                done_workers += 1
                continue
            slot_id, vb = int(a), int(b)
            pinned_stage[:vb].copy_(torch.from_numpy(ring_data[slot_id, :vb]))
            free_q.put(slot_id, timeout=queue_timeout_s)
            x_gpu = pinned_stage[:vb].to(device, non_blocking=pin_memory)
            _ = forward_fp16(model, x_gpu)
            warm_consumed += 1
            if startup_s is None:
                torch.cuda.synchronize(device)
                startup_s = time.perf_counter() - t_init0

        torch.cuda.synchronize(device)
        if startup_s is None:
            startup_s = time.perf_counter() - t_init0

        # 2. Release barrier and begin steady-state timed consumption
        t_steady0 = time.perf_counter()
        steady_gate_event.set()
        t_step0 = t_steady0
        b_count = 0

        while done_workers < n_workers:
            if max_batches is not None and b_count >= max_batches:
                break
            try:
                msg_type, a, b, c = ready_q.get(timeout=queue_timeout_s)
            except queue.Empty as exc:
                raise TimeoutError(f"Consumer timed out after {queue_timeout_s}s waiting on ready_q") from exc

            if msg_type == "ERROR":
                raise RuntimeError(f"Ring worker {a} failed: {b}")
            if msg_type == "DONE":
                done_workers += 1
                continue

            slot_id, vb, b_seq = int(a), int(b), int(c)
            # Stage slot into consumer pinned buffer and IMMEDIATELY recycle slot_id to free_q
            # so CPU producers refill it in parallel with GPU H2D + compute!
            ids_batch = ring_ids[slot_id, :vb].copy()
            pinned_stage[:vb].copy_(torch.from_numpy(ring_data[slot_id, :vb]))
            free_q.put(slot_id, timeout=queue_timeout_s)
            t_ready = time.perf_counter()

            # Defensive check in case an out-of-order warmup batch arrived after n_warm_expected
            if b_seq < 0:
                x_gpu = pinned_stage[:vb].to(device, non_blocking=pin_memory)
                _ = forward_fp16(model, x_gpu)
                torch.cuda.synchronize(device)
                t_step0 = time.perf_counter()
                continue

            ev_h2d_0.record()
            x_gpu = pinned_stage[:vb].to(device, non_blocking=pin_memory)
            ev_gpu_0.record()
            logits = forward_fp16(model, x_gpu)
            ev_gpu_1.record()
            torch.cuda.synchronize(device)
            t_step1 = time.perf_counter()

            q_ms = (t_ready - t_step0) * 1000.0
            e2e_ms = (t_step1 - t_step0) * 1000.0
            h2d_ms = float(ev_h2d_0.elapsed_time(ev_gpu_0))
            gpu_ms = float(ev_gpu_0.elapsed_time(ev_gpu_1))

            queue_wait_ms_all.append(q_ms)
            batch_e2e_ms_all.append(e2e_ms)
            if vb == batch_size:
                batch_e2e_ms_full.append(e2e_ms)
            h2d_ms_all.append(h2d_ms)
            gpu_ms_all.append(gpu_ms)

            ids_list = [int(v) for v in ids_batch.tolist()]
            seen_ids.extend(ids_list)

            logits_f32 = logits.float().cpu().numpy()
            checksum += float(logits_f32.sum(dtype=np.float64))
            if logits_by_id is not None:
                for i, item_id in enumerate(ids_list):
                    logits_by_id[item_id] = logits_f32[i]

            b_count += 1
            t_step0 = time.perf_counter()

        steady_state_s = time.perf_counter() - t_steady0
    finally:
        t_td0 = time.perf_counter()
        stop_event.set()
        steady_gate_event.set()
        _drain_queue_nowait(task_q)
        _drain_queue_nowait(ready_q)
        _drain_queue_nowait(free_q)

        for p in workers:
            p.join(timeout=5.0)
            if p.is_alive():
                forced_terminations += 1
                p.terminate()
                p.join(timeout=2.0)

        _drain_queue_nowait(ready_q)
        for q_obj in (task_q, free_q, ready_q):
            try:
                q_obj.close()
                q_obj.join_thread()
            except Exception:
                pass

        # Release NumPy views before closing SharedMemory handles (mandatory on Windows!)
        del ring_data
        del ring_ids

        for shm_obj in (data_shm, ids_shm):
            try:
                shm_obj.close()
            finally:
                try:
                    shm_obj.unlink()
                except FileNotFoundError:
                    pass

        teardown_s = time.perf_counter() - t_td0
        apply_process_affinity(ALL_LOGICAL_CPUS)

    expected = len(seen_ids) if max_batches is not None else len(target_items)
    return _summarize_batch_timings(
        startup_s=startup_s if startup_s is not None else 0.0,
        steady_state_s=steady_state_s,
        teardown_s=teardown_s,
        n_target_expected=expected,
        seen_ids=seen_ids,
        batch_e2e_ms_full=batch_e2e_ms_full,
        batch_e2e_ms_all=batch_e2e_ms_all,
        queue_wait_ms_all=queue_wait_ms_all,
        h2d_ms_all=h2d_ms_all,
        gpu_ms_all=gpu_ms_all,
        checksum=checksum,
        logits_by_id=logits_by_id,
        extra={
            "data_shm_name": data_shm_name,
            "ids_shm_name": ids_shm_name,
            "forced_terminations": forced_terminations,
            "ring_mb": round((data_bytes + ids_bytes) / (1024.0 * 1024.0), 2),
        },
    )

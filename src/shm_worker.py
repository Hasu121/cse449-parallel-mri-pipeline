"""Pure-CPU SharedMemory Ring-Buffer Producer Worker for Native Windows `spawn`.

Intentionally imports ZERO PyTorch modules so spawned producer processes avoid loading
multi-gigabyte CUDA DLLs on Windows, keeping worker RSS compact and `spawn` startup fast.
"""

from __future__ import annotations

from multiprocessing import shared_memory
import os
import queue
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from src.denoise import preprocess_with_denoise
from src.preprocess import (
    CROP_SIZE,
    apply_process_affinity,
    enforce_single_thread,
    preprocess_file_path,
)


def shm_ring_producer_loop(
    worker_id: int,
    cpus: list[int],
    data_shm_name: str,
    ids_shm_name: str,
    ring_slots: int,
    batch_size: int,
    storage_mode: str,
    task_q: Any,
    free_q: Any,
    ready_q: Any,
    steady_gate_event: Any,
    stop_event: Any,
    queue_timeout_s: float = 10.0,
    start_barrier: Any = None,
    warm_path: str = "",
) -> None:
    """Producer worker loop attaching to `SharedMemory` by string `name` only."""
    enforce_single_thread()
    apply_process_affinity(cpus)

    unbuffered = storage_mode == "cold_disk"
    data_shm: shared_memory.SharedMemory | None = None
    ids_shm: shared_memory.SharedMemory | None = None

    try:
        data_shm = shared_memory.SharedMemory(name=data_shm_name, create=False)
        ids_shm = shared_memory.SharedMemory(name=ids_shm_name, create=False)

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

        if start_barrier is not None:  # every worker (and its OpenCL kernels) is ready before any task is taken
            for _ in range(2):
                preprocess_with_denoise(warm_path, storage_mode)
            start_barrier.wait(timeout=120)

        poll_slice = 0.2
        while not stop_event.is_set():
            # 1. Pull next batch descriptor (or None sentinel) from task_q
            task = None
            waited = 0.0
            got_task = False
            while not stop_event.is_set():
                try:
                    task = task_q.get(timeout=poll_slice)
                    got_task = True
                    break
                except queue.Empty:
                    waited += poll_slice
                    if waited >= queue_timeout_s:
                        raise TimeoutError(f"Worker {worker_id} timed out waiting on task_q")

            if not got_task or stop_event.is_set() or task is None:
                break

            batch_seq_idx, items = task  # items: list[tuple[int, str]]
            valid_b = len(items)

            # Wait at barrier after warmup batches so timed target batches start cleanly at t_steady0
            if batch_seq_idx >= 0 and not steady_gate_event.is_set():
                waited = 0.0
                while not stop_event.is_set() and not steady_gate_event.wait(timeout=poll_slice):
                    waited += poll_slice
                    if waited >= queue_timeout_s:
                        raise TimeoutError(f"Worker {worker_id} timed out waiting on steady_gate_event")
                if stop_event.is_set():
                    break

            # 2. Acquire a free slot from bounded free_q (back-pressure point)
            slot_id: int | None = None
            waited = 0.0
            while not stop_event.is_set():
                try:
                    slot_id = int(free_q.get(timeout=poll_slice))
                    break
                except queue.Empty:
                    waited += poll_slice
                    if waited >= queue_timeout_s:
                        raise TimeoutError(f"Worker {worker_id} timed out waiting on free_q")

            if stop_event.is_set() or slot_id is None:
                break

            # 3. Decode, brain-contour crop, resize & float32 normalize directly into SharedMemory slot
            slot_tensor = ring_data[slot_id]
            slot_ids = ring_ids[slot_id]
            for pos, (item_id, path_str) in enumerate(items):
                slot_tensor[pos] = (
                    preprocess_with_denoise(path_str, storage_mode)
                    if storage_mode.startswith("denoise_")
                    else preprocess_file_path(path_str, unbuffered=unbuffered)
                )
                slot_ids[pos] = int(item_id)

            # 4. Publish filled slot to bounded ready_q
            waited = 0.0
            while not stop_event.is_set():
                try:
                    ready_q.put(("BATCH", slot_id, valid_b, batch_seq_idx), timeout=poll_slice)
                    break
                except queue.Full:
                    waited += poll_slice
                    if waited >= queue_timeout_s:
                        raise TimeoutError(f"Worker {worker_id} timed out pushing to ready_q")

    except BaseException as exc:
        try:
            ready_q.put(("ERROR", worker_id, f"{type(exc).__name__}: {exc}", -1), timeout=1.0)
        except Exception:
            pass
    finally:
        # Notify consumer of worker exit when completing normally
        if not stop_event.is_set():
            try:
                ready_q.put(("DONE", worker_id, 0, -1), timeout=2.0)
            except Exception:
                pass
        if data_shm is not None:
            try:
                data_shm.close()
            except Exception:
                pass
        if ids_shm is not None:
            try:
                ids_shm.close()
            except Exception:
                pass

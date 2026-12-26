"""Stage 3 Reusable GPU Kernels & Concurrency Runners (L3a, L3b, L3c, L4a, L4b).

Implements:
- L3a: Batch Size (`B in {1..64}`) x Precision (`FP32` SIMT vs. `FP16` Tensor Core) profiler
- L3b: H2D Transfer & Dual-Stream (`copy_stream` + `compute_stream`) double-buffered overlap
- L3c: CPU `float32` CHW (`19.3 MB`/batch) vs. GPU-offloaded `uint8` HWC (`4.8 MB`/batch) preprocessing
- L4a: Multi-process Windows WDDM concurrent inference (`spawn`, `mp.Barrier(K)`)
- L4b: Single-process multi-stream concurrent inference (`ThreadPoolExecutor`, `threading.Barrier(K)`,
       dedicated `torch.cuda.Stream` per worker synchronized via `stream_k.synchronize()`)
"""

from __future__ import annotations

import concurrent.futures as cf
import gc
import multiprocessing as mp
import os
import threading
import time
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn

from bench.harness import CpuTelemetrySampler
from src.models import (
    build_inference_model,
    forward_model,
    gpu_normalize_uint8_hwc,
)
from src.preprocess import (
    CROP_SIZE,
    brain_contour_crop_rgb,
    decode_jpeg_bytes_to_rgb,
    enforce_single_thread,
    normalize_rgb_to_chw,
)


def run_l3a_batch_precision(
    model: nn.Module,
    pinned_chw_pool: torch.Tensor,
    *,
    batch_size: int,
    precision: str,
    n_items: int,
    warmup_batches: int = 4,
    sampler: CpuTelemetrySampler | None = None,
) -> dict[str, Any]:
    """L3a: Benchmark batch size & precision (`fp32` vs `fp16`) from pinned host memory."""
    device = torch.device("cuda")
    n_pool = int(pinned_chw_pool.shape[0])
    assert n_items % batch_size == 0, f"n_items ({n_items}) must be divisible by batch_size ({batch_size})"
    n_batches = n_items // batch_size

    t_init0 = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    # Warmup passes (excluded from steady_state_s)
    for wb in range(warmup_batches):
        s = (wb * batch_size) % max(1, n_pool - batch_size + 1)
        x_gpu = pinned_chw_pool[s : s + batch_size].to(device, non_blocking=True)
        _ = forward_model(model, x_gpu, precision=precision)
    torch.cuda.synchronize(device)
    startup_s = time.perf_counter() - t_init0

    if sampler is not None:
        sampler.mark_steady_start()

    ev_h2d_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
    ev_gpu_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
    ev_gpu_1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
    batch_wall_ms: list[float] = []
    gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

    torch.cuda.synchronize(device)
    t_steady0 = time.perf_counter()
    for b in range(n_batches):
        t_b0 = time.perf_counter()
        s = (b * batch_size) % (n_pool - batch_size + 1) if n_pool >= batch_size else 0
        ev_h2d_0[b].record()
        x_gpu = pinned_chw_pool[s : s + batch_size].to(device, non_blocking=True)
        ev_gpu_0[b].record()
        out = forward_model(model, x_gpu, precision=precision)
        gpu_acc += out.float().sum(dtype=torch.float64)
        ev_gpu_1[b].record()
        torch.cuda.synchronize(device)
        batch_wall_ms.append((time.perf_counter() - t_b0) * 1000.0)

    steady_state_s = time.perf_counter() - t_steady0
    checksum = float(gpu_acc.item())

    h2d_ms_list = [float(ev_h2d_0[b].elapsed_time(ev_gpu_0[b])) for b in range(n_batches)]
    gpu_ms_list = [float(ev_gpu_0[b].elapsed_time(ev_gpu_1[b])) for b in range(n_batches)]
    p50, p95, p99 = np.percentile(np.asarray(batch_wall_ms, dtype=np.float64), [50.0, 95.0, 99.0])

    return {
        "startup_s": startup_s,
        "steady_state_s": steady_state_s,
        "teardown_s": 0.0,
        "n_items": n_items,
        "n_batches": n_batches,
        "mean_h2d_ms": round(float(np.mean(h2d_ms_list)), 3),
        "mean_gpu_ms": round(float(np.mean(gpu_ms_list)), 3),
        "p50_batch_ms": round(float(p50), 3),
        "p95_batch_ms": round(float(p95), 3),
        "p99_batch_ms": round(float(p99), 3),
        "checksum": checksum,
    }


def run_l3b_transfer_mode(
    model: nn.Module,
    pageable_chw_batches: Sequence[torch.Tensor],
    pinned_chw_batches: Sequence[torch.Tensor],
    *,
    transfer_mode: str,
    precision: str = "fp16",
    warmup_batches: int = 4,
    sampler: CpuTelemetrySampler | None = None,
    collect_outputs: bool = False,
) -> dict[str, Any]:
    """L3b: Compare `blocking_pageable`, `pinned_default_stream`, and `dual_stream_overlap`."""
    device = torch.device("cuda")
    n_batches = len(pinned_chw_batches)
    batch_size = int(pinned_chw_batches[0].shape[0])
    n_items = n_batches * batch_size

    t_init0 = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    for wb in range(min(warmup_batches, n_batches)):
        x_w = pinned_chw_batches[wb].to(device, non_blocking=True)
        _ = forward_model(model, x_w, precision=precision)
    torch.cuda.synchronize(device)

    outputs_list: list[np.ndarray] = []

    if transfer_mode == "blocking_pageable":
        startup_s = time.perf_counter() - t_init0
        if sampler is not None:
            sampler.mark_steady_start()

        ev_h2d_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_gpu_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_gpu_1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

        torch.cuda.synchronize(device)
        t_steady0 = time.perf_counter()
        for b in range(n_batches):
            ev_h2d_0[b].record()
            x_gpu = pageable_chw_batches[b].to(device, non_blocking=False)
            ev_gpu_0[b].record()
            out = forward_model(model, x_gpu, precision=precision)
            gpu_acc += out.float().sum(dtype=torch.float64)
            ev_gpu_1[b].record()
            if collect_outputs:
                outputs_list.append(out.float().cpu().numpy())
        torch.cuda.synchronize(device)
        steady_state_s = time.perf_counter() - t_steady0

        h2d_ms = float(np.mean([ev_h2d_0[b].elapsed_time(ev_gpu_0[b]) for b in range(n_batches)]))
        gpu_ms = float(np.mean([ev_gpu_0[b].elapsed_time(ev_gpu_1[b]) for b in range(n_batches)]))
        e2e_list = [float(ev_h2d_0[b].elapsed_time(ev_gpu_1[b])) for b in range(n_batches)]
        p50, p95, p99 = np.percentile(np.asarray(e2e_list, dtype=np.float64), [50.0, 95.0, 99.0])
        checksum = float(gpu_acc.item())

    elif transfer_mode == "pinned_default_stream":
        startup_s = time.perf_counter() - t_init0
        if sampler is not None:
            sampler.mark_steady_start()

        ev_h2d_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_gpu_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_gpu_1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

        torch.cuda.synchronize(device)
        t_steady0 = time.perf_counter()
        for b in range(n_batches):
            ev_h2d_0[b].record()
            x_gpu = pinned_chw_batches[b].to(device, non_blocking=True)
            ev_gpu_0[b].record()
            out = forward_model(model, x_gpu, precision=precision)
            gpu_acc += out.float().sum(dtype=torch.float64)
            ev_gpu_1[b].record()
            if collect_outputs:
                outputs_list.append(out.float().cpu().numpy())
        torch.cuda.synchronize(device)
        steady_state_s = time.perf_counter() - t_steady0

        h2d_ms = float(np.mean([ev_h2d_0[b].elapsed_time(ev_gpu_0[b]) for b in range(n_batches)]))
        gpu_ms = float(np.mean([ev_gpu_0[b].elapsed_time(ev_gpu_1[b]) for b in range(n_batches)]))
        e2e_list = [float(ev_h2d_0[b].elapsed_time(ev_gpu_1[b])) for b in range(n_batches)]
        p50, p95, p99 = np.percentile(np.asarray(e2e_list, dtype=np.float64), [50.0, 95.0, 99.0])
        checksum = float(gpu_acc.item())

    elif transfer_mode == "dual_stream_overlap":
        copy_stream = torch.cuda.Stream(device=device)
        compute_stream = torch.cuda.Stream(device=device)
        gpu_bufs = [
            torch.empty((batch_size, 3, CROP_SIZE, CROP_SIZE), dtype=torch.float32, device=device),
            torch.empty((batch_size, 3, CROP_SIZE, CROP_SIZE), dtype=torch.float32, device=device),
        ]
        copy_done = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        compute_done = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        # Initialize compute_done events as already signaled
        compute_done[0].record(compute_stream)
        compute_done[1].record(compute_stream)

        ev_cp_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_cp_1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_cm_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        ev_cm_1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
        gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

        torch.cuda.synchronize(device)
        startup_s = time.perf_counter() - t_init0
        if sampler is not None:
            sampler.mark_steady_start()

        t_steady0 = time.perf_counter()
        # Prime slot 0 on copy_stream
        with torch.cuda.stream(copy_stream):
            ev_cp_0[0].record(copy_stream)
            gpu_bufs[0].copy_(pinned_chw_batches[0], non_blocking=True)
            ev_cp_1[0].record(copy_stream)
            copy_done[0].record(copy_stream)

        for b in range(n_batches):
            cur = b % 2
            nxt = (b + 1) % 2

            # Overlap next batch H2D DMA on copy_stream while compute_stream runs batch b
            if b + 1 < n_batches:
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(compute_done[nxt])
                    ev_cp_0[b + 1].record(copy_stream)
                    gpu_bufs[nxt].copy_(pinned_chw_batches[b + 1], non_blocking=True)
                    ev_cp_1[b + 1].record(copy_stream)
                    copy_done[nxt].record(copy_stream)

            with torch.cuda.stream(compute_stream):
                compute_stream.wait_event(copy_done[cur])
                ev_cm_0[b].record(compute_stream)
                out = forward_model(model, gpu_bufs[cur], precision=precision)
                gpu_acc += out.float().sum(dtype=torch.float64)
                ev_cm_1[b].record(compute_stream)
                compute_done[cur].record(compute_stream)
                if collect_outputs:
                    compute_stream.synchronize()
                    outputs_list.append(out.float().cpu().numpy())

        torch.cuda.synchronize(device)
        steady_state_s = time.perf_counter() - t_steady0

        h2d_ms = float(np.mean([ev_cp_0[b].elapsed_time(ev_cp_1[b]) for b in range(n_batches)]))
        gpu_ms = float(np.mean([ev_cm_0[b].elapsed_time(ev_cm_1[b]) for b in range(n_batches)]))
        cm_list = [float(ev_cm_0[b].elapsed_time(ev_cm_1[b])) for b in range(n_batches)]
        p50, p95, p99 = np.percentile(np.asarray(cm_list, dtype=np.float64), [50.0, 95.0, 99.0])
        checksum = float(gpu_acc.item())
    else:
        raise ValueError(f"Unknown transfer_mode: {transfer_mode!r}")

    res: dict[str, Any] = {
        "startup_s": startup_s,
        "steady_state_s": steady_state_s,
        "teardown_s": 0.0,
        "n_items": n_items,
        "n_batches": n_batches,
        "mean_h2d_ms": round(h2d_ms, 3),
        "mean_gpu_ms": round(gpu_ms, 3),
        "p50_batch_ms": round(float(p50), 3),
        "p95_batch_ms": round(float(p95), 3),
        "p99_batch_ms": round(float(p99), 3),
        "checksum": checksum,
    }
    if collect_outputs:
        res["outputs"] = np.concatenate(outputs_list, axis=0)
    return res


def run_l3c_preprocess_offload(
    model: nn.Module,
    cropped_u8_hwc_array: np.ndarray,
    *,
    offload_mode: str,
    batch_size: int = 32,
    warmup_batches: int = 4,
    sampler: CpuTelemetrySampler | None = None,
    collect_outputs: bool = False,
) -> dict[str, Any]:
    """L3c: Compare CPU float32 CHW normalize (`19.3 MB`/batch H2D) vs GPU uint8 HWC offload (`4.8 MB`/batch H2D)."""
    enforce_single_thread()
    torch.set_num_threads(1)
    device = torch.device("cuda")
    n_items = int(cropped_u8_hwc_array.shape[0])
    assert n_items % batch_size == 0
    n_batches = n_items // batch_size

    t_init0 = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    pinned_f32 = torch.empty((batch_size, 3, CROP_SIZE, CROP_SIZE), dtype=torch.float32, pin_memory=True)
    pinned_f32_np = pinned_f32.numpy()
    pinned_u8 = torch.empty((batch_size, CROP_SIZE, CROP_SIZE, 3), dtype=torch.uint8, pin_memory=True)
    pinned_u8_np = pinned_u8.numpy()

    for wb in range(min(warmup_batches, n_batches)):
        sl = cropped_u8_hwc_array[wb * batch_size : (wb + 1) * batch_size]
        if offload_mode == "cpu_fp32_norm_19mb":
            for i in range(batch_size):
                pinned_f32_np[i] = normalize_rgb_to_chw(sl[i])
            x_gpu = pinned_f32.to(device, non_blocking=True)
        else:
            np.copyto(pinned_u8_np, sl)
            u8_gpu = pinned_u8.to(device, non_blocking=True)
            x_gpu = gpu_normalize_uint8_hwc(u8_gpu, out_dtype=torch.float32)
        _ = forward_model(model, x_gpu, precision="fp16")

    torch.cuda.synchronize(device)
    startup_s = time.perf_counter() - t_init0
    if sampler is not None:
        sampler.mark_steady_start()

    ev_h2d_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
    ev_gpu_0 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
    ev_gpu_1 = [torch.cuda.Event(enable_timing=True) for _ in range(n_batches)]
    cpu_norm_ms_list: list[float] = []
    batch_wall_ms: list[float] = []
    outputs_list: list[np.ndarray] = []
    gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

    torch.cuda.synchronize(device)
    t_steady0 = time.perf_counter()

    for b in range(n_batches):
        t_b0 = time.perf_counter()
        sl = cropped_u8_hwc_array[b * batch_size : (b + 1) * batch_size]

        if offload_mode == "cpu_fp32_norm_19mb":
            for i in range(batch_size):
                pinned_f32_np[i] = normalize_rgb_to_chw(sl[i])
            t_cpu_done = time.perf_counter()
            ev_h2d_0[b].record()
            x_gpu = pinned_f32.to(device, non_blocking=True)
            ev_gpu_0[b].record()
            out = forward_model(model, x_gpu, precision="fp16")
        elif offload_mode == "gpu_uint8_offload_5mb":
            np.copyto(pinned_u8_np, sl)
            t_cpu_done = time.perf_counter()
            ev_h2d_0[b].record()
            u8_gpu = pinned_u8.to(device, non_blocking=True)
            ev_gpu_0[b].record()
            x_gpu = gpu_normalize_uint8_hwc(u8_gpu, out_dtype=torch.float32)
            out = forward_model(model, x_gpu, precision="fp16")
        else:
            raise ValueError(f"Unknown offload_mode: {offload_mode!r}")

        gpu_acc += out.float().sum(dtype=torch.float64)
        ev_gpu_1[b].record()
        torch.cuda.synchronize(device)
        t_b1 = time.perf_counter()

        cpu_norm_ms_list.append((t_cpu_done - t_b0) * 1000.0)
        batch_wall_ms.append((t_b1 - t_b0) * 1000.0)
        if collect_outputs:
            outputs_list.append(out.float().cpu().numpy())

    steady_state_s = time.perf_counter() - t_steady0
    h2d_ms = float(np.mean([ev_h2d_0[b].elapsed_time(ev_gpu_0[b]) for b in range(n_batches)]))
    gpu_ms = float(np.mean([ev_gpu_0[b].elapsed_time(ev_gpu_1[b]) for b in range(n_batches)]))
    p50, p95, p99 = np.percentile(np.asarray(batch_wall_ms, dtype=np.float64), [50.0, 95.0, 99.0])

    res = {
        "startup_s": startup_s,
        "steady_state_s": steady_state_s,
        "teardown_s": 0.0,
        "n_items": n_items,
        "n_batches": n_batches,
        "mean_cpu_prep_ms": round(float(np.mean(cpu_norm_ms_list)), 3),
        "mean_h2d_ms": round(h2d_ms, 3),
        "mean_gpu_ms": round(gpu_ms, 3),
        "p50_batch_ms": round(float(p50), 3),
        "p95_batch_ms": round(float(p95), 3),
        "p99_batch_ms": round(float(p99), 3),
        "checksum": float(gpu_acc.item()),
    }
    if collect_outputs:
        res["outputs"] = np.concatenate(outputs_list, axis=0)
    return res


# ---------------------------------------------------------------------------
# L4a (Multi-Process Isolated WDDM Contexts) & L4b (Single-Process Multi-Stream)
# ---------------------------------------------------------------------------
def _l4a_process_worker(
    worker_id: int,
    model_name: str,
    batch_size: int,
    n_batches: int,
    warmup_batches: int,
    sample_npy_path: str,
    barrier: Any,
    steady_started_evt: Any,
    result_q: Any,
) -> None:
    """Isolated Windows `spawn` process owning its own WDDM CUDA context."""
    enforce_single_thread()
    torch.set_num_threads(1)
    try:
        device = torch.device("cuda:0")
        model = build_inference_model(model_name, device=device, seed=44914)
        raw_np = np.load(sample_npy_path)
        n_pool = int(raw_np.shape[0])
        pinned_pool = torch.from_numpy(raw_np).pin_memory()

        torch.cuda.reset_peak_memory_stats(device)
        for wb in range(warmup_batches):
            s = ((wb + worker_id) * batch_size) % max(1, n_pool - batch_size + 1)
            x_gpu = pinned_pool[s : s + batch_size].to(device, non_blocking=True)
            _ = forward_model(model, x_gpu, precision="fp16")
        torch.cuda.synchronize(device)

        # Synchronize all K processes so steady-state windows overlap 100%
        idx = barrier.wait()
        if idx == 0:
            steady_started_evt.set()

        t_w0 = time.perf_counter()
        latencies_ms: list[float] = []
        gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

        for b in range(n_batches):
            t_b0 = time.perf_counter()
            s = ((b + worker_id) * batch_size) % max(1, n_pool - batch_size + 1)
            x_gpu = pinned_pool[s : s + batch_size].to(device, non_blocking=True)
            out = forward_model(model, x_gpu, precision="fp16")
            gpu_acc += out.float().sum(dtype=torch.float64)
            torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t_b0) * 1000.0)

        t_w1 = time.perf_counter()
        vram_alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        checksum = float(gpu_acc.item())

        result_q.put(
            (
                "OK",
                worker_id,
                {
                    "t_start": t_w0,
                    "t_end": t_w1,
                    "latencies_ms": latencies_ms,
                    "vram_alloc_mb": vram_alloc_mb,
                    "checksum": checksum,
                },
            )
        )
    except BaseException as exc:
        is_oom = "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()
        try:
            barrier.abort()
        except Exception:
            pass
        result_q.put(("OOM" if is_oom else "ERROR", worker_id, f"{type(exc).__name__}: {exc}"))


def run_l4a_multiprocess_wddm(
    model_name: str,
    sample_npy_path: str,
    *,
    k_workers: int,
    batch_size: int,
    n_batches_per_worker: int,
    warmup_batches: int = 4,
    sampler: CpuTelemetrySampler | None = None,
) -> dict[str, Any]:
    """L4a: Spawn `K` separate OS processes on one RTX 4060 under Windows WDDM."""
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(k_workers, timeout=90.0)
    steady_evt = ctx.Event()
    result_q = ctx.Queue()

    t_init0 = time.perf_counter()
    procs: list[mp.Process] = []
    for wid in range(k_workers):
        p = ctx.Process(
            target=_l4a_process_worker,
            args=(
                wid,
                model_name,
                batch_size,
                n_batches_per_worker,
                warmup_batches,
                sample_npy_path,
                barrier,
                steady_evt,
                result_q,
            ),
        )
        p.start()
        procs.append(p)

    try:
        # Wait until all K workers finish warmup and release the steady-state barrier
        while not steady_evt.wait(timeout=0.15):
            if any(not p.is_alive() for p in procs):
                break
        startup_s = time.perf_counter() - t_init0
        if sampler is not None and steady_evt.is_set():
            sampler.mark_steady_start()

        results: list[dict[str, Any]] = []
        errors: list[tuple[str, str]] = []
        for _ in range(k_workers):
            status, wid, payload = result_q.get(timeout=180.0)
            if status == "OK":
                results.append(payload)
            else:
                errors.append((status, f"worker={wid}: {payload}"))
    finally:
        t_td0 = time.perf_counter()
        for p in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
        try:
            result_q.close()
            result_q.join_thread()
        except Exception:
            pass
        teardown_s = time.perf_counter() - t_td0

    if errors:
        if any(st == "OOM" for st, _ in errors):
            raise torch.cuda.OutOfMemoryError("; ".join(msg for _, msg in errors))
        raise RuntimeError("; ".join(msg for _, msg in errors))

    t0_min = min(r["t_start"] for r in results)
    t1_max = max(r["t_end"] for r in results)
    steady_state_s = max(t1_max - t0_min, 1e-6)
    durs = [r["t_end"] - r["t_start"] for r in results]
    overlap_ratio = min(durs) / max(durs) if max(durs) > 0 else 1.0

    all_lats = [lat for r in results for lat in r["latencies_ms"]]
    p50, p95, p99 = np.percentile(np.asarray(all_lats, dtype=np.float64), [50.0, 95.0, 99.0])
    total_items = k_workers * n_batches_per_worker * batch_size
    sum_worker_vram = sum(float(r["vram_alloc_mb"]) for r in results)

    return {
        "startup_s": startup_s,
        "steady_state_s": steady_state_s,
        "teardown_s": teardown_s,
        "n_items": total_items,
        "n_batches": k_workers * n_batches_per_worker,
        "per_worker_ips": round((total_items / steady_state_s) / k_workers, 3),
        "overlap_ratio": round(float(overlap_ratio), 4),
        "p50_batch_ms": round(float(p50), 3),
        "p95_batch_ms": round(float(p95), 3),
        "p99_batch_ms": round(float(p99), 3),
        "sum_worker_vram_alloc_mb": round(sum_worker_vram, 2),
        "checksum": sum(float(r["checksum"]) for r in results),
    }


def run_l4b_multistream_threads(
    model: nn.Module,
    pinned_chw_pool: torch.Tensor,
    *,
    k_workers: int,
    batch_size: int,
    n_batches_per_worker: int,
    warmup_batches: int = 4,
    sampler: CpuTelemetrySampler | None = None,
    collect_worker0_outputs: bool = False,
) -> dict[str, Any]:
    """L4b: Single process, shared CUDA context, `K` threads each driving its own `torch.cuda.Stream`."""
    enforce_single_thread()
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    n_pool = int(pinned_chw_pool.shape[0])

    t_init0 = time.perf_counter()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    streams = [torch.cuda.Stream(device=device) for _ in range(k_workers)]
    barrier = threading.Barrier(k_workers, timeout=60.0)
    steady_gate_ts: list[float] = []

    def _thread_worker(tid: int) -> dict[str, Any]:
        st = streams[tid]
        for wb in range(warmup_batches):
            s = ((wb + tid) * batch_size) % max(1, n_pool - batch_size + 1)
            with torch.cuda.stream(st):
                x_gpu = pinned_chw_pool[s : s + batch_size].to(device, non_blocking=True)
                _ = forward_model(model, x_gpu, precision="fp16")
        st.synchronize()

        idx = barrier.wait()
        if idx == 0:
            steady_gate_ts.append(time.perf_counter())
            if sampler is not None:
                sampler.mark_steady_start()

        t_w0 = time.perf_counter()
        lats: list[float] = []
        outs_w0: list[np.ndarray] = []
        with torch.cuda.stream(st):
            gpu_acc = torch.zeros((), dtype=torch.float64, device=device)

        for b in range(n_batches_per_worker):
            t_b0 = time.perf_counter()
            s = ((b + tid) * batch_size) % max(1, n_pool - batch_size + 1)
            with torch.cuda.stream(st):
                x_gpu = pinned_chw_pool[s : s + batch_size].to(device, non_blocking=True)
                out = forward_model(model, x_gpu, precision="fp16")
                gpu_acc += out.float().sum(dtype=torch.float64)
            # Synchronize ONLY this thread's CUDA stream so sibling streams overlap freely on GPU SMs!
            st.synchronize()
            lats.append((time.perf_counter() - t_b0) * 1000.0)
            if collect_worker0_outputs and tid == 0:
                outs_w0.append(out.float().cpu().numpy())

        t_w1 = time.perf_counter()
        return {
            "t_start": t_w0,
            "t_end": t_w1,
            "latencies_ms": lats,
            "checksum": float(gpu_acc.item()),
            "outs_w0": outs_w0,
        }

    ex = cf.ThreadPoolExecutor(max_workers=k_workers)
    try:
        futs = [ex.submit(_thread_worker, tid) for tid in range(k_workers)]
        results = [f.result() for f in futs]
    finally:
        t_td0 = time.perf_counter()
        ex.shutdown(wait=True)
        torch.cuda.synchronize(device)
        teardown_s = time.perf_counter() - t_td0

    startup_s = (steady_gate_ts[0] - t_init0) if steady_gate_ts else 0.0
    t0_min = min(r["t_start"] for r in results)
    t1_max = max(r["t_end"] for r in results)
    steady_state_s = max(t1_max - t0_min, 1e-6)
    durs = [r["t_end"] - r["t_start"] for r in results]
    overlap_ratio = min(durs) / max(durs) if max(durs) > 0 else 1.0

    all_lats = [lat for r in results for lat in r["latencies_ms"]]
    p50, p95, p99 = np.percentile(np.asarray(all_lats, dtype=np.float64), [50.0, 95.0, 99.0])
    total_items = k_workers * n_batches_per_worker * batch_size
    vram_alloc_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)

    out_dict: dict[str, Any] = {
        "startup_s": startup_s,
        "steady_state_s": steady_state_s,
        "teardown_s": teardown_s,
        "n_items": total_items,
        "n_batches": k_workers * n_batches_per_worker,
        "per_worker_ips": round((total_items / steady_state_s) / k_workers, 3),
        "overlap_ratio": round(float(overlap_ratio), 4),
        "p50_batch_ms": round(float(p50), 3),
        "p95_batch_ms": round(float(p95), 3),
        "p99_batch_ms": round(float(p99), 3),
        "sum_worker_vram_alloc_mb": round(vram_alloc_mb, 2),
        "checksum": sum(float(r["checksum"]) for r in results),
    }
    if collect_worker0_outputs:
        out_dict["worker0_outputs"] = np.concatenate(results[0]["outs_w0"], axis=0)
    return out_dict

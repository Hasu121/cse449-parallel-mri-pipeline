---
name: hpc-benchmark-standards
description: Enforces rigorous HPC benchmarking rules: warmup discard, CUDA sync, randomized repeats, median+IQR, spawn vs steady-state separation, GPU thermal/clock/VRAM telemetry, cold vs cached labels, and resumable CSV checkpointing.
---

# HPC Benchmark Standards

## 1. Timing Rigor & Synchronization
- **Warm-up Discard:** Always execute and discard warm-up iterations/batches (e.g., >=2 batches for GPU, >=1 warm pass or explicit cold-cache label for I/O) before starting timers.
- **CUDA Synchronization:** Always call `torch.cuda.synchronize()` immediately *before* starting and *before* stopping any wall-clock timer measuring GPU work (`time.perf_counter()`). Use `torch.cuda.Event(enable_timing=True)` to isolate kernel and H2D transfer sub-timings.
- **Latency Definition:** Explicitly log whether latency is per-batch or per-image and whether it includes queue wait (`queue_wait_ms`, `h2d_ms`, `gpu_ms`, `e2e_batch_ms`). Report `p50`, `p95`, and `p99`.
- **Spawn vs. Steady-State:** On native Windows (`spawn`), measure and log `startup_s` (pool/worker init + first batch ready) and `teardown_s` **separately** from `steady_state_ips` (steady-state throughput).

## 2. Statistical Repeats & Execution Hygiene
- **Repeats & Randomization:** Run `>= 3` repeats per configuration. Shuffle the `(config_key, repeat_id)` execution order across the sweep to eliminate systematic thermal-drift bias.
- **Summary Statistics:** Report **median** and **IQR** (plus min–max spread). Never report single runs or mean-only values as final results.
- **Machine State:** Run plugged in, one benchmark at a time, with heavy background apps closed. Record exact `storage_mode`: `cold_disk`, `os_page_cache`, or `ram_cached` on every row.

## 3. GPU Telemetry & Thermal Guard
- **Log Per Run:** Sample GPU temperature (`gpu_temp_start_c`, `gpu_temp_peak_c`), graphics clock (`gpu_clock_mhz`), and peak VRAM (`vram_alloc_mb` via `torch.cuda.max_memory_allocated()`, `vram_reserved_mb`, and driver-level VRAM via `pynvml`/`nvidia-smi`).
- **Thermal Cooldown Gate:** If `gpu_temp_c > 80.0`, pause execution before the next run until GPU temp cools below `70.0°C` (or log `thermal_throttled=True` and halt if temp fails to drop within 120 s). Reset peak memory stats (`torch.cuda.reset_peak_memory_stats()`) before each run.

## 4. Resumable Checkpointing & OOM Logging
- **Primary Key:** Identify every run by `(config_key, repeat_id)`. Before running a pair, load existing CSV keys and **skip** completed rows — never overwrite completed data.
- **Append-Only & Atomic:** Flush each completed row immediately to disk so crashes or thermal halts lose at most one repeat.
- **Explicit Failure Rows:** Wrap GPU runs in `try/except torch.OutOfMemoryError` (and general exceptions). On OOM, log `status="OOM"`, record `vram_alloc_mb`, call `torch.cuda.empty_cache()`, and continue — never hide or omit OOM points.
- **Formula Verification:** Before implementing `RUE` or `ET_slope` (Bahbouh & Ahmad, APPLIED '25), verify exact equations from the paper PDF and document them in code docstrings.

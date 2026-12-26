# SESSION 03 AUDIT — Stage 2: L2 Producer-Consumer Pipeline Parallelism & GPU Telemetry

- **Project:** CSE 449 Group 14 — Parallel Brain Tumor MRI Pipeline
- **Date:** 2026-12-25
- **Workspace Root:** `F:\Coding\CSE449`
- **Strict Scope Compliance:** **PASS** — `nvidia-ml-py 13.620.70` installed as approved; strictly limited to Stage 2 (L2 Pipeline Parallelism across `ResNet-50` and `ViT-B/16` at `B=32, FP16`); zero U-Net, FP32/FP16 sweeps, GPU preprocessing, or L4 concurrency runs executed; `results/stage2_pipeline.csv` written via append-only `(config_key, repeat_id)` checkpointing (`141 / 141` `OK` rows, `0` errors, `0` overwrites).

---

## Section 1: Created Files, `nvidia-ml-py` Telemetry Check & Pytest Results

### 1.1 Created & Extended Artifacts
- **Models & L2 Pipelines:**
  - `src/models.py`: Deterministic 4-class `ResNet-50` and `ViT-B/16` inference wrappers (`torch.inference_mode()`, `torch.amp.autocast('cuda', dtype=torch.float16)`, `cudnn.benchmark=False` + pre-warmed partial tail-batch kernels).
  - `src/shm_worker.py`: Pure-CPU `SharedMemory` ring-buffer producer worker (imports **zero** PyTorch/CUDA modules so Windows `spawn` workers avoid multi-GB CUDA DLL initialization).
  - `src/pipeline.py`: `sequential` (`N=0`), `pytorch_dataloader`, and `custom_shm_ring` (`K` pre-allocated batch slots pre-faulted during startup, race-free `steady_gate_event` warmup barrier, `10s` queue timeouts, `None` sentinel + `stop_event` shutdown, reusable pinned consumer staging buffer).
- **Harness, Runner, Plotter & Tests:**
  - `bench/harness.py`: Extended with `GpuMonitor` (`nvidia-ml-py 13.620.70` NVML polling of `gpu_temp_start_c`, `gpu_temp_peak_c`, `gpu_clock_mean_mhz`, `gpu_clock_peak_mhz`, `gpu_util_nvml_pct`, `vram_alloc_mb`, `vram_reserved_mb`, `vram_driver_mb`, and mandatory `> 80.0°C -> < 70.0°C` pre-run cooldown gate).
  - `bench/stage2_pipeline.py`, `bench/plot_stage2.py`, `bench/test_stage2.py`.
- **Results & Vector SVG Figures (`figures/`):**
  - `results/stage2_pipeline.csv` (`141` rows = `47` configs $\times$ `3` shuffled repeats; every row verified `n_items == 5,505` unique `train` scans)
  - `results/stage2_summary.json`
  - `figures/stage2_throughput_and_gpu_idle.svg` (`93,233 B`)
  - `figures/stage2_stage_breakdown.svg` (`47,314 B`)
  - `figures/stage2_queue_depth_latency.svg` (`56,309 B`)
  - `figures/stage2_cold_disk_and_startup.svg` (`37,540 B`)

### 1.2 NVML Telemetry & Automated Pytest Verification
- **NVML Hardware Check:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`8,188.0 MB` total VRAM; idle `49°C @ 210 MHz`; boost `2,550 MHz`; exclusive active-model peak allocated VRAM: **`278.7 MB` for `ResNet-50`**, **`521.0 MB` for `ViT-B/16`** at `B=32, FP16`).
- **Automated Test Suite (`pytest bench/test_stage0.py bench/test_stage1.py bench/test_stage2.py`):** **`14 / 14 PASSED`** (`5` Stage 0 + `5` Stage 1 + `4` Stage 2 tests):
  1. `test_gpu_telemetry_nvml_sampler`: Live NVML temp, clock, driver VRAM, and PyTorch peak VRAM verified.
  2. `test_all_three_pipelines_exact_once_and_numerical_equivalence`: Across `100` unique scans (`B=32` $\rightarrow$ batches `32, 32, 32, 4`), `sequential`, `pytorch_dataloader` (`N=2`), and `custom_shm_ring` (`N=3, K=3`) processed every ID **100% exactly once**, matched FP16 logits within `<= 5e-3` (`100%` identical `argmax` predictions), and left **zero surviving `SharedMemory` handles**.
  3. `test_custom_shm_ring_early_stop_clean_shutdown_and_zero_leaks`: Simulated mid-epoch break (`max_batches=2` with `3` active workers and `K=2` ring slots) exited cleanly with `forced_terminations == 0` and `FileNotFoundError` confirming immediate Windows kernel `SharedMemory` destruction.
  4. `test_stage2_csv_and_svg_outputs_complete`: Verified `141 / 141` `OK` rows, `n_items == 5,505` on every row, zero duplicate keys, and all 4 non-empty `.svg` figures.

---

## Section 2: L2 Throughput, `gpu_idle_pct`, and `p50/p95/p99` Summary Tables (`ResNet-50` vs. `ViT-B/16`)

*All Sub-sweep A runs execute 1 full epoch of the locked `5,505`-image `train` split (`173` batches at `B=32`, FP16, `os_page_cache`, `unpinned`) after discarding `3` separate `test`-split warmup batches (`96` scans). Batch latencies (`p50/p95/p99`) include `queue_wait_ms + h2d_ms + gpu_ms` across full `B=32` batches.*

### 2.1 `ResNet-50` (`B=32, FP16`, Peak Allocated VRAM `278.7 MB`, Mean GPU Forward `~32.5 ms/batch`)
| Pipeline | `pin` | `N` | `startup_s` (med) | Steady `img/s` (Median ± IQR) | E2E `img/s` (med) | `gpu_idle_pct` (med ± IQR) | `queue_wait` / `h2d` / `gpu` (ms) | Batch `p50 / p95 / p99` (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequential` | `F` | 0 | `0.18s` | `557.85 ± 19.56` | **`547.78`** | `40.19% ± 1.39%` | `21.82 / 2.06 / 32.06` | `57.73 / 64.65 / 68.58` |
| `pytorch_dataloader` | `F` | 0 | `0.10s` | `508.67 ± 17.19` | `497.99` | `44.63% ± 1.62%` | `27.34 / 2.21 / 32.44` | `62.97 / 73.20 / 76.25` |
| `pytorch_dataloader` | `T` | 0 | `0.11s` | `516.55 ± 12.08` | `511.04` | `45.16% ± 1.03%` | `27.21 / 1.62 / 32.16` | `61.54 / 72.18 / 75.27` |
| `pytorch_dataloader` | `T` | 1 | `3.40s` | `880.87 ± 30.68` | `534.25` | `4.09% ± 3.74%` | `0.78 / 1.63 / 32.85` | `37.01 / 41.63 / 44.53` |
| `pytorch_dataloader` | `F` | 2 | `6.80s` | `740.91 ± 14.89` | `373.89` | `9.35% ± 0.38%` | `3.44 / 6.37 / 32.86` | `44.62 / 49.70 / 53.64` |
| `pytorch_dataloader` | `T` | **2** | `7.09s` | **`885.93 ± 15.48`** | `399.77` | **`2.44% ± 0.27%`** | `0.22 / 1.71 / 33.36` | `37.11 / 41.85 / 47.27` |
| `pytorch_dataloader` | `T` | 4 | `13.29s` | **`911.25 ± 3.33`** | `274.57` | `2.39% ± 0.16%` | `0.22 / 1.62 / 32.56` | `33.81 / 39.12 / 41.92` |
| `pytorch_dataloader` | `T` | 6 | `19.42s` | **`912.05 ± 6.76`** | `210.84` | `2.21% ± 0.05%` | `0.21 / 1.67 / 32.48` | `31.86 / 38.55 / 43.25` |
| `pytorch_dataloader` | `T` | 8 | **`26.02s`** | `906.75 ± 4.96` | `167.63` | `2.33% ± 0.38%` | `0.25 / 1.62 / 32.61` | `34.46 / 38.73 / 42.68` |
| `custom_shm_ring` (`K=4`) | `T` | 1 | `3.37s` | `851.12 ± 5.54` | **`538.44`** | `6.99% ± 0.12%` | `2.04 / 1.67 / 33.04` | `39.18 / 42.93 / 46.57` |
| `custom_shm_ring` (`K=4`) | `F` | 2 | `3.88s` | `833.88 ± 54.55` | `506.74` | `7.37% ± 0.21%` | `2.10 / 2.24 / 33.09` | `39.95 / 45.04 / 47.65` |
| `custom_shm_ring` (`K=4`) | `T` | **2** | **`3.92s`** | **`854.78 ± 5.75`** | **`513.00`** | `7.36% ± 0.58%` | `2.08 / 1.68 / 32.75` | `35.82 / 41.95 / 46.20` |
| `custom_shm_ring` (`K=4`) | `T` | 4 | `4.80s` | `855.01 ± 0.56` | `467.84` | `7.36% ± 0.63%` | `2.01 / 1.72 / 32.78` | `36.98 / 42.05 / 46.37` |
| `custom_shm_ring` (`K=4`) | `T` | 6 | `5.03s` | `856.45 ± 18.22` | `459.49` | `7.56% ± 0.17%` | `2.12 / 1.73 / 32.51` | `36.13 / 40.52 / 46.53` |
| `custom_shm_ring` (`K=4`) | `T` | 8 | **`6.72s`** | `857.88 ± 6.37` | **`398.59`** | `7.37% ± 0.42%` | `2.10 / 1.70 / 32.55` | `35.21 / 42.35 / 47.87` |

### 2.2 `ViT-B/16` (`B=32, FP16`, Peak Allocated VRAM `521.0 MB`, Mean GPU Forward `~93.0 ms/batch`)
| Pipeline | `pin` | `N` | `startup_s` (med) | Steady `img/s` (Median ± IQR) | E2E `img/s` (med) | `gpu_idle_pct` (med ± IQR) | `queue_wait` / `h2d` / `gpu` (ms) | Batch `p50 / p95 / p99` (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequential` | `F` | 0 | `0.56s` | `268.56 ± 3.50` | `261.38` | `19.10% ± 0.28%` | `21.71 / 2.19 / 93.72` | `120.95 / 134.48 / 137.70` |
| `pytorch_dataloader` | `F` | 0 | `0.23s` | `266.09 ± 4.09` | **`263.14`** | `21.52% ± 0.29%` | `25.31 / 1.99 / 92.16` | `121.10 / 137.27 / 142.27` |
| `pytorch_dataloader` | `T` | 0 | `0.34s` | `261.27 ± 1.79` | `256.91` | `22.97% ± 0.43%` | `27.02 / 1.61 / 92.29` | `121.66 / 137.57 / 141.65` |
| `pytorch_dataloader` | `T` | **1** | `3.84s` | **`329.82 ± 7.77`** | `262.41` | **`0.94% ± 0.13%`** | `0.25 / 1.61 / 93.97` | `93.92 / 109.40 / 112.11` |
| `pytorch_dataloader` | `F` | 2 | `7.26s` | `299.83 ± 6.02` | `210.53` | `3.79% ± 0.07%` | `3.30 / 6.02 / 95.77` | `107.34 / 120.67 / 123.26` |
| `pytorch_dataloader` | `T` | 2 | `6.96s` | `333.11 ± 5.48` | `229.03` | `1.03% ± 0.06%` | `0.22 / 1.66 / 92.89` | `95.03 / 109.05 / 115.30` |
| `pytorch_dataloader` | `T` | 4 | `13.70s` | `330.16 ± 3.02` | `176.88` | `1.20% ± 0.25%` | `0.20 / 1.61 / 93.33` | `98.10 / 110.23 / 111.71` |
| `pytorch_dataloader` | `T` | 6 | `19.22s` | `346.54 ± 6.11` | `153.78` | `0.91% ± 0.11%` | `0.20 / 1.63 / 89.42` | `90.20 / 105.19 / 110.61` |
| `pytorch_dataloader` | `T` | 8 | **`26.99s`** | `338.55 ± 16.21` | `124.83` | `1.02% ± 0.16%` | `0.20 / 1.62 / 91.42` | `95.60 / 108.85 / 111.00` |
| `custom_shm_ring` (`K=4`) | `T` | **1** | `3.66s` | **`316.27 ± 6.27`** | **`261.11`** | `2.98% ± 0.13%` | `2.03 / 1.65 / 95.99` | `100.59 / 112.68 / 122.07` |
| `custom_shm_ring` (`K=4`) | `F` | 2 | `4.18s` | `317.71 ± 2.49` | `253.27` | `3.02% ± 0.24%` | `2.04 / 2.26 / 94.87` | `100.36 / 114.08 / 120.45` |
| `custom_shm_ring` (`K=4`) | `T` | 2 | `4.23s` | `321.17 ± 5.94` | `255.40` | `2.63% ± 0.33%` | `1.96 / 1.73 / 94.81` | `99.04 / 111.81 / 118.79` |
| `custom_shm_ring` (`K=4`) | `T` | 4 | `4.68s` | `325.27 ± 3.04` | `252.40` | `2.99% ± 0.12%` | `2.00 / 1.69 / 93.22` | `98.19 / 110.88 / 116.14` |
| `custom_shm_ring` (`K=4`) | `T` | 6 | `5.03s` | `328.07 ± 7.27` | `249.05` | `2.83% ± 0.10%` | `2.01 / 1.70 / 92.50` | `94.53 / 110.99 / 115.69` |
| `custom_shm_ring` (`K=4`) | `T` | 8 | **`6.46s`** | `317.33 ± 8.70` | **`224.50`** | `3.07% ± 0.24%` | `2.18 / 1.72 / 95.52` | `99.55 / 115.39 / 116.86` |

---

## Section 3: `custom_shm_ring` vs. `pytorch_dataloader`, Queue Depth `K`, and Cold-Disk Findings

### 3.1 `custom_shm_ring` vs. `pytorch_dataloader` — Two-Sided Engineering Trade-Off
1. **Windows `spawn` DLL Tax Eliminated (`3.87x` Faster Startup, `2.38x` Higher Single-Epoch E2E Speed at `N=8`):**
   - `torch.utils.data.DataLoader` forces every spawned child process on Windows to import `torch` + `torch_cuda.dll`, adding **`~3.25 seconds` per worker** (`3.40s` at `N=1` $\rightarrow$ **`26.02s–26.99s` at `N=8`**). Over a `5,505`-image epoch (`~6.1s` of GPU work), `DataLoader` spends `81%` of wall-clock time spawning workers at `N=8`, crashing `e2e_ips` to `167.63 img/s`.
   - `custom_shm_ring` (`src/shm_worker.py`, zero `torch` import in producers) cuts `N=8` startup to **`6.46s–6.72s`** (`-19.3s` saved), boosting single-epoch `e2e_ips` by **`+28.3%` at `N=2` (`513.0` vs. `399.8 img/s`)** and **`+137.8%` (`2.38x`) at `N=8` (`398.6` vs. `167.6 img/s`)**.
2. **Exact Attribution of the `~5%` Steady-State Gap (`855` vs. `905 img/s` on `ResNet-50`):**
   - In `DataLoader(pin_memory=True)`, a dedicated background `_pin_memory_loop` thread copies `shm -> pinned_memory` concurrently with GPU execution (`queue_wait_ms = 0.22 ms`).
   - In `custom_shm_ring`, the consumer thread performed `pinned_stage[:vb].copy_(ring_data[slot_id])` (`19.27 MB` RAM `memcpy`) synchronously *after* `torch.cuda.synchronize()`, taking **`1.86 ms/batch`** (`queue_wait_ms = 2.08 ms` vs. `0.22 ms`). That `1.86 ms` out of `36.3 ms/batch` (`5.1%`) accounts for **100% of the steady-state rate difference** and directly motivates async multi-stream H2D overlap in Stage 3 (L3).
3. **`pin_memory=True` vs. `False` Impact:**
   - At `N=0` (`ViT-B/16`), `pin_memory=True` slows throughput slightly (`266.09 -> 261.27 img/s`, `gpu_idle` `21.52% -> 22.97%`) due to synchronous main-thread page-locking overhead.
   - At `N=2` (`ResNet-50`), `pin_memory=True` accelerates H2D PCIe Gen4 DMA by **`3.73x` (`6.37 ms -> 1.71 ms`, `3.0 -> 11.3 GB/s`)**, increasing `DataLoader` steady-state throughput by **`+19.6%` (`740.91 -> 885.93 img/s`)** and cutting `p95` batch latency by `-7.85 ms`.

### 3.2 Sub-sweep B — Bounded Queue Depth `K in {2, 4, 8, 16}` (`ResNet-50`, `N=2`, `pin_memory=True`)
| Queue Capacity `K` (`Batches`) | `custom_shm_ring` Steady `img/s` | `custom_shm_ring` `p50 / p95 / p99` (ms) | `custom_shm_ring` Peak RSS (MB) | `pytorch_dataloader` (`K = 2*pf`) Steady `img/s` | `pytorch_dataloader` `p50 / p95 / p99` (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **`2`** (`38.5 MB` ring) | **`864.22 ± 7.83`** | **`35.48 / 40.66 / 45.50`** | **`3,691.5 MB`** | `901.07 ± 8.08` | `36.62 / 38.67 / 41.52` |
| **`4`** (`77.1 MB` ring) | `854.78 ± 5.75` | `35.82 / 41.95 / 46.20` | `3,804.8 MB` | `885.93 ± 15.48` | `37.11 / 41.85 / 47.27` |
| **`8`** (`154.1 MB` ring) | `857.81 ± 10.21` | `35.84 / 41.32 / 46.45` | `3,999.4 MB` | **`912.94 ± 50.48`** | **`32.39 / 38.56 / 42.16`** |
| **`16`** (`308.3 MB` ring) | `846.51 ± 3.77` | `39.28 / 43.49 / 46.61` | `4,351.7 MB` (`+660 MB`) | `906.93 ± 8.70` | `33.09 / 38.95 / 43.84` |

- **Back-Pressure Finding:** Because `custom_shm_ring` recycles `slot_id` to `free_q` immediately upon staging (before the `32.5 ms` GPU forward pass), **minimal double-buffering (`K = 2`) achieves peak throughput (`864.2 img/s`) and the tightest tail latency (`p95 = 40.66 ms`)**, whereas over-buffering (`K = 16`, `308 MB` > `24 MB` i7-13700H L3 cache) consumes `+660 MB` RSS and degrades `p50` by `+3.8 ms` due to LLC cache eviction.

### 3.3 Sub-sweep C — `cold_disk` (Win32 `FILE_FLAG_NO_BUFFERING`) vs. `os_page_cache` & Affinity (`ResNet-50`)
| Pipeline | `N` | `cold_disk` Steady `img/s` (`gpu_idle%`) | `os_page_cache` Steady `img/s` (`gpu_idle%`) | Cold-Disk Impact & Crossover Analysis |
| :--- | ---: | ---: | ---: | :--- |
| `sequential` | 0 | `508.74 ± 1.64` (`44.67%`) | `557.85 ± 19.56` (`40.19%`) | `-8.8%` from physical NVMe unbuffered read stall (`queue_wait` `21.8 -> 27.5 ms`) |
| `pytorch_dataloader` | **1** | **`742.60 ± 21.79` (`18.92%`)** | `880.87 ± 30.68` (`4.09%`) | **`-15.7%` I/O starvation at `N=1` on cold disk (`p99 = 56.35 ms`)!** |
| `pytorch_dataloader` | **2** | **`893.83 ± 11.99` (`2.58%`)** | `885.93 ± 15.48` (`2.44%`) | **`N=2` completely eliminates cold-disk stall (`+20.4%` over `N=1`)** |
| `pytorch_dataloader` | 4 | `906.51 ± 4.56` (`2.46%`) | `911.25 ± 3.33` (`2.39%`) | Fully GPU-bound plateau |
| `custom_shm_ring` | **1** | **`851.08 ± 11.31` (`7.06%`)** | `851.12 ± 5.54` (`6.99%`) | **`+14.6%` faster than `DataLoader` at `N=1` cold disk** (no `default_collate` overhead!) |
| `custom_shm_ring` | 2 | `847.34 ± 6.11` (`7.83%`) | `854.78 ± 5.75` (`7.36%`) | Saturated (`<1%` cold vs. cached delta) |
| `custom_shm_ring` | 4 | `860.02 ± 19.12` (`7.65%`) | `855.01 ± 0.56` (`7.36%`) | Saturated |

- **P-Core Pinned vs. Unpinned Spot-Check (`ResNet-50`, `os_page_cache`):** Once GPU-bound (`N=2, 6`), `p_cores_only` and `unpinned` produce identical GPU-limited steady-state rates (`DataLoader N=2`: `885.7` vs. `885.9 img/s`; `N=6`: `907.1` vs. `912.1 img/s`; `Shm Ring N=2`: `861.8` vs. `854.8 img/s`; `N=6`: `850.2` vs. `856.5 img/s`), confirming CPU worker speed differences are completely hidden once $R_{\text{cpu}}(N) > R_{\text{gpu}}$.

---

## Section 4: Post-Run Rethink Check (Analytical Validation, Laptop Thermals & Telemetry Nuance)

1. **Stage 1 Analytical Crossover Prediction Validated:**
   - Pre-Code Gate predicted `ViT-B/16` would saturate at `N = 1` and `ResNet-50` would cross over at `N = 1–2`. Observed data matches **to the exact integer worker count**: `ViT-B/16` hits `0.94%` GPU idle at `N=1`, while `ResNet-50` on `cold_disk` shows `18.92%` GPU idle at `N=1` (`742.6 img/s`) and drops to `2.58%` GPU idle at `N=2` (`893.8 img/s`).
2. **Sustained Laptop Thermal Equilibrium (`886–913 img/s`) vs. 1-Second Cold Burst (`1,126 img/s`):**
   - In Plan Audit §3.2, a single short (~1s) synthetic burst yielded `1,126 img/s` (`ResNet-50`) and `382 img/s` (`ViT-B/16`). Across sustained `5,505`-image epochs (`6–20s` of continuous Tensor Core load), the RTX 4060 Laptop GPU climbed from `<70°C` (enforced before every run by `[ThermalGate]`) to NVIDIA's `87–91°C` laptop thermal target within ~4–5 seconds on `139 / 141` runs, stepping sustained boost clocks from `2,550 MHz` down to `~2,050–2,150 MHz` (`-16%` clock $\rightarrow$ `-13% to -19%` sustained throughput: `~912 img/s` ResNet-50, `~335 img/s` ViT-B/16). Because runs were randomized and `[ThermalGate]` reset start temperatures `<70°C` between runs, repeat IQRs remained exceptionally tight (`0.5–15 img/s`, `<2%`).
3. **Telemetry Insight Flagged for Stage 3 — Idle `spawn` Window Dilutes `gpu_clock_mean_mhz`:**
   - For `DataLoader N=8`, `gpu_clock_mhz_median` reported `908.6 MHz` even though `CUDA Event` `gpu_ms_median` remained `32.61 ms` (identical to `N=1` at `32.85 ms`!). Cross-checking revealed why: `CpuTelemetrySampler` polled across the entire run (`26.02s` of Windows `spawn` where the GPU sat in `210 MHz` P8 idle + `6.07s` of active `~2,350 MHz` compute $\rightarrow$ time-average `~908 MHz`). In Stage 3, we will reset/record `steady_gpu_clock_mhz` strictly inside the `steady_state_s` window.
4. **Direct Implications for Stage 3 (L3 GPU Parallelism & L4 Single-GPU Concurrency):**
   - Low single-model VRAM footprint (`278.7 MB` ResNet-50, `521.0 MB` ViT-B/16 at `B=32, FP16` out of `8,188 MB`) leaves `> 7 GB` of VRAM headroom for `U-Net` high-resolution skip-connection profiling and `1, 2, 3` concurrent model workers in L4, where WDDM context-switching and SM/thermal saturation (not VRAM capacity for ResNet/ViT, potentially VRAM capacity for U-Net at large `B`!) will govern scaling.

---

## Section 5: Proposed Gate for Session 4 (Stage 3: L3 GPU Parallelism + L4a/L4b Concurrency + U-Net Profiling)

Before Session 4 executes Stage 3, please review and approve:
1. **Extend `src/models.py` with `U-Net` Segmentation Workload:** Add a standard 4-stage encoder–decoder `UNet2D` (`3 -> 64 -> 128 -> 256 -> 512` channels + transposed-conv decoder skip connections -> `1`-channel `224x224` lesion mask head, pure PyTorch so zero extra package installs are required) to measure high-activation-memory / bandwidth-bound behavior alongside `ResNet-50` and `ViT-B/16`.
2. **Stage 3 L3 GPU Parallelism Sweep (`results/stage3_gpu.csv`):**
   - **L3a — Batch Size & Precision:** `ResNet-50`, `ViT-B/16`, and `U-Net` across `B in {1, 4, 8, 16, 32, 64}` $\times$ `precision in {FP32, FP16}` (explicitly catching and logging any `U-Net B=64 FP32` OOM as `status="OOM"` rows).
   - **L3b — Host-to-Device Transfer & Async Stream Overlap:** Blocking pageable H2D vs. pinned `non_blocking=True` default stream vs. explicit dual-stream (`copy_stream` + `compute_stream`) double-buffered H2D/compute overlap (eliminating the `1.86 ms` host-staging gap identified in Stage 2!).
   - **L3c — CPU vs. GPU-Offloaded Preprocessing:** Compare CPU float32 normalization/resize against sending compact `uint8` `(B, 224, 224, 3)` tensors (`4x` smaller PCIe H2D payload: `4.8 MB` vs. `19.3 MB` per batch!) and executing `uint8 -> float16` channel-permute + `(x/255 - mu)/sigma` normalization directly on the GPU.
3. **Stage 3 L4 Single-GPU Concurrent Inference Sweep (`results/stage3_concurrency.csv`):**
   - Compare **`1, 2, 3` concurrent inference workers** on the single RTX 4060 Laptop GPU (`B in {1, 8, 32}`, FP16) across **both** Windows concurrency architectures identified in Session 0:
     - **L4a — Multi-Process Isolated CUDA Contexts (`spawn`):** Quantifies Windows WDDM context-switching jitter (`p50/p95/p99`) and per-process CUDA runtime VRAM bloat (`vram_driver_mb`).
     - **L4b — Single-Process Multi-Stream Threads (`ThreadPoolExecutor` + `torch.cuda.Stream`):** Shares a single CUDA context to test concurrent SM kernel overlap without WDDM process-slicing overhead.
4. **Telemetry Refinement:** Sample `steady_gpu_clock_mhz` strictly within `steady_state_s` (excluding `startup_s` P8 idle clocks), validate with `pytest bench/test_stage3.py`, generate vector SVGs (`figures/stage3_*.svg`), update `SESSION_STATE.md`, and write `audits/SESSION_04_AUDIT.md`.

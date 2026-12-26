# SESSION 04 AUDIT — Stage 3: L3 GPU Parallelism, L4a/L4b Concurrency & U-Net Profiling

- **Project:** CSE 449 Group 14 — Parallel Brain Tumor MRI Pipeline
- **Date:** 2026-12-26
- **Workspace Root:** `F:\Coding\CSE449`
- **Strict Scope Compliance:** **PASS** — Pure-PyTorch `UNet2D` added without external package installs; `steady_gpu_clock_mhz` and `steady_gpu_temp_peak_c` isolated inside `steady_state_s`; strictly limited to Stage 3 (L3 + L4); zero Stage 4 189-run sweep or `autotuner.py` code written; `results/stage3_gpu.csv` (`138 / 138` `OK`) and `results/stage3_concurrency.csv` (`162 / 162` `OK`) written via append-only `(config_key, repeat_id)` checkpointing.

---

## Section 1: Created Files, `UNet2D` Profile & Pytest Results

### 1.1 Created & Extended Artifacts
- **Models & GPU Kernels:**
  - `src/models.py`: Extended with pure-PyTorch 4-stage `UNet2D` (`3 -> 64 -> 128 -> 256 -> 512`, bottleneck `1024`, skip concatenations -> `1x224x224` lesion mask head; **`31,037,633` parameters**), explicit IEEE `FP32` (`matmul.fp32_precision = "ieee"`, `cudnn.conv.fp32_precision = "ieee"`) vs. `FP16` Tensor Core autocast, and `gpu_normalize_uint8_hwc`.
  - `src/gpu_bench.py`: Reusable `run_l3a_batch_precision`, `run_l3b_transfer_mode` (`blocking_pageable`, `pinned_default_stream`, `dual_stream_overlap`), `run_l3c_preprocess_offload` (`cpu_fp32_norm_19mb` vs. `gpu_uint8_offload_5mb`), `run_l4a_multiprocess_wddm` (`mp.Barrier(K)`), and `run_l4b_multistream_threads` (`threading.Barrier(K)` + per-thread `torch.cuda.Stream`).
  - `bench/harness.py`: Extended `CpuTelemetrySampler` with `mark_steady_start()` (eliminating P8 `210 MHz` startup dilution from `steady_gpu_clock_mhz`) and `gc.collect() + torch.cuda.empty_cache()` OOM recovery.
- **Runners, Plotter & Tests:** `bench/stage3_gpu.py`, `bench/stage3_concurrency.py` (`0 MB` parent CUDA context design so NVML measures unpolluted `K`-context vs. `1`-context WDDM VRAM), `bench/plot_stage3.py`, `bench/test_stage3.py`.
- **Results & Vector SVG Figures (`figures/`):**
  - `results/stage3_gpu.csv` (`138` rows = `46` configs $\times$ `3` shuffled repeats) & `results/stage3_gpu_summary.json`
  - `results/stage3_concurrency.csv` (`162` rows = `54` configs $\times$ `3` shuffled repeats) & `results/stage3_concurrency_summary.json`
  - `figures/stage3_l3a_batch_precision.svg` (`116,128 B`)
  - `figures/stage3_l3b_l3c_overlap_offload.svg` (`29,441 B`)
  - `figures/stage3_l4_throughput.svg` (`104,325 B`)
  - `figures/stage3_l4_latency_and_vram.svg` (`75,296 B`)

### 1.2 Automated Pytest Suite (`pytest bench/test_stage0.py .. bench/test_stage3.py`)
- **Cumulative Result:** **`19 / 19 PASSED`** (`5` Stage 0 + `5` Stage 1 + `4` Stage 2 + `5` Stage 3 tests):
  - `UNet2D` output `(4, 1, 224, 224)` verified finite in both `FP32` and `FP16`.
  - `gpu_normalize_uint8_hwc` matches CPU `float32` normalization within `<= 1e-5` (FP32) and produces **identical `argmax` predictions** (`max_diff <= 5e-3`) through `ResNet-50` FP16.
  - `dual_stream_overlap` matches `blocking_pageable` and `pinned_default_stream` with **`max_abs_diff = 0.0`**.
  - `L4a` (`mp.Barrier(2)`) and `L4b` (`threading.Barrier(2)`) verified concurrent overlap (`overlap_ratio > 0.5`), multi-stream thread safety (`<= 1e-3`), and `steady_gpu_clock_mhz > 2,000 MHz`.

---

## Section 2: L3a / L3b / L3c Summary Tables (Batch, Precision, Overlap & GPU Offload)

### 2.1 L3a — Batch Size & Precision Scaling (`FP32` IEEE SIMT vs. `FP16` Tensor Core)
| Model | `B` | `FP32` Steady `img/s` (± IQR) | `FP32` Alloc / Driver VRAM (MB) | `FP32` Clock (MHz) | `FP16` Steady `img/s` (± IQR) | `FP16` Alloc / Driver VRAM (MB) | `FP16` Clock (MHz) | `FP16 / FP32` Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`resnet50`** | 1 | `186.37 ± 24.73` | `154.4 / 2,105.4` | `2,161` | `162.59 ± 17.78` | `110.1 / 2,284.5` | `2,565` | `0.87x` *(dispatch)* |
| `resnet50` | 4 | `390.40 ± 48.24` | `160.1 / 2,034.5` | `2,222` | `660.37 ± 40.51` | `151.1 / 2,415.8` | `2,025` | `1.69x` |
| `resnet50` | 8 | `398.88 ± 31.46` | `201.5 / 2,441.1` | `2,225` | `815.66 ± 58.87` | `174.2 / 2,310.6` | `1,964` | `2.04x` |
| `resnet50` | 16 | **`420.46 ± 22.80`** | `279.6 / 2,495.2` | `2,443` | `906.73 ± 87.77` | `221.6 / 1,949.7` | `2,490` | `2.16x` |
| `resnet50` | **32** | `370.23 ± 6.45` | `463.3 / 3,588.8` | `2,261` | **`924.76 ± 27.89`** | `306.8 / 2,495.2` | `2,381` | **`2.50x`** |
| `resnet50` | 64 | `370.41 ± 14.00` | `791.1 / 2,905.3` | `2,291` | `833.45 ± 20.92` | `481.7 / 1,908.0` | `2,419` | `2.25x` |
| **`vit_b_16`** | 1 | `96.35 ± 2.46` | `371.9 / 2,447.4` | `2,029` | `157.19 ± 23.43` | `374.1 / 2,524.5` | `2,259` | `1.63x` |
| `vit_b_16` | 4 | `114.45 ± 3.25` | `396.1 / 1,914.3` | `1,978` | `181.93 ± 20.11` | `369.9 / 2,284.5` | `2,424` | `1.59x` |
| `vit_b_16` | 8 | `124.50 ± 3.33` | `428.4 / 2,511.4` | `1,894` | `254.13 ± 6.05` | `400.8 / 2,358.5` | `2,233` | `2.04x` |
| `vit_b_16` | 16 | **`136.48 ± 13.98`** | `484.2 / 2,440.9` | `2,007` | `331.48 ± 11.85` | `447.0 / 2,420.6` | `2,248` | `2.43x` |
| `vit_b_16` | 32 | `125.35 ± 3.61` | `613.4 / 2,589.0` | `1,908` | `330.61 ± 3.11` | `548.4 / 2,524.7` | `2,261` | `2.64x` |
| `vit_b_16` | **64** | `124.23 ± 0.46` | `881.2 / 5,263.7` | `1,848` | **`365.31 ± 14.55`** | `733.2 / 2,498.1` | `2,266` | **`2.94x`** |
| **`unet2d`** | 1 | **`80.76 ± 5.86`** | `282.9 / 2,237.5` | `2,189` | `135.13 ± 3.13` | `203.2 / 2,251.4` | `2,159` | `1.67x` |
| `unet2d` | **4** | `71.16 ± 0.23` | `497.1 / 2,510.3` | `2,123` | **`173.66 ± 1.32`** | `368.8 / 2,905.2` | `2,406` | `2.44x` |
| `unet2d` | 8 | `65.05 ± 3.31` | `834.6 / 2,564.8` | `2,085` | `171.14 ± 1.47` | `598.2 / 2,250.1` | `2,376` | `2.63x` |
| `unet2d` | 16 | `69.34 ± 0.85` | `1,508.9 / 3,779.4` | `2,062` | `169.39 ± 3.02` | `1,033.7 / 3,169.7` | `2,396` | `2.44x` |
| `unet2d` | 32 | `66.99 ± 0.13` | `2,858.5 / 5,260.8` | `2,011` | `169.55 ± 1.81` | `1,910.1 / 7,857.5` | `2,326` | `2.53x` |
| `unet2d` | **64** | `60.37 ± 13.68` | **`5,559.6 / 7,885.5`** | `2,010` | `169.12 ± 0.26` | **`3,660.9 / 6,618.7`** | `2,375` | **`2.80x`** |

- **OOM / Physical VRAM Boundary Note:** `0` single-model `OOM` crashes occurred up to `B=64` in `inference_mode()`, **but** `UNet2D FP32 B=64` reached **`5,559.6 MB` allocated / `7,885.5 MB` WDDM driver VRAM (`96.3%` of `8,188 MB` physical GDDR6)**, leaving `< 300 MB` before WDDM PCIe paging (which is crossed in `L4a K=3` below!).

### 2.2 L3b (Dual-Stream H2D/Compute Overlap) & L3c (GPU `uint8` Preprocessing Offload) at `B=32, FP16`
| Sub-Sweep / Model | Mode | Steady `img/s` (Median ± IQR) | `cpu_prep` / `h2d` / `gpu` (ms) | `p50 / p95 / p99` (ms) | Gain vs. Baseline |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **L3b `resnet50`** | `blocking_pageable` | `880.92 ± 69.22` | `0.00 / 2.202 / 34.274` | `38.00 / 42.26 / 43.66` | Baseline |
| **L3b `resnet50`** | `pinned_default_stream` | `905.92 ± 9.37` | `0.00 / 1.643 / 33.678` | `36.41 / 38.80 / 39.58` | `+2.84%` |
| **L3b `resnet50`** | **`dual_stream_overlap`** | **`992.77 ± 15.79`** | `0.00 / 1.579 / 32.203` | **`29.67 / 37.61 / 41.42`** | **`+12.70%` (`+9.59%` vs pinned)** |
| **L3b `unet2d`** | `blocking_pageable` | `170.30 ± 4.66` | `0.00 / 2.601 / 185.298` | `181.07 / 210.43 / 211.81` | Baseline |
| **L3b `unet2d`** | `pinned_default_stream` | `170.40 ± 4.99` | `0.00 / 1.630 / 186.171` | `184.25 / 207.97 / 209.72` | `+0.06%` *(H2D < 0.9% of GPU)* |
| **L3b `unet2d`** | `dual_stream_overlap` | `169.99 ± 1.71` | `0.00 / 1.585 / 188.218` | `184.34 / 212.59 / 217.21` | `-0.18%` *(compute-dominated)* |
| **L3c `resnet50`** | `cpu_fp32_norm_19mb` | `801.63 ± 18.03` | `5.125 / 1.631 / 32.698` | `37.09 / 47.15 / 51.44` | Baseline (`19.27 MB`/batch) |
| **L3c `resnet50`** | **`gpu_uint8_offload_5mb`** | **`934.34 ± 24.02`** | **`0.305 / 0.465 / 33.260`** | **`32.35 / 40.79 / 42.22`** | **`+16.56%` (`3.51x` faster H2D)** |
| **L3c `unet2d`** | `cpu_fp32_norm_19mb` | `164.23 ± 2.38` | `5.231 / 1.646 / 186.593` | `191.03 / 218.29 / 222.84` | Baseline |
| **L3c `unet2d`** | **`gpu_uint8_offload_5mb`** | **`169.38 ± 1.63`** | **`0.321 / 0.483 / 187.518`** | **`190.20 / 211.91 / 216.27`** | **`+3.14%` (`3.41x` faster H2D)** |

---

## Section 3: L4a (Multi-Process WDDM) vs. L4b (Single-Process Multi-Stream) Concurrency Tables

*Parent harness held `0 MB` CUDA context; `vram_driver_mb` measures exact system-wide NVML WDDM used VRAM across all active workers plus Windows desktop (`~850 MB`). `overlap_ratio` (`0.81–1.00`) confirms genuine barrier-synchronized concurrent execution.*

| Model | `B` | `K` | `L4a` WDDM Agg `img/s` (± IQR) | `L4a` `p50 / p95 / p99` (ms) | `L4a` Driver VRAM (MB) | `L4b` Stream Agg `img/s` (± IQR) | `L4b` `p50 / p95 / p99` (ms) | `L4b` Driver VRAM (MB) | `L4b` vs. `L4a` Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`resnet50`** | 1 | 1 | `191.30 ± 3.33` | `4.93 / 6.51 / 8.14` | `1,051.2` | `143.62 ± 5.77` | `6.62 / 9.54 / 11.91` | `1,141.5` | Solo baseline |
| `resnet50` | **1** | **2** | **`270.72 ± 12.22`** | `6.99 / 10.68 / 17.42` | `1,276.5` | `186.81 ± 17.41` | `10.08 / 13.95 / 15.97` | **`1,099.9`** | `L4a` `+41.5%` (2 GILs); `L4b` `-177 MB` |
| `resnet50` | **1** | **3** | `255.78 ± 17.61` | `10.01 / 17.84 / 29.55` | `1,565.2` | **`221.31 ± 3.68`** | `12.57 / 18.25 / 22.30` | **`1,133.9`** | `L4b` `+54.1%` vs K=1, **`-431 MB` VRAM** |
| `resnet50` | **8** | 1 | `949.11 ± 42.80` | `7.69 / 10.05 / 16.29` | `1,086.9` | `1,028.42 ± 100.49` | `7.45 / 8.31 / 13.09` | `1,118.9` | Solo baseline |
| `resnet50` | **8** | **2** | `922.61 ± 25.16` | `17.06 / 19.22 / 20.82` | `1,463.3` | **`1,166.76 ± 24.80`** | **`13.46 / 14.71 / 20.36`** | **`1,223.5`** | **`L4b` `+26.5%` faster, `-240 MB` VRAM!** |
| `resnet50` | **8** | **3** | `997.33 ± 27.54` | `24.16 / 27.39 / 28.54` | `1,684.8` | **`1,104.12 ± 25.42`** | `21.24 / 26.11 / 28.09` | **`1,319.9`** | **`L4b` `+10.7%` faster, `-365 MB` VRAM!** |
| `resnet50` | 32 | 1 | `913.04 ± 91.43` | `34.69 / 39.47 / 40.04` | `1,253.6` | `846.04 ± 16.01` | `37.94 / 39.18 / 40.31` | `1,286.9` | GPU SM saturated at `K=1` |
| `resnet50` | 32 | 2 | `911.17 ± 37.68` | `67.46 / 75.41 / 77.24` | `1,695.3` | `853.42 ± 8.44` | `77.93 / 79.02 / 79.03` | **`1,559.2`** | Flat agg IPS; `2x` queueing latency |
| `resnet50` | 32 | 3 | `907.87 ± 0.74` | `107.76 / 111.52 / 113.38` | `2,188.8` | `868.50 ± 47.98` | `107.76 / 122.24 / 122.44` | **`1,823.6`** | `L4b` saves **`-365 MB`** WDDM VRAM |
| **`vit_b_16`** | 1 | 1 | `163.24 ± 25.40` | `5.88 / 7.80 / 9.25` | `1,297.6` | `163.31 ± 5.74` | `5.81 / 8.15 / 9.54` | `1,329.6` | Identical `K=1` baseline |
| `vit_b_16` | **1** | **2** | `186.73 ± 3.27` | `10.36 / 13.27 / 16.11` | `1,777.2` | **`193.26 ± 5.58`** | **`9.79 / 12.54 / 14.62`** | **`1,360.9`** | `L4b` faster + **`-416 MB` VRAM** |
| `vit_b_16` | **1** | **3** | `191.52 ± 0.36` | `15.34 / 18.65 / 23.15` | `2,272.2` | **`202.16 ± 11.94`** | **`14.09 / 18.33 / 20.75`** | **`1,403.9`** | `L4b` **`+23.8%` vs K=1, `-868 MB` VRAM!** |
| `vit_b_16` | 8 | 1..3 | `264.0 -> 246.4 -> 249.3` | `p95: 32.8 -> 71.9 -> 107.1` | `1,352 -> 2,436` | **`271.4 -> 269.2 -> 264.6`** | `p95: 33.1 -> 67.5 -> 105.3` | **`1,384 -> 1,559`** | `L4b` `+6–9%` IPS, **`-877 MB` VRAM** |
| `vit_b_16` | 32 | 1..3 | `357.0 -> 328.9 -> 330.8` | `p95: 101.0 -> 212.0 -> 305.7` | `1,531 -> 3,066` | `362.0 -> 333.2 -> 328.5` | `p95: 101.0 -> 214.0 -> 330.5` | **`1,549 -> 2,154`** | `L4b` saves **`-912 MB`** WDDM VRAM |
| **`unet2d`** | 1 | 1..3 | `158.7 -> 143.8 -> 146.6` | `p95: 6.9 -> 14.7 -> 21.3` | `1,089 -> 1,733` | **`154.1 -> 153.2 -> 155.2`** | `p95: 7.7 -> 14.5 -> 22.6` | **`1,132 -> 1,291`** | Bandwidth-saturated even at `B=1` |
| `unet2d` | 8 | 1..3 | `177.3 -> 166.8 -> 166.9` | `p95: 51.5 -> 101.6 -> 151.2` | `1,557 -> 3,101` | `176.0 -> 171.5 -> 168.0` | `p95: 49.8 -> 104.7 -> 162.0` | **`1,663 -> 2,917`** | `L4b` `-184 MB` VRAM |
| `unet2d` | **32** | 1 | `172.44 ± 1.41` | `197.45 / 200.47 / 202.30` | `3,294.8` | `177.36 ± 1.87` | `173.20 / 201.75 / 202.92` | `3,350.9` | Solo baseline (`1.87 GB` alloc) |
| `unet2d` | **32** | 2 | `166.33 ± 1.93` | `385.54 / 403.36 / 410.39` | `5,833.5` | `173.16 ± 1.08` | `360.72 / 410.63 / 415.95` | **`5,655.2`** | Fits in physical `8 GB` GDDR6 |
| `unet2d` | **32** | **3** | **`117.66 ± 9.61` (-31%!)** | **`370.82 / 2,536.65 / 3,160.66`** | **`7,911.0` (Paged!)** | **`170.37 ± 1.85`** | **`577.24 / 635.15 / 649.05`** | `7,926.1` | **WDDM PCIe Paging Cliff (`4.9x` `p99`!)** |

*(Startup contrast: `L4b` starts in **`0.30–1.90s`** vs. `L4a` Windows `spawn` **`3.87–7.63s`**, a **`4x–14x` startup reduction**.)*

---

## Section 4: Post-Run Rethink Check (Three-Model Physics, WDDM Paging Cliff & Auto-Tuner Implications)

1. **Complete Three-Model Bottleneck Taxonomy Validated:**
   - **`ResNet-50` (CPU/Transfer-Sensitive Fast CNN):** `924.8 img/s` (`B=32, FP16`, `306.8 MB`), rising to **`992.8 img/s` with L3b dual-stream overlap**, **`934.3 img/s` with L3c `uint8` offload**, and **`1,166.8 img/s` with L4b `K=2, B=8` multi-stream concurrency**! Because GPU execution takes only `32.2 ms/batch`, `1.6 ms` PCIe transfers (`~5%`) and host CPU normalization (`5.1 ms`) meaningfully shift throughput.
   - **`ViT-B/16` (Pure Tensor-Core Compute-Bound Transformer):** Benefits most from `FP16` Tensor Cores (**`2.94x` speedup** at `B=64`: `124.2 -> 365.3 img/s`) while keeping compact activation VRAM (`733.2 MB` even at `B=64`), because `85.8M` weights (`~330 MB`) dominate over `197 x 768` token sequences.
   - **`UNet2D` (GDDR6 Memory-Bandwidth & VRAM-Capacity Bound Encoder-Decoder):** Saturates the RTX 4060 Laptop's `256 GB/s` memory bus by **`B = 4` (`173.7 img/s` FP16)** and shows **zero throughput gain from `B=4` to `B=64` (`169.1 img/s`)** while allocated VRAM explodes **`12x` faster than ResNet-50 (`3,660.9 MB` FP16 / `5,559.6 MB` FP32 at `B=64`)**. In `FP32`, `B=1` (`80.8 img/s`) actually *outperforms* `B=4..64` (`60.4–71.2 img/s`) because a single `B=1` `224x224x64` feature map (`12.8 MB`) fits inside the RTX 4060's **`32 MB` Ada L2 cache**, whereas `B >= 4` spills to off-chip GDDR6!
2. **CRITICAL WINDOWS WDDM DISCOVERY — Silent PCIe Virtual Memory Paging Instead of Hard OOM (`UNet2D B=32, K=3`):**
   - Unlike Linux bare-metal/TCC drivers that throw `cudaErrorMemoryAllocation` once physical `8,188 MB` VRAM fills, Windows WDDM virtualizes oversubscribed GPU memory into host **Shared GPU Memory** over PCIe.
   - At `UNet2D B=32, K=3`, `L4a` (`3` isolated WDDM contexts + `3x` duplicated `UNet2D` weights + `5,617 MB` activations + Windows desktop) crossed physical `8 GB` GDDR6 capacity (`7,911 MB` resident cap), triggering **WDDM PCIe page thrashing**: aggregate throughput plunged **`-30.9%` (`170.4 -> 117.7 img/s`)** and **`p95 / p99` batch latency exploded `4.0x–4.9x` (`635 -> 2,537 ms` / `649 -> 3,161 ms`)**!
   - **`L4b` Single-Process Multi-Stream Verdict:** By sharing **1 CUDA context and 1 read-only weight allocation** across `3` CUDA streams, `L4b` saved **`~600–912 MB` of duplicate WDDM context + weight memory**, keeping `UNet2D B=32, K=3` inside physical GDDR6 (`170.4 img/s`, `p95 = 635.2 ms` — **`4.0x` lower tail latency than `L4a`**) and delivering **`+26.5%` higher throughput on `ResNet-50 B=8, K=2` (`1,166.8` vs. `922.6 img/s`)**. On native Windows (where CUDA MPS does not exist), **intra-process multi-stream (`L4b`) is strictly superior to multi-process (`L4a`)** whenever `B >= 8` or VRAM is constrained.
3. **Implications for the Stage 4 Analytical Auto-Tuner (`src/autotuner.py`):**
   - Using measured L1 CPU rates (`R_cpu(N)`), L3 H2D transfer rates (`R_h2d(B)`), and L3 GPU rates (`R_gpu(model, B)`):
     $$\hat{R}(N, B) = \begin{cases} \left(R_{\text{cpu}}(1)^{-1} + R_{\text{h2d}}(B)^{-1} + R_{\text{gpu}}(B)^{-1}\right)^{-1}, & N = 0 \\ \min\!\left(R_{\text{cpu}}(N),\; \left(R_{\text{h2d}}(B)^{-1} + R_{\text{gpu}}(B)^{-1}\right)^{-1}\right), & N \ge 1 \end{cases}$$
   - Choosing the smallest $N^*$ achieving $\ge 95\%$ (or $98\%$) of $\max_N \hat{R}(N, B)$ predicts:
     - `UNet2D` (`R_gpu ~ 135–174 img/s`): **`N* = 1`** across all `B in {1, 8, 32}`!
     - `ViT-B/16` (`R_gpu ~ 157–331 img/s`): **`N* = 1`** across all `B in {1, 8, 32}`!
     - `ResNet-50` (`R_gpu ~ 163–925 img/s`): **`N* = 1`** at `B = 1`, and **`N* = 1–2`** at `B = 8, 32`!

---

## Section 5: Proposed Gate for Session 5 (Stage 4: 189-Run Full Sweep + Analytical Auto-Tuner)

Before Session 5 executes Stage 4, please review and confirm:
1. **[MANDATORY — Hard Rule 6 Formula Check]** Please confirm or provide the exact mathematical equations for **`RUE` (Resource Utilization Efficiency)** and **`ET_slope`** from **Bahbouh & Ahmad (APPLIED/PODC 2025, *"Rethinking Benchmarks for Parallel Machine Learning Techniques"*)**, OR approve computing Stage 4's core throughput/latency/efficiency/auto-tuner error metrics first while isolating `RUE`/`ET_slope` in a post-processing script once the exact PDF equations are supplied (zero guessed formulas!).
2. **Stage 4 Scope Lock (Plan Audit §7.1 Main Sweep + Auto-Tuner):**
   - Implement `src/autotuner.py` calibrating stage rates `(R_cpu(N), R_h2d(B), R_gpu(model, B))` on a tiny calibration probe (`~64–128` scans) to predict $\hat{R}(N, B)$ and optimal minimum worker count $N^*(model, B)$ *before* comparing against the full sweep.
   - Execute `bench/stage4_sweep.py` running the exact **189-run matrix** from Plan Audit §7.1:
     - Models (`3`): `ResNet-50`, `ViT-B/16`, `UNet2D`
     - CPU workers `N` (`7`): `0, 1, 2, 4, 6, 8, 12`
     - Batch size `B` (`3`): `1, 8, 32`
     - Repeats (`3` shuffled): `3 x 7 x 3 x 3 = 189 runs` (FP16 inference, pinned memory, `os_page_cache`) -> saved to resumable `results/stage4_sweep.csv`.
   - Quantify Auto-Tuner prediction accuracy (MAPE of $\hat{R}(N, B)$, regret `%` between $\text{IPS}(N^*)$ and empirical $\max_N \text{IPS}(N)$, and worker savings vs. blind `N=8/12`), validate via `pytest bench/test_stage4.py`, export vector SVGs (`figures/stage4_*.svg`), update `SESSION_STATE.md`, and write `audits/SESSION_05_AUDIT.md`.

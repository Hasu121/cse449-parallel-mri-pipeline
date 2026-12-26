# SESSION 05 AUDIT — Stage 4: 189-Run Full Matrix Sweep & Analytical Stage-Rate Auto-Tuner

- **Date:** 2026-12-26
- **Workspace:** `F:\Coding\CSE449`
- **Stage Executed:** Stage 4 — Pre-Registered Analytical Auto-Tuner (`src/autotuner.py`) + 189-Run Main Matrix Sweep (`bench/stage4_sweep.py`)
- **Status:** Complete / Pending User Gate Approval (Hard Rule 5: halted immediately after audit)

---

## Section 1: Created Files, Calibration Runtime & Pytest Results (`189/189` Completeness)

### 1.1 Created & Updated Files
| File | Lines | Purpose |
| :--- | :---: | :--- |
| [src/autotuner.py](file:///f:/Coding/CSE449/src/autotuner.py) | 280 | Fast stage-rate calibration (`R_cpu(N)`, `R_h2d(B)`, `R_gpu(M,B)`) on real `data/manifest.csv` scans; pre-registers all `63` predictions and `9` optimal `N*` picks (`95%` & `98%` thresholds). |
| [bench/stage4_sweep.py](file:///f:/Coding/CSE449/bench/stage4_sweep.py) | 412 | Resumable `189`-run main sweep (`3` models × `7` `N` × `3` `B` × `3` shuffled repeats, `FP16`, `pin_memory=True`, `os_page_cache`) + out-of-sample evaluation (`MAPE`, regret, 1-epoch E2E speedup). |
| [bench/plot_stage4.py](file:///f:/Coding/CSE449/bench/plot_stage4.py) | 211 | Generates 3 publication-grade vector `.svg` figures strictly from `results/stage4_*.csv`. |
| [bench/test_stage4.py](file:///f:/Coding/CSE449/bench/test_stage4.py) | 83 | Verifies Hard Rule 6 `NotImplementedError` placeholders, pre-registration timestamp ordering, `189/189` sweep completeness, `steady_gpu_clock_mhz > 500 MHz`, and SVG artifacts. |
| [src/pipeline.py](file:///f:/Coding/CSE449/src/pipeline.py) | 718 | Added `sampler.mark_steady_start()`, `DataLoader(..., timeout=60.0)` for `n_workers > 0`, and `try...finally` teardown + `gc.collect()` around warmup to prevent deadlocks on Windows `spawn` crashes. |
| [src/metrics.py](file:///f:/Coding/CSE449/src/metrics.py) | 185 | Added Hard Rule 6 placeholder hooks `compute_bahbouh_rue()` and `compute_bahbouh_et_slope()` raising `NotImplementedError` until verbatim equations are supplied. |
| [bench/harness.py](file:///f:/Coding/CSE449/bench/harness.py) | 434 | Updated `ResumableCsvCheckpoint` to preserve logged `ERROR` rows without duplicating or silently retrying past reproducible failures (Hard Rules 2 & 4). |

### 1.2 Calibration Runtime & Output Artifacts
- **Pre-Registered Calibration Wall Time:** **`29.88 s`** (`results/stage4_autotuner_predictions.csv` timestamp strictly predates `results/stage4_sweep.csv` earliest timestamp).
- **Full 189-Run Sweep Sum of Run Wall Times:** **`3,834.76 s` (`63.9 min`)** $\rightarrow$ Auto-Tuner calibration is **`128.3x` faster** than exhaustive grid search.
- **CSV Completeness (`results/stage4_sweep.csv`):** **`189 / 189`** unique `(config_key, repeat_id)` rows (`0` duplicates, `63` unique configs): **`186 OK`** + **`3 ERROR`** (all `3/3` repeats of `S4__unet2d__B32__N12` logged as Windows Host Virtual-Commit OOM / `WinError 1455` / `ArrayMemoryError`).
- **Generated Vector SVGs:**
  - [stage4_sweep_curves.svg](file:///f:/Coding/CSE449/figures/stage4_sweep_curves.svg) (`153,613` bytes)
  - [stage4_autotuner_parity.svg](file:///f:/Coding/CSE449/figures/stage4_autotuner_parity.svg) (`54,732` bytes)
  - [stage4_e2e_vs_steady_tax.svg](file:///f:/Coding/CSE449/figures/stage4_e2e_vs_steady_tax.svg) (`48,002` bytes)

### 1.3 Cumulative Pytest Verification
- **Stage 4 Suite (`pytest -v bench/test_stage4.py`):** **`4 / 4` PASSED** (`0.58 s`).
- **Cumulative Suite (`bench/test_stage0.py` .. `bench/test_stage4.py`):** **`23 / 23` PASSED** (`16.12 s`).

---

## Section 2: Full 189-Run Sweep Summary (Peak Throughput, Crossover `N`, Thermal/Clock Stability)

### 2.1 Median Steady-State Throughput (`img/s`) Across `N in {0, 1, 2, 4, 6, 8, 12}`
| Model | `B` | `N=0` | `N=1` (`N*`) | `N=2` | `N=4` | `N=6` | `N=8` | `N=12` | Peak `img/s` (`N_emp`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-50`** | `1` | 135.8 | 124.4 | 131.8 | 130.7 | 129.9 | **149.1** | 141.9 | **149.1** (`N=8`) |
| **`ResNet-50`** | `8` | 501.2 | 676.7 | 865.9 | 753.7 | 810.2 | 769.1 | **875.7** | **875.7** (`N=12`) |
| **`ResNet-50`** | `32` | 514.1 | 840.1 | 817.8 | **894.1** | 890.7 | 876.6 | 866.8 | **894.1** (`N=4`) |
| **`ViT-B/16`** | `1` | 132.5 | **141.3** | 139.1 | 131.4 | 130.6 | 124.1 | 122.1 | **141.3** (`N=1`) |
| **`ViT-B/16`** | `8` | 214.1 | 255.0 | 252.4 | 260.9 | 255.6 | 258.8 | **264.3** | **264.3** (`N=12`) |
| **`ViT-B/16`** | `32` | 270.7 | 324.0 | 335.6 | **350.4** | 341.0 | 340.7 | 336.1 | **350.4** (`N=4`) |
| **`UNet2D`** | `1` | 108.6 | **126.9** | 122.7 | 125.7 | 123.3 | 123.8 | 121.5 | **126.9** (`N=1`) |
| **`UNet2D`** | `8` | 145.5 | 161.7 | 161.5 | 162.8 | **166.6** | 166.5 | 164.0 | **166.6** (`N=6`) |
| **`UNet2D`** | `32` | 145.7 | 165.2 | 164.5 | **166.8** | 166.3 | 163.7 | `OOM (3/3)` | **166.8** (`N=4`) |

### 2.2 Steady-State Telemetry, Latency & VRAM (`B=32, N=1`) + Thermal Stability
| Model (`B=32, N=1`) | Steady `img/s` | `p95` Batch Latency | GPU Idle% | VRAM Alloc (MB) | VRAM Driver (MB) | Steady Clock (MHz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-50`** | 840.1 | 44.61 ms | 1.99% | 279.4 | 1,711.8 | 2,124.3 |
| **`ViT-B/16`** | 324.0 | 111.87 ms | 0.89% | 521.0 | 1,717.4 | 2,180.2 |
| **`UNet2D`** | 165.2 | 219.06 ms | 1.56% | 1,881.6 | 3,534.9 | 2,294.4 |

- **Thermal & Clock Stability Across All `186` `OK` Runs:**
  - `steady_gpu_clock_mhz`: min **`1,897.1 MHz`**, median **`2,298.2 MHz`**, max **`2,554.6 MHz`** (zero P8 `210 MHz` startup dilution).
  - `steady_gpu_temp_peak_c`: median **`81.0°C`**, max **`90.0°C`**.
  - Thermal gate (`>80°C` -> `<70°C`) triggered **`12`** cooldown pauses totaling **`38.0 s`**, cleanly keeping the RTX 4060 Laptop GPU inside safe sustained boost bands (`~1.90–2.55 GHz`).

---

## Section 3: Pre-Registered Auto-Tuner Evaluation Table

All `9` `(Model, B)` pairs were pre-registered at **`N*(95%) = N*(98%) = 1`** (`workers_saved = 7` vs. `N=8`, `11` vs. `N=12`).

| Model | `B` | `N*` | `N_emp` | Pred `R̂` (`N*`) | Obs `img/s` (`N*`) | Emp Peak | Regret (%) | Pair MAPE (%) | Startup Saved vs `N=8` / `N=12` | 1-Epoch E2E Speedup vs `N=8` / `N=12` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet50` | `1` | `1` | `8` | 209.4 | 124.4 | 149.1 | 16.52% | 53.13% | `22.48s` / `36.10s` | **`1.32x`** / **`1.65x`** |
| `resnet50` | `8` | `1` | `12` | 1,136.0 | 676.7 | 875.7 | 22.72% | 42.28% | `22.76s` / `35.32s` | **`2.93x`** / **`3.96x`** |
| `resnet50` | `32` | `1` | `4` | 1,040.6 | 840.1 | 894.1 | 6.04% | 20.32% | `21.85s` / `36.12s` | **`3.16x`** / **`4.60x`** |
| `vit_b_16` | `1` | `1` | `1` | 216.0 | 141.3 | 141.3 | **0.00%** | 61.62% | `22.48s` / `37.46s` | **`1.66x`** / **`2.03x`** |
| `vit_b_16` | `8` | `1` | `12` | 329.9 | 255.0 | 264.3 | **3.51%** | 27.71% | `22.25s` / `36.27s` | **`1.88x`** / **`2.43x`** |
| `vit_b_16` | `32` | `1` | `4` | 414.9 | 324.0 | 350.4 | 7.52% | 22.40% | `22.59s` / `36.44s` | **`2.05x`** / **`2.73x`** |
| `unet2d` | `1` | `1` | `1` | 171.9 | 126.9 | 126.9 | **0.00%** | 39.14% | `22.27s` / `37.17s` | **`1.50x`** / **`1.84x`** |
| `unet2d` | `8` | `1` | `6` | 200.1 | 161.7 | 166.6 | **2.92%** | 22.02% | `22.64s` / `35.89s` | **`1.58x`** / **`1.94x`** |
| `unet2d` | `32` | `1` | `4` | 198.3 | 165.2 | 166.8 | **0.97%** | 19.98% | `23.14s` / `N=12 OOM` | **`1.63x`** / **`N=12 OOM`** |
| **Mean** | — | **`1`** | — | — | — | — | **`6.69%`** | **`34.52%`** | **`22.50s` / `36.35s`** | **`1.97x` / `2.65x`** |

- **MAPE Breakdown by Batch Size:** `B=32`: **`20.95%`** | `B=8`: **`30.67%`** | `B=1`: **`51.29%`** (by Model: `UNet2D`: `27.40%`, `ViT-B/16`: `37.24%`, `ResNet-50`: `38.57%`).

---

## Section 4: Rethink Check — Analytical Residual Diagnosis & Full L1–L4 Synthesis

### 4.1 Why Absolute MAPE Was `34.52%` (Not Rationalized — Quantitatively Decomposed)
1. **Thermal-Equilibrium Clock Bias (`~15–20%` systematic over-prediction across `B=8, 32`):** The `29.88s` cold-burst calibration measures `R_gpu` on a cool RTX 4060 Laptop boosting at `~2,550 MHz`. During the sustained `63.9 min` 189-run sweep, laptop thermal equilibrium settles to a median `2,298 MHz` (`2,124–2,180 MHz` on `B=32` runs, dipping to `1,897 MHz` at `81–90°C`). That `~14–18%` clock reduction directly accounts for nearly all of the `20.95%` MAPE at `B=32` (`19.98%–22.40%`). A future v2 auto-tuner can close this gap by applying a single scalar thermal-clock derating factor `f_steady / f_boost` (~`0.85`).
2. **Unmodeled `B=1` Per-Batch Python + Synchronous D2H Dispatch Tax (`51.29%` MAPE):** At `B=1`, the isolated `R_gpu` probe measures pure GPU kernel time (`4.58–5.77 ms/scan` -> `173–218 img/s`), whereas the real pipeline executes `logits.float().cpu().numpy()` + `torch.cuda.synchronize()` + Python iterator overhead on **every single scan** (`512` syncs/run). Measured `B=1, N=1` `batch_total` was `7.08–8.04 ms` (`gpu_ms=6.61–7.58 ms`, `q_ms=0.14–0.17 ms`), adding `~2.0–2.5 ms/scan` of unmodeled host-sync tax that accounts for the entire jump from `20.95%` (`B=32`) to `51.29%` (`B=1`).
3. **Why `ResNet-50 B=8` Experienced `22.72%` Steady-State Regret (`N*=1` vs. `N=2`):** Calibration measured `R_cpu(1) = 1,210 img/s > R_gpu(resnet50, B=8) = 1,202 img/s` on a single bare thread, placing `N=1` right on the knife-edge. Under `DataLoader` `spawn` IPC + `pin_memory` contention at `B=8` (`4x` more batches/s than `B=32`), 1 worker delivered `676.7 img/s` (`6.66%` GPU idle) while `N=2` jumped to `865.9 img/s`. Adding a `15%` IPC safety margin to `R_cpu(1)` would shift `ResNet-50 B=8` to `N*=2` while keeping `ViT-B/16` and `UNet2D` at `N*=1`.
4. **Reproducible Windows Virtual-Commit Cliff at `N=12` (`S4__unet2d__B32__N12` `3/3` `ERROR`):** On native Windows 11 (`32 GB` RAM), `N=12` `DataLoader` `spawn` workers simultaneously commit `12 × ~2.3 GB` of PyTorch CUDA DLL virtual address space (`cufft64_12.dll`, etc.) plus `24 × 19.3 MB` of prefetched shared-memory file mappings alongside `UNet2D`'s `3.53 GB` WDDM driver footprint, deterministically triggering `WinError 1455` (paging file too small) / `ArrayMemoryError`.

### 4.2 Full L1–L4 Systems Synthesis (Stages 1–4)
- **L1 (CPU):** OpenCV releases the GIL (`threads` beats `spawn` processes cleanly with `0s` startup); C++/OpenMP (`dynamic,16`) reaches `7,450+ img/s` pure-compute and exposes P+E hybrid stragglers under `static` scheduling.
- **L2 (Pipeline):** Crossover occurs at `N=1` (`ViT-B/16`, `UNet2D`) to `N=1–2` (`ResNet-50`); custom `SharedMemory` ring buffer eliminates PyTorch `DataLoader` CUDA-DLL spawn bloat (`~2–3s` vs `25–40s` at `N=8–12`).
- **L3 (GPU):** `FP16` Tensor Cores yield `2.50x–2.94x` speedups and cut `UNet2D B=64` VRAM `-34.2%` (`5.56 -> 3.66 GB`); dual-stream overlap (`+12.7%`) and GPU `uint8` offload (`+16.6%`, `3.51x` faster H2D) further accelerate `ResNet-50`.
- **L4 (Concurrency):** Single-process multi-stream threads (`L4b`) outperform multi-process WDDM (`L4a`) in throughput (`+26.5%` on `ResNet-50 B=8`), VRAM (`-240` to `-912 MB`), and tail latency (`4.9x` lower `p99` on `UNet2D B=32, K=3` by avoiding the WDDM PCIe paging cliff).
- **Stage 4 Auto-Tuner Verdict:** Even with `~20–35%` thermal/dispatch calibration bias, selecting minimal `N*=1` in `29.88s` (`128.3x` faster than sweeping) delivers **`1.97x` (vs `N=8`) to `2.65x` (vs `N=12`)** faster 1-epoch E2E throughput, saves **`22.5–36.4s`** startup and `7–11` CPU workers per run, and completely prevents Windows `WinError 1455` host-commit crashes.

---

## Section 5: Proposed Gate for Session 6

Awaiting explicit user approval on two decisions before starting Session 6:
1. **Next Stage Scope:**
   - **Option A (Recommended per Plan Audit):** Proceed to **Stage 5 — Clinical Accuracy & Robustness Validation** (fine-tuning/evaluating `ResNet-50` and `ViT-B/16` on the locked `5,505` `train` / `1,092` `test` / `3,874` `synthetic_robustness` splits from `data/manifest.csv`, reporting macro-F1, accuracy, confusion matrices, and FP32 vs. FP16 parity).
   - **Option B:** Skip Stage 5 training and proceed directly to **Stage 6 — Final Report Synthesis & Publication Tables**.
2. **Bahbouh & Ahmad (2025) `RUE` & `ET_slope`:** Provide verbatim equations/PDF if these metrics should be implemented in `src/metrics.py` (currently locked behind Hard Rule 6 `NotImplementedError` placeholders), or confirm omitting them from the final report.

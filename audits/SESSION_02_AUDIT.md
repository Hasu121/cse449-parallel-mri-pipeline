# SESSION 02 AUDIT — Stage 1: L1 CPU Data Parallelism & Reusable Harness

- **Project:** CSE 449 Group 14 — Parallel Brain Tumor MRI Pipeline
- **Date:** 2026-12-25
- **Workspace Root:** `F:\Coding\CSE449`
- **Strict Scope Compliance:** **PASS** — Pure L1 CPU benchmarking only; `nvidia-ml-py` not installed; zero L2/L3/L4 GPU runs executed; `results/stage1_cpu.csv` written via append-only `(config_key, repeat_id)` checkpointing (`300 / 300` `OK` rows, `0` errors, `0` overwrites).

---

## Section 1: Created Files, Equivalence Verification & Test Results

### 1.1 Created Artifacts
- **Core Python Modules:** `src/__init__.py`, `src/metrics.py` (Speedup, Efficiency, Karp-Flatt `e`, Gustafson weak scaling, median + IQR), `src/preprocess.py` (shared preprocessing, zero-oversubscription worker init, P-core affinity helper, `JpegSharedArena`, Win32 `FILE_FLAG_NO_BUFFERING` cold-disk reader)
- **Benchmark Harness & Scripts:** `bench/__init__.py`, `bench/harness.py`, `bench/stage1_cpu.py`, `bench/plot_stage1.py`, `bench/test_stage1.py`
- **C++ / OpenMP Implementation:** `cpp/stb_image.h` (`v2.34`), `cpp/preprocess_omp.cpp`, `cpp/build.ps1`, `cpp/preprocess_omp.exe` (compiled cleanly via MinGW `g++ 13.1.0 -std=c++17 -O3 -fopenmp -march=native -Wall -Wextra` with zero warnings)
- **Results & Vector SVG Figures (`figures/`):**
  - `results/stage1_cpu.csv` (`300` rows: `100` configs x `3` shuffled repeats)
  - `results/stage1_summary.json`, `results/stage1_equivalence.json`
  - `figures/stage1_strong_scaling.svg` (`87,496 B`)
  - `figures/stage1_karp_flatt_and_startup.svg` (`47,543 B`)
  - `figures/stage1_pcore_vs_unpinned.svg` (`70,378 B`)
  - `figures/stage1_schedules_chunksize_storage.svg` (`49,419 B`)
  - `figures/stage1_weak_scaling.svg` (`36,863 B`)

### 1.2 Numerical Equivalence & Pytest Suite (`pytest bench/test_stage0.py bench/test_stage1.py`)
- **Automated Test Result:** **`10 / 10 PASSED` in `1.69s`** (`5` Stage 0 tests + `5` Stage 1 tests).
- **Stratified 64-Image Equivalence Check (`results/stage1_equivalence.json`, spanning all 4 classes and all 4 degradations including 1-channel `L` grayscale motion scans):**

| Comparison Pair (`(64, 3, 224, 224)` `float32` CHW) | Max Abs Diff / Mean MAE (Normalized) | Mean Pixel MAE (`0..255`) | Median Per-Image Pixel MAE (`0..255`) | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Python `serial` vs. `threads` (`N=4`) | **`0.0` (max abs)** | **`0.0000 / 255`** | **`0.0000 / 255`** | **Bit-Identical** |
| Python `serial` vs. `processes` (`N=4`, `spawn`) | **`0.0` (max abs)** | **`0.0000 / 255`** | **`0.0000 / 255`** | **Bit-Identical** |
| C++/OpenMP `N=1` vs. `N=8` (`dynamic, 4`) | **`0.0` (max abs)** | **`0.0000 / 255`** | **`0.0000 / 255`** | **Bit-Identical** |
| C++/OpenMP `pure_compute` vs. Python/OpenCV | `0.02406` (mean MAE) | **`1.1847 / 255`** | **`0.1146 / 255`** | **PASS (`<= 2.5/255`)** |
| C++/OpenMP `e2e_stb` (`stb_image`) vs. Python/OpenCV | `0.01981` (mean MAE) | **`0.9754 / 255`** | **`0.1189 / 255`** | **PASS (`<= 4.0/255`)** |
| Win32 `FILE_FLAG_NO_BUFFERING` vs. `Path.read_bytes()` | `0` byte mismatches | — | — | **Byte-Exact** |

---

## Section 2: Strong & Weak Scaling Summary Tables

### 2.1 Sub-sweep A — Strong Scaling (`unpinned`, `ram_cached`, `3x` Manifest = `31,413` Images, `3` Shuffled Repeats)
*Python `serial` (`N=1`) baseline: **`1,723.83 ± 25.06 img/s`** (`startup_s = 0.0000s`, `steady_state_s = 18.2228s`). Each parallel backend's Speedup `S(N)`, Efficiency `E(N)`, and Karp-Flatt `e(N)` are measured against its own `N=1` median steady-state rate.*

| Backend | `N` | `startup_s` (med) | Steady `img/s` (Median ± IQR) | E2E `img/s` (med) | Speedup `S(N)` | Efficiency `E(N)` | Karp-Flatt `e(N)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`threads`** (OpenCV GIL-free, batch-32) | 1 | `0.0003s` | `1,744.45 ± 26.16` | `1,744.41` | `1.000x` | `100.00%` | — |
| `threads` | 2 | `0.0003s` | `3,129.29 ± 8.06` | `3,129.15` | `1.794x` | `89.69%` | `0.1149` |
| `threads` | 4 | `0.0006s` | `5,080.83 ± 63.08` | `5,080.07` | `2.913x` | `72.81%` | `0.1245` |
| `threads` | **6** | `0.0006s` | **`5,863.69 ± 143.30`** | **`5,862.69`** | **`3.361x`** | `56.02%` | `0.1570` |
| `threads` | 8 | `0.0007s` | `4,576.96 ± 70.06` | `4,576.20` | `2.624x` | `32.80%` | `0.2927` |
| `threads` | 12 | `0.0008s` | `3,859.06 ± 86.14` | `3,858.41` | `2.212x` | `18.43%` | `0.4022` |
| `threads` | 14 | `0.0011s` | `3,741.68 ± 101.22` | `3,740.85` | `2.145x` | `15.32%` | `0.4252` |
| `threads` | 20 | `0.0010s` | `3,688.70 ± 78.50` | `3,687.94` | `2.115x` | `10.57%` | `0.4452` |
| **`processes`** (`spawn`, `chunksize=32`) | 1 | `0.6183s` | `1,177.86 ± 40.10` | `1,147.19` | `1.000x` | `100.00%` | — |
| `processes` | 2 | `1.1743s` | `2,245.96 ± 36.45` | `2,059.08` | `1.907x` | `95.34%` | `0.0489` |
| `processes` | 4 | `1.0816s` | `4,025.71 ± 252.56` | `3,436.61` | `3.418x` | `85.45%` | `0.0568` |
| `processes` | **6** | `1.7227s` | **`4,460.15 ± 38.96`** | **`3,526.26`** | **`3.787x`** | `63.11%` | `0.1169` |
| `processes` | 8 | `1.7133s` | `4,273.24 ± 56.94` | `3,375.17` | `3.628x` | `45.35%` | `0.1722` |
| `processes` | 12 | `2.2580s` | `3,823.84 ± 8.73` | `2,927.24` | `3.246x` | `27.05%` | `0.2451` |
| `processes` | 14 | `2.8033s` | `3,706.00 ± 25.55` | `2,711.89` | `3.146x` | `22.47%` | `0.2654` |
| `processes` | 20 | **`3.3664s`** | `2,912.85 ± 64.77` | `2,156.77` | `2.473x` | `12.37%` | `0.3730` |
| **`cpp_openmp_e2e`** (`stb_image`, `dyn,16`) | 1 | `0.3599s` | `698.51 ± 11.12` | `692.69` | `1.000x` | `100.00%` | — |
| `cpp_openmp_e2e` | 2 | `0.3618s` | `1,285.28 ± 11.32` | `1,267.08` | `1.840x` | `92.00%` | `0.0869` |
| `cpp_openmp_e2e` | 4 | `0.3445s` | `2,304.67 ± 19.91` | `2,244.80` | `3.299x` | `82.49%` | `0.0708` |
| `cpp_openmp_e2e` | 6 | `0.3701s` | `3,144.95 ± 12.19` | `3,029.19` | `4.502x` | `75.04%` | `0.0665` |
| `cpp_openmp_e2e` | 8 | `0.3527s` | `3,611.88 ± 16.59` | `3,469.16` | `5.171x` | `64.64%` | `0.0782` |
| `cpp_openmp_e2e` | 12 | `0.3522s` | `4,409.59 ± 49.47` | `4,195.32` | `6.313x` | `52.61%` | `0.0819` |
| `cpp_openmp_e2e` | 14 | `0.3799s` | `4,745.30 ± 27.40` | `4,489.31` | `6.794x` | `48.52%` | `0.0816` |
| `cpp_openmp_e2e` | **20** | `0.3828s` | **`5,551.56 ± 103.07`** | **`5,158.95`** | **`7.948x`** | `39.74%` | `0.0798` |
| **`cpp_openmp_pure`** (raw RGB, `dyn,16`) | 1 | `0.5464s` | `866.59 ± 10.23` | `853.34` | `1.000x` | `100.00%` | — |
| `cpp_openmp_pure` | 2 | `0.5662s` | `1,631.04 ± 11.75` | `1,582.94` | `1.882x` | `94.11%` | `0.0626` |
| `cpp_openmp_pure` | 4 | `0.6171s` | `2,862.55 ± 20.40` | `2,722.30` | `3.303x` | `82.58%` | `0.0703` |
| `cpp_openmp_pure` | 6 | `0.5791s` | `3,995.09 ± 25.32` | `3,726.58` | `4.610x` | `76.84%` | `0.0603` |
| `cpp_openmp_pure` | 8 | `0.5583s` | `4,508.58 ± 147.45` | `4,174.09` | `5.203x` | `65.03%` | `0.0768` |
| `cpp_openmp_pure` | 12 | `0.5511s` | `5,505.92 ± 59.89` | `5,041.34` | `6.354x` | `52.95%` | `0.0808` |
| `cpp_openmp_pure` | 14 | `0.5664s` | `5,777.11 ± 47.96` | `5,243.29` | `6.667x` | `47.62%` | `0.0846` |
| `cpp_openmp_pure` | **20** | `0.5695s` | **`6,916.45 ± 31.49`** | **`6,164.90`** | **`7.981x`** | `39.91%` | `0.0793` |

### 2.2 Sub-sweep E — Weak Scaling / Gustafson (`1,500 * N` Images per Run, `unpinned`, `ram_cached`)
| `N` (`Items`) | `threads` (`img/s` ± IQR) | `threads` `S_weak` / `E_weak` | `cpp_openmp_e2e` (`img/s` ± IQR) | `cpp_e2e` `S_weak` / `E_weak` | `cpp_openmp_pure` (`img/s` ± IQR) | `cpp_pure` `S_weak` / `E_weak` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (`1,500`) | `1,771.02 ± 23.89` | `1.000x` / `100.0%` | `738.32 ± 2.77` | `1.000x` / `100.0%` | `878.56 ± 12.03` | `1.000x` / `100.0%` |
| `2` (`3,000`) | `3,233.12 ± 80.63` | `1.826x` / `91.28%` | `1,378.27 ± 16.97` | `1.867x` / `93.34%` | `1,587.85 ± 20.24` | `1.807x` / `90.37%` |
| `4` (`6,000`) | `5,455.78 ± 362.13` | `3.081x` / `77.01%` | `2,363.59 ± 11.44` | `3.201x` / `80.03%` | `2,855.10 ± 56.71` | `3.250x` / `81.24%` |
| `6` (`9,000`) | `5,411.81 ± 301.88` | `3.056x` / `50.93%` | `3,155.47 ± 15.94` | `4.274x` / `71.23%` | `3,984.59 ± 189.58` | `4.535x` / `75.59%` |
| `8` (`12,000`) | `4,459.63 ± 212.78` | `2.518x` / `31.48%` | `3,611.80 ± 18.47` | `4.892x` / `61.15%` | `4,561.02 ± 74.47` | `5.192x` / `64.89%` |
| `12` (`18,000`) | `3,902.93 ± 89.49` | `2.204x` / `18.36%` | `4,285.39 ± 19.86` | `5.804x` / `48.37%` | `5,373.00 ± 182.31` | `6.116x` / `50.96%` |

---

## Section 3: Affinity (P-Core vs. Hybrid), OpenMP Schedule, Chunksize & Cold-vs-Cached Findings

### 3.1 Sub-sweep B — P-Core Affinity Pinning (`[0,2,4,6,8,10]` for `N<=6`, `[0..11]` for `N=8,12`) vs. Unpinned
| `N` | `threads` P-Core vs. Unpinned (`Delta`) | `processes` P-Core vs. Unpinned (`Delta`) | `cpp_openmp_e2e` P-Core vs. Unpinned (`Delta`) |
| ---: | :--- | :--- | :--- |
| `1` | `1,694.86` vs. `1,744.45` (`-2.8%`) | `1,225.08` vs. `1,177.86` (`+4.0%`) | `662.48` vs. `698.51` (`-5.2%`) |
| `2` | `3,096.15` vs. `3,129.29` (`-1.1%`) | `2,250.93` vs. `2,245.96` (`+0.2%`) | `1,173.56` vs. `1,285.28` (`-8.7%`) |
| `4` | `5,115.60` vs. `5,080.83` (`+0.7%`) | `3,937.04` vs. `4,025.71` (`-2.2%`) | `2,216.80` vs. `2,304.67` (`-3.8%`) |
| **`6`** | **`6,076.66`** vs. `5,863.69` (**`+3.6%`**) | **`4,640.27`** vs. `4,460.15` (**`+4.0%`**) | **`3,179.75`** vs. `3,144.95` (**`+1.1%`**, `E=80.0%`) |
| **`8`** | **`6,057.10`** vs. `4,576.96` (**`+32.3%`**) | `4,165.05` vs. `4,273.24` (`-2.5%`) | `3,215.16` vs. **`3,611.88`** (`-11.0%`, loses E-cores) |
| **`12`** | **`5,905.15`** vs. `3,859.06` (**`+53.0%`**) | `3,652.03` vs. `3,823.84` (`-4.5%`) | `3,598.29` vs. **`4,409.59`** (`-18.4%`, loses E-cores) |

- **Headline Discovery:** Pinning has **opposite** effects on GIL-coupled Python threads vs. lock-free C++/OpenMP at `N > 6`:
  - **Python `threads` gains `+32.3%` at `N=8` and `+53.0%` at `N=12` from P-core pinning!** Keeping threads off E-cores prevents an E-core thread from holding the Python GIL while fast P-cores stall waiting for it.
  - **C++/OpenMP loses `11.0%–18.4%` at `N=8, 12` when restricted to P-cores `[0..11]`** because OpenMP has zero GIL; forcing `8–12` threads onto `6` physical P-cores (HT contention) discards `2–6` physical Gracemont E-cores that unpinned OpenMP utilizes productively (`4,409.6` vs. `3,598.3 img/s`).

### 3.2 Sub-sweep C — C++/OpenMP Scheduling Policies (`unpinned` Hybrid Cores)
| Backend / `N` | `static` (`img/s` ± IQR) | `dynamic(16)` (`img/s` ± IQR) | `dynamic(64)` (`img/s` ± IQR) | `guided` (`img/s` ± IQR) | Best Schedule |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `cpp_openmp_e2e` (`N=6`) | `3,083.13 ± 6.47` | `3,144.95 ± 12.19` | **`3,154.70 ± 28.92`** | `3,104.20 ± 24.94` | `dynamic(64)` (`+2.3%` vs `static`) |
| `cpp_openmp_e2e` (`N=12`) | `4,365.69 ± 50.53` | **`4,409.59 ± 49.47`** | `4,279.15 ± 97.85` | `4,391.82 ± 62.10` | `dynamic(16)` (`+1.0%` vs `static`) |
| `cpp_openmp_e2e` (`N=20`) | `5,534.87 ± 61.39` | `5,551.56 ± 103.07` | `5,498.43 ± 45.71` | **`5,571.73 ± 130.41`** | `guided` (`+0.7%` vs `static`) |
| `cpp_openmp_pure` (`N=20`) | `6,838.54 ± 117.35` | `6,916.45 ± 31.49` | `6,874.88 ± 61.98` | **`7,085.69 ± 258.04`** | **`guided` (`+3.6%` vs `static`, Global Peak)** |

*(Control check: `cpp_openmp_e2e` `static` on `p_cores_only` at `N=6` achieved `3,014.54 ± 21.51 img/s` vs. `3,179.75 ± 23.13` with `dynamic(16)` on `p_cores_only`, confirming that `15.6x` JPEG file-size variance `3.3–50.9 KB` alone creates `+5.5%` static load imbalance even on homogeneous physical P-cores.)*

### 3.3 Sub-sweep D — Python `ProcessPoolExecutor` IPC `chunksize` (`N=6`, `unpinned`, `31,413` Images)
| `chunksize` | Steady `img/s` (Median ± IQR) | E2E `img/s` (incl. `~1.7s` `spawn`) | Gain vs. `chunksize=1` | Interpretation |
| ---: | ---: | ---: | ---: | :--- |
| `1` | `3,684.87 ± 66.37` | `3,013.60` | Baseline | `31,413` individual pipe/pickle round-trips bottleneck main feeder thread |
| **`8`** | **`5,119.83 ± 50.04`** | **`3,924.43`** | **`+38.94%`** | **Optimal trade-off:** `8x` lower IPC rate + fine tail load balance across 6 workers |
| `32` | `4,460.15 ± 38.96` | `3,526.26` | `+21.04%` | Coarser batches increase worker tail-wait variance |
| `64` | `4,478.27 ± 70.51` | `3,539.86` | `+21.53%` | Plateaus alongside `chunksize=32` |

### 3.4 Sub-sweep F — Differential Storage Stall Attribution (`10,471` Unique Scans, Single Pass)
| Backend (`N`) | `cold_disk` (Win32 `NO_BUFFERING`) | `os_page_cache` (Warm NTFS) | `ram_cached` (In-RAM Arena) | `ram_cached` vs. `cold_disk` |
| :--- | ---: | ---: | ---: | ---: |
| `serial` (`N=1`) | `1,158.30 ± 51.36` | `1,404.99 ± 42.46` (`+21.3%`) | **`1,700.18 ± 61.53`** | **`+46.78%`** |
| `threads` (`N=6`) | `2,965.56 ± 54.84` | `3,962.65 ± 30.04` (`+33.6%`) | **`5,935.71 ± 237.55`** | **`+100.16%` (`2.00x`)** |
| `processes` (`N=6`) | `3,834.49 ± 59.64` | **`4,470.05 ± 36.69`** (`+16.6%`) | `3,468.62 ± 58.35`* | *(see Rethink #4)* |
| `cpp_openmp_e2e` (`N=1`) | `622.06 ± 6.04` | `646.48 ± 19.24` (`+3.9%`) | **`692.37 ± 20.63`** | **`+11.30%`** |
| `cpp_openmp_e2e` (`N=6`) | `2,836.55 ± 11.34` | `3,004.46 ± 10.77` (`+5.9%`) | **`3,199.52 ± 47.22`** | **`+12.80%`** |

---

## Section 4: Post-Run Rethink Check (Anomalies, Microarchitecture & Stage 2 Implications)

1. **ANOMALY EXPLAINED — Unpinned Python `threads` `-34.2%` Regression Past `N=6` vs. `+53.0%` P-Core Rescue:**
   - Standard Amdahl's Law predicts monotonically non-decreasing speedup $S(N)$, yet unpinned Python `threads` peaked at `N=6` (`5,863.7 img/s`, `cpu_util = 32.6%`) and fell to `3,859.1 img/s` (`N=12`, `e = 0.402`) and `3,688.7 img/s` (`N=20`, `e = 0.445`).
   - **Root Cause Proven by Sub-sweep B:** Between GIL-free OpenCV calls, workers re-acquire Python's single GIL for NumPy buffer wrapping and float accumulation. When `N > 6` unpinned threads spill onto Gracemont E-cores (`[12..19]`), an E-core holding the GIL executes Python bytecode slower and induces cross-cluster cache-line transfers of the GIL mutex, creating a classic **heterogeneous lock-convoy**. Pinning to P-cores (`[0..11]`) eliminated the convoy (`5,905.2 img/s` at `N=12`, `+53.0%`).
2. **SIMD Library Baseline vs. Parallel Scalability (`OpenCV` vs. `C++/OpenMP`):**
   - At `N=1`, Python/OpenCV (`1,723.8 img/s`) is `2.47x` faster than `cpp_openmp_e2e` (`698.5 img/s`) because OpenCV links hand-tuned AVX2 `libjpeg-turbo` assembly + IPP kernels whereas `stb_image.h` uses portable C/SSE2 Huffman decode.
   - However, C++/OpenMP exhibits textbook lock-free scaling (`S(20) = 7.95x–7.98x`, flat Karp-Flatt `e ~ 0.06–0.08`, CPU utilization `88.7%`), overtaking unpinned Python `processes` by `N=12` (`4,409.6` vs. `3,823.8 img/s`) and unpinned Python `threads` by `N=12–20` (`5,571.7` e2e / `7,085.7 img/s` pure vs. `3,688.7 img/s`), while fastest practical `N<=6` end-to-end throughput belongs to **P-core-pinned Python `threads` at `N=6` (`6,076.7 img/s`, `startup_s = 0.0007s`)**!
3. **Why OpenMP `static` at `N=20` Suffered Only `~0.7%–3.6%` Penalty vs. `guided`:**
   - At `N=20`, all 6 P-cores are split across 12 Hyper-Threads (`~0.58x` per logical HT slot), closely matching the per-thread throughput of the 8 single-threaded physical E-cores (`~0.55x` of a solo P-core). This unplanned **HT-to-E-core throughput equalization** reduces static barrier skew at `N=20` on large `31,413`-item loops, whereas `guided` / `dynamic` still win cleanly due to `15.6x` JPEG size variance.
4. **ANOMALY FLAGGED — `processes` Single-Pass `ram_cached` (`3,468.6 img/s`) vs. `os_page_cache` (`4,470.1 img/s`):**
   - On a short single pass (`10,471` items, `~2.3–3.0s`), `processes` in `ram_cached` mode (`startup_s = 1.72s`) incurred first-touch virtual-memory page-table mapping faults across 6 freshly spawned child processes attaching to the `129 MB` `SharedMemory` JPEG arena (plus pickling two `10,471`-element `int64` index arrays in `initargs`), whereas on the `3x` pass (`31,413` items) those page mappings stayed hot and hit **`4,460–5,120 img/s`**.
   - **Direct Lesson for Stage 2 (L2 Custom `SharedMemory` Ring Buffer):** Keep the L2 `SharedMemory` ring buffer **compact and slot-reused** (`K` slots $\times$ `B` batch $\times$ `3x224x224` `float32`/`float16`, e.g., `K=8, B=32 -> 154 MB` pre-faulted during warmup before steady-state timing begins!).
5. **Telemetry Note (`psutil.cpu_freq()` on Windows):**
   - `psutil.cpu_freq().current` reported constant `2400.0 MHz` (the i7-13700H nominal base clock) across all 300 runs — a known Windows Win32 `CallNtPowerInformation` quirk where dynamic Turbo Boost frequencies (`4.1–5.0 GHz`) are not exposed via `cpu_freq().current`. Tight IQRs (`< 1–3%` across randomized repeats) confirm absence of thermal drift across the 48-minute shuffled run.
6. **Quantitative Prediction for Stage 2 (L2 Pipeline Crossover):**
   - Comparing real Stage 1 CPU rates (`os_page_cache`: `N=1 -> 1,405 img/s`, `N=2 -> ~2,500 img/s`, `N=6 -> 3,963–4,470 img/s`; `cold_disk`: `N=1 -> 1,158 img/s`, `N=6 -> 2,966–3,834 img/s`) against RTX 4060 FP16 inference (`ViT-B/16 ~ 382 img/s`, `ResNet-50 ~ 1,126–1,334 img/s`):
     - **`ViT-B/16`** will transition from `~300 img/s` (`N=0` sequential) to **100% GPU-bound (`~382 img/s`, `<5%` GPU idle)** at **`N = 1` worker**!
     - **`ResNet-50`** will be CPU/I/O-starved at `N=0` (`~580–640 img/s`) and `N=1` (`~1,126` ceiling barely met on `cold_disk`), crossing over to **GPU-bound saturation at `N = 2` workers**!

---

## Section 5: Proposed Gate for Session 3 (Stage 2: L2 Pipeline Parallelism + `nvidia-ml-py` Install)

Before Session 3 executes Stage 2, please review and approve:
1. **Install `nvidia-ml-py`:** Approve running `pip install nvidia-ml-py` so `bench/harness.py` can enable hardware GPU telemetry (`gpu_temp_start_c`, `gpu_temp_peak_c`, `gpu_clock_mhz`, driver VRAM, and the mandatory `> 80°C` cooldown guard per `hpc-benchmark-standards`).
2. **Stage 2 Scope Lock (L2 Producer–Consumer Pipeline Parallelism):**
   - Implement `src/pipeline.py` containing the three L2 architectures required by Plan Audit §5 & §7:
     1. **`sequential` (`N=0`):** Main thread decodes/crops/normalizes batch `B` $\rightarrow$ H2D copy $\rightarrow$ GPU forward pass (`ResNet-50` & `ViT-B/16`, FP16 inference).
     2. **`pytorch_dataloader`:** Standard `torch.utils.data.DataLoader` (`num_workers=N`, `pin_memory=True/False`, `persistent_workers=True` after `startup_s` logged separately, `cv2.setNumThreads(1)` in `worker_init_fn`).
     3. **`custom_shm_ring`:** Custom bounded `multiprocessing.shared_memory` ring-buffer pipeline (`K` pre-allocated batch slots, bounded `free_q` & `ready_q` with `10s` deadlock timeouts, string `shm.name` attachment on Windows `spawn`, `None` sentinel shutdown, zero leaked `SharedMemory` blocks verified by automated check).
   - Measure per-stage & end-to-end metrics (`steady_state_ips`, `startup_s`, batch latency `p50/p95/p99`, `gpu_idle_pct` = GPU data-stall wait time / total step time, IPC/queue wait time, GPU temp/clock/peak VRAM) across:
     - Models: `ResNet-50` (fast GPU consumer) and `ViT-B/16` (heavy GPU consumer) at `B = 32, FP16`
     - Workers `N in {0, 1, 2, 4, 6, 8}` (`P-core` pinned vs. `unpinned` spot-check)
     - Ring-buffer / prefetch queue depth `K in {2, 4, 8, 16}` (back-pressure & tail-latency sweep)
     - Storage mode: `os_page_cache` + `cold_disk` spot-check
   - Write automated `pytest` (`bench/test_stage2.py`) verifying every unique image in the test pass is processed **exactly once** (zero dropped/duplicated IDs), clean sentinel shutdown without deadlock, and **zero leaked `SharedMemory` blocks**, followed by vector SVG plots (`figures/stage2_*.svg`), `SESSION_STATE.md`, and `audits/SESSION_03_AUDIT.md`.

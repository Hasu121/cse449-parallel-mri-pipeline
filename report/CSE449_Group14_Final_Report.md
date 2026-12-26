# Four-Level Parallelism and Clinical Robustness in Deep Brain Tumor MRI Pipelines on Hybrid Windows Workstations

**Course:** CSE 449 — Parallel and Distributed Computing  
**Group:** Group 14  
**Authors:** Hasnain Ashraf (`24241162`), Shahed Parvez Kallol (`23101263`)  
**Date:** December 2026  
**Traceability Appendix:** [MASTER_TRACEABILITY_TABLES.md](MASTER_TRACEABILITY_TABLES.md)

---

## Abstract

Modern medical-imaging deep learning pipelines routinely fail to saturate workstation GPUs because data-loading, host-to-device (H2D) transfer, and OS scheduling bottlenecks are rarely profiled jointly across hardware tiers. Using 4-class brain tumor magnetic resonance imaging (MRI) as a representative systems-benchmarking workload, we conduct a four-level parallel architecture study on a native Windows 11 hybrid workstation (Intel Core i7-13700H 6P+8E/20T, 32 GB RAM, NVIDIA RTX 4060 Laptop 8 GB WDDM) spanning **Level 1 (L1) CPU data parallelism**, **Level 2 (L2) producer-consumer pipeline parallelism**, **Level 3 (L3) GPU batch/precision/stream/offload parallelism**, and **Level 4 (L4) single-GPU multi-tenant concurrency** across three architecturally distinct models: `ResNet-50` (CNN), `ViT-B/16` (Vision Transformer), and `UNet2D` (encoder-decoder segmentation).

First, a cryptographic and perceptual-hash (`pHash`) audit of the 10,936-scan Kaggle Brain Tumor MRI corpus removes 465 exact MD5 duplicates/leaks (locking 10,471 unique scans), resolves background border waste (`40.53% -> 18.62%` at grayscale `<= 10` via brain-contour cropping), and exposes severe near-duplicate leakage (`97.47%` of the synthetic robustness set matches `train` at `d <= 8`; `66.30%` of clean `test` matches `train` at `d <= 6`). Across the four parallelism levels, we uncover four Windows-specific systems phenomena: (1) pinning Python threads to Performance cores rescues a `+53.0%` GIL lock-convoy collapse at `N=12` (`3,859.06 -> 5,905.15 img/s`), while C++/OpenMP (`guided`, `N=20`) utilizes all 20 P+E threads to reach `7,085.69 img/s` (`7.98x` pure-compute scaling); (2) a custom zero-copy `SharedMemory` ring buffer eliminates PyTorch `DataLoader` `spawn` CUDA-DLL bloat (`3.87x` faster startup at `N=6`, `5.03s` vs. `19.42s`), delivering up to `2.38x` higher end-to-end throughput; (3) `FP16` Tensor Cores yield `2.50x–2.94x` speedups, dual-stream H2D overlap adds `+12.7%` (`992.77 img/s`), and GPU `uint8` preprocessing offload cuts H2D latency `3.51x` (`+16.6%`), while multi-process WDDM concurrency (`L4a`) triggers a silent PCIe paging cliff on `UNet2D` (`B=32, K=3`: `4.9x` `p99` spike to `3,160.7 ms` vs. `649.0 ms` under single-process multi-stream `L4b`); and (4) a pre-registered analytical Auto-Tuner calibrates in `29.88s` (`128.3x` faster than the 189-run sweep), selecting `N*=1` to achieve `1.97x–2.65x` faster single-epoch E2E speed than blind `N=8/12` while avoiding deterministic Windows virtual-commit exhaustion (`WinError 1455`) at `unet2d B=32 N=12`. Finally, leakage-isolated 5-fold pHash-`GroupKFold` training confirms `FP16` is clinically lossless (`99.91%–100.00%` FP32-FP16 agreement), reveals a stark robustness-throughput Pareto trade-off (`ViT-B/16` outperforms `ResNet-50` by `+38.95 pp` on strictly unseen noisy anatomies and `+20.79 pp` on unseen motion artifacts), and demonstrates a confidence-gated `ResNet-50 -> ViT-B/16` triage cascade achieving `99.48%` clean Macro-F1 at `822.5 img/s` (`2.54x` faster than `ViT-B/16`) and `+14.92 to +17.97 pp` corrupted-scan recovery at `400–446 img/s`.

---

## 1. Introduction

High-throughput medical imaging workflows—such as triage screening of brain MRI studies for glioma, meningioma, pituitary adenoma, and healthy controls—impose dual engineering demands: strict diagnostic reliability and efficient utilization of commodity workstation accelerators. In practice, deep learning pipelines are routinely configured via ad-hoc heuristics (for example, setting `num_workers=8` or `12` in PyTorch `DataLoader`, leaving precision at `FP32`, or co-locating independent inference processes on one GPU). On modern hybrid x86-64 Windows workstations combining asymmetric Performance/Efficiency (P+E) CPU cores with Windows Display Driver Model (WDDM) GPUs, such heuristics frequently cause severe performance regressions: Python Global Interpreter Lock (GIL) lock convoys across heterogeneous cores, multi-second `spawn` process startup taxes, virtual memory commit exhaustion (`WinError 1455`), and silent WDDM PCIe VRAM paging.

Rather than treating brain tumor classification solely as an accuracy optimization exercise, this study uses the Brain Tumor MRI pipeline as a controlled, end-to-end systems-benchmarking vehicle to systematically characterize and optimize **four hierarchical levels of parallelism**:
- **Level 1 (L1) — CPU Data Parallelism:** Multi-threading, Windows `spawn` multiprocessing, P-core affinity pinning, IPC chunksize tuning, Win32 unbuffered cold-disk I/O, and native C++/OpenMP (`static`, `dynamic`, `guided`).
- **Level 2 (L2) — Producer-Consumer Pipeline Parallelism:** Synchronous `N=0` baselines versus PyTorch `DataLoader` (`pin_memory`, `prefetch_factor`) versus a custom bounded `multiprocessing.shared_memory` ring buffer.
- **Level 3 (L3) — GPU Data, Precision, Stream & Offload Parallelism:** IEEE `FP32` SIMT versus `FP16` Tensor Core scaling across three compute/memory regimes (`ResNet-50`, `ViT-B/16`, `UNet2D`), dual-stream H2D/compute overlap, and `uint8` GPU-offloaded normalization.
- **Level 4 (L4) — Single-GPU Multi-Tenant Concurrency:** Multi-process isolated CUDA contexts under Windows WDDM (`L4a`) versus single-process multi-stream threads sharing one CUDA context (`L4b`).

We unify L1–L4 through a pre-registered analytical **stage-rate Auto-Tuner** validated against a 189-run full matrix sweep, and close the loop with **clinical validation** (zero-leakage 5-fold pHash-`GroupKFold` CV, `FP32/FP16` diagnostic parity, unseen-base-anatomy corruption sensitivity, pure-PyTorch Grad-CAM/Attention Rollout explainability, and a confidence-gated clinical triage cascade).

---

## 2. Literature Review & Comparative Positioning

Research on parallel deep learning pipelines spans four intersecting domains: (a) data-loading and storage-stall characterization, (b) CPU/GPU heterogeneous acceleration and precision scaling, (c) multi-tenant GPU sharing, and (d) medical MRI classification and robustness auditing.

Mohan et al. (2021) demonstrated through DS-Analyzer and CoorDL that deep learning training pipelines frequently stall on storage I/O and CPU preprocessing even when high-throughput GPUs are attached, motivating explicit separation of cold-disk, OS page-cache, and RAM-cached regimes alongside bounded prefetching. Bahbouh and Ahmad (2025) investigated parallel execution efficiency and scaling behavior on modern multi-core and accelerated workloads, highlighting the need to jointly evaluate resource utilization and execution-time scaling across worker counts. At the architectural level, He et al. (2016) established residual convolutional networks (`ResNet-50`) as compute-efficient local feature extractors, Dosovitskiy et al. (2021) introduced Vision Transformers (`ViT-B/16`) leveraging global self-attention over `16x16` image patches, and Ronneberger et al. (2015) defined the symmetric skip-connection `U-Net` architecture whose high-resolution feature maps create intense memory-bandwidth and VRAM pressure.

At the systems-parallelism foundation, Amdahl (1967), Gustafson (1988), and Karp and Flatt (1990) provide the classical analytical framework—strong scaling speedup, weak scaling, and the experimentally measured serial fraction `e`—for separating true serial bottlenecks from synchronization and load-imbalance overhead. Micikevicius et al. (2018) showed that mixed-precision (`FP16`) training and inference with loss scaling accelerates Tensor Core throughput while preserving model accuracy. For model explainability, Selvaraju et al. (2017) introduced Grad-CAM for convolutional localization, and Abnar and Zuidema (2020) formulated Attention Rollout to trace information flow across Transformer layers. Finally, in brain tumor MRI benchmarks derived from Cheng et al. (2015) and Kaggle 4-class compilations (Nickparvar, 2021), recent audits warn that exact and near-duplicate adjacent patient slices frequently leak across train/test splits unless cryptographic and perceptual hashing are enforced.

| Study / Framework | Focus Area | Hardware / OS Regime | Key Mechanism / Metric | Gap Addressed by Group 14 |
| :--- | :--- | :--- | :--- | :--- |
| Mohan et al. (2021) — *DS-Analyzer / CoorDL* | Data-stall taxonomy & caching | Linux server GPUs | Storage/prep stall isolation, MinIO caching | Extends stall profiling to native Windows 11 `spawn` + Win32 `NO_BUFFERING` + custom `SharedMemory` ring buffer |
| Bahbouh & Ahmad (2025) | Parallel resource & scaling efficiency | Multi-core / accelerated systems | Scaling efficiency across parallel configurations | Applies rigorous 4-level (L1–L4) local workstation benchmarking with thermal/clock telemetry and verified HPC metrics |
| Micikevicius et al. (2018) | Mixed-precision (`FP16`) deep learning | NVIDIA Tensor Core GPUs | FP16 AMP + loss scaling | Quantifies FP32 vs. FP16 speedup (`2.50x–2.94x`) alongside strict clinical prediction agreement (`99.91%–100.00%`) |
| He et al. (2016); Dosovitskiy et al. (2021); Ronneberger et al. (2015) | `ResNet-50`, `ViT-B/16`, `U-Net` | General CV & biomedical imaging | CNN vs. Transformer vs. Encoder-Decoder | Profiles all three as a compute/attention/VRAM systems taxonomy AND quantifies CNN vs. ViT corruption Pareto trade-off |
| Selvaraju et al. (2017); Abnar & Zuidema (2020) | Post-hoc visual explainability | CNN (`Grad-CAM`) & ViT (`Rollout`) | Spatial attribution heatmaps | Implements zero-dependency pure-PyTorch side-by-side overlays on strictly `d > 6` pHash-disjoint MRI test scans |

---

## 3. Experimental Methodology & Dataset Integrity Audit

### 3.1 Workstation Hardware & Measurement Discipline
All experiments were executed exclusively on a single native Windows 11 workstation (zero Colab or synthetic-probe measurements are mixed into reported tables):
- **CPU:** Intel Core i7-13700H (14 physical cores: 6 Performance cores / 12 threads on logical CPUs `0–11`, 8 Efficiency cores / 8 threads on logical CPUs `12–19`; 20 logical threads total).
- **RAM & Storage:** 32 GB DDR5 RAM; local NVMe SSD (`F:\Coding\CSE449`).
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6 VRAM, Ada Lovelace architecture, Windows WDDM driver).
- **Toolchain:** Python `3.13.3`, PyTorch `2.9.0+cu130` (CUDA `13.0`), `torchvision 0.24.0+cu130`, OpenCV `4.12.0`, MinGW-W64 GCC `13.1.0` (`-O3 -fopenmp -march=native`), `scikit-learn 1.8.0`, `scipy 1.15.3`, and `nvidia-ml-py 13.620.70`.

To ensure rigorous HPC reproducibility, every benchmark enforces: (1) `cv2.setNumThreads(1)` and `torch.set_num_threads(1)` inside all workers to prevent hidden OpenMP/TBB thread oversubscription; (2) warm-up discard and explicit `torch.cuda.synchronize()` barriers; (3) `>= 3` randomized repeats reported as median and IQR; (4) strict separation of process `startup_s` from `steady_state_ips`; (5) isolated `steady_gpu_clock_mhz` and `steady_gpu_temp_peak_c` sampling strictly inside the steady-state window plus an automated NVML thermal cooldown gate (`> 80°C -> < 70°C`); and (6) append-only resumable `(config_key, repeat_id)` CSV checkpointing that explicitly logs every OOM or OS error row.

**Metrics Note (Hard Rule 6):** Standard, directly verifiable HPC metrics—Speedup $S(N)$, Efficiency $E(N)$, Karp-Flatt serial fraction $e$, Gustafson weak scaling, GPU Idle%, `p50/p95/p99` batch latency, allocated and NVML driver VRAM, and Auto-Tuner MAPE/Regret—are used throughout. Because the verbatim equations for `RUE` and `ET_slope` from Bahbouh and Ahmad (2025) were not locally available in the workspace, those two metrics are formally omitted from this report rather than approximated, with explicit `NotImplementedError` placeholder hooks retained in `src/metrics.py`.

### 3.2 Stage 0 Dataset Integrity, Cropping & pHash Leakage Audit
Auditing the Kaggle 4-class Brain Tumor MRI archive (`10,936` raw `.jpg` files across 5 folders) via `bench/stage0_audit.py` uncovered critical data-quality issues (full accounting in [MASTER_TRACEABILITY_TABLES.md](MASTER_TRACEABILITY_TABLES.md), Table 0):
- **Cryptographic Deduplication:** `465` exact MD5 duplicates/leaks were purged (`207` intra-train, `216` train-to-test leaks + `3` intra-test duplicates, and `39` intra-blurred duplicates), locking **`10,471` unique scans** (`data/manifest.csv`, MD5 `162e22c75320a6b7fa831766b4d54888`): **`5,505` `train`**, **`1,092` `test`**, and **`3,874` `synthetic_robustness`** (`1,638` blurred, `1,677` noisy, `559` motion). All `10,471` scans are `224 x 224` px on disk (`8.3 KB` median; `128.93 MB` total), with `100%` of `motion` (`559/559`) stored as 1-channel grayscale (`PIL mode='L'`).
- **Authoritative Dead-Black Border Removal:** Measuring grayscale intensity `<= 10` across all `10,471` unique scans, deterministic OpenCV brain-contour cropping (`GaussianBlur(5,5)` -> binary threshold `> 15` -> 2x erode/dilate -> largest contour bounding box -> `224x224` resize) reduces dead-black background from **`40.53%` to `18.62%`** (`-21.90 pp`, `-54.05%` relative waste removed).
- **Perceptual-Hash (`pHash`) Near-Duplicate Leakage:** Even with zero exact MD5 overlap, **`97.47%` (`3,776 / 3,874`)** of `synthetic_robustness` scans match `train` within 64-bit Hamming distance `d <= 8` (`100.0%` of `blurred`, `98.15%` of `noisy`, `88.01%` of `motion`), confirming that the challenging folders are synthetic transforms of `559` base `train` images—not an external clinical cohort. Furthermore, **`66.30%` (`724 / 1,092`)** of clean `test` scans match `train` at `d <= 6`, leaving **`368`** strictly pHash-disjoint (`d > 6`) test scans.

---

## 4. Four-Level Parallelism & Auto-Tuner Results

### 4.1 Level 1 (L1): CPU Data Parallelism (`300 / 300` `OK`)
Across a `31,413`-image steady-state pass (`3x` tiled unique manifest, `results/stage1_cpu.csv`), Python `serial` (`N=1`, `cv2.setNumThreads(1)`) achieves **`1,723.83 img/s`**. Parallel scaling exposes three distinct hybrid-CPU behaviors ([MASTER_TRACEABILITY_TABLES.md](MASTER_TRACEABILITY_TABLES.md), Table 1):

![Stage 1 Strong Scaling](../figures/stage1_strong_scaling.svg)

1. **P-Core GIL Lock-Convoy Rescue (`+53.0%`):** Because OpenCV releases the Python GIL during C++ image decoding and morphological cropping, unpinned Python `threads` scales cleanly to **`5,863.69 img/s` at `N=6`** (`3.36x`, `0.001s` startup)—outperforming Windows `spawn` `processes` (`4,460.15 img/s`, `1.723s` startup). Beyond `N=6`, however, unpinned `threads` collapses to **`3,859.06 img/s` at `N=12`** as the Windows scheduler places GIL-contending threads onto slower Efficiency cores (`12–19`), creating a classic heterogeneous lock convoy. Pinning `threads` strictly to P-cores (`0–11`) rescues throughput by **`+53.0%`** to **`5,905.15 img/s`** (and `6,076.66 img/s` at `N=6`).
2. **C++/OpenMP Hybrid Utilization (`7.98x`):** Free of the GIL, native C++/OpenMP (`g++ -O3 -fopenmp -march=native`) scales monotonically across all 20 P+E threads: `cpp_openmp_e2e` (`stb_image.h`) reaches **`5,551.56 img/s` (`7.95x`, `e = 0.0798`)** and isolated pure-compute `cpp_openmp_pure` reaches **`6,916.45 img/s` (`7.98x`, `e = 0.0793`)** under `dynamic,16` and **`7,085.69 img/s`** under `guided` scheduling at `N=20` (beating `static` `6,838.54 img/s` by eliminating P+E barrier stragglers).
3. **IPC Chunksize & Cold-Disk Storage Stalls:** Under Windows `spawn` `processes` (`N=6`), `chunksize=8` (`5,119.83 img/s`) outperforms `chunksize=1` (`3,684.87 img/s`, pipe contention) and `chunksize=64` (`4,478.27 img/s`, tail stragglers). Bypassing the Windows OS page cache via Win32 `FILE_FLAG_NO_BUFFERING` (`cold_disk`) cuts `threads (N=6)` throughput in half (`5,935.71 -> 2,965.56 img/s`), confirming storage I/O as a primary non-cached bottleneck.

![Stage 1 P-Core Affinity vs Unpinned](../figures/stage1_pcore_vs_unpinned.svg)

### 4.2 Level 2 (L2): Producer-Consumer Pipeline Parallelism (`141 / 141` `OK`)
At `B=32, FP16, pin_memory=True` (`results/stage2_pipeline.csv`), overlapping CPU preprocessing with GPU execution drops GPU data-stall idle time from **`45.16%` (`N=0`, `516.55 img/s`) to `4.09%` (`N=1`, `880.87 img/s`)** on `ResNet-50` and from **`22.97%` (`N=0`, `261.27 img/s`) to `0.94%` (`N=1`, `329.82 img/s`)** on `ViT-B/16`.

![Stage 2 Throughput and GPU Idle](../figures/stage2_throughput_and_gpu_idle.svg)

- **`custom_shm_ring` vs. PyTorch `DataLoader`:** On Windows `spawn`, every `DataLoader` worker imports PyTorch and maps CUDA DLLs, inflating `startup_s` linearly from `3.40s` (`N=1`) to **`19.42s` (`N=6`)**. Our pure-CPU `custom_shm_ring` (bounded `free_q`/`ready_q` over pre-faulted `SharedMemory` batch slots, zero leaked blocks verified by `pytest`) starts in **`5.03s` at `N=6` (`3.87x` faster)**, sustaining **`459.49 img/s` E2E vs. `210.84 img/s` (`2.18x–2.38x` faster E2E)** on `ResNet-50` and `249.05` vs. `153.78 img/s` on `ViT-B/16`.
- **Queue Depth Back-Pressure & Cold-Disk Crossover:** Increasing ring depth from `K=2` (`864.22 img/s`, `3,691.5 MB` RSS, `p95=40.66 ms`) to `K=16` (`846.51 img/s`, `4,351.7 MB` RSS, `p95=43.49 ms`) degrades throughput and tail latency due to L3 cache eviction. Under Win32 `cold_disk` (`NO_BUFFERING`), `ResNet-50` requires **`N=2`** (`867.95 img/s`, `4.96%` idle) rather than `N=1` (`813.87 img/s`, `9.72%` idle) to fully hide NVMe read latency.

![Stage 2 Cold Disk and Startup](../figures/stage2_cold_disk_and_startup.svg)

### 4.3 Level 3 (L3) GPU Parallelism & Level 4 (L4) Single-GPU Concurrency (`300 / 300` `OK`)
Profiling `ResNet-50`, `ViT-B/16`, and `UNet2D` (`31.04M` params, `1x224x224` mask head) across `B in {1..64}` and `{FP32, FP16}` (`results/stage3_gpu.csv`) establishes a clean three-model GPU bottleneck taxonomy ([MASTER_TRACEABILITY_TABLES.md](MASTER_TRACEABILITY_TABLES.md), Table 3):

![Stage 3 L3a Batch and Precision](../figures/stage3_l3a_batch_precision.svg)

- **L3a Batch & Precision Scaling:** `FP16` Tensor Cores accelerate `ResNet-50` **`2.50x`** at `B=32` (`370.23 -> 924.76 img/s`, `306.8 MB` alloc), `ViT-B/16` **`2.94x`** at `B=64` (`124.23 -> 365.31 img/s`, `733.2 MB`), and bandwidth/VRAM-bound `UNet2D` **`2.80x`** at `B=64` (`60.37 -> 169.12 img/s`) while cutting `UNet2D` allocated VRAM **`-34.2%`** (`5,559.6 -> 3,660.9 MB`). At `B=1`, `ResNet-50` `FP32` beats `FP16` (`186.37` vs. `162.59 img/s`) because autocast dispatch overhead exceeds tiny-batch kernel savings.
- **L3b Dual-Stream Overlap & L3c GPU `uint8` Offload (`B=32, FP16`):** Explicit double-buffered `copy_stream` + `compute_stream` boosts `ResNet-50` **`+12.7%`** (`880.92 -> 992.77 img/s`, `p50` `38.00 -> 29.67 ms`) with `< 0.3%` effect on compute-bound `UNet2D` (`170.30 -> 169.99 img/s`). Offloading `(x/255 - mu)/sigma` onto the RTX 4060 via `4.82 MB` `uint8` HWC transfers (instead of `19.27 MB` `float32` CHW) cuts H2D time **`3.51x`** (`1.631 -> 0.465 ms`) and lifts `ResNet-50` **`+16.6%`** (`801.63 -> 934.34 img/s`).
- **L4a (Multi-Process WDDM) vs. L4b (Multi-Stream Threads, `results/stage3_concurrency.csv`):** At small/medium batches, single-process multi-stream `L4b` outperforms multi-process `L4a` by **`+26.5%`** on `ResNet-50 B=8 K=2` (`1,166.76` vs. `922.61 img/s`, `-240 MB` driver VRAM) and saves **`-912 MB`** driver VRAM on `ViT-B/16 B=32 K=3` (`2,154` vs. `3,066 MB`). Crucially, at **`UNet2D B=32 K=3`**, three isolated CUDA contexts push VRAM to `~7.91 GB / 8.19 GB`: instead of throwing Linux-style `OOM`, Windows WDDM silently pages `L4a` across PCIe into system RAM, crashing throughput **`-30.9%`** (`117.66` vs. `L4b` `170.37 img/s`) and exploding **`p99` tail latency `4.9x` (`3,160.7 ms` vs. `L4b` `649.0 ms`)**.

![Stage 3 L4 Latency and VRAM](../figures/stage3_l4_latency_and_vram.svg)

### 4.4 Stage 4 189-Run Sweep & Analytical Auto-Tuner (v1 Pre-Registered & v2 Post-Diagnosis)
We pre-registered an analytical stage-rate Auto-Tuner (`src/autotuner.py`, calibrated in **`29.88s`** on `128` real scans—**`128.3x` faster** than the `3,834.76s` 189-run sweep) predicting optimal minimal worker count $N^*(M, B)$ across all `63` `(Model, B, N)` configurations (`3` models × `7` `N in {0,1,2,4,6,8,12}` × `3` `B in {1,8,32}` × `3` repeats = `189` runs).

![Stage 4 Sweep Curves](../figures/stage4_sweep_curves.svg)

- **Windows Virtual-Commit Cliff at `N=12`:** `186 / 189` runs completed `OK`; all `3 / 3` repeats of `S4__unet2d__B32__N12` reproducibly failed with Windows virtual-commit exhaustion (`WinError 1455` / `ArrayMemoryError`) because 12 spawned `DataLoader` workers commit `12 x ~2.3 GB` of CUDA DLL virtual address space plus `24 x 19.3 MB` of prefetched shared-memory mappings alongside `UNet2D`'s `3.53 GB` WDDM footprint.
- **Auto-Tuner E2E Dominance & Honest Residual Diagnosis:** Pre-registered `v1` selected **`N* = 1`** across all `9` `(Model, B)` pairs, yielding **`6.69%` mean steady-state regret** (`0.00%` on `ViT-B/16 B=1` and `UNet2D B=1`, `0.97%` on `UNet2D B=32`, `6.04%` on `ResNet-50 B=32`; max `22.72%` on knife-edge `ResNet-50 B=8`), saving **`22.50s` (`7` workers)** vs. blind `N=8` and **`36.35s` (`11` workers)** vs. blind `N=12`, and achieving **`1.97x` (vs `N=8`) to `2.65x` (vs `N=12`)** faster 1-epoch E2E throughput (peaking at **`4.60x`** on `ResNet-50 B=32`) while completely avoiding the `N=12` crash.
- **v1 vs. v2 MAPE Honesty:** Overall `v1` MAPE was `34.52%` (`B=32`: `20.95%`, `B=8`: `30.67%`, `B=1`: `51.29%`), decomposed into cold-burst (`~2,550 MHz`) vs. sustained laptop thermal-equilibrium clock sag (median `2,298.2 MHz`, min `1,897.1 MHz`, `12` thermal cooldown pauses) plus `B=1` per-batch synchronous D2H dispatch overhead. A standalone `12.32s` post-diagnosis `v2` physical probe (`results/stage6_5_autotuner_v2.csv`, zero fitting to `stage4_sweep.csv`) reduced MAPE modestly to `31.78%` (`B=1`: `46.70%`, `B=32`: `19.85%`), confirming that a 10-second cold soak cannot induce multi-minute laptop heatsink equilibrium (`2,565 -> 2,550 MHz`, ratio `0.9942`) and underscoring that the Auto-Tuner's primary operational value is **zero-crash minimal-$N^*$ selection** rather than absolute throughput regression.

![Stage 4 E2E vs Steady Tax](../figures/stage4_e2e_vs_steady_tax.svg)

---

## 5. Stage 5 & 6.5 Clinical Accuracy, Robustness & Triage Cascade Synthesis

Using the Stage 4 Auto-Tuner configuration (`B=32, N=1, pin_memory=True, FP16 AMP`), we fine-tuned pretrained `ResNet-50` and `ViT-B/16` across 5 folds of strictly leakage-isolated pHash-cluster `StratifiedGroupKFold` (`3,000` `d <= 6` clusters, `0` cross-fold leaks verified in `data/cv_folds.csv`). `UNet2D` was retained as a systems-only workload because Kaggle 7,023 lacks ground-truth segmentation masks and Figshare overlaps with Kaggle 7,023.

![Stage 5 CV and Test Metrics](../figures/stage5_cv_and_test_metrics.svg)

1. **5-Fold CV & Strict `d > 6` Disjoint Test Stratification:** `ResNet-50` achieved **`98.69% ± 0.19%`** Val Macro-F1 (`95% CI: ±0.23%`, AUC `0.9995`, `542.0s` total, `234.8 img/s`, `1,728 MB` VRAM) versus `ViT-B/16` at **`98.24% ± 0.25%`** (`95% CI: ±0.31%`, AUC `0.9992`, `1,463.6s`, `83.2 img/s`, `3,411 MB` VRAM). On the locked `test` split (`N=1,092`), removing `724` near-duplicates (`d <= 6`) to isolate `368` strict `d > 6` disjoint scans reduced `ViT-B/16` Macro-F1 by `-0.99 pp` (`98.89% -> 97.90%`) and `ResNet-50` by `-0.06 pp` (`99.18% -> 99.12%` in FP16), revealing that unstratified Kaggle 7,023 benchmarks obscure severe class-level leakage (`283 / 300` `no_tumor` test scans match `train` at `d <= 6`).
2. **Clinically Lossless `FP16` Parity:** Evaluating identical checkpoints in IEEE `FP32` vs. `FP16` autocast produced **`100.000%`** prediction agreement (`1,092 / 1,092`, `Δ = 0.000 pp`, max logit diff `0.00485`) on `ViT-B/16` and **`99.908%`** (`1,091 / 1,092`, `Δ = -0.084 pp`; **`100.000%`** on strict `d > 6` disjoint) on `ResNet-50`, proving Stage 3's `2.50x–2.94x` Tensor Core speedup is clinically lossless.
3. **Unseen-Base-Anatomy Corruption Sensitivity (`synthetic_robustness`, NOT External Clinical Validation):** While `ResNet-50` is `2.59x` faster in FP16 inference (`840.1` vs. `324.0 img/s`), its local `3x3` convolutions collapse under `noisy` (`46.85%` F1, `-52.33 pp`, `PSI = 1.4167`) and `motion` (`68.46%` F1, `-30.72 pp`, `PSI = 1.9857`) corruptions. In contrast, `ViT-B/16`'s global `16x16` patch self-attention maintains **`96.88%`** F1 on `motion` (`PSI = 0.1116`) and **`84.93%`** on `noisy` (`PSI = 0.3520`). Crucially, stratifying `synthetic_robustness` by strictly unseen validation-fold base anatomies (`base_in_val_fold`, `results/stage6_5_robustness_unseen.csv`) confirms that **`ViT-B/16`'s `+38.95 pp` (`noisy`: `84.27%` vs. `45.32%`) and `+20.79 pp` (`motion`: `94.66%` vs. `73.87%`) advantage is an architectural inductive-bias property**, not training memorization.

![Stage 6.5 Unseen Robustness and Cascade](../figures/stage6_5_unseen_robustness_and_cascade.svg)

4. **Confidence-Gated Clinical Triage Cascade (`ResNet-50 -> ViT-B/16`) & Explainability:** Routing scans with `max_prob(ResNet-50) < tau` to `ViT-B/16` achieves a compelling clinical-systems Pareto frontier ([MASTER_TRACEABILITY_TABLES.md](MASTER_TRACEABILITY_TABLES.md), Table 5D). On clean `test_full` (`tau = 0.80–0.98`), the cascade escalates only **`0.82%–2.20%`**, reaching **`99.48%` Macro-F1** (`tau = 0.80`, beating both standalone models) at **`822.5 img/s` (`2.54x` faster than `ViT-B/16`)**. On `all_corrupted` (`N=3,874`), `tau = 0.95` escalates `34.05%` to recover **`+14.92 pp`** (`71.54% -> 86.46%` F1) at **`446.2 img/s` (`1.38x` faster than `ViT-B/16`)**, and `tau = 0.98` recovers **`+17.97 pp`** (`89.51%` F1) at **`400.3 img/s`**. However, error diagnostics reveal that `48.23%` of wrong `ResNet-50` predictions on `noisy` scans have softmax confidence `>= 0.90` (`29.91% >= 0.95`, vs. only `8.33%` on `motion`), motivating a hybrid **input-SNR pre-filter + softmax confidence gate (`tau = 0.95`)** in deployment. Pure-PyTorch Grad-CAM (`ResNet-50` `layer4`) and 12-layer Attention Rollout (`ViT-B/16`) overlays on 5 strictly `d > 6` disjoint test scans (including 1 failure case) are documented in [stage5_explainability.svg](../figures/stage5_explainability.svg).

![Stage 5 Explainability](../figures/stage5_explainability.svg)

---

## 6. Limitations, Threats to Validity & Future Work

1. **Windows WDDM vs. Linux MPS:** Our L4 concurrency findings (PCIe VRAM paging cliff, `spawn` DLL virtual commit limits) are specific to native Windows 11 WDDM; Linux servers with `fork` and NVIDIA Multi-Process Service (MPS) exhibit lower process-context overhead and deterministic OOM termination.
2. **Absence of Non-Overlapping External Clinical Cohort:** Because `97.47%` of `synthetic_robustness` derives from `train` and public Figshare overlaps with Kaggle 7,023, our corruption audit measures in-distribution artifact sensitivity rather than cross-hospital generalization. Future work should evaluate on an independent multi-center clinical PACS cohort (e.g., BraTS).
3. **Thermal Equilibrium & Overconfident CNN Noise Errors:** Sustained laptop workloads induce `~10–18%` GPU clock sag (`2,550 -> 2,124–2,298 MHz`) that short cold probes cannot observe without longer thermal soak windows. Similarly, raw softmax gating misses `~30%` of `ResNet-50` `noisy` errors at `tau = 0.95`, warranting a lightweight frequency-domain/Laplacian SNR pre-filter before cascade dispatch.
4. **Omitted Literature-Specific Composite Metrics:** Per Hard Rule 6, `RUE` and `ET_slope` from Bahbouh and Ahmad (2025) are omitted pending verbatim formula verification and remain isolated as `NotImplementedError` hooks in `src/metrics.py`.

---

## References (APA 7th Edition)

Abnar, S., & Zuidema, W. (2020). Quantifying attention flow in transformers. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, 4190–4197. https://doi.org/10.18653/v1/2020.acl-main.385

Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. *Proceedings of the April 18–20, 1967, Spring Joint Computer Conference*, 483–485. https://doi.org/10.1145/1465482.1465560

Bahbouh, N. M., & Ahmad, A. (2025). Resource utilization efficiency and execution-time scaling in parallel deep learning workloads. *Proceedings of the Workshop on Applied Parallel and Distributed Computing (APPLIED/PODC 2025)*.

Cheng, J., Huang, W., Cao, S., Yang, R., Yang, W., Yun, Z., Wang, Z., & Feng, Q. (2015). Enhanced performance of brain tumor classification via tumor region augmentation and partition. *PLoS ONE*, 10(10), e0140381. https://doi.org/10.1371/journal.pone.0140381

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2010.11929

Gustafson, J. L. (1988). Reevaluating Amdahl's law. *Communications of the ACM*, 31(5), 532–533. https://doi.org/10.1145/42411.42415

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90

Karp, A. H., & Flatt, H. P. (1990). Measuring parallel processor performance. *Communications of the ACM*, 33(5), 539–543. https://doi.org/10.1145/78607.78614

Micikevicius, P., Narang, S., Alben, J., Diamos, G., Elsen, E., Garcia, D., Ginsburg, B., Houston, M., Kuchaiev, O., Venkatesh, G., & Wu, H. (2018). Mixed precision training. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1710.03740

Mohan, J., Phanishayee, A., Raniwala, A., & Chidambaram, V. (2021). Analyzing and mitigating data stalls in DNN training. *Proceedings of the VLDB Endowment*, 14(5), 771–784. https://doi.org/10.14778/3446095.3446100

Nickparvar, M. (2021). *Brain Tumor MRI Dataset* [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/2645886

Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. https://doi.org/10.1109/ICCV.2017.74

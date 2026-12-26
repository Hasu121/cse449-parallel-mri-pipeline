# Four-Level Parallelism in a Brain Tumor MRI Pipeline

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9%20%2B%20CUDA%2013.0-ee4c2c?logo=pytorch&logoColor=white)
![OpenMP](https://img.shields.io/badge/C%2B%2B-GCC%2013.1%20OpenMP-00599C?logo=cplusplus&logoColor=white)
![Platform](https://img.shields.io/badge/OS-Native%20Windows%2011%20(WDDM)-0078D6?logo=windows&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-42%2F42%20Passing-brightgreen)

**CSE 449 — Parallel and Distributed Computing (Group 14)**  
**Authors:** Hasnain Ashraf (`24241162`), Shahed Parvez Kallol (`23101263`)

A systematic four-level parallelism study on a single hybrid Windows 11 workstation (Intel Core i7-13700H 6P+8E/20T, 32 GB RAM, NVIDIA RTX 4060 Laptop 8 GB WDDM), using 4-class brain tumor MRI classification (`ResNet-50`, `ViT-B/16`) and segmentation (`UNet2D`, systems workload) to measure **where parallelism helps, where it stalls, and how to predict the right worker count**.

> **Start here:** Open the pre-executed [Walkthrough Notebook (`CSE449_Group14_Walkthrough.ipynb`)](CSE449_Group14_Walkthrough.ipynb) (renders inline on GitHub with real `src/` code, EDA, MRI crops, plots, and Grad-CAM) or read the [Final Technical Report](report/CSE449_Group14_Final_Report.md). Every reported number is traced programmatically in [Master Traceability Tables](report/MASTER_TRACEABILITY_TABLES.md). New to the codebase? See [PROJECT_GUIDE.md](PROJECT_GUIDE.md) and the re-test audits ([Session 8](audits/SESSION_08_AUDIT.md), [Session 9](audits/SESSION_09_AUDIT.md)).

![CPU scaling and heavy-denoising pipeline throughput](figures/stage8_systems.svg)

---

## Key Findings at a Glance

- **L1 — Hybrid CPU Data Parallelism:** Python threads are fastest up to 6 workers (OpenCV releases the GIL, near-zero startup), then lose **38%** of throughput between 6 and 12 workers; pinning threads to P-cores recovers **+48%** at 12 threads (`5,812 img/s`). Multiprocessing scales to 20 workers (**`7,730 img/s`**), and C++/OpenMP reaches `5,552 img/s` full-pipeline (`7.9x` self-relative speedup).
- **L2 — CUDA-Free `SharedMemory` Ring Buffer:** On Windows `spawn`, every PyTorch `DataLoader` worker imports CUDA (~1 GB reserved memory and ~3.3 s startup per worker), failing with `WinError 1455` at 12 workers (and sometimes 8). Our custom `SharedMemory` ring buffer uses pure-CPU workers, starts **3.9x faster** at 6 workers (`5.0 s` vs. `19.4 s`), scales to **20 workers**, and runs **47% faster** than the best working `DataLoader` configuration on a heavy denoising workload (`459` vs. `313 img/s`).
- **L3 & L4 — GPU Precision, Streams & Multi-Tenancy:** `FP16` delivers **2.5x–2.9x** speedup over `FP32` with matching predictions on at least `1,091 / 1,092` test scans. Dual-stream H2D overlap adds **+4.6%** over pinned transfer, and GPU normalization adds **+16.6%** (about 80% from CPU work avoided). Under L4 concurrency, neither multi-stream nor multi-process always wins, but three `UNet2D` processes at batch 32 collapse near the 8 GB VRAM limit (`170 -> 118 img/s`, `p99` `0.65 -> 3.2 s`).
- **Stage-Rate Auto-Tuner & NNoPP Metrics:** A stage-rate analytical model predicts the best worker count within **1.4%** in 4 of 6 heavy-workload cases where its pick fits in memory; adding a memory-limit and job-size check ensures every pick runs on a new workload (at 0–21% steady-state loss). Includes `ET_slope` and `RUE` from Bahbouh & Ahmad (2025, DOI: `10.1145/3743642.3743649`).
- **Model Robustness & Triage Cascade:** On matched strictly unseen noisy scans, `ViT-B/16` leads `ResNet-50` by **+43.2 Macro-F1 points** (`95% CI: +40.3 to +46.2`) while being `2.6x` slower. A confidence-gated `ResNet-50 -> ViT-B/16` cascade runs at a measured **`874 img/s`** on clean scans (**2.5x** faster than `ViT-B/16`) and **`455 img/s`** on corrupted scans (**1.3x** faster).

---

## Architecture & Results Map

| Level / Component | What Is Compared | Implementation | Primary Results |
| :--- | :--- | :--- | :--- |
| **Stage 0: Data Audit** | MD5 deduplication (`10,936 -> 10,471`), `pHash` leakage (`d <= 6`), border crop | `bench/stage0_audit.py`, `src/splits.py` | `data/manifest.csv`, `results/stage0_summary.json` |
| **L1: CPU Parallelism** | Serial, threads, P-core affinity, processes, C++/OpenMP | `src/preprocess.py`, `cpp/preprocess_omp.cpp` | `results/stage1_cpu.csv`, `results/stage8_affinity.csv` |
| **L2: Pipeline Parallelism** | Sequential, PyTorch `DataLoader`, custom `SharedMemory` ring | `src/pipeline.py`, `src/shm_worker.py` | `results/stage2_pipeline.csv`, `results/stage8_ring.csv` |
| **L3: GPU Parallelism** | Batch size, `FP32`/`FP16`, stream overlap, GPU `uint8` offload | `src/models.py`, `src/gpu_bench.py` | `results/stage3_gpu.csv`, `results/stage8_overlap.csv` |
| **L4: GPU Concurrency** | Multi-process WDDM (`L4a`) vs. multi-stream threads (`L4b`) | `src/gpu_bench.py`, `bench/stage3_concurrency.py` | `results/stage3_concurrency.csv` |
| **Auto-Tuner & Metrics** | Stage-rate prediction, memory-aware tuner, `RUE` & `ET_slope` | `src/autotuner.py`, `src/metrics.py` | `results/stage4_*.csv`, `results/stage8_tuner_*.csv`, `results/stage9_*.csv` |
| **Models & Cascade** | 5-fold pHash-`GroupKFold`, FP32/FP16 parity, cascade, Grad-CAM / Rollout | `bench/stage5_train_eval.py`, `bench/stage8_oof.py`, `src/explain.py` | `results/stage5_*.csv`, `results/stage8_oof_*.csv` |

---

## Repository Structure

```text
CSE449/
├── src/                # Core modules: preprocess, models, pipeline, shm_worker, gpu_bench, autotuner, splits, explain, metrics
├── cpp/                # Native C++/OpenMP kernel (preprocess_omp.cpp, stb_image.h, build.ps1)
├── bench/              # Resumable benchmark drivers, SVG plotters, traceability builder, and 42 pytest checks
├── data/               # Locked manifest.csv, cv_folds.csv, test_stratification.csv (data/raw/ gitignored)
├── results/            # Append-only benchmark CSVs & JSON summaries (checkpoints/*.pt gitignored)
├── figures/            # 23 vector .svg plots generated strictly from results/*.csv
├── report/             # Final Technical Report, Master Traceability Tables, and Presentation Script
├── audits/             # Session-by-session verification audits (SESSION_00 .. SESSION_09)
├── PROJECT_GUIDE.md    # Walkthrough and study guide for the repository
└── requirements.txt    # Python dependencies
```

---

## Hardware & Software Environment

- **CPU:** Intel Core i7-13700H (6 P-cores / 12T on CPUs `0–11`, 8 E-cores / 8T on CPUs `12–19`; 20 logical threads)
- **RAM & GPU:** 32 GB RAM; NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Windows WDDM)
- **OS & Toolchain:** Native Windows 11, Python `3.13.3`, PyTorch `2.9.0+cu130` (CUDA `13.0`), OpenCV `4.12.0`, MinGW-W64 GCC `13.1.0` (`-O3 -fopenmp -march=native`), `nvidia-ml-py`

---

## Quickstart & Reproducibility

### 1. Install Dependencies & Build C++/OpenMP Binary
```powershell
pip install -r requirements.txt
powershell -File cpp/build.ps1        # requires MinGW-W64 g++ with OpenMP
python -m pytest bench -q             # verifies 42/42 integrity & unit tests
```

### 2. Acquire Dataset (Not Tracked in Git)
Download the Kaggle archive `mohamadabouali1/mri-brain-tumor-dataset-4-class-7023-images` (139 MB, MIT license) and extract it into `data/raw/` so relative paths match [data/manifest.csv](data/manifest.csv). Trained `.pt` model checkpoints are also excluded from Git via `.gitignore`.

### 3. Run Benchmarks (Resumable & Append-Only)
All benchmark drivers append to `results/*.csv` and skip already-completed `(config_key, repeat_id)` rows. Run one script at a time on AC power so thermal gates (`> 80 °C -> < 70 °C`) remain consistent:

```powershell
# Core Stages 0-5
python bench/stage0_audit.py
python bench/stage1_cpu.py
python bench/stage2_pipeline.py
python bench/stage3_gpu.py
python bench/stage3_concurrency.py
python bench/stage4_sweep.py
python bench/stage5_train_eval.py

# Stage 8 Re-tests, Heavy Workload & Measured Cascade
python bench/stage8_affinity.py
python bench/stage8_systems.py overlap
python bench/stage8_systems.py tuner
python bench/stage8_ring.py
python bench/stage8_jobsize.py
python bench/stage8_oof.py train      # then: analyze, cascade

# Stage 9 NNoPP Metrics (ET_slope, RUE) & Memory-Aware Tuner
python bench/stage9_scaling.py
python bench/stage9_tuner.py
python bench/stage9_metrics.py

# Rebuild Master Traceability Tables strictly from results/
python bench/build_traceability.py
```

---

## Known Limitations

- **Single Windows 11 Laptop:** WDDM memory virtualization, Windows `spawn` process overhead, and laptop thermal throttling shape these numbers; Linux servers with `fork` and NVIDIA MPS will behave differently.
- **No External Clinical Cohort:** `97.5%` of the dataset's corrupted folders are altered copies of training scans, and `66.3%` of clean test scans have close `pHash` matches in `train` (`368` strict `d > 6` disjoint scans are reported separately).
- **Systems-Only U-Net:** `UNet2D` is profiled for speed and VRAM only (no ground-truth segmentation masks exist in this dataset). `Swin-UNet`, multi-GPU scaling, `PPSE`, and `MBEPR` were outside single-workstation scope.
- **Adapted `RUE`:** Computed against the whole RTX 4060 Laptop GPU and its calculated peak TFLOPS rather than hardware-partitioned server slices.

---

## Documentation Index

- **Final Report:** [report/CSE449_Group14_Final_Report.md](report/CSE449_Group14_Final_Report.md)
- **Master Traceability Tables:** [report/MASTER_TRACEABILITY_TABLES.md](report/MASTER_TRACEABILITY_TABLES.md)
- **Presentation Script & Slide Plan:** [report/CSE449_Group14_Presentation_Script.md](report/CSE449_Group14_Presentation_Script.md)
- **Project Study Guide:** [PROJECT_GUIDE.md](PROJECT_GUIDE.md)
- **Verification Audits:** [audits/SESSION_00_AUDIT.md](audits/SESSION_00_AUDIT.md) through [audits/SESSION_09_AUDIT.md](audits/SESSION_09_AUDIT.md)

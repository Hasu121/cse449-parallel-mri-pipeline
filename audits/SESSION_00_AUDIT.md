# SESSION 00 AUDIT — Workspace & Skillset Bootstrap

- **Project:** CSE 449 Group 14 — Parallel Brain Tumor MRI Pipeline (Local Workstation)
- **Date:** 2026-12-25
- **Workspace Root:** `F:\Coding\CSE449`
- **Strict Scope Compliance:** **PASS** — Zero dataset files downloaded; zero benchmark or model code written; zero packages installed.

---

## Section 1: Created Files & Exact Line Counts

### 1.1 Governed Documentation & Skills
| File (relative to `F:\Coding\CSE449`) | Exact Lines | Budget Limit | Status |
| :--- | ---: | ---: | :--- |
| `AGENTS.md` | 32 | <= 60 | **PASS** |
| `SESSION_STATE.md` | 34 | <= 80 | **PASS** |
| `.agent/skills/token-and-session-ops/SKILL.md` | 33 | <= 90 | **PASS** |
| `.agent/skills/rethink-and-verify/SKILL.md` | 32 | <= 90 | **PASS** |
| `.agent/skills/hpc-benchmark-standards/SKILL.md` | 27 | <= 90 | **PASS** |
| `.agent/skills/parallel-architecture/SKILL.md` | 34 | <= 90 | **PASS** |
| `audits/SESSION_00_AUDIT.md` | *(this file)* | N/A | **CREATED** |

### 1.2 Directory Tree Created
- `data/raw/`, `src/`, `cpp/`, `bench/`, `results/`, `figures/`, `audits/`, `.agent/skills/` (with 4 skill subdirectories).
- Existing reference files untouched: `cse-449-group-14-local-execution-plan-audit.md`, `cse-449-group-14-complete-project-audit.md`, and the 3 project PDFs.

---

## Section 2: Environment & Missing Package Check

*All checks executed strictly read-only; no packages were installed.*

### 2.1 Verified Hardware, OS & Compilers
| Component | Observed Value | Notes |
| :--- | :--- | :--- |
| **OS** | Native Windows (64-bit) | `spawn` multiprocessing; WDDM GPU driver model |
| **CPU** | 13th Gen Intel Core i7-13700H (14C / 20T) | Verified via `GetSystemCpuSetInformation`: P-cores = CPUs `0–11` (physical primaries `0,2,4,6,8,10`, HT siblings `1,3,5,7,9,11`); E-cores = CPUs `12–19` |
| **RAM** | 31.78 GB | Ample for full 224x224x3 `uint8` RAM cache (~1.6 GB) |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU | 8,188 MiB (8.0 GB VRAM), Driver `621.14`, Idle Temp `47.96°C`, Base Idle Clock `210 MHz` |
| **Disk (`F:`)** | 55.24 GB free / 178.01 GB used | Down slightly from ~59 GB in plan audit; >390x the 139 MB dataset |
| **C++ Compiler** | MinGW-W64 `g++` 13.1.0 (`C:\mingw64\bin\g++.exe`) | `_OPENMP = 201511` (OpenMP 4.5 active); **No C++ OpenCV headers** in `C:\mingw64\include` or `C:\opencv` |
| **`nvidia-smi`** | Available on PATH | Working CSV telemetry query verified |

### 2.2 Python & Package Inventory
- **Interpreter:** Python `3.13.3` (`C:\Users\USER\AppData\Local\Programs\Python\Python313\python.exe`)

| Category | Package | Status / Exact Version |
| :--- | :--- | :--- |
| **Core DL / CUDA** | `torch` / `torchvision` | `2.9.0+cu130` / `0.24.0+cu130` (`cuda.is_available() == True`, CUDA `13.0`) |
| **Imaging / Data** | `cv2`, `PIL`, `numpy`, `pandas`, `scipy`, `sklearn` | `4.12.0`, `12.0.0`, `2.2.6`, `3.0.1`, `1.15.3`, `1.8.0` |
| **Stage 0 & EDA** | `kagglehub`, `imagehash`, `h5py`, `albumentations`, `datasets` | `0.3.13`, `4.3.2`, `3.14.0`, `2.0.8`, `4.6.1` |
| **System / Plots / Tests** | `psutil`, `matplotlib`, `seaborn`, `tqdm`, `pytest` | `5.9.8`, `3.10.8`, `0.13.2`, `4.67.1`, `9.1.1` |
| **Missing (Telemetry)** | `nvidia-ml-py` (`pynvml`) | **MISSING** — install before Stages 2–4 for low-overhead GPU temp/clock/VRAM polling (`nvidia-smi` works as fallback) |
| **Missing (Optional / Later)** | `timm`, `segmentation-models-pytorch`, `pytorch-grad-cam` / `captum`, `kaggle` CLI, `umap-learn` | **MISSING** — not needed for Stage 0 (`kagglehub 0.3.13` handles Kaggle download); decide before Stages 3 & 5 |

**Recommended `pip install` before Stage 0 / Stage 2:**
- **Before Stage 0:** None strictly required (`kagglehub 0.3.13`, `imagehash 4.3.2`, `cv2 4.12.0`, `pandas 3.0.1`, `psutil 5.9.8` are already installed).
- **Before Stages 2–4:** `pip install nvidia-ml-py` (official NVIDIA package exposing `import pynvml`; replaces deprecated `pynvml` wrapper).
- **Before Stages 3–5 (only if used):** `pip install timm segmentation-models-pytorch grad-cam`.

---

## Section 3: Skillset Coverage Matrix

| Skill | Optimization | Token Efficiency | Workflow | Understanding | Rethinking |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`token-and-session-ops`** | Prevents redundant re-runs via single-stage scope | Enforces targeted line-range reads, CSV summaries, `<=80`-line `SESSION_STATE.md` | Governs session boot, single-stage execution, fixed 5-section audit & halt | Preserves clean stage-by-stage state continuity across sessions | Requires Section 4 Post-Run Rethink on every session audit |
| **`rethink-and-verify`** | Anchors optimization to analytical bottleneck bounds (`max(T_cpu, T_h2d, T_gpu)`) | Eliminates wasted debug loops by catching traps before coding | Enforces Pre-Code 3-step gate and Post-Run audit gate | Forces explicit mechanistic hypotheses (Amdahl, crossover `N`, VRAM) | Core engine: flags anomalies vs. physics instead of rationalizing |
| **`hpc-benchmark-standards`** | Isolates steady-state throughput, H2D overlap, and thermal throttling (>80°C pause) | Resumable `(config_key, repeat_id)` CSV prevents re-running completed sweeps | Standardizes warmup, CUDA sync, randomized `>=3` repeats, OOM logging | Separates startup vs. steady-state, cold vs. cached, median + IQR, tail latency | Prevents biased claims from cold/warm mix, single runs, or hidden OOMs |
| **`parallel-architecture`** | Eliminates OpenCV/PyTorch oversubscription, E-core static barriers, and pickle IPC | Encodes Windows/hardware constraints once so scripts don't reinvent boilerplate | Provides blueprints for `spawn`, P-core pinning, L2 `SharedMemory`, OpenMP, L4 | Maps verified i7-13700H P/E topology (`0–11` vs `12–19`) & WDDM vs. MPS | Surfaces OS-specific traps (Windows shm lifetime, WDDM context bloat) |

---

## Section 4: Rethink Check (Contradictions, Windows Traps & Online Literature Findings)

1. **Workspace Path Discrepancy (`F:\CSE449` vs. `F:\Coding\CSE449`):**
   - The prompt referenced `F:\CSE449`, which did not exist on disk. The active workspace `F:\Coding\CSE449` already contains `cse-449-group-14-local-execution-plan-audit.md`, `cse-449-group-14-complete-project-audit.md`, and the proposal/EDA PDFs. All folders, `AGENTS.md`, `SESSION_STATE.md`, and `.agent/skills/` were created in `F:\Coding\CSE449` so Antigravity auto-discovers the skills and keeps all artifacts co-located.
2. **CRITICAL Dataset Overlap Trap (Online Verification — Kaggle 7,023 vs. Figshare 3,064):**
   - Online literature confirms Masoud Nickparvar's BT-7023 dataset (the core of `mohamadabouali1/mri-brain-tumor-dataset-4-class-7023-images`) is a **composite of Figshare (Jun Cheng 3,064 T1-CE MRI) + SARTAJ + Br35H** (with flawed SARTAJ glioma scans replaced by Figshare scans).
   - **Consequence:** Figshare 3,064 **cannot** be used as an external validation set (heavy direct image overlap with Kaggle 7,023). Even when using Figshare for U-Net segmentation masks (Stages 3 & 5), keep segmentation evaluation strictly decoupled from classification external validation. For true external validation (Decision 3), select an independent source (e.g., BraTS 2020/2021 2D T1-CE slices or TCIA/Rembrandt).
3. **Windows WDDM Lacks NVIDIA CUDA MPS (L4 Concurrency Trap):**
   - NVIDIA CUDA MPS is **Linux-only**. Under Windows WDDM, running 2–3 concurrent PyTorch processes on an 8 GB RTX 4060 incurs (a) ~300–500 MB+ isolated CUDA context VRAM overhead per process and (b) preemptive WDDM time-slicing instead of true SM spatial multiplexing.
   - **Improvement:** In Stage 3 (L4), benchmark **L4a (multi-process isolated CUDA contexts)** against **L4b (single-process multi-thread + `torch.cuda.Stream`)**. This turns a Windows driver constraint into a strong CSE 449 systems comparison.
4. **MinGW GCC 13.1.0 Has No C++ OpenCV Headers (Stage 1 Trap):**
   - `C:\mingw64\include\opencv4` and `C:\opencv` are absent. Plan Audit Section 7 assumes a C++/OpenMP version of the preprocessing step.
   - **Mitigation:** In Stage 1 (`cpp/`), implement a self-contained C++/OpenMP binary using header-only `stb_image.h` (MIT/public domain) for JPEG decode + native C++ grayscale/threshold/bounding-box crop/bilinear resize/normalize, OR read a raw decoded tensor file to isolate pure compute. Document exact pixel MAE tolerance against Python/OpenCV.
5. **Windows `SharedMemory` Lifetime & `spawn` Trap (L2 Custom Pipeline):**
   - Unlike POSIX `/dev/shm`, Windows `multiprocessing.shared_memory` is page-file backed and immediately destroyed once the last handle closes (`unlink()` is a no-op). Passing `SharedMemory` instances across `spawn` breaks handles. Workers must attach via string `shm.name` while the parent holds its handle open until all workers join, with `shm.close()` inside worker `finally` blocks.
6. **Hybrid Core Affinity Granularity (`0–11` vs. Primary Physical P-Cores `0,2,4,6,8,10`):**
   - Verified via Windows `GetSystemCpuSetInformation` that P-cores occupy `[0..11]` with physical primaries at even IDs `[0, 2, 4, 6, 8, 10]` and HT siblings at odd IDs `[1, 3, 5, 7, 9, 11]`, while E-cores are `[12..19]`. For `N <= 6`, pinning to `[0, 2, 4, 6, 8, 10]` avoids HT contention; comparing `static` vs. `dynamic` vs. `guided` OpenMP schedules across P-only vs. mixed P+E will cleanly expose barrier straggler effects.
7. **Unverified Metric Formulas (`RUE`, `ET_slope`) & Literature Upgrade:**
   - Verified citation: **Bahbouh & Ahmad (APPLIED '25 / PODC '25, June 2025, pp. 1–10)**, *"Rethinking Benchmarks for Parallel Machine Learning Techniques: Integrating Qualitative and Quantitative Evaluation Metrics"* (NNoPP framework; introduces RUE and power/scalability slope metrics). Exact equations for `RUE` and `ET_slope` are not yet extracted from the full paper PDF and **must be verified before Stage 4 coding**.
   - **Recommended additional reference:** **Mohan et al. (PVLDB 2021)**, *"Analyzing and Mitigating Data Stalls in DNN Training"* (DS-Analyzer & CoorDL) — provides a rigorous differential-timing method to separate storage fetch stalls, CPU preprocessing stalls, and GPU compute, directly strengthening Stages 2–3 and the Stage 6 literature table.
8. **Minor Tooling Watch-Out (`pandas 3.0.1`):**
   - `pandas 3.0.1` enforces Copy-on-Write (CoW) semantics by default; avoid chained indexing (`df[mask][col] = ...`) in all Stage 0–6 scripts.

---

## Section 5: Proposed Gate for Session 1 (Stage 0 — Dataset Setup & Integrity Audit)

Before Session 1 starts Stage 0, please confirm/approve:
1. **[Required — Plan Audit §11.1]** Approve downloading Kaggle `mohamadabouali1/mri-brain-tumor-dataset-4-class-7023-images` (139 MB, MIT) into `F:\Coding\CSE449\data\raw\` using `kagglehub` (confirm Kaggle API credentials are configured locally, or confirm whether a manual zip is already on disk).
2. **[Required — Path Confirmation]** Confirm `F:\Coding\CSE449` is the canonical project root (rather than creating a separate `F:\CSE449` outside the workspace).
3. **[Recommended Before Stage 2]** Approve installing `nvidia-ml-py` (`pip install nvidia-ml-py`) when needed for programmatic GPU temp/clock/VRAM telemetry (not strictly blocking Stage 0).
4. **[Carry-Forward — Plan Audit §11.2 & §11.3]** Track instructor sign-off on (a) Swin-UNet optional + L4 single-GPU concurrency replacing 2x T4 DDP, and (b) selecting a truly non-overlapping external MRI dataset (not Figshare 3,064) before Stage 5.
5. **[Stage 0 Scope Lock]** Session 1 will ONLY perform: dataset download/unpack, exact MD5 deduplication, perceptual-hash near-duplicate check between train/test/synthetic-stress splits, channel & dead-black-margin re-verification (`39.5%` vs `39.2%`), saving deterministic `data/manifest.csv`, updating `SESSION_STATE.md`, and writing `audits/SESSION_01_AUDIT.md`.

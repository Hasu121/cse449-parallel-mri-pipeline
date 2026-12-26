# SESSION 01 AUDIT — Stage 0: Dataset Acquisition, Integrity & Split Lock

- **Project:** CSE 449 Group 14 — Parallel Brain Tumor MRI Pipeline
- **Date:** 2026-12-25
- **Workspace Root:** `F:\Coding\CSE449`
- **Artifacts Created:** `data/raw/` (`10,936` `.jpg` files), `bench/stage0_audit.py`, `bench/test_stage0.py`, `data/manifest.csv` (MD5 `162e22c75320a6b7fa831766b4d54888`), `results/stage0_summary.json`
- **Verification Suite (`pytest bench/test_stage0.py`):** **5 / 5 PASSED** (`0.65s`) — zero nulls, 100% workspace-relative `data/raw/...` paths resolving on disk, zero MD5 duplicates, zero `train`–`test` MD5 overlap, spot-checked file MD5s match manifest.

---

## Section 1: Exact Corpus & Split Counts (Reconciled Against Inherited Audit)

Every single inherited count (`10,936` raw -> `10,471` unique -> `5,505` train / `1,092` test / `3,874` synthetic) reproduced **100% identically** on disk, with `0` corrupt files and `0` cross-class MD5 conflicts.

### 1.1 Raw-to-Unique Cryptographic Accounting
| Subset / Split | Raw Folder(s) | Raw Files | Exact MD5 Dups / Leaks Purged | Final Unique (`manifest.csv`) | Inherited Target | Reconciliation |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`train`** (`clean`) | `BT-MRI .../Training` | 5,712 | `-207` (intra-train MD5 dups) | **5,505** | 5,505 | **EXACT MATCH** |
| **`test`** (`clean`) | `BT-MRI .../Testing` | 1,311 | `-219` (`216` rows matching `189` `train` MD5s + `3` intra-test dups) | **1,092** | 1,092 | **EXACT MATCH** |
| **`synthetic_robustness`** (`blurred`) | `Challenging .../Blurred Dataset` | 1,677 | `-39` (all intra-`blurred` `no_tumor` dups; `0` shared with clean) | **1,638** | — | — |
| **`synthetic_robustness`** (`noisy`) | `Challenging .../Noisy Dataset` | 1,677 | `0` | **1,677** | — | — |
| **`synthetic_robustness`** (`motion`) | `Challenging .../Patient Motion Artifact Dataset` | 559 | `0` | **559** | — | — |
| **`synthetic_robustness` Subtotal** | All 3 Challenging folders | 3,913 | `-39` | **3,874** | 3,874 | **EXACT MATCH** |
| **Grand Total** | 5 folders x 4 classes | **10,936** | **`-465`** | **10,471** | **10,471** | **EXACT MATCH** |

### 1.2 Locked Class Distribution Across Unique Splits
| Split (`degradation`) | `glioma` | `meningioma` | `no_tumor` | `pituitary` | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` (`clean`) | 1,321 | 1,333 | 1,406 | 1,445 | **5,505** |
| `test` (`clean`) | 299 | 198 | 300 | 295 | **1,092** |
| `synthetic_robustness` (`blurred`) | 342 | 399 | 498 | 399 | **1,638** |
| `synthetic_robustness` (`noisy`) | 342 | 399 | 537 | 399 | **1,677** |
| `synthetic_robustness` (`motion`) | 114 | 133 | 179 | 133 | **559** |
| **Total Unique** | **2,418** | **2,462** | **2,920** | **2,671** | **10,471** |

---

## Section 2: pHash Near-Duplicate Audit (`imagehash.phash`, 64-bit DCT)

Pairwise minimum 64-bit Hamming distances (`d`) were computed between all `3,874` unique `synthetic_robustness` images and the `5,505` clean `train` images (plus cross-checks against `test`).

### 2.1 `synthetic_robustness` Queries vs. Clean `train` Reference (`N_ref = 5,505`)
| Query Subset (`N_query`) | `d == 0` (Exact pHash) | `d <= 4` (Any / Same-Class) | `d <= 6` (Any / Same-Class) | `d <= 8` (Any / Same-Class) | Interpretation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **All `synthetic_robustness` (`3,874`)** | 1,737 (`44.84%`) | **3,364 (`86.84%`)** / 3,363 (`86.81%`) | **3,638 (`93.91%`)** / 3,634 (`93.80%`) | **3,776 (`97.47%`)** / 3,766 (`97.21%`) | **Massive direct derivation from `train`** |
| `blurred` (`1,638`) | 1,066 (`65.08%`) | 1,621 (`98.96%`) / 1,621 (`98.96%`) | 1,636 (`99.88%`) / 1,636 (`99.88%`) | **1,638 (`100.00%`)** / 1,638 (`100.00%`) | 100% are blurred copies of `train` images |
| `noisy` (`1,677`) | 651 (`38.82%`) | 1,475 (`87.95%`) / 1,475 (`87.95%`) | 1,599 (`95.35%`) / 1,599 (`95.35%`) | **1,646 (`98.15%`)** / 1,645 (`98.09%`) | ~98.2% match `train` at `d <= 8` |
| `motion` (`559`) | 20 (`3.58%`) | 268 (`47.94%`) / 267 (`47.76%`) | 403 (`72.09%`) / 399 (`71.38%`) | **492 (`88.01%`)** / 483 (`86.40%`) | Directional motion smear shifts DCT bits (`96.78%` by `d <= 10`) |

- **Generative Structure Uncovered:** Raw counts of `Blurred` (`1,677`) and `Noisy` (`1,677`) are **exact 3x multiples** of `Motion` (`559`) in every single class (`114x3=342`, `133x3=399`, `179x3=537`, `133x3=399`). The archive creator sampled `559` base `train` images and applied 3 severity levels of blur, 3 levels of noise, and 1 grayscale motion-artifact transform.
- **Additional Cross-Check (`test` vs. `train`, `N = 1,092`):** Even with `0` exact MD5 overlap, **`200 / 1,092` (`18.32%`)** of clean `test` images share an **exact `d == 0` pHash** (100% same-class) with a clean `train` image, **`499 / 1,092` (`45.70%`)** match at `d <= 4`, and **`724 / 1,092` (`66.30%`)** at `d <= 6` (see Section 4).

---

## Section 3: Channel & Dead-Black Background Verification

### 3.1 Channel & Spatial Profile
- **Channel Audit:** `100%` of `Patient Motion Artifact Dataset` (`559 / 559` files) are single-channel grayscale (`PIL mode = 'L'`, `channels = 1`). All remaining `10,377` raw files (`9,912` unique across `train`, `test`, `blurred`, `noisy`) are 3-channel RGB (`PIL mode = 'RGB'`, `channels = 3`).
- **Resolution Profile:** **100% of files (`10,471 / 10,471`) are already `224 x 224` px on disk** (`file_bytes`: min `3,266 B`, median `8,292 B`, p95 `43,852 B`, max `50,863 B`; total unique dataset size `128.93 MB`). Because every image has identical pixel area (`50,176` px), per-image mean% and pixel-weighted corpus% are mathematically identical.

### 3.2 Single Authoritative Dead-Black Background Percentage
- **Authoritative Definition (Locked for All Future Reports/Slides):** Percentage of pixels with **grayscale intensity `<= 10`** (`uint8` `0..255`, absorbing JPEG dark-ringing noise `0..10`) across the full unique corpus (`N = 10,471`), measured before vs. after deterministic OpenCV brain-contour cropping (`GaussianBlur(5,5)` -> binary threshold `> 15` -> 2x morphological erode/dilate -> largest external contour bounding box -> `224x224` resize):
  - **Before Crop:** **`40.53%`** (`40.5257%`)
  - **After Crop:** **`18.62%`** (`18.6226%`)
  - **Net Border Waste Removed:** **`-21.90` percentage points** (`-54.05%` relative reduction).
  - **Clean `train` (`N = 5,505`) Cropped RGB Normalization Stats:** `mu = 0.2515`, `sigma = 0.1931`.

| Threshold Sensitivity (`N = 10,471` Unique) | Before Crop (%) | After Crop (%) | Absolute Delta (pp) | Notes on Earlier `39.5%` vs. `39.2%` Discrepancy |
| :--- | ---: | ---: | ---: | :--- |
| `intensity == 0` | 14.11% | 1.87% | `-12.24 pp` | Misses JPEG dark-ringing floor (`1..10`) |
| `intensity <= 5` | 33.04% | 12.69% | `-20.36 pp` | Partial JPEG dark-margin capture |
| **`intensity <= 10` (Authoritative)** | **40.53%** | **18.62%** | **`-21.90 pp`** | Canonical dark-background floor |
| `intensity <= 15` | 43.47% | 21.56% | `-21.91 pp` | Includes faint skull-edge halo |

*(Why `39.5%` vs. `39.2%` occurred previously: `40.18%` on raw `10,936` vs. `40.53%` on unique `10,471` at `<=10`, and `~39.2–39.5%` corresponds to an undocumented `<=9` cutoff / subset sample, while `22.5%` post-crop came from thresholding without 2-iteration morphological speckle removal. Using **`40.53% -> 18.62%` at `grayscale <= 10` on `N = 10,471`** resolves this permanently.)*

---

## Section 4: Rethink Check (Anomalies, Skew & Stage 1 Benchmarking Implications)

1. **CRITICAL STAGE 1 IMPLICATION — Real Images Are `224 x 224` (~8.3 KB), NOT `512 x 512`:**
   - The Plan Audit §3 synthetic probe benchmarked `512 x 512` JPEGs (`262,144` px/img -> `616 img/s` at `N=1`). Real dataset files are **100% `224 x 224`** (`50,176` px/img — **`5.22x` fewer pixels** and median `8.3 KB` file size!).
   - **Consequence for Stage 1 & Stages 2–4:**
     - Real-dataset single-worker (`N=1`) throughput will likely jump to **`1,500–2,500+ img/s`**, meaning `10,471` images finish in **`< 1–2 seconds` at `N >= 6`**.
     - On Windows, `spawn` worker startup (`~0.5–1.5 s`) will easily exceed total compute time on a single `10,471`-image pass unless (a) `startup_s` and `steady_state_ips` are strictly separated per `hpc-benchmark-standards`, and (b) steady-state L1/L2 benchmarks iterate over a deterministic multi-epoch / tiled manifest list (e.g., `3x–5x` pass = `31,413–52,355` items after warmup) so each timed window lasts `>= 3–5 seconds`.
     - Faster CPU decode/crop also pushes the L2/L3 GPU-saturation switch point to **`N = 1` for ViT-B/16 and `N = 1–2` for ResNet-50** on cached runs, making **cold-disk vs. RAM-cached** and **process `spawn` vs. thread pool** comparisons even more central.
2. **ANOMALY FLAGGED — Clean `test` vs. `train` Near-Duplicate Leakage (`45.7%` at `d <= 4`):**
   - Even after purging all `216` exact-MD5 leaked test rows, `200 / 1,092` (`18.32%`) of `test` images have `d == 0` pHash matches in `train` (re-saved JPEGs or nearly identical adjacent patient MRI slices from Cheng/Figshare).
   - **Stage 5 Impact:** Do NOT alter `manifest.csv` splits (keeping `5,505 / 1,092` preserves comparability with prior audit baselines), **but** in Stage 5 report clean `test` Macro-F1 **both** overall (`N = 1,092`) and stratified on the **strict pHash-disjoint subset (`d > 6`, `N = 368`)**, and use pHash-cluster GroupKFold for 5-fold CV so patient slices never leak across folds!
3. **Post-Purge Test Class Skew (`meningioma = 198` vs. `~298` for other classes):**
   - Purging train–test MD5 leaks reduced `test` `meningioma` to `198` (`18.1%` of `test`) vs. `295–300` (`~27%` each) for the other 3 classes. Stage 5 must therefore prioritize **Macro-F1** and **per-class F1 / ROC-AUC** over raw accuracy.
4. **Confirmed Invalidity of `synthetic_robustness` as External Validation:**
   - With `97.47%` matching `train` at `d <= 8` (`100.0%` of `blurred`), evaluating on `synthetic_robustness` measures **in-distribution corruption invariance** (sensitivity to blur/noise/motion on seen training anatomies), NOT out-of-distribution clinical generalization. When reporting Stage 5 robustness, evaluate models on the subset of `synthetic_robustness` whose base images are NOT in the training fold (or frame it strictly as a controlled corruption sensitivity test alongside a true external dataset).

---

## Section 5: Proposed Gate for Session 2 (Stage 1: L1 CPU Data Parallelism + `bench/harness.py`)

Before Session 2 executes Stage 1, please review and approve:
1. **Stage 1 Scope Lock:** Implement shared CPU preprocessing (`src/preprocess.py` matching `brain_contour_crop_rgb` + float32 normalization), reusable timing/checkpointing harness (`bench/harness.py` following `hpc-benchmark-standards` — CPU-only telemetry via `psutil` in Stage 1; no `nvidia-ml-py` install required yet), four L1 implementations (`Python Serial`, `ThreadPoolExecutor`, `ProcessPoolExecutor` via `spawn`, and `cpp/preprocess_omp.cpp` compiled with `g++ -O3 -fopenmp -march=native`), and `bench/stage1_cpu.py`.
2. **C++ JPEG Decoder Choice (`cpp/`):** Approve vendoring single-header `stb_image.h` into `cpp/stb_image.h` so `cpp/preprocess_omp.cpp` performs real end-to-end JPEG decode + grayscale + threshold/bbox crop + bilinear `224x224` resize + normalize without requiring C++ OpenCV libraries, with an explicit numerical acceptance check against Python/OpenCV (accounting for `libjpeg-turbo`/OpenCV vs. `stb_image` IDCT rounding, e.g., mean absolute pixel difference `MAE <= 2.0 / 255` on identical crop boxes, plus an isolated pure-compute kernel benchmark on pre-decoded raw buffers).
3. **L1 Sweep Matrix Approval:**
   - Implementations: `serial`, `threads`, `processes`, `cpp_openmp`
   - Workers `N`: `1, 2, 4, 6, 8, 12, 14, 20`
   - Affinity modes: `p_cores_only` (`[0,2,4,6,8,10]` for `N<=6`, `[0..11]` for `N<=12`) vs. `unpinned`
   - OpenMP schedules (`cpp_openmp`): `static`, `dynamic` (chunk `16, 64`), `guided`
   - Workload sizing: Warmup discard + `>= 3` randomized repeats over the `10,471` unique manifest (tiled `3x = 31,413` images for steady-state cached runs so `N=20` runs stay `>> 1s`, plus an explicit `cold_vs_cached` single-pass diagnostic) -> saved to resumable `results/stage1_cpu.csv`.

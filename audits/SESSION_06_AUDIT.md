# SESSION 06 AUDIT — Stage 5: Clinical Accuracy, 5-Fold pHash-GroupKFold CV, FP32/FP16 Parity, Corruption Sensitivity & Explainability

- **Date:** 2026-12-26
- **Workspace:** `F:\Coding\CSE449`
- **Stage Executed:** Stage 5 — `ResNet-50` & `ViT-B/16` Clinical Accuracy, pHash-Cluster GroupKFold CV, FP32/FP16 Parity, Synthetic Corruption Sensitivity & Pure-PyTorch Explainability (`UNet2D` retained as systems-only workload)
- **Status:** Complete / Pending User Gate Approval (Hard Rule 5: halted immediately after audit)

---

## Section 1: Created Files, Training Time/VRAM & Cumulative Pytest Results

### 1.1 Created Files
| File | Lines | Purpose |
| :--- | :---: | :--- |
| [src/splits.py](file:///f:/Coding/CSE449/src/splits.py) | 221 | Exact `uint64` XOR+popcount connected-component clustering (`d <= 6`) on `train` (`5,505` -> `3,000` clusters, `max_size=103`, `0` cross-fold leaks), 5-fold `StratifiedGroupKFold` (`data/cv_folds.csv`), and strict `d > 6` tagging of locked `test` (`data/test_stratification.csv`, `N=368` disjoint). |
| [src/explain.py](file:///f:/Coding/CSE449/src/explain.py) | 222 | Zero-dependency pure-PyTorch **Grad-CAM** (`ResNet-50` `layer4[-1]`) and 12-layer **Attention Rollout** (`ViT-B/16`) rendering [stage5_explainability.svg](file:///f:/Coding/CSE449/figures/stage5_explainability.svg). |
| [bench/stage5_train_eval.py](file:///f:/Coding/CSE449/bench/stage5_train_eval.py) | 662 | Resumable 5-fold FP16 AMP training (`B=32, N=1, pin_memory=True`, thermal gate active), locked `test` FP32/FP16 evaluation, `synthetic_robustness` PSI/JSD shift audit, and checkpoint saving. |
| [bench/plot_stage5.py](file:///f:/Coding/CSE449/bench/plot_stage5.py) | 177 | Generates [stage5_cv_and_test_metrics.svg](file:///f:/Coding/CSE449/figures/stage5_cv_and_test_metrics.svg) and [stage5_confusion_and_robustness.svg](file:///f:/Coding/CSE449/figures/stage5_confusion_and_robustness.svg) strictly from `results/stage5_*.csv`. |
| [bench/test_stage5.py](file:///f:/Coding/CSE449/bench/test_stage5.py) | 79 | Verifies zero cross-fold `d <= 6` pHash leakage, zero `test` leakage into CV, exact `N=368` disjoint count, complete CSVs, and non-empty SVGs. |

### 1.2 Training Runtime, Throughput, VRAM & Checkpoints
| Model (`B=32, N=1, FP16 AMP`) | 5-Fold Total Wall Time | Mean Train Throughput | Peak Allocated VRAM | Best Val Fold | Saved Checkpoint |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ResNet-50`** (`AdamW 3e-4`, cosine) | `542.00 s` (`9.03 min`) | **`234.76 img/s`** | `1,728.0 MB` | Fold 1 (`val_F1=0.9892`) | [resnet50_best.pt](file:///f:/Coding/CSE449/results/checkpoints/resnet50_best.pt) |
| **`ViT-B/16`** (`AdamW 1e-4`, 1-ep warmup + cosine) | `1,463.64 s` (`24.39 min`) | `83.21 img/s` | `3,411.4 MB` | Fold 3 (`val_F1=0.9846`) | [vit_b_16_best.pt](file:///f:/Coding/CSE449/results/checkpoints/vit_b_16_best.pt) |

- **Thermal Safety:** NVML thermal gate (`>80°C` -> `<70°C`) held GPU safely below `70°C` before every fold (`6` cooldown pauses of `22–28s`, zero thermal errors).
- **Generated Vector SVGs:** [stage5_cv_and_test_metrics.svg](file:///f:/Coding/CSE449/figures/stage5_cv_and_test_metrics.svg) (`35,654` B), [stage5_confusion_and_robustness.svg](file:///f:/Coding/CSE449/figures/stage5_confusion_and_robustness.svg) (`54,136` B), [stage5_explainability.svg](file:///f:/Coding/CSE449/figures/stage5_explainability.svg) (`1,473,505` B).
- **Pytest Verification:** **`3 / 3`** Stage 5 tests PASSED (`2.37 s`); **`26 / 26`** cumulative tests (`Stages 0–5`) PASSED (`18.88 s`).
- **Housekeeping Fix Applied:** Updated [SESSION_STATE.md](file:///f:/Coding/CSE449/SESSION_STATE.md) with Stage 1's verified CSV peak for `cpp_openmp_pure` at `N=20` (`6,916.45 img/s` `dynamic,16` / `7,085.69 img/s` `guided`), correcting the `7,450+` prose typo from Session 5.

---

## Section 2: 5-Fold pHash-GroupKFold CV & Locked Test Results (Full vs. Strict `d > 6` Disjoint & FP32/FP16 Parity)

### 2.1 5-Fold pHash-Cluster StratifiedGroupKFold (`d <= 6`, `0` Cross-Fold Leaks)
| Model | Val Macro-F1 (Mean ± Std) | 95% Student-t CI (`df=4`) | Val Accuracy (Mean ± Std) | Val Macro ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| **`ResNet-50`** | **`0.98687 ± 0.00186`** (`98.69%`) | `[98.46%, 98.92%]` (`±0.23%`) | `0.98692 ± 0.00177` (`98.69%`) | `0.99946 ± 0.00035` |
| **`ViT-B/16`** | **`0.98243 ± 0.00253`** (`98.24%`) | `[97.93%, 98.56%]` (`±0.31%`) | `0.98256 ± 0.00244` (`98.26%`) | `0.99919 ± 0.00034` |

### 2.2 Locked Test Evaluation (`N=1,092` Full vs. `N=368` Strict `d > 6` Disjoint) & FP32 vs. FP16 Parity
| Model | Subset (`N`) | Precision | Macro-F1 | Accuracy | Macro ROC-AUC | Per-Class F1 (`Gl / Me / No / Pi`) | FP32-FP16 Agreement | Max Logit Diff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-50`** | `test_full` (`1,092`) | `FP32` | **0.99268** | 0.99359 | 0.99987 | `0.992 / 0.983 / 1.000 / 0.997` | **99.908%** (`1,091/1,092`) | `0.05821` |
| **`ResNet-50`** | `test_full` (`1,092`) | `FP16` | **0.99184** | 0.99267 | 0.99987 | `0.990 / 0.983 / 1.000 / 0.995` | **99.908%** (`Δ=-0.084pp`) | `0.05821` |
| **`ResNet-50`** | `disjoint_d6` (`368`) | `FP32` | **0.99123** | 0.98913 | 0.99997 | `0.990 / 0.980 / 1.000 / 0.995` | **100.000%** (`368/368`) | `0.05821` |
| **`ResNet-50`** | `disjoint_d6` (`368`) | `FP16` | **0.99123** | 0.98913 | 0.99997 | `0.990 / 0.980 / 1.000 / 0.995` | **100.000%** (`Δ=0.000pp`) | `0.05821` |
| **`ViT-B/16`** | `test_full` (`1,092`) | `FP32` | **0.98890** | 0.98993 | 0.99962 | `0.986 / 0.978 / 0.998 / 0.993` | **100.000%** (`1,092/1,092`) | `0.00485` |
| **`ViT-B/16`** | `test_full` (`1,092`) | `FP16` | **0.98890** | 0.98993 | 0.99962 | `0.986 / 0.978 / 0.998 / 0.993` | **100.000%** (`Δ=0.000pp`) | `0.00485` |
| **`ViT-B/16`** | `disjoint_d6` (`368`) | `FP32` | **0.97903** | 0.98098 | 0.99907 | `0.980 / 0.970 / 0.971 / 0.995` | **100.000%** (`368/368`) | `0.00485` |
| **`ViT-B/16`** | `disjoint_d6` (`368`) | `FP16` | **0.97903** | 0.98098 | 0.99907 | `0.980 / 0.970 / 0.971 / 0.995` | **100.000%** (`Δ=0.000pp`) | `0.00485` |

- **Confusion Matrix Error Pattern (`test_full`, FP16):** Almost all errors are clinically expected `glioma -> meningioma` boundary ambiguities (`5/8` total errors for `ResNet-50`, `6/11` for `ViT-B/16`), with `300/300` (`100%`) `no_tumor` recall for both models.

---

## Section 3: Synthetic Corruption Sensitivity, PSI/JSD Shift & Explainability Summary

> [!NOTE]
> Per Stage 0 audit, `synthetic_robustness` (`blurred`, `noisy`, `motion`) is **93.9%–100% derived from `train`** via synthetic transforms and is reported strictly as **in-distribution corruption sensitivity**, NOT external clinical validation.

| Model | Corruption (`N`) | Macro-F1 | Accuracy | Macro ROC-AUC | F1 Drop vs Clean Test | Mean Conf. | PSI (Conf.) | JSD (Conf.) | JSD (Class Probs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ResNet-50`** | `blurred` (`1,638`) | 0.92330 | 0.92857 | 0.99860 | `-6.85 pp` | 0.9607 | 0.2429 | 0.0355 | 0.0166 |
| **`ResNet-50`** | `noisy` (`1,677`) | **0.46853** | 0.51163 | 0.84291 | **`-52.33 pp`** | 0.8653 | **1.4167** | **0.1657** | **0.1436** |
| **`ResNet-50`** | `motion` (`559`) | **0.68461** | 0.69946 | 0.96417 | **`-30.72 pp`** | 0.8335 | **1.9857** | **0.2390** | **0.0698** |
| **`ViT-B/16`** | `blurred` (`1,638`) | **0.95638** | 0.95788 | 0.99827 | `-3.25 pp` | 0.9804 | 0.1312 | 0.0147 | 0.0105 |
| **`ViT-B/16`** | `noisy` (`1,677`) | **0.84931** | 0.84914 | 0.99000 | **`-13.96 pp`** | 0.9681 | **0.3520** | **0.0321** | **0.0342** |
| **`ViT-B/16`** | `motion` (`559`) | **0.96875** | 0.96780 | 0.99833 | **`-2.02 pp`** | 0.9850 | **0.1116** | **0.0120** | **0.0044** |

- **Explainability Panel ([stage5_explainability.svg](file:///f:/Coding/CSE449/figures/stage5_explainability.svg)):** Rendered 5 strict `d > 6` disjoint `test` scans — 1 representative scan per class (`MRI_05505` glioma, `MRI_05804` meningioma, `MRI_06021` no_tumor, `MRI_06303` pituitary) plus 1 `d > 6` failure case (`MRI_05512` glioma) — contrasting `ResNet-50` localized `layer4` Grad-CAM activations against `ViT-B/16` global 12-layer Attention Rollout maps.

---

## Section 4: Rethink Check — Leakage Inflation, FP16 Parity & Accuracy-vs-Throughput Pareto Trade-Off

1. **Quantifying Near-Duplicate Test Leakage (`N=1,092` vs. `N=368` Disjoint `d > 6`):**
   - Even after exact-MD5 purge, `724 / 1,092` (`66.3%`) of clean `test` scans match `train` at `d <= 6` — and **`283 / 300` (`94.3%`)** of `no_tumor` test scans are near-duplicates, leaving only `17` strict disjoint `no_tumor` scans!
   - On `ViT-B/16`, removing near-duplicates drops Macro-F1 by **`-0.99 pp`** (`98.89% -> 97.90%`, `Acc 98.99% -> 98.10%`). On `ResNet-50`, the drop is smaller (`-0.06 pp` in FP16, `Acc 99.27% -> 98.91%`, `4/368` errors), showing that both models genuinely generalize on clean brain MRI morphology, **yet** reporting unstratified Kaggle 7,023 `test` scores still hides a `~0.4–1.0 pp` optimism bias and severe class-skew (`no_tumor` `n=17`).
2. **FP16 Tensor Core Speedup (`2.50x–2.94x`) Is Clinically Lossless:**
   - Across `1,092` locked test scans, `FP16` vs. `FP32` achieved **`100.000%`** prediction agreement on `ViT-B/16` (`Δ = 0.000 pp`, max logit diff `0.00485`) and **`99.908%`** (`1,091 / 1,092`, `Δ = -0.084 pp`, **`100.000%`** on strict `d > 6` disjoint) on `ResNet-50`. Every clinical deployment on RTX 4060 should default to FP16 AMP.
3. **The Decisive Accuracy-Robustness-Throughput Pareto Trade-Off (`ResNet-50` vs. `ViT-B/16`):**
   - **Clean Throughput Winner (`ResNet-50`):** `2.55x–2.80x` faster FP16 inference (`840–894` vs `324–350 img/s` at `B=32`), `2.82x` faster 5-fold training (`234.8` vs `83.2 img/s`), `~2x` lower training VRAM (`1.73` vs `3.41 GB`), and slightly higher clean CV Macro-F1 (`98.69%` vs `98.24%`).
   - **Corruption Robustness Winner (`ViT-B/16`):** Under high-frequency `noisy` and directional `motion` artifacts, `ResNet-50`'s local `3x3` convolutional filters suffer catastrophic degradation (`-52.3 pp` on `noisy`, `-30.7 pp` on `motion`; `PSI = 1.42–1.99`, well above the `0.25` severe-drift threshold!), whereas `ViT-B/16`'s global `16x16` patch self-attention retains **`96.87%` F1 on `motion` (`+28.4 pp` over ResNet-50, `PSI=0.11`)** and **`84.93%` F1 on `noisy` (`+38.1 pp` over ResNet-50, `PSI=0.35`)**!
   - **Clinical Systems Prescription:** Use **`ResNet-50` (FP16, `B=32, N*=1`)** for high-throughput screening on clean, standardized scanner acquisitions, and route noisy/motion-artifacted scans (flagged via input SNR or confidence PSI `> 0.25`) to **`ViT-B/16` (FP16, `B=32, N*=1`)** for artifact-resilient triage.

---

## Section 5: Proposed Gate for Session 7 (Stage 6: Final Report, Master Traceability Tables & Presentation Slides)

All experimental stages (`Stages 0–5`) are now 100% complete with `26 / 26` passing unit/integrity tests and `19` publication-grade vector `.svg` figures. Please confirm to unlock **Session 7 (Stage 6)**:
1. **Final Deliverables Scope:** Generate (a) Master Traceability Tables mapping every reported number to its exact CSV/JSON source, (b) the comprehensive CSE 449 Final Technical Report (Markdown/IEEE-structured), and (c) Presentation Slide Deck / Speaker Outline.
2. **Bahbouh & Ahmad (2025) `RUE` / `ET_slope`:** Confirm leaving them omitted from the final report (per Hard Rule 6) unless you wish to provide the verbatim formulas now.

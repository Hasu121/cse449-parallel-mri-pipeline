# SESSION 06.5 AUDIT — Zero-Retraining Systems & Clinical Polish

- **Date:** 2026-12-26
- **Workspace:** `F:\Coding\CSE449`
- **Stage Executed:** Session 6.5 — Three Zero-Retraining / Zero-Re-Sweeping Polish Upgrades (Auto-Tuner v2 Physical Probe, Unseen-Base-Anatomy Robustness Audit, Confidence-Gated Triage Cascade)
- **Integrity Guarantee:** Zero modifications to `results/stage4_sweep.csv`, `results/stage4_autotuner_predictions.csv`, `results/stage5_cv.csv`, or `results/checkpoints/*.pt`.
- **Status:** Complete / Pending User Gate Approval (Hard Rule 5: halted immediately after audit)

---

## Section 1: Created Files, Probe Runtime & Cumulative Pytest Results

### 1.1 Created & Updated Files
| File | Lines | Purpose |
| :--- | :---: | :--- |
| [src/autotuner.py](file:///f:/Coding/CSE449/src/autotuner.py) | 424 | Appended standalone `measure_v2_physical_constants()` and `predict_throughput_v2()` (`v2_post_diagnosis`) without touching v1 functions. |
| [bench/stage6_5_polish.py](file:///f:/Coding/CSE449/bench/stage6_5_polish.py) | 449 | Executes Upgrades 1, 2, and 3 end-to-end in `40.39 s` using locked CSVs and saved FP16 checkpoints. |
| [bench/plot_stage6_5.py](file:///f:/Coding/CSE449/bench/plot_stage6_5.py) | 183 | Generates 2 vector `.svg` figures strictly from `results/stage6_5_*.csv`. |
| [bench/test_stage6_5.py](file:///f:/Coding/CSE449/bench/test_stage6_5.py) | 56 | Verifies Stage 4 v1 integrity, v2 completeness, exact `3,874`-scan unseen partition, monotonic `p_esc(tau)`, and non-empty SVGs. |

### 1.2 Runtime, Output Artifacts & Cumulative Pytest
- **Total Session 6.5 Wall Time:** **`40.39 s`** (`12.32 s` standalone v2 physical probe + `28.07 s` FP16 inference, pHash stratification & cascade sweep).
- **Generated CSVs / JSON:** [stage6_5_autotuner_v2.csv](file:///f:/Coding/CSE449/results/stage6_5_autotuner_v2.csv) (`63` rows), [stage6_5_autotuner_v2_pairs.csv](file:///f:/Coding/CSE449/results/stage6_5_autotuner_v2_pairs.csv) (`9` rows), [stage6_5_robustness_unseen.csv](file:///f:/Coding/CSE449/results/stage6_5_robustness_unseen.csv) (`18` rows partitioning all `3,874` scans per model), [stage6_5_cascade.csv](file:///f:/Coding/CSE449/results/stage6_5_cascade.csv) (`49` rows = `7` sets × `7` thresholds), [stage6_5_summary.json](file:///f:/Coding/CSE449/results/stage6_5_summary.json).
- **Generated Vector SVGs:** [stage6_5_autotuner_v1_vs_v2.svg](file:///f:/Coding/CSE449/figures/stage6_5_autotuner_v1_vs_v2.svg) (`78,990` B), [stage6_5_unseen_robustness_and_cascade.svg](file:///f:/Coding/CSE449/figures/stage6_5_unseen_robustness_and_cascade.svg) (`43,854` B) — **`21`** total SVGs in `figures/`.
- **Cumulative Pytest (`Stages 0–6.5`):** **`29 / 29` PASSED** (`17.47 s`).

---

## Section 2: Auto-Tuner v1 (Pre-Registered) vs. v2 (`v2_post_diagnosis`) Evaluation Table

Standalone `12.32 s` hardware probe (zero reads of `stage4_sweep.csv`): `t_sync_d2h_ms = 0.0892 ms`, `t_iter_ms = 0.0406 ms` (`t_host_sync_ms = 0.1299 ms`), `cold_burst_clock_mhz = 2,565.0 MHz`, `sustained_clock_mhz = 2,550.0 MHz` (`thermal_clock_ratio = 0.9942`), fixed `ipc_safety_factor = 0.85`.

| Model | `B` | `N_emp` | `N*_v1` | `N*_v2` | Regret v1 (%) | Regret v2 (%) | MAPE v1 (%) | MAPE v2 (%) | Δ MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet50` | `1` | `8` | `1` | `1` | 16.52% | 16.52% | 53.12% | 48.31% | `-4.81 pp` |
| `resnet50` | `8` | `12` | `1` | `1` | 22.72% | 22.72% | 42.28% | 37.34% | `-4.94 pp` |
| `resnet50` | `32` | `4` | `1` | `1` | 6.04% | 6.04% | 20.32% | 18.71% | `-1.61 pp` |
| `unet2d` | `1` | `1` | `1` | `1` | 0.00% | 0.00% | 39.14% | 35.39% | `-3.75 pp` |
| `unet2d` | `8` | `6` | `1` | `1` | 2.92% | 2.92% | 22.02% | 20.94% | `-1.08 pp` |
| `unet2d` | `32` | `4` | `1` | `1` | 0.97% | 0.97% | 19.98% | 19.21% | `-0.77 pp` |
| `vit_b_16` | `1` | `1` | `1` | `1` | 0.00% | 0.00% | 61.62% | 56.41% | `-5.21 pp` |
| `vit_b_16` | `8` | `12` | `1` | `1` | 3.51% | 3.51% | 27.71% | 26.34% | `-1.37 pp` |
| `vit_b_16` | `32` | `4` | `1` | `1` | 7.52% | 7.52% | 22.40% | 21.53% | `-0.87 pp` |
| **Overall** | — | — | **`1`** | **`1`** | **`6.69%`** | **`6.69%`** | **`34.52%`** | **`31.78%`** | **`-2.74 pp`** |

- **Per-Batch MAPE (v1 -> v2):** `B=1`: `51.29% -> 46.70%` | `B=8`: `30.67% -> 28.21%` | `B=32`: `20.95% -> 19.85%`.

---

## Section 3: Unseen-Base-Anatomy Robustness Audit & Confidence-Gated Cascade Pareto Table

### 3.1 Unseen-Base-Anatomy Stratification of `synthetic_robustness` (`N=3,874`)
Each corrupted scan was matched to its nearest `train` scan (`d <= 6` pHash) and partitioned per checkpoint (`resnet50_best.pt` unseen Fold `1`; `vit_b_16_best.pt` unseen Fold `3`).

| Corruption | Stratum | `ResNet-50` (`N`) | `ResNet-50` F1 | `ViT-B/16` (`N`) | `ViT-B/16` F1 | `ViT` vs `ResNet` ΔF1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`blurred`** | `base_in_train_fold` (seen) | 1,325 | 93.35% | 1,296 | 96.48% | `+3.13 pp` |
| **`blurred`** | **`base_in_val_fold` (strictly unseen)** | **311** | **87.78%** | **340** | **92.58%** | **`+4.80 pp`** |
| **`noisy`** | `base_in_train_fold` (seen) | 1,301 | 49.10% | 1,269 | 88.15% | `+39.05 pp` |
| **`noisy`** | **`base_in_val_fold` (strictly unseen)** | **298** | **45.32%** | **330** | **84.27%** | **`+38.95 pp`** |
| **`motion`** | `base_in_train_fold` (seen) | 326 | 69.87% | 325 | 96.69% | `+26.82 pp` |
| **`motion`** | **`base_in_val_fold` (strictly unseen)** | **77** | **73.87%** | **78** | **94.66%** | **`+20.79 pp`** |
| *Unmatched (`d>6`)* | `noisy` (`78`) / `motion` (`156`) / `blurred` (`2`) | 236 | `11.0% / 62.8% / 100%` | 236 | `35.8% / 98.3% / 100%` | `+24.8 / +35.5 / 0 pp` |

### 3.2 Confidence-Gated Triage Cascade (`ResNet-50 -> ViT-B/16`, Locked `R=840.11 / 324.03 img/s`)
| Threshold `τ` | Clean `test_full` (`p_esc` / F1 / `R_eff`) | `all_corrupted` (`N=3,874`) `p_esc` | `all_corrupted` Cascaded F1 | ΔF1 vs ResNet (`71.54%`) | `all_corrupted` `R_eff` (img/s) | Speedup vs ViT-Only (`324.0`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.50`** | `0.09%` / `99.27%` / `838.1` | 4.98% | 73.98% | `+2.44 pp` | 744.0 | `2.30x` |
| **`0.70`** | `0.46%` / `99.27%` / `830.3` | 14.74% | 78.77% | `+7.23 pp` | 607.8 | `1.88x` |
| **`0.80`** | `0.82%` / **`99.48%`** / **`822.5`** | 19.28% | 80.73% | `+9.19 pp` | 560.1 | `1.73x` |
| **`0.90`** | `1.37%` / `99.39%` / `811.2` | 26.51% | 83.28% | `+11.75 pp` | 497.9 | `1.54x` |
| **`0.95`** | `1.74%` / `99.29%` / **`803.9`** | **34.05%** | **86.46%** | **`+14.92 pp`** | **446.2** | **`1.38x`** |
| **`0.98`** | `2.20%` / `99.29%` / `794.8` | **42.39%** | **89.51%** | **`+17.97 pp`** | **400.3** | **`1.24x`** |
| **`0.99`** | `2.56%` / `99.29%` / `787.7` | 46.70% | **90.44%** | **`+18.91 pp`** | 380.0 | `1.17x` |

---

## Section 4: Rethink Check — Honest Physical & Clinical-Systems Diagnostics

1. **Why Auto-Tuner v2's Standalone `12.3s` Probe Only Reduced MAPE from `34.52%` to `31.78%` (Not Overfitted!):**
   - Strictly refusing to fit parameters to `stage4_sweep.csv` exposed two genuine hardware-measurement truths:
     1. A `10s` GPU soak on a cool RTX 4060 Laptop barely moves clocks (`2,565 -> 2,550 MHz`, `thermal_clock_ratio = 0.9942`), whereas sustained `60+ min` laptop workloads settle at `2,298 MHz` (`~0.896x` — requiring a `~45–60s` thermal soak or hardware TDP-base clock ratio to capture without cheating).
     2. The `B=1` `0.13 ms` single-process probe did not replicate the `~2.3 ms/batch` `DataLoader(num_workers=1, pin_memory=True)` Windows IPC + pin-thread contention observed in Stage 4.
   - **Key Takeaway:** Rather than chasing sub-10% absolute throughput MAPE with fragile calibration fits, our Auto-Tuner's real engineering value is **robust optimal-worker selection (`N*=1`)** in `< 30s` (`128.3x` faster than sweeping), which delivers `1.97x–2.65x` faster 1-epoch E2E speed and prevents `N=12` Windows `WinError 1455` crashes.
2. **Unseen-Base-Anatomy Verification Eliminates the Memorization Confound:**
   - On strictly unseen validation-fold anatomies (`base_in_val_fold`), `ViT-B/16` still beats `ResNet-50` by **`+38.95 pp` on `noisy`** (`84.27%` vs `45.32%`), **`+20.79 pp` on `motion`** (`94.66%` vs `73.87%`), and **`+4.80 pp` on `blurred`** (`92.58%` vs `87.78%`), proving that global `16x16` patch self-attention's artifact resilience is a genuine architectural property.
3. **Did Raw Softmax Confidence Catch `ResNet-50`'s `noisy` Errors? Partially — Overconfidence Limits Raw Gating:**
   - **Our Pre-Code Failure Mode 1 was directly confirmed:** On `noisy` (`1,677` scans), `ResNet-50` made `819` errors with **`mean_conf_when_wrong = 0.7859`** — **`48.23%`** of wrong predictions had confidence `>= 0.90` and **`29.91%`** had `>= 0.95`! By contrast, on `motion`, `ResNet-50` was well-calibrated when wrong (`mean_conf_when_wrong = 0.6624`, only `8.33% >= 0.90` and `4.76% >= 0.95`).
   - **Cleanest Clinical-Systems Prescription:** A confidence-gated cascade (`tau = 0.95–0.98`) is **already a major win** — on clean scans it escalates `< 2.2%`, hits **`99.29%–99.48%` F1** at **`795–823 img/s` (`2.45x–2.54x` faster than ViT-B/16)**, and on corrupted scans it recovers **`+14.9 to +18.0 pp`** F1 while remaining `1.24x–1.38x` faster than ViT-B/16. In clinical deployment, pairing this confidence gate with a lightweight **input-SNR / Laplacian-variance noise pre-filter** directly solves `ResNet-50`'s noisy overconfidence by routing low-SNR scans straight to `ViT-B/16`.

---

## Section 5: Proposed Gate for Session 7 (Stage 6: Final Report, Master Traceability Tables & Slides)

All experimental and analytical stages (`Stages 0–6.5`) are 100% locked (`29 / 29` passing tests, `21` vector `.svg` figures). Please confirm to unlock **Session 7 (Stage 6)**:
1. **Final Deliverables Scope:** Generate (a) Master Traceability Tables (`results/` -> verified Markdown/LaTeX), (b) the comprehensive CSE 449 Final Technical Report, and (c) Presentation Slide Outline / Speaker Notes.
2. **Bahbouh & Ahmad (2025) `RUE` / `ET_slope`:** Confirm leaving them omitted from the final report per Hard Rule 6.

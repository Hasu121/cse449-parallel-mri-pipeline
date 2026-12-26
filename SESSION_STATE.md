# SESSION_STATE.md — CSE 449 Group 14

- **Last Updated:** 2026-12-26 (Session 7 / Stage 6 — Project Closure)
- **Workspace Root:** `F:\Coding\CSE449`
- **Stage:** **PROJECT COMPLETE** (Sessions 0–7 / Stages 0–6 Finished & Verified)
- **Test Status:** **`32 / 32` cumulative `pytest` PASS** (`16.55s`, Stages 0–6)

## Complete Deliverables Inventory
- **Final Report & Presentation (`report/`):**
  - `report/CSE449_Group14_Final_Report.md` (`3,943` words, `172` lines, APA 7th citations, `10` embedded SVGs)
  - `report/MASTER_TRACEABILITY_TABLES.md` (`232` lines, auto-generated strictly from locked `results/*.csv` & `results/*.json` via `bench/build_traceability.py`)
  - `report/CSE449_Group14_Presentation_Script.md` (`12` slides, `2,006` words, verbatim speaker notes + Q&A defense sheet, all `21` SVGs mapped)
- **Core Code (`src/`, `cpp/`, `bench/`):** `src/{preprocess,metrics,models,shm_worker,pipeline,gpu_bench,autotuner,splits,explain}.py`, `cpp/{stb_image.h,preprocess_omp.cpp,build.ps1,preprocess_omp.exe}`, `bench/{harness,stage0_audit,stage1_cpu,stage2_pipeline,stage3_gpu,stage3_concurrency,stage4_sweep,stage5_train_eval,stage6_5_polish,build_traceability}.py`, `bench/plot_stage*.py`, `bench/test_stage*.py`
- **Locked Data & Checkpoints (`data/`, `results/`):** `data/manifest.csv` (`10,471` unique, MD5 `162e22c75320a6b7fa831766b4d54888`), `data/cv_folds.csv` (`3,000` `d<=6` clusters, `0` leaks), `data/test_stratification.csv` (`368` strict `d>6`), `results/checkpoints/{resnet50,vit_b_16}_best.pt`, `11` locked CSVs (`1,181`+ benchmark/eval rows), `21` vector `.svg` figures in `figures/`
- **Session Audits (`audits/`):** `SESSION_00_AUDIT.md` through `SESSION_07_AUDIT.md` (`9` audit files including `SESSION_06_5_AUDIT.md`)

## Locked Headline Findings (Local Native Windows 11 Workstation Only)
- **Stage 0:** `10,936 -> 10,471` MD5 dedup; `40.53% -> 18.62%` black-border crop; `97.47%` synthetic derivation; `66.30%` `test` `d<=6` near-dups (`368` strict `d>6`).
- **Stage 1 (L1 CPU):** P-core affinity rescues `+53.0%` Python GIL lock convoy (`3,859 -> 5,905 img/s` at `N=12`); C++/OpenMP `cpp_openmp_pure` hits `6,916.45` (`dynamic,16`, `7.98x`) / `7,085.69 img/s` (`guided`) at `N=20`.
- **Stage 2 (L2 Pipeline):** `custom_shm_ring` starts `3.87x` faster than `DataLoader` (`5.03s` vs `19.42s` at `N=6`, `2.18x` E2E); `cold_disk` shifts crossover to `N=2`.
- **Stage 3 (L3/L4 GPU):** `FP16` `2.50x–2.94x`; dual-stream `+12.7%`; `uint8` offload `+16.6%` (`3.51x` faster H2D); `L4a` WDDM hits silent PCIe paging cliff on `UNet2D B=32 K=3` (`4.9x` `p99` spike: `3,160.7` vs `L4b` `649.0 ms`).
- **Stage 4 & 6.5 (Auto-Tuner):** `29.88s` calibration (`128.3x` faster than 189-run sweep), selects `N*=1`, beats blind `N=8/12` by `1.97x–2.65x` E2E, prevents `WinError 1455` at `unet2d B=32 N=12`.
- **Stage 5 & 6.5 (Clinical):** 5-fold pHash-`GroupKFold` CV (`98.69%` / `98.24%`), lossless `FP16` (`99.91%–100%` agreement), `ViT-B/16` `+38.95 pp` (`noisy`) / `+20.79 pp` (`motion`) on strictly unseen anatomies, and `ResNet-50 -> ViT-B/16` cascade (`99.48%` clean F1 at `822.5 img/s`; `+14.9–18.0 pp` corrupted recovery at `400–446 img/s`).
- **Hard Rule 6:** Bahbouh & Ahmad (2025) `RUE`/`ET_slope` formally omitted; `NotImplementedError` hooks retained in `src/metrics.py`.

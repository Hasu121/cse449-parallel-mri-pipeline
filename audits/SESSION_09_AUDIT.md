# SESSION 09 AUDIT: Stage 9, Paper Metrics and Memory-Aware Tuner

**Date:** 2026-12-26

## 1. Files and Verification
- **Tests:** `python -m pytest bench -q`: 42 passed.
- **New:** `bench/stage9_{scaling,tuner,metrics}.py`, `bench/test_stage9.py`, `PROJECT_GUIDE.md`, `results/stage9_*.csv`.
- **Changed:** `src/metrics.py` (RUE and ET_slope replace the placeholders), `src/autotuner.py` (`plan_workers`, `available_commit_gb`), `src/denoise.py` (one new level), `bench/stage8_systems.py` (fixed to its two original levels), report, slides script, tables.
- **Source checked:** Bahbouh & Ahmad (2025), pages 6 and 8, read from the PDF the user supplied.

## 2. Results
| Check | Result |
| :--- | :--- |
| ET_slope up to 8 workers | Processes −14.1, threads −21.8, C++ −11.6 points per doubling |
| RUE compute, FP16, batch 32 | ResNet-50 11.9%, ViT-B/16 18.3%, U-Net 19.7% |
| Tuner with memory limit | All 3 choices ran; loss 16%, 21%, 0% |
| Old rule, same workload | 2 of 3 choices could not run |

## 3. Acceptance Matrix
| Requirement | Status |
| :--- | :--- |
| Formulas taken from the paper | Met; a test reproduces the Figure 3b slope |
| Choices saved before the sweep | Met, by timestamp |
| Failures logged | Met: 18 `ERROR` rows (8 and 12 workers) |
| PPSE, MBEPR and 1-to-5 scores | **Not done:** they need several nodes or subjective scoring |

## 4. Post-Run Rethink
- **Memory cause confirmed:** `WinError 1455` is now in a logged row (12 workers). The 8-worker failure has a truncated message, so its cause is likely but not recorded.
- **Limit too strict:** it allowed 5 workers and 6 ran, probably because of the 1 GB reserve and because Windows can grow its page file.
- **RUE peak is calculated,** using NVIDIA's published 4-to-1 ratio of FP16 tensor to FP32 speed for this architecture.
- **Two mistakes caught before reporting:** the FLOP counter skipped ViT attention, and "reserved" GPU memory carried over between runs.
- **C++ and pipeline slopes** use earlier sweeps, not the Session 9 curve.

## 5. Proposed Gate
Stop for user review. Open items: instructor agreement on scope, exported PDF and slides.

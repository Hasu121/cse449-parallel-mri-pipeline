# SESSION 08 AUDIT: Stage 8, Re-tests and Corrections

**Date:** 2026-12-26

## 1. Files and Verification
- **Tests:** `python -m pytest bench -q`: 39 passed (32 earlier, 7 new in `bench/test_stage8.py`).
- **New code:** `src/{denoise,workloads}.py`, `bench/stage8_{affinity,systems,ring,jobsize,oof}.py`, `bench/plot_stage8.py`.
- **Changed code:** `src/shm_worker.py` (accepts denoising levels), `bench/build_traceability.py` (two table groupings pooled different settings; Table 6 added), `bench/test_stage6_report.py` (23 figures).
- **Rewritten:** report, slides script, traceability tables. **New:** `README.md`, `requirements.txt`, two figures.
- **Untouched:** all earlier CSV files, figures, checkpoints and audits.

## 2. Results
| Check | Result |
| :--- | :--- |
| Processes, 20 workers | 7,730 images/s (earlier: 2,913) |
| P-core pinning, 12 threads | +48%, confirms the earlier finding |
| Stream overlap against pinned transfer | +4.6% (earlier +12.7%, against pageable) |
| Tuner on heavy CPU work | Within 1.4% of the best in 4 of 6 cases; 2 picks (12 workers) could not run |
| Ring at 20 workers, heavy denoising | 459 images/s; best `DataLoader` 313 |
| ViT-B/16 minus ResNet-50, noisy, same images | +43.2 points (95% interval 40.3 to 46.2) |
| Cascade, measured | 874 images/s clean, 455 corrupted |

## 3. Acceptance Matrix
| Requirement | Status |
| :--- | :--- |
| Append-only CSVs, failures logged | Met: 18 `ERROR` rows at 12 `DataLoader` workers |
| Tuner predictions saved before the sweep | Met, by timestamp |
| Threshold not chosen on test data | Met |
| Robustness on the same unseen images | Met: 3,502 of 3,874; 372 excluded because they have no clean unseen fold |
| Citation correct | Met for Bahbouh & Ahmad, by Crossref |
| RUE and ET_slope | **Not met:** formulas not verified |
| Segmentation accuracy, Swin-UNet, external data | **Not met:** disclosed in the report |

## 4. Post-Run Rethink
- **Start-up of 12 `DataLoader` workers:** `WinError 1455` was seen once in an unlogged first attempt. The logged rows record only "no progress for 300 s", so memory is the likely cause of those, not a proven one. All repeats of a level shared one process, so the 18 rows come from 2 failed launches.
- **Process scaling:** both the start barrier and the chunk size changed, so we cannot say which one removed the earlier slowdown.
- **An affinity run was discarded:** it timed workers that were still loading PyTorch. Its partial CSV was deleted and the test rewritten.
- **Cascade threshold:** it was chosen partly on corrupted images, so the corrupted score is slightly optimistic.
- **Not checked by Crossref:** Gustafson, Karp & Flatt, He, and Ronneberger entries.
- **Older figures** that show replaced results are listed in the slides script as not for presentation.

## 5. Proposed Gate
Stop for user review. Open items: read the Bahbouh & Ahmad PDF, confirm the scope change with the instructor, export the report and slides, then commit.

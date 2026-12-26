# Master Traceability Tables — CSE 449 Group 14

> Auto-generated strictly from locked local workstation `results/*.csv` and `results/*.json` files on disk (Intel Core i7-13700H 6P+8E/20T, 32 GB RAM, NVIDIA RTX 4060 Laptop 8 GB WDDM, Native Windows 11). Zero Colab/synthetic-probe numbers included.


---

## Table 0: Stage 0 — Dataset Acquisition, Integrity & Split Lock
- **Source:** `results/stage0_summary.json`, `data/manifest.csv`

| Metric | Verified Value | Notes / Key |
| :--- | ---: | ---: |
| Raw Discovered JPEGs | 10,936 | 5 folders x 4 classes |
| Exact MD5 Duplicates / Leaks Purged | 465 | 207 intra-train, 219 test, 39 blurred |
| Final Unique Corpus (`data/manifest.csv`) | 10,471 | MD5 `162e22c75320a6b7fa831766b4d54888` |
| Clean `train` Split | 5,505 | 4 classes (glioma, meningioma, no_tumor, pituitary) |
| Clean `test` Split | 1,092 | 0 exact MD5 overlap with train |
| `synthetic_robustness` Subtotal | 3,874 | 1,638 blurred + 1,677 noisy + 559 motion |
| Dead-Black Background (`<=10` Raw -> Crop) | 40.53% -> 18.62% | Delta: -21.90 pp |
| `synthetic_robustness` vs `train` (`d <= 8`) | 97.47% | 3,776 / 3,874 near-duplicates |
| Clean `test` vs `train` (`d <= 6`) | 66.30% | 724 / 1,092 near-duplicates (`368` strict `d > 6`) |

---

## Table 1: Stage 1 — L1 CPU Data Parallelism (`300 / 300` `OK`)
- **Source:** `results/stage1_cpu.csv`, `results/stage1_equivalence.json`
- **Baseline:** Python `serial` (`N=1`, `cv2.setNumThreads(1)`) = `1,723.83 img/s`

### 1A. Strong Scaling Summary (Unpinned, 31,413-image steady-state pass)
| Backend | N=1 (img/s) | Peak (img/s) | Self Speedup | Eff. | Karp-Flatt `e` | Startup at Peak |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `serial` | 1,723.83 | 1,723.83 (`N=1`) | 1.00x | 100.0% | 0.0000 | 0.000s |
| `threads` | 1,744.45 | 5,863.69 (`N=6`) | 3.36x | 56.0% | 0.1570 | 0.001s |
| `processes` | 1,177.86 | 4,460.15 (`N=6`) | 3.79x | 63.1% | 0.1169 | 1.723s |
| `cpp_openmp_e2e` | 698.51 | 5,551.56 (`N=20`) | 7.95x | 39.7% | 0.0798 | 0.383s |
| `cpp_openmp_pure` | 866.59 | 6,916.45 (`N=20`) | 7.98x | 39.9% | 0.0793 | 0.569s |

### 1B. P-Core Affinity, OpenMP Schedules (`N=20`), IPC Chunksize & Storage Tiers
| Diagnostic Config | Unpinned (img/s) | Measured (img/s) | Delta / Context |
| :--- | ---: | ---: | ---: |
| Affinity `threads` `N=6` | 5,863.69 | 6,076.66 | +3.6% |
| Affinity `threads` `N=12` | 3,859.06 | 5,905.15 | +53.0% |
| Affinity `processes` `N=6` | 4,460.15 | 4,640.27 | +4.0% |
| Affinity `processes` `N=12` | 3,823.84 | 3,652.03 | -4.5% |
| OpenMP `cpp_openmp_e2e` `N=20` `dynamic_64` | — | 5,498.43 | OpenMP schedule sweep |
| OpenMP `cpp_openmp_e2e` `N=20` `guided` | — | 5,571.73 | OpenMP schedule sweep |
| OpenMP `cpp_openmp_e2e` `N=20` `static` | — | 5,534.87 | OpenMP schedule sweep |
| OpenMP `cpp_openmp_pure` `N=20` `dynamic_64` | — | 6,874.88 | OpenMP schedule sweep |
| OpenMP `cpp_openmp_pure` `N=20` `guided` | — | 7,085.69 | OpenMP schedule sweep |
| OpenMP `cpp_openmp_pure` `N=20` `static` | — | 6,838.54 | OpenMP schedule sweep |
| IPC `processes` `N=6` `chunk=1` | — | 3,684.87 | Windows spawn IPC |
| IPC `processes` `N=6` `chunk=8` | — | 5,119.83 | Windows spawn IPC |
| IPC `processes` `N=6` `chunk=64` | — | 4,478.27 | Windows spawn IPC |
| Storage `cpp_openmp_e2e` `cold_disk` | — | 1,720.15 | N=1 |
| Storage `cpp_openmp_e2e` `os_page_cache` | — | 1,838.15 | N=1 |
| Storage `cpp_openmp_e2e` `ram_cached` | — | 1,910.85 | N=6 |
| Storage `processes` `cold_disk` | — | 3,834.49 | N=6 |
| Storage `processes` `os_page_cache` | — | 4,470.05 | N=6 |
| Storage `processes` `ram_cached` | — | 3,468.62 | N=6 |
| Storage `serial` `cold_disk` | — | 1,158.30 | N=1 |
| Storage `serial` `os_page_cache` | — | 1,404.99 | N=1 |
| Storage `serial` `ram_cached` | — | 1,700.18 | N=1 |
| Storage `threads` `cold_disk` | — | 2,965.56 | N=6 |
| Storage `threads` `os_page_cache` | — | 3,962.65 | N=6 |
| Storage `threads` `ram_cached` | — | 5,935.71 | N=6 |

---

## Table 2: Stage 2 — L2 Producer-Consumer Pipeline Parallelism (`141 / 141` `OK`)
- **Source:** `results/stage2_pipeline.csv`, `results/stage2_summary.json`

### 2A. Main L2 Scaling (`B=32`, FP16, `pin_memory=True`, `os_page_cache`)
| Model | Pipeline | N | Steady (img/s) | E2E (img/s) | Startup | GPU Idle% | p95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | `pytorch_dataloader` | 0 | 516.55 | 511.04 | 0.11s | 45.16% | 72.18 ms |
| `resnet50` | `pytorch_dataloader` | 1 | 880.87 | 534.25 | 3.40s | 4.09% | 41.63 ms |
| `resnet50` | `pytorch_dataloader` | 2 | 885.93 | 399.77 | 7.09s | 2.44% | 41.85 ms |
| `resnet50` | `pytorch_dataloader` | 6 | 912.05 | 210.84 | 19.42s | 2.21% | 38.55 ms |
| `resnet50` | `custom_shm_ring` | 1 | 851.12 | 538.44 | 3.37s | 6.99% | 42.93 ms |
| `resnet50` | `custom_shm_ring` | 2 | 854.78 | 513.00 | 3.92s | 7.36% | 41.95 ms |
| `resnet50` | `custom_shm_ring` | 6 | 856.45 | 459.49 | 5.03s | 7.56% | 40.52 ms |
| `vit_b_16` | `pytorch_dataloader` | 0 | 261.27 | 256.91 | 0.34s | 22.97% | 137.57 ms |
| `vit_b_16` | `pytorch_dataloader` | 1 | 329.82 | 262.41 | 3.84s | 0.94% | 109.40 ms |
| `vit_b_16` | `pytorch_dataloader` | 2 | 333.11 | 229.03 | 6.96s | 1.03% | 109.05 ms |
| `vit_b_16` | `pytorch_dataloader` | 6 | 346.54 | 153.78 | 19.22s | 0.91% | 105.19 ms |
| `vit_b_16` | `custom_shm_ring` | 1 | 316.27 | 261.11 | 3.66s | 2.98% | 112.68 ms |
| `vit_b_16` | `custom_shm_ring` | 2 | 321.17 | 255.40 | 4.23s | 2.63% | 111.81 ms |
| `vit_b_16` | `custom_shm_ring` | 6 | 328.07 | 249.05 | 5.03s | 2.83% | 110.99 ms |

### 2B. Queue Depth Back-Pressure (`K`) & Cold-Disk (`NO_BUFFERING`) Crossover (`ResNet-50`)
| Sub-Sweep Config | Steady (img/s) | Latency (p50/p95/p99) | Memory / Idle |
| :--- | ---: | ---: | ---: |
| Queue `custom_shm_ring` `K=2` (`N=2`) | 864.22 | 35.48 / 40.66 / 45.50 ms | 3691.5 MB RSS |
| Queue `custom_shm_ring` `K=8` (`N=2`) | 857.81 | 35.84 / 41.32 / 46.45 ms | 3999.4 MB RSS |
| Queue `custom_shm_ring` `K=16` (`N=2`) | 846.51 | 39.28 / 43.49 / 46.61 ms | 4351.7 MB RSS |
| Queue `pytorch_dataloader` `K=2` (`N=2`) | 901.07 | 36.62 / 38.67 / 41.52 ms | 3681.6 MB RSS |
| Queue `pytorch_dataloader` `K=8` (`N=2`) | 912.94 | 32.39 / 38.56 / 42.16 ms | 3705.6 MB RSS |
| Queue `pytorch_dataloader` `K=16` (`N=2`) | 906.93 | 33.09 / 38.95 / 43.84 ms | 3691.9 MB RSS |
| Storage `cold_disk` `unpinned` `N=0` | 508.74 | p95=74.76 ms | Idle=44.67% |
| Storage `cold_disk` `unpinned` `N=1` | 813.87 | p95=45.70 ms | Idle=9.72% |
| Storage `cold_disk` `unpinned` `N=2` | 867.95 | p95=42.94 ms | Idle=4.96% |
| Storage `cold_disk` `unpinned` `N=4` | 883.26 | p95=40.34 ms | Idle=4.99% |
| Storage `os_page_cache` `p_cores_only` `N=2` | 869.52 | p95=40.89 ms | Idle=5.07% |
| Storage `os_page_cache` `p_cores_only` `N=6` | 877.09 | p95=40.60 ms | Idle=5.00% |

---

## Table 3: Stage 3 — L3 GPU Parallelism (`138 / 138` `OK`) & L4 Single-GPU Concurrency (`162 / 162` `OK`)
- **Source:** `results/stage3_gpu.csv`, `results/stage3_concurrency.csv`

### 3A. L3a Batch Size & Precision Scaling (`FP32` IEEE SIMT vs. `FP16` Tensor Core)
| Model | B | FP32 (img/s) | FP16 (img/s) | FP16 Speedup | Alloc VRAM (FP32 / FP16) | FP16 Driver VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | 1 | 186.37 | 162.59 | 0.87x | 154.4 / 110.1 MB | 2284.5 MB |
| `resnet50` | 8 | 398.88 | 815.66 | 2.04x | 201.5 / 174.2 MB | 2310.6 MB |
| `resnet50` | 32 | 370.23 | 924.76 | 2.50x | 463.3 / 306.8 MB | 2495.2 MB |
| `resnet50` | 64 | 370.41 | 833.45 | 2.25x | 791.1 / 481.7 MB | 1908.0 MB |
| `vit_b_16` | 1 | 96.35 | 157.19 | 1.63x | 371.9 / 374.1 MB | 2524.5 MB |
| `vit_b_16` | 8 | 124.50 | 254.13 | 2.04x | 428.4 / 400.8 MB | 2358.5 MB |
| `vit_b_16` | 32 | 125.35 | 330.61 | 2.64x | 613.4 / 548.4 MB | 2524.7 MB |
| `vit_b_16` | 64 | 124.23 | 365.31 | 2.94x | 881.2 / 733.2 MB | 2498.1 MB |
| `unet2d` | 1 | 80.76 | 135.13 | 1.67x | 282.9 / 203.2 MB | 2251.4 MB |
| `unet2d` | 8 | 65.05 | 171.14 | 2.63x | 834.6 / 598.2 MB | 2250.1 MB |
| `unet2d` | 32 | 66.99 | 169.55 | 2.53x | 2858.5 / 1910.1 MB | 7857.5 MB |
| `unet2d` | 64 | 60.37 | 169.12 | 2.80x | 5559.6 / 3660.9 MB | 6618.7 MB |

### 3B. L3b Dual-Stream H2D Overlap & L3c GPU `uint8` Preprocessing Offload (`B=32, FP16`)
| Sub-Sweep | Model | Mode | Steady (img/s) | Mean H2D | p50 Batch |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `L3b_transfer_overlap` | `resnet50` | `blocking_pageable` | 880.92 | 2.202 ms | 38.00 ms |
| `L3b_transfer_overlap` | `resnet50` | `dual_stream_overlap` | 992.77 | 1.579 ms | 29.67 ms |
| `L3b_transfer_overlap` | `resnet50` | `pinned_default_stream` | 905.92 | 1.643 ms | 36.41 ms |
| `L3b_transfer_overlap` | `unet2d` | `blocking_pageable` | 170.30 | 2.601 ms | 181.07 ms |
| `L3b_transfer_overlap` | `unet2d` | `dual_stream_overlap` | 169.99 | 1.585 ms | 184.34 ms |
| `L3b_transfer_overlap` | `unet2d` | `pinned_default_stream` | 170.40 | 1.630 ms | 184.25 ms |
| `L3c_preprocess_offload` | `resnet50` | `cpu_fp32_norm_19mb` | 801.63 | 1.631 ms | 37.09 ms |
| `L3c_preprocess_offload` | `resnet50` | `gpu_uint8_offload_5mb` | 934.34 | 0.465 ms | 32.35 ms |
| `L3c_preprocess_offload` | `unet2d` | `cpu_fp32_norm_19mb` | 164.23 | 1.646 ms | 191.03 ms |
| `L3c_preprocess_offload` | `unet2d` | `gpu_uint8_offload_5mb` | 169.38 | 0.483 ms | 190.20 ms |

### 3C. L4a (Multi-Process WDDM) vs. L4b (Single-Process Multi-Stream Threads, `FP16`)
| Model | B | K | L4a Agg (img/s) | L4b Agg (img/s) | p99 Latency (L4a / L4b) | Driver VRAM (L4a / L4b) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | 1 | 1 | 191.30 | 143.62 | 8.1 / 11.9 ms | 1051 / 1142 MB |
| `resnet50` | 1 | 2 | 270.72 | 186.81 | 17.4 / 16.0 ms | 1277 / 1100 MB |
| `resnet50` | 1 | 3 | 255.78 | 221.31 | 29.6 / 22.3 ms | 1565 / 1134 MB |
| `resnet50` | 8 | 1 | 949.11 | 1,028.42 | 16.3 / 13.1 ms | 1087 / 1119 MB |
| `resnet50` | 8 | 2 | 922.61 | 1,166.76 | 20.8 / 20.4 ms | 1463 / 1224 MB |
| `resnet50` | 8 | 3 | 997.33 | 1,104.12 | 28.5 / 28.1 ms | 1685 / 1320 MB |
| `resnet50` | 32 | 1 | 913.04 | 846.04 | 40.0 / 40.3 ms | 1254 / 1287 MB |
| `resnet50` | 32 | 2 | 911.17 | 853.42 | 77.2 / 79.0 ms | 1695 / 1559 MB |
| `resnet50` | 32 | 3 | 907.87 | 868.50 | 113.4 / 122.4 ms | 2189 / 1824 MB |
| `vit_b_16` | 1 | 1 | 163.24 | 163.31 | 9.2 / 9.5 ms | 1298 / 1330 MB |
| `vit_b_16` | 1 | 2 | 186.73 | 193.26 | 16.1 / 14.6 ms | 1777 / 1361 MB |
| `vit_b_16` | 1 | 3 | 191.52 | 202.16 | 23.1 / 20.7 ms | 2272 / 1404 MB |
| `vit_b_16` | 8 | 1 | 263.99 | 271.43 | 33.9 / 35.0 ms | 1352 / 1384 MB |
| `vit_b_16` | 8 | 2 | 246.35 | 269.21 | 73.1 / 72.5 ms | 1979 / 1474 MB |
| `vit_b_16` | 8 | 3 | 249.31 | 264.62 | 111.3 / 112.0 ms | 2436 / 1559 MB |
| `vit_b_16` | 32 | 1 | 356.96 | 362.01 | 101.4 / 102.0 ms | 1531 / 1549 MB |
| `vit_b_16` | 32 | 2 | 328.86 | 333.21 | 215.6 / 220.9 ms | 2328 / 1821 MB |
| `vit_b_16` | 32 | 3 | 330.76 | 328.54 | 320.7 / 334.4 ms | 3066 / 2154 MB |
| `unet2d` | 1 | 1 | 158.71 | 154.08 | 8.4 / 8.2 ms | 1089 / 1132 MB |
| `unet2d` | 1 | 2 | 143.82 | 153.16 | 15.9 / 15.2 ms | 1422 / 1226 MB |
| `unet2d` | 1 | 3 | 146.60 | 155.21 | 23.2 / 23.3 ms | 1733 / 1291 MB |
| `unet2d` | 8 | 1 | 177.27 | 175.96 | 52.0 / 50.2 ms | 1557 / 1663 MB |
| `unet2d` | 8 | 2 | 166.84 | 171.45 | 104.6 / 106.5 ms | 2331 / 2363 MB |
| `unet2d` | 8 | 3 | 166.87 | 167.99 | 155.2 / 165.7 ms | 3101 / 2917 MB |
| `unet2d` | 32 | 1 | 172.44 | 177.36 | 202.3 / 202.9 ms | 3295 / 3351 MB |
| `unet2d` | 32 | 2 | 166.33 | 173.16 | 410.4 / 416.0 ms | 5833 / 5655 MB |
| `unet2d` | 32 | 3 | 117.66 | 170.37 | 3160.7 / 649.0 ms | 7911 / 7926 MB |

---

## Table 4: Stage 4 (189-Run Sweep) & Session 6.5 Auto-Tuner v1 vs. v2
- **Source:** `results/stage4_sweep.csv` (`186 OK`, `3 HOST_COMMIT_OOM` at `unet2d__B32__N12`), `results/stage4_autotuner_eval.csv`, `results/stage6_5_autotuner_v2_pairs.csv`
- **Calibration vs. Sweep Speedup:** `29.88s` vs. `3834.76s` = **`128.3x`** faster | **Overall MAPE:** v1 `34.52%` -> v2 `31.78%` | **Mean Regret:** `6.69%` | **Mean 1-Epoch E2E Speedup:** `1.97x` vs `N=8`, `2.65x` vs `N=12`

| Model | B | N* (v1=v2) | N_emp | Obs @ N* | Emp Peak | Regret | MAPE (v1 -> v2) | 1-Ep E2E vs N=8 / N=12 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | 1 | 1 | 8 | 124.44 | 149.06 | 16.52% | 53.13% -> 48.31% | 1.32x / 1.65x |
| `resnet50` | 8 | 1 | 12 | 676.74 | 875.72 | 22.72% | 42.28% -> 37.34% | 2.93x / 3.96x |
| `resnet50` | 32 | 1 | 4 | 840.11 | 894.08 | 6.04% | 20.32% -> 18.71% | 3.16x / 4.60x |
| `unet2d` | 1 | 1 | 1 | 126.92 | 126.92 | 0.00% | 39.14% -> 35.39% | 1.50x / 1.84x |
| `unet2d` | 8 | 1 | 6 | 161.71 | 166.58 | 2.92% | 22.02% -> 20.94% | 1.58x / 1.94x |
| `unet2d` | 32 | 1 | 4 | 165.19 | 166.80 | 0.97% | 19.98% -> 19.21% | 1.63x / N=12 OOM |
| `vit_b_16` | 1 | 1 | 1 | 141.28 | 141.28 | 0.00% | 61.62% -> 56.41% | 1.66x / 2.03x |
| `vit_b_16` | 8 | 1 | 12 | 255.04 | 264.32 | 3.51% | 27.71% -> 26.34% | 1.88x / 2.43x |
| `vit_b_16` | 32 | 1 | 4 | 324.03 | 350.38 | 7.52% | 22.40% -> 21.53% | 2.05x / 2.73x |

---

## Table 5: Stage 5 & Session 6.5 — Clinical Accuracy, Unseen Robustness & Triage Cascade
- **Source:** `results/stage5_cv.csv`, `results/stage5_test_eval.csv`, `results/stage5_robustness.csv`, `results/stage6_5_robustness_unseen.csv`, `results/stage6_5_cascade.csv`

### 5A. 5-Fold pHash-GroupKFold CV (`d <= 6`, `0` cross-fold leaks, `B=32, N=1, FP16 AMP`)
| Model | Val Macro-F1 (Mean ± Std) | 95% t-CI | Val ROC-AUC | 5-Fold Wall | Train IPS | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | 98.69% ± 0.19% | ±0.23% | 0.9995 | 542.0s | 234.8 img/s | 1728.0 MB |
| `vit_b_16` | 98.24% ± 0.25% | ±0.31% | 0.9992 | 1463.6s | 83.2 img/s | 3411.4 MB |

### 5B. Locked Test Evaluation (`test_full` vs. `test_disjoint_d6`) & FP32/FP16 Parity
| Model | Subset (N) | Precision | Macro-F1 | Accuracy | ROC-AUC | FP32-FP16 Agree |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | `test_full` (1092) | `fp32` | 99.27% | 99.36% | 0.99987 | 99.908% |
| `resnet50` | `test_disjoint_d6` (368) | `fp32` | 99.12% | 98.91% | 0.99997 | 100.000% |
| `resnet50` | `test_full` (1092) | `fp16` | 99.18% | 99.27% | 0.99987 | 99.908% |
| `resnet50` | `test_disjoint_d6` (368) | `fp16` | 99.12% | 98.91% | 0.99997 | 100.000% |
| `vit_b_16` | `test_full` (1092) | `fp32` | 98.89% | 98.99% | 0.99962 | 100.000% |
| `vit_b_16` | `test_disjoint_d6` (368) | `fp32` | 97.90% | 98.10% | 0.99907 | 100.000% |
| `vit_b_16` | `test_full` (1092) | `fp16` | 98.89% | 98.99% | 0.99962 | 100.000% |
| `vit_b_16` | `test_disjoint_d6` (368) | `fp16` | 97.90% | 98.10% | 0.99907 | 100.000% |

### 5C. Synthetic Corruption Sensitivity (Overall & Strictly Unseen `base_in_val_fold`) + PSI/JSD
| Model | Corruption (N) | All F1 | Δ vs Clean | Unseen Val-Base F1 | PSI (Conf) | JSD (Conf) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | `blurred` (1638) | 92.33% | -6.85 pp | 87.78% (N=311) | 0.2429 | 0.0355 |
| `resnet50` | `noisy` (1677) | 46.85% | -52.33 pp | 45.32% (N=298) | 1.4167 | 0.1657 |
| `resnet50` | `motion` (559) | 68.46% | -30.72 pp | 73.87% (N=77) | 1.9857 | 0.2390 |
| `vit_b_16` | `blurred` (1638) | 95.64% | -3.25 pp | 92.58% (N=340) | 0.1311 | 0.0147 |
| `vit_b_16` | `noisy` (1677) | 84.93% | -13.96 pp | 84.27% (N=330) | 0.3520 | 0.0321 |
| `vit_b_16` | `motion` (559) | 96.88% | -2.02 pp | 94.66% (N=78) | 0.1116 | 0.0120 |

### 5D. Confidence-Gated Clinical Triage Cascade (`ResNet-50 -> ViT-B/16`)
| τ | Clean Test (p_esc / F1 / R_eff) | Corrupt p_esc | Corrupt F1 | Δ vs ResNet | Corrupt R_eff | vs ViT-Only |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.09% / 99.27% / 838.1 | 4.98% | 73.98% | +2.44 pp | 744.0 img/s | 2.30x |
| 0.70 | 0.46% / 99.27% / 830.2 | 14.74% | 78.77% | +7.23 pp | 607.8 img/s | 1.88x |
| 0.80 | 0.82% / 99.48% / 822.5 | 19.28% | 80.73% | +9.19 pp | 560.1 img/s | 1.73x |
| 0.90 | 1.37% / 99.39% / 811.2 | 26.51% | 83.28% | +11.75 pp | 497.9 img/s | 1.54x |
| 0.95 | 1.74% / 99.29% / 803.9 | 34.05% | 86.46% | +14.92 pp | 446.2 img/s | 1.38x |
| 0.98 | 2.20% / 99.29% / 794.8 | 42.39% | 89.51% | +17.97 pp | 400.3 img/s | 1.24x |
| 0.99 | 2.56% / 99.29% / 787.7 | 46.70% | 90.44% | +18.91 pp | 380.0 img/s | 1.17x |

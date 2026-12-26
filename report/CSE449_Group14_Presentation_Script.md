# CSE 449 Group 14 — Presentation Deck Outline, Speaker Script & Q&A Defense

- **Title:** Four-Level Parallelism and Clinical Robustness in Deep Brain Tumor MRI Pipelines on Hybrid Windows Workstations
- **Presenters:** Hasnain Ashraf (`24241162`) & Shahed Parvez Kallol (`23101263`) — Group 14, CSE 449
- **Target Duration:** 12 Minutes (`12` slides, ~1 min/slide) + 3–5 Minutes Faculty Q&A
- **Priority Order:** L1–L4 Parallel Systems Engineering first (`Slides 1–8`), Clinical Pareto & Cascade Synthesis second (`Slides 9–12`).

---

## Slide-by-Slide Outline & Verbatim Speaker Notes

### Slide 1 — Title & Problem Motivation
- **Visuals:** System block diagram (`Disk -> L1 CPU -> L2 Ring/DataLoader -> L3 GPU FP16/Streams -> L4 Concurrency -> Clinical Triage`).
- **Bullets:**
  - Deep learning pipelines routinely underutilize GPUs due to unprofiled CPU, IPC, OS, and memory-tier bottlenecks.
  - Native Windows 11 hybrid workstation: Intel i7-13700H (`6P+8E/20T`), 32 GB RAM, NVIDIA RTX 4060 Laptop (8 GB WDDM).
  - Workload vehicle: 4-class Brain Tumor MRI (`ResNet-50`, `ViT-B/16`, `UNet2D`).
- **Speaker Notes:** "Good morning everyone. In CSE 449 Group 14, we used brain tumor MRI classification and segmentation as a controlled systems-benchmarking vehicle to dissect four levels of parallelism on a native Windows 11 hybrid workstation—an Intel i7-13700H with 6 Performance and 8 Efficiency cores paired with an 8 GB RTX 4060 Laptop GPU under WDDM. Our goal was to replace ad-hoc tuning heuristics like `num_workers=8` with rigorous measurement, custom parallel primitives, and an analytical auto-tuner."

### Slide 2 — Stage 0: Dataset Integrity, Cropping & pHash Leakage Audit
- **Visuals:** Summary callout box (`10,936 -> 10,471` MD5 dedup; `40.53% -> 18.62%` black-border crop; `97.47%` synthetic derivation; `66.30%` `test` `d <= 6` near-dups).
- **Bullets:**
  - Purged `465` exact MD5 duplicates/leaks -> `10,471` unique `224x224` scans (`5,505` train, `1,092` test, `3,874` synthetic).
  - Brain-contour cropping removes `-21.90 pp` dead-black border waste (`40.53% -> 18.62%` at grayscale `<= 10`).
  - `64`-bit pHash audit exposes `97.47%` synthetic derivation from `train` and `66.30%` near-duplicate leakage into `test` (`368` strict `d > 6` disjoint).
- **Speaker Notes:** "Before benchmarking a single kernel, we audited the dataset cryptographically and perceptually. Removing 465 exact MD5 leaks locked 10,471 unique scans, and brain-contour cropping cut dead-black borders from 40.53% down to 18.62%. Crucially, 64-bit pHash proved that 97.47% of the challenging folders are synthetic transforms of training images—so we strictly treat them as in-distribution corruption sensitivity, never external clinical validation."

### Slide 3 — L1 CPU Data Parallelism: Hybrid P+E Cores & OpenMP Scaling
- **Figures:** `../figures/stage1_strong_scaling.svg`, `../figures/stage1_pcore_vs_unpinned.svg`
- **Bullets:**
  - Python `serial` (`N=1`): `1,723.83 img/s`; `threads` peaks at `5,863.69 img/s` (`N=6`, `0.001s` startup) vs. `processes` `4,460.15 img/s` (`1.723s` startup).
  - **Hybrid GIL Lock-Convoy Discovery:** Unpinned `threads` collapses at `N=12` (`3,859.06 img/s`); P-core affinity (`0–11`) rescues **`+53.0%`** (`5,905.15 img/s`).
  - **C++/OpenMP (`N=20`):** `cpp_openmp_pure` hits **`6,916.45 img/s` (`7.98x`, `dynamic,16`)** and **`7,085.69 img/s` (`guided`)** using all 20 P+E threads.
- **Speaker Notes:** "At Level 1, OpenCV releases the GIL so Python threads beat Windows spawn processes up to N=6. Beyond N=6, unpinned threads spill onto slower Efficiency cores and suffer a GIL lock convoy—dropping to 3,859 images per second at N=12. Pinning threads to P-cores rescues +53.0%. Meanwhile, GIL-free C++/OpenMP scales across all 20 P+E threads to 7,085.69 images per second under guided scheduling."

### Slide 4 — L1 Diagnostics: Karp-Flatt `e`, Chunksize, Weak Scaling & Cold-Disk Stalls
- **Figures:** `../figures/stage1_karp_flatt_and_startup.svg`, `../figures/stage1_schedules_chunksize_storage.svg`, `../figures/stage1_weak_scaling.svg`
- **Bullets:**
  - Karp-Flatt serial fraction `e`: `0.0793` (`cpp_openmp_pure`) vs. `0.1570` (`threads`).
  - Windows `spawn` IPC optimal at `chunksize=8` (`5,119.83 img/s` vs. `3,684.87` at `chunk=1`).
  - Win32 `FILE_FLAG_NO_BUFFERING` (`cold_disk`) cuts `threads (N=6)` throughput `2.0x` (`5,935.71 -> 2,965.56 img/s`).
- **Speaker Notes:** "Our Level 1 diagnostics isolate three practical knobs: Karp-Flatt e confirms low serial overhead in OpenMP, chunksize=8 balances pipe contention and stragglers in Windows spawn IPC, and bypassing the OS page cache with Win32 NO_BUFFERING cuts multi-threaded throughput in half—motivating our Level 2 cold-disk crossover test."

### Slide 5 — L2 Pipeline Parallelism: Custom `SharedMemory` Ring vs. PyTorch `DataLoader`
- **Figures:** `../figures/stage2_throughput_and_gpu_idle.svg`, `../figures/stage2_stage_breakdown.svg`, `../figures/stage2_queue_depth_latency.svg`, `../figures/stage2_cold_disk_and_startup.svg`
- **Bullets:**
  - Overlapping CPU and GPU drops `ResNet-50` GPU idle from `45.16%` (`N=0`) to `4.09%` (`N=1`, `880.87 img/s`) and `ViT-B/16` from `22.97%` to `0.94%`.
  - **Custom `SharedMemory` Ring (`N=6`):** `5.03s` startup vs. `19.42s` `DataLoader` (**`3.87x` faster startup**, **`2.18x` faster E2E**: `459.5` vs. `210.8 img/s`).
  - Queue depth `K=2` beats `K=16` (`864.2` vs `846.5 img/s`, lower RSS/p95 due to LLC pressure); `cold_disk` shifts `ResNet-50` crossover from `N=1` to `N=2`.
- **Speaker Notes:** "At Level 2, a single worker already drops GPU idle below 5% on cached data. The surprise on Windows is spawn startup: PyTorch DataLoader workers each import CUDA DLLs, taking 19.4 seconds at N=6. Our pure-CPU SharedMemory ring buffer starts 3.87x faster in 5.0 seconds, delivering over 2x higher end-to-end throughput with zero leaked memory blocks."

### Slide 6 — L3 GPU Parallelism: 3-Model Taxonomy, FP16, Dual-Stream & `uint8` Offload
- **Figures:** `../figures/stage3_l3a_batch_precision.svg`, `../figures/stage3_l3b_l3c_overlap_offload.svg`
- **Bullets:**
  - Three-model regime: `ResNet-50` (compute/PCIe-sensitive, `924.8 img/s` `FP16` `2.50x`), `ViT-B/16` (attention-bound, `365.3 img/s` `2.94x`), `UNet2D` (VRAM/bandwidth-bound, `169.1 img/s` `2.80x`, `-34.2%` VRAM in `FP16`).
  - **L3b Dual-Stream Overlap:** `+12.7%` on `ResNet-50` (`880.9 -> 992.8 img/s`, `p50` `38.0 -> 29.7 ms`).
  - **L3c GPU `uint8` Offload (`4.82` vs `19.27 MB`):** Cuts H2D latency **`3.51x`** (`1.631 -> 0.465 ms`), boosting `ResNet-50` **`+16.6%`** (`934.3 img/s`).
- **Speaker Notes:** "At Level 3, FP16 Tensor Cores deliver 2.50x to 2.94x speedups across all three architectures and cut UNet2D's B=64 VRAM by 34.2%. For fast CNNs like ResNet-50, double-buffered dual CUDA streams add +12.7% and offloading uint8 normalization to the GPU cuts PCIe transfer time 3.51x for a +16.6% gain."

### Slide 7 — L4 Single-GPU Concurrency: Windows WDDM PCIe Paging Cliff
- **Figures:** `../figures/stage3_l4_throughput.svg`, `../figures/stage3_l4_latency_and_vram.svg`
- **Bullets:**
  - Single-process multi-stream `L4b` beats multi-process WDDM `L4a` by **`+26.5%`** on `ResNet-50 B=8 K=2` (`1,166.8` vs. `922.6 img/s`) and saves up to **`-912 MB`** VRAM on `ViT-B/16`.
  - **WDDM Paging Cliff (`UNet2D B=32 K=3`, `~7.91/8.19 GB`):** Instead of throwing OOM, Windows WDDM silently pages `L4a` across PCIe—crashing throughput **`-30.9%`** (`117.7` vs `170.4 img/s`) and exploding **`p99` latency `4.9x` (`3,160.7 ms` vs `649.0 ms`)**.
- **Speaker Notes:** "Level 4 exposed our most dramatic Windows GPU finding. Sharing one CUDA context via multi-stream threads consistently beats multi-process WDDM. Worse, when three UNet2D processes approach the 8 GB VRAM ceiling, Windows WDDM does not crash with an OOM—it silently pages across PCIe, causing a 4.9x p99 tail-latency explosion to 3.16 seconds."

### Slide 8 — Stage 4: 189-Run Sweep & Pre-Registered Analytical Auto-Tuner (v1 & v2)
- **Figures:** `../figures/stage4_sweep_curves.svg`, `../figures/stage4_e2e_vs_steady_tax.svg`, `../figures/stage4_autotuner_parity.svg`, `../figures/stage6_5_autotuner_v1_vs_v2.svg`
- **Bullets:**
  - Pre-registered `v1` calibrates in **`29.88s`** (**`128.3x` faster** than `3,835s` 189-run sweep) and locks `N*=1` across all 9 workloads.
  - Beats blind `N=8` by **`1.97x`** (`22.5s` startup saved) and `N=12` by **`2.65x`** (`36.4s` saved, up to `4.60x` on `ResNet-50 B=32`) while preventing deterministic `WinError 1455` host-commit crashes at `unet2d B=32 N=12`.
  - Honest residual diagnosis: `v1` MAPE `34.52%` -> `v2` (`12.3s` probe) `31.78%` due to multi-minute laptop thermal sag (`2,550 -> 2,298 MHz`) and `B=1` `DataLoader` IPC.
- **Speaker Notes:** "To unify Levels 1 through 4, we pre-registered an analytical stage-rate Auto-Tuner before running a 189-run full sweep. In under 30 seconds—128x faster than grid search—it selects N*=1, beating blind N=8 and N=12 by 2x to 4.6x in single-epoch E2E speed and completely avoiding the deterministic WinError 1455 virtual-commit crash we logged on UNet2D at N=12."

### Slide 9 — Stage 5: Leakage-Isolated 5-Fold CV & Clinically Lossless FP16 Parity
- **Figures:** `../figures/stage5_cv_and_test_metrics.svg`, `../figures/stage5_confusion_and_robustness.svg`
- **Bullets:**
  - 5-fold pHash-`GroupKFold` (`3,000` `d <= 6` clusters, `0` leaks): `ResNet-50` **`98.69% ± 0.19%`** (`9.0 min`), `ViT-B/16` **`98.24% ± 0.25%`** (`24.4 min`).
  - Strict `d > 6` disjoint `test` (`N=368`) exposes `-0.99 pp` inflation on `ViT-B/16` (`98.89% -> 97.90%`) and `94.3%` near-dup rate in `no_tumor`.
  - **FP32 vs. FP16 Parity:** **`100.000%`** agreement on `ViT-B/16`, **`99.908%`** (`1,091/1,092`, `100%` on `d > 6`) on `ResNet-50` -> FP16 speedup is clinically lossless.
- **Speaker Notes:** "Closing the clinical loop with our Auto-Tuner's B=32, N=1, FP16 config, both models exceed 98% Macro-F1 under strict zero-leakage pHash-GroupKFold. Most importantly, FP16 matches IEEE FP32 on 100% of ViT-B/16 and 99.91% of ResNet-50 test predictions—proving our 2.5x to 2.9x Tensor Core speedup costs zero diagnostic accuracy."

### Slide 10 — Architectural Robustness Trade-Off & Pure-PyTorch Explainability
- **Figures:** `../figures/stage5_explainability.svg`, `../figures/stage6_5_unseen_robustness_and_cascade.svg` (Panel A)
- **Bullets:**
  - Under synthetic `noisy` and `motion` corruptions, `ResNet-50` collapses (`46.85%` / `68.46%` F1, `PSI 1.42–1.99`) while `ViT-B/16` stays resilient (`84.93%` / `96.88%` F1, `PSI 0.11–0.35`).
  - **Unseen-Base-Anatomy Proof (`base_in_val_fold`):** `ViT-B/16` still wins by **`+38.95 pp` (`noisy`)** and **`+20.79 pp` (`motion`)** on strictly unseen anatomies.
  - Pure-PyTorch Grad-CAM vs. 12-layer Attention Rollout visualizes localized vs. global tumor attention on `d > 6` scans.
- **Speaker Notes:** "Here is the decisive clinical-systems trade-off: ResNet-50 is 2.6x faster, but its local 3x3 convolutions collapse under high-frequency noise and motion artifacts. ViT-B/16's global 16x16 patch attention beats ResNet-50 by +39 points on strictly unseen noisy anatomies and +21 points on unseen motion scans—proving this resilience is architectural, not memorization."

### Slide 11 — Confidence-Gated Clinical Triage Cascade (`ResNet-50 -> ViT-B/16`)
- **Figures:** `../figures/stage6_5_unseen_robustness_and_cascade.svg` (Panel B)
- **Bullets:**
  - Router: `if max_prob(ResNet-50) < tau -> escalate to ViT-B/16`.
  - **Clean `test_full` (`tau=0.80–0.98`):** Escalates `< 2.2%`, hits **`99.48%` F1** at **`822.5 img/s` (`2.54x` faster than ViT)**.
  - **Corrupted Scans (`tau=0.95–0.98`):** Recovers **`+14.9 to +18.0 pp`** (`86.5%–89.5%` F1) at **`400–446 img/s` (`1.24x–1.38x` vs ViT)**.
  - **Overconfidence Insight:** `48.2%` of wrong `ResNet-50` `noisy` predictions have confidence `>= 0.90` -> pair gate with an input-SNR pre-filter.
- **Speaker Notes:** "Rather than forcing a binary choice between ResNet-50's speed and ViT-B/16's robustness, our confidence-gated cascade runs ResNet-50 first and escalates uncertain scans to ViT-B/16. On clean scans it escalates under 2%, beats both standalone models at 99.48% F1, and runs 2.54x faster than ViT. Because CNNs can be overconfident under severe noise, pairing this gate with a lightweight input-SNR pre-filter is our recommended clinical deployment architecture."

### Slide 12 — Summary, Limitations & Reproducibility
- **Bullets:**
  - End-to-end 4-level synthesis: P-core affinity (`+53%`), `SharedMemory` ring (`3.87x` startup), FP16+dual-stream+`uint8` offload, `L4b` vs. WDDM cliff (`4.9x p99`), Auto-Tuner (`128x` faster, `2.65x` E2E), lossless FP16 & triage cascade.
  - Honest scope boundaries: Windows WDDM vs. Linux MPS; no non-overlapping external clinical cohort; Bahbouh & Ahmad `RUE`/`ET_slope` formally omitted per Hard Rule 6.
  - Reproducibility: `32 / 32` automated `pytest` checks passing across Stages 0–6; `21` vector SVGs; programmatic Master Traceability Tables.
- **Speaker Notes:** "To conclude, every claim in this study is backed by resumable CSV checkpoints, 21 vector figures, and 32 automated verification tests. Thank you, and we welcome your questions."

---

## Faculty Q&A Defense Sheet

1. **Q: Why did you omit `RUE` and `ET_slope` from Bahbouh & Ahmad (2025)?**  
   **A:** Under our zero-silent-assumption rule, we never fabricate unverified equations. Because the verbatim PDF equations were not locally available, we used universally standardized HPC metrics (Speedup, Efficiency, Karp-Flatt `e`, Gustafson scaling, GPU Idle%, p50/p95/p99, VRAM, and Regret) and retained explicit `NotImplementedError` hooks in `src/metrics.py` for drop-in extension.
2. **Q: Why did Auto-Tuner v1 and v2 both have ~32–35% MAPE, and why is it still useful?**  
   **A:** Two physical effects: a 10–30s cold calibration runs at 2,550 MHz boost clocks while 60-minute laptop sweeps settle to ~2,298 MHz thermal equilibrium (~15–20% sag), and `B=1` `DataLoader` incurs per-batch IPC/D2H sync overhead. Crucially, relative stage ordering is preserved—picking `N*=1` with `6.69%` mean steady-state regret, `1.97x–2.65x` faster E2E speed, and zero `WinError 1455` crashes.
3. **Q: Why didn't `UNet2D` fail with CUDA OOM at `B=32, K=3` in L4a?**  
   **A:** Windows WDDM virtualizes GPU memory into Shared System RAM across PCIe. Instead of raising a Linux-style CUDA OOM at 7.91/8.19 GB, WDDM silently pages activations over PCIe, degrading throughput `-30.9%` and spiking `p99` latency `4.9x` to `3,160.7 ms`.
4. **Q: Isn't `synthetic_robustness` leaked from `train`?**  
   **A:** Yes—our Stage 0 pHash audit proved `97.47%` derivation from `train`, so we never claim it as external clinical validation. Furthermore, in Session 6.5 we stratified `synthetic_robustness` by strictly unseen validation-fold base anatomies (`base_in_val_fold`) and confirmed `ViT-B/16`'s `+38.95 pp` (`noisy`) and `+20.79 pp` (`motion`) advantage holds identically on unseen anatomies.

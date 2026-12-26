---
name: rethink-and-verify
description: Enforce a mandatory 3-step Pre-Code Rethink Gate before writing code and a quantitative Post-Run Rethink Gate to flag anomalies instead of rationalizing them.
---

# Rethink & Verify Protocol

## 1. Pre-Code Rethink Gate (Mandatory Before Coding)
Before writing or running any benchmark, preprocessing, pipeline, or model script, explicitly document these 3 steps (in chat or a brief comment/design note):

1. **Hypothesis & Expected Bottleneck:**
   - State the expected limiting resource (Disk I/O, CPU decode/crop, IPC/shared-memory copy, PCIe H2D transfer, GPU compute, or VRAM capacity).
   - Provide a rough analytical bound from prior measured stage rates (e.g., `T_pipe >= max(T_cpu(N), T_h2d, T_gpu)` or Amdahl ceiling `S(N) <= 1 / (s + (1-s)/N)`).
2. **Two Concrete Failure Modes:**
   - Identify at least 2 machine- or domain-specific failure modes for this stage:
     - *Hardware/OS:* Laptop thermal throttling (>80°C), i7-13700H P/E-core straggler skew, Windows `spawn` startup dominating short runs, WDDM multi-process GPU serialization/VRAM bloat.
     - *Correctness/Data:* Thread oversubscription (OpenCV/PyTorch internal threads), shared-memory handle leaks or deadlocks, silent train/test near-duplicate leakage, OOM silently swallowed.
   - State the concrete guard/instrumentation built into the script for each failure mode.
3. **Exact Acceptance Test:**
   - Define binary Pass/Fail criteria *before* running:
     - Output equivalence (e.g., Python serial vs. threaded vs. multiprocessing bit-exact; C++/OpenMP within stated pixel MAE/PSNR tolerance).
     - Accounting invariants (every image processed exactly once, zero dropped/duplicated IDs, zero leaked shared-memory blocks).
     - Schema completeness (all expected `(config_key, repeat_id)` rows present, including explicit OOM/error rows).

## 2. Post-Run Rethink Gate (Mandatory After Every Run)
After executing any benchmark or experiment, audit the numbers before accepting them:

1. **Analytical Cross-Check:** Compare observed speedup, efficiency, throughput, and VRAM against Step 1 predictions and hardware limits (e.g., 6 physical P-cores, 8 GB VRAM, PCIe bandwidth).
2. **Flag Anomalies — Never Rationalize:**
   - Flag unexpected regressions (e.g., super-linear speedup caused by OS page-cache warming, flat scaling from oversubscription, sudden throughput drop from GPU clock throttling, suspiciously high accuracy from near-duplicate leakage).
   - If a number contradicts physics or prior measurements, mark it **ANOMALY** in `audits/SESSION_XX_AUDIT.md` Section 4 and propose a targeted diagnostic rather than explaining it away.
3. **Integrity Audit:** Confirm no Colab/synthetic numbers were merged, no completed CSV rows were overwritten, and every claim traces to a real CSV row.

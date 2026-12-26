# AGENTS.md — CSE 449 Group 14 Workspace Rules

## Project Context
- **Study:** Four-level parallel pipeline benchmark (L1 CPU, L2 Pipeline, L3 GPU, L4 Concurrency) using Brain Tumor MRI workloads (ResNet-50, ViT-B/16, U-Net; Swin-UNet optional).
- **Plan Source:** `cse-449-group-14-local-execution-plan-audit.md` (replaces Colab/Kaggle roadmap).
- **Machine:** Native Windows 11, Intel i7-13700H (6P+8E cores, 20T; P-core CPUs `0–11`, E-core CPUs `12–19`), 32 GB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, WDDM).
- **Toolchain:** Python 3.13.3, PyTorch 2.9.0+cu130 (CUDA 13.0), OpenCV 4.12.0, MinGW-W64 GCC 13.1.0 with OpenMP 4.5 (`-O3 -fopenmp -march=native`). No WSL, MPI, or `nvcc`.
- **Layout:** `data/raw/`, `src/`, `cpp/`, `bench/`, `results/`, `figures/`, `audits/`, `.agent/skills/`.

## Hard Rules (Non-Negotiable)
1. **One stage per session.** Never combine multiple roadmap stages into a single run.
2. **Never overwrite completed CSV rows.** Append or resume via `(config_key, repeat_id)` checkpointing only.
3. **Never mix hardware or synthetic probes with reported results.** Keep Colab/Kaggle numbers and synthetic probes strictly isolated from local real-dataset CSVs.
4. **Always log OOMs, errors, and thermal throttles.** Record failures as structured CSV rows; never hide, drop, or silently retry past them.
5. **Stop after every session audit.** Update `SESSION_STATE.md` (`<=80` lines), write `audits/SESSION_XX_AUDIT.md`, and halt for user approval before starting the next stage.
6. **Zero silent assumptions.** Verify formulas (e.g., Bahbouh & Ahmad 2025 `RUE`, `ET_slope`) and dataset splits before coding; flag contradictions explicitly.

## Skill Routing Table
Load the matching skill(s) before starting work:

| Skill | Path | Trigger / Purpose |
| :--- | :--- | :--- |
| `token-and-session-ops` | `.agent/skills/token-and-session-ops/SKILL.md` | Every session start/end; context budgeting, targeted reads, `SESSION_STATE.md`, and audit schema. |
| `rethink-and-verify` | `.agent/skills/rethink-and-verify/SKILL.md` | Before writing code (3-step Rethink Gate) and after every run (analytical anomaly audit). |
| `hpc-benchmark-standards` | `.agent/skills/hpc-benchmark-standards/SKILL.md` | Any timing, throughput, latency, VRAM, thermal, or CSV checkpointing benchmark code. |
| `parallel-architecture` | `.agent/skills/parallel-architecture/SKILL.md` | Windows `spawn` workers, thread caps, P-core affinity, L2 `SharedMemory` ring buffer, C++/OpenMP. |

## Session Protocol Summary
1. Read `SESSION_STATE.md` + only the active stage section of the plan audit.
2. Load required skill(s) from the table above.
3. Complete Pre-Code Rethink Gate before editing or running scripts.
4. Execute the single stage, run Post-Run Rethink Gate, update `SESSION_STATE.md`, write `audits/SESSION_XX_AUDIT.md`, and STOP.

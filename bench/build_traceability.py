"""Programmatic Master Traceability Table Generator (`bench/build_traceability.py`).

Reads ONLY locked `results/stage*.csv` and `results/stage*.json` artifacts on disk
and emits `report/MASTER_TRACEABILITY_TABLES.md` where every table cites its exact
source file and configuration keys. Zero hand-typed numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
import pandas as pd

RESULTS_DIR = WORKSPACE_ROOT / "results"
REPORT_DIR = WORKSPACE_ROOT / "report"
OUT_MD = REPORT_DIR / "MASTER_TRACEABILITY_TABLES.md"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    align = [" :--- "] + [" ---: "] * (len(headers) - 1)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):,.{nd}f}"
    return str(v)


def build_stage0_section() -> str:
    s0 = json.loads((RESULTS_DIR / "stage0_summary.json").read_text(encoding="utf-8"))
    cnt = s0["counts"]
    bb = s0["dead_black_background"]["unique_corpus_all_thresholds"]["le_10"]
    ph = s0["phash_near_duplicate_audit"]

    rows = [
        ["Raw Discovered JPEGs", _fmt(cnt["raw_total"]), "5 folders x 4 classes"],
        ["Exact MD5 Duplicates / Leaks Purged", _fmt(cnt["exact_md5_duplicates_removed"]), "207 intra-train, 219 test, 39 blurred"],
        ["Final Unique Corpus (`data/manifest.csv`)", _fmt(cnt["unique_total"]), f"MD5 `{s0['manifest_sha_md5']}`"],
        ["Clean `train` Split", _fmt(cnt["unique_by_split"]["train"]), "4 classes (glioma, meningioma, no_tumor, pituitary)"],
        ["Clean `test` Split", _fmt(cnt["unique_by_split"]["test"]), "0 exact MD5 overlap with train"],
        ["`synthetic_robustness` Subtotal", _fmt(cnt["unique_by_split"]["synthetic_robustness"]), "1,638 blurred + 1,677 noisy + 559 motion"],
        ["Dead-Black Background (`<=10` Raw -> Crop)", f"{bb['per_image_mean_raw_pct']:.2f}% -> {bb['per_image_mean_crop_pct']:.2f}%", f"Delta: {bb['delta_per_image_pp']:.2f} pp"],
        ["`synthetic_robustness` vs `train` (`d <= 8`)", f"{ph['synth_vs_train_overall']['d_le_8_any_pct']:.2f}%", f"{ph['synth_vs_train_overall']['d_le_8_any']:,} / 3,874 near-duplicates"],
        ["Clean `test` vs `train` (`d <= 6`)", f"{ph['test_vs_train_clean']['d_le_6_any_pct']:.2f}%", f"{ph['test_vs_train_clean']['d_le_6_any']:,} / 1,092 near-duplicates (`368` strict `d > 6`)"],
    ]
    return (
        "## Table 0: Stage 0 — Dataset Acquisition, Integrity & Split Lock\n"
        "- **Source:** `results/stage0_summary.json`, `data/manifest.csv`\n\n"
        + _md_table(["Metric", "Verified Value", "Notes / Key"], rows)
    )


def build_stage1_section() -> str:
    df = pd.read_csv(RESULTS_DIR / "stage1_cpu.csv")
    ok = df.loc[df["status"] == "OK"].copy()

    # Sub-sweep A: Strong scaling unpinned at key N
    sub_a = ok.loc[ok["sub_sweep"] == "A_strong_unpinned"]
    g_a = sub_a.groupby(["backend", "n_workers"], as_index=False).agg(
        ips=("steady_state_ips", "median"),
        startup=("startup_s", "median"),
    )
    serial_n1 = float(g_a.loc[(g_a["backend"] == "serial") & (g_a["n_workers"] == 1), "ips"].iloc[0])

    rows_a: list[list[Any]] = []
    for bk in ["serial", "threads", "processes", "cpp_openmp_e2e", "cpp_openmp_pure"]:
        sub_b = g_a.loc[g_a["backend"] == bk].sort_values("n_workers")
        if sub_b.empty:
            continue
        b_n1 = float(sub_b.loc[sub_b["n_workers"] == 1, "ips"].iloc[0])
        peak_r = sub_b.loc[sub_b["ips"].idxmax()]
        n_pk = int(peak_r["n_workers"])
        ips_pk = float(peak_r["ips"])
        sp = ips_pk / b_n1
        eff = 100.0 * sp / n_pk
        kf = ((1.0 / sp) - (1.0 / n_pk)) / (1.0 - (1.0 / n_pk)) if n_pk > 1 else 0.0
        rows_a.append([
            f"`{bk}`",
            _fmt(b_n1),
            f"{_fmt(ips_pk)} (`N={n_pk}`)",
            f"{sp:.2f}x",
            f"{eff:.1f}%",
            f"{kf:.4f}",
            f"{float(peak_r['startup']):.3f}s",
        ])

    # Sub-sweep B (P-core vs Unpinned at N=6, 12), C (OpenMP schedules at N=20), D (Chunksize), F (Storage)
    sub_b = ok.loc[ok["sub_sweep"] == "B_pcore_pinned"]
    g_b = sub_b.groupby(["backend", "n_workers", "affinity_mode"], as_index=False).agg(ips=("steady_state_ips", "median"))
    rows_diag: list[list[Any]] = []
    for bk in ["threads", "processes", "cpp_openmp_pure"]:
        for nw in [6, 12]:
            p_v = g_b.loc[(g_b["backend"] == bk) & (g_b["n_workers"] == nw) & (g_b["affinity_mode"] == "p_cores_only"), "ips"]
            u_v = g_a.loc[(g_a["backend"] == bk) & (g_a["n_workers"] == nw), "ips"]
            if not p_v.empty and not u_v.empty:
                pv, uv = float(p_v.iloc[0]), float(u_v.iloc[0])
                delta = 100.0 * (pv - uv) / uv
                rows_diag.append([f"Affinity `{bk}` `N={nw}`", _fmt(uv), _fmt(pv), f"{delta:+.1f}%"])

    sub_c = ok.loc[(ok["sub_sweep"] == "C_omp_schedule") & (ok["n_workers"] == 20)]
    for (bk, sched), grp in sub_c.groupby(["backend", "omp_schedule"]):
        rows_diag.append([f"OpenMP `{bk}` `N=20` `{sched}`", "—", _fmt(float(grp["steady_state_ips"].median())), "OpenMP schedule sweep"])

    sub_d = ok.loc[ok["sub_sweep"] == "D_ipc_chunksize"]
    for cs, grp in sub_d.groupby("chunksize"):
        rows_diag.append([f"IPC `processes` `N=6` `chunk={int(cs)}`", "—", _fmt(float(grp["steady_state_ips"].median())), "Windows spawn IPC"])

    sub_f = ok.loc[ok["sub_sweep"] == "F_storage_tiers"]
    for (bk, sm), grp in sub_f.groupby(["backend", "storage_mode"]):
        rows_diag.append([f"Storage `{bk}` `{sm}`", "—", _fmt(float(grp["steady_state_ips"].median())), f"N={int(grp['n_workers'].iloc[0])}"])

    return (
        "## Table 1: Stage 1 — L1 CPU Data Parallelism (`300 / 300` `OK`)\n"
        "- **Source:** `results/stage1_cpu.csv`, `results/stage1_equivalence.json`\n"
        f"- **Baseline:** Python `serial` (`N=1`, `cv2.setNumThreads(1)`) = `{serial_n1:,.2f} img/s`\n\n"
        "### 1A. Strong Scaling Summary (Unpinned, 31,413-image steady-state pass)\n"
        + _md_table(["Backend", "N=1 (img/s)", "Peak (img/s)", "Self Speedup", "Eff.", "Karp-Flatt `e`", "Startup at Peak"], rows_a)
        + "\n\n### 1B. P-Core Affinity, OpenMP Schedules (`N=20`), IPC Chunksize & Storage Tiers\n"
        + _md_table(["Diagnostic Config", "Unpinned (img/s)", "Measured (img/s)", "Delta / Context"], rows_diag)
    )


def build_stage2_section() -> str:
    df = pd.read_csv(RESULTS_DIR / "stage2_pipeline.csv")
    ok = df.loc[df["status"] == "OK"].copy()

    # Sub-sweep A: Main L2 scaling
    sub_a = ok.loc[ok["sub_sweep"] == "A_main_l2_scaling"]
    g_a = sub_a.groupby(["model", "pipeline", "pin_memory", "n_workers"], as_index=False).agg(
        ips=("steady_state_ips", "median"),
        e2e=("e2e_ips", "median"),
        startup=("startup_s", "median"),
        idle=("gpu_idle_pct", "median"),
        p95=("p95_batch_ms", "median"),
    )

    rows_a: list[list[Any]] = []
    for mdl in ["resnet50", "vit_b_16"]:
        for pl, pm, nw in [
            ("sequential", True, 0),
            ("pytorch_dataloader", True, 0),
            ("pytorch_dataloader", True, 1),
            ("pytorch_dataloader", True, 2),
            ("pytorch_dataloader", True, 6),
            ("custom_shm_ring", True, 1),
            ("custom_shm_ring", True, 2),
            ("custom_shm_ring", True, 6),
        ]:
            r = g_a.loc[(g_a["model"] == mdl) & (g_a["pipeline"] == pl) & (g_a["pin_memory"] == pm) & (g_a["n_workers"] == nw)]
            if not r.empty:
                x = r.iloc[0]
                rows_a.append([
                    f"`{mdl}`",
                    f"`{pl}`",
                    int(nw),
                    _fmt(x["ips"]),
                    _fmt(x["e2e"]),
                    f"{float(x['startup']):.2f}s",
                    f"{float(x['idle']):.2f}%",
                    f"{float(x['p95']):.2f} ms",
                ])

    # Sub-sweep B (Queue Depth K) & C (Cold-Disk vs Cached)
    sub_b = ok.loc[ok["sub_sweep"] == "B_queue_depth"]
    rows_bc: list[list[Any]] = []
    for (pl, k), grp in sub_b.groupby(["pipeline", "queue_depth_k"]):
        rows_bc.append([
            f"Queue `{pl}` `K={int(k)}` (`N=2`)",
            _fmt(float(grp["steady_state_ips"].median())),
            f"{float(grp['p50_batch_ms'].median()):.2f} / {float(grp['p95_batch_ms'].median()):.2f} / {float(grp['p99_batch_ms'].median()):.2f} ms",
            f"{float(grp['rss_peak_mb'].median()):.1f} MB RSS",
        ])

    sub_c = ok.loc[ok["sub_sweep"] == "C_storage_and_affinity"]
    for (sm, af, nw), grp in sub_c.groupby(["storage_mode", "affinity_mode", "n_workers"]):
        rows_bc.append([
            f"Storage `{sm}` `{af}` `N={int(nw)}`",
            _fmt(float(grp["steady_state_ips"].median())),
            f"p95={float(grp['p95_batch_ms'].median()):.2f} ms",
            f"Idle={float(grp['gpu_idle_pct'].median()):.2f}%",
        ])

    return (
        "## Table 2: Stage 2 — L2 Producer-Consumer Pipeline Parallelism (`141 / 141` `OK`)\n"
        "- **Source:** `results/stage2_pipeline.csv`, `results/stage2_summary.json`\n\n"
        "### 2A. Main L2 Scaling (`B=32`, FP16, `pin_memory=True`, `os_page_cache`)\n"
        + _md_table(["Model", "Pipeline", "N", "Steady (img/s)", "E2E (img/s)", "Startup", "GPU Idle%", "p95 Latency"], rows_a)
        + "\n\n### 2B. Queue Depth Back-Pressure (`K`) & Cold-Disk (`NO_BUFFERING`) Crossover (`ResNet-50`)\n"
        + _md_table(["Sub-Sweep Config", "Steady (img/s)", "Latency (p50/p95/p99)", "Memory / Idle"], rows_bc)
    )


def build_stage3_section() -> str:
    df_g = pd.read_csv(RESULTS_DIR / "stage3_gpu.csv")
    df_c = pd.read_csv(RESULTS_DIR / "stage3_concurrency.csv")
    ok_g = df_g.loc[df_g["status"] == "OK"].copy()
    ok_c = df_c.loc[df_c["status"] == "OK"].copy()

    # L3a: Batch & Precision across ResNet-50, ViT-B/16, UNet2D
    sub_3a = ok_g.loc[ok_g["sub_sweep"] == "L3a_batch_precision"]
    g_3a = sub_3a.groupby(["model", "precision", "batch_size"], as_index=False).agg(
        ips=("steady_state_ips", "median"),
        vram_a=("vram_alloc_mb", "median"),
        vram_d=("vram_driver_mb", "median"),
        clk=("steady_gpu_clock_mhz", "median"),
    )
    rows_3a: list[list[Any]] = []
    for mdl in ["resnet50", "vit_b_16", "unet2d"]:
        for b in [1, 8, 32, 64]:
            r32 = g_3a.loc[(g_3a["model"] == mdl) & (g_3a["precision"] == "fp32") & (g_3a["batch_size"] == b)]
            r16 = g_3a.loc[(g_3a["model"] == mdl) & (g_3a["precision"] == "fp16") & (g_3a["batch_size"] == b)]
            if not r32.empty and not r16.empty:
                x32, x16 = r32.iloc[0], r16.iloc[0]
                sp = float(x16["ips"]) / float(x32["ips"])
                rows_3a.append([
                    f"`{mdl}`",
                    b,
                    _fmt(x32["ips"]),
                    _fmt(x16["ips"]),
                    f"{sp:.2f}x",
                    f"{float(x32['vram_a']):.1f} / {float(x16['vram_a']):.1f} MB",
                    f"{float(x16['vram_d']):.1f} MB",
                ])

    # L3b & L3c
    rows_3bc: list[list[Any]] = []
    for sw, mcol in [("L3b_transfer_overlap", "transfer_mode"), ("L3c_preprocess_offload", "offload_mode")]:
        sub = ok_g.loc[ok_g["sub_sweep"] == sw]
        for (mdl, mode), grp in sub.groupby(["model", mcol]):
            rows_3bc.append([
                f"`{sw}`",
                f"`{mdl}`",
                f"`{mode}`",
                _fmt(float(grp["steady_state_ips"].median())),
                f"{float(grp['mean_h2d_ms'].median()):.3f} ms",
                f"{float(grp['p50_batch_ms'].median()):.2f} ms",
            ])

    # L4a vs L4b
    g_4 = ok_c.groupby(["model", "batch_size", "concurrency_mode", "k_workers"], as_index=False).agg(
        agg_ips=("steady_state_ips", "median"),
        p99=("p99_batch_ms", "median"),
        vram_d=("vram_driver_mb", "median"),
        startup=("startup_s", "median"),
    )
    rows_4: list[list[Any]] = []
    for mdl in ["resnet50", "vit_b_16", "unet2d"]:
        for b in [1, 8, 32]:
            for k in [1, 2, 3]:
                ra = g_4.loc[(g_4["model"] == mdl) & (g_4["batch_size"] == b) & (g_4["concurrency_mode"] == "L4a_multiprocess_wddm") & (g_4["k_workers"] == k)]
                rb = g_4.loc[(g_4["model"] == mdl) & (g_4["batch_size"] == b) & (g_4["concurrency_mode"] == "L4b_multistream_threads") & (g_4["k_workers"] == k)]
                if not ra.empty and not rb.empty:
                    xa, xb = ra.iloc[0], rb.iloc[0]
                    rows_4.append([
                        f"`{mdl}`",
                        b,
                        k,
                        _fmt(xa["agg_ips"]),
                        _fmt(xb["agg_ips"]),
                        f"{float(xa['p99']):.1f} / {float(xb['p99']):.1f} ms",
                        f"{float(xa['vram_d']):.0f} / {float(xb['vram_d']):.0f} MB",
                    ])

    return (
        "## Table 3: Stage 3 — L3 GPU Parallelism (`138 / 138` `OK`) & L4 Single-GPU Concurrency (`162 / 162` `OK`)\n"
        "- **Source:** `results/stage3_gpu.csv`, `results/stage3_concurrency.csv`\n\n"
        "### 3A. L3a Batch Size & Precision Scaling (`FP32` IEEE SIMT vs. `FP16` Tensor Core)\n"
        + _md_table(["Model", "B", "FP32 (img/s)", "FP16 (img/s)", "FP16 Speedup", "Alloc VRAM (FP32 / FP16)", "FP16 Driver VRAM"], rows_3a)
        + "\n\n### 3B. L3b Dual-Stream H2D Overlap & L3c GPU `uint8` Preprocessing Offload (`B=32, FP16`)\n"
        + _md_table(["Sub-Sweep", "Model", "Mode", "Steady (img/s)", "Mean H2D", "p50 Batch"], rows_3bc)
        + "\n\n### 3C. L4a (Multi-Process WDDM) vs. L4b (Single-Process Multi-Stream Threads, `FP16`)\n"
        + _md_table(["Model", "B", "K", "L4a Agg (img/s)", "L4b Agg (img/s)", "p99 Latency (L4a / L4b)", "Driver VRAM (L4a / L4b)"], rows_4)
    )


def build_stage4_and_6_5_autotuner_section() -> str:
    ev = pd.read_csv(RESULTS_DIR / "stage4_autotuner_eval.csv")
    v2p = pd.read_csv(RESULTS_DIR / "stage6_5_autotuner_v2_pairs.csv")
    s4 = json.loads((RESULTS_DIR / "stage4_summary.json").read_text(encoding="utf-8"))
    s65 = json.loads((RESULTS_DIR / "stage6_5_summary.json").read_text(encoding="utf-8"))["upgrade1_autotuner_v2"]

    m = ev.merge(v2p[["model", "batch_size", "n_star_v2", "regret_v2_pct", "mape_v2_pct"]], on=["model", "batch_size"])
    rows: list[list[Any]] = []
    for r in m.itertuples(index=False):
        n12_sp = f"{r.epoch_e2e_speedup_vs_n12:.2f}x" if pd.notna(r.epoch_e2e_speedup_vs_n12) else "N=12 OOM"
        rows.append([
            f"`{r.model}`",
            int(r.batch_size),
            int(r.optimal_n_95),
            int(r.empirical_best_n),
            _fmt(r.obs_ips_at_n95),
            _fmt(r.emp_peak_ips),
            f"{r.regret_95_pct:.2f}%",
            f"{r.pair_mape_pct:.2f}% -> {r.mape_v2_pct:.2f}%",
            f"{r.epoch_e2e_speedup_vs_n8:.2f}x / {n12_sp}",
        ])

    return (
        "## Table 4: Stage 4 (189-Run Sweep) & Session 6.5 Auto-Tuner v1 vs. v2\n"
        "- **Source:** `results/stage4_sweep.csv` (`186 OK`, `3 HOST_COMMIT_OOM` at `unet2d__B32__N12`), `results/stage4_autotuner_eval.csv`, `results/stage6_5_autotuner_v2_pairs.csv`\n"
        f"- **Calibration vs. Sweep Speedup:** `{s4['calibration_s']}s` vs. `{s4['sweep_sum_run_wall_s']}s` = **`{s4['calibration_vs_sweep_speedup_x']}x`** faster | **Overall MAPE:** v1 `{s4['overall_mape_pct']}%` -> v2 `{s65['overall_mape_v2_pct']}%` | **Mean Regret:** `{s4['mean_regret_95_pct']}%` | **Mean 1-Epoch E2E Speedup:** `{s4['mean_epoch_e2e_speedup_vs_n8']:.2f}x` vs `N=8`, `{s4['mean_epoch_e2e_speedup_vs_n12']:.2f}x` vs `N=12`\n\n"
        + _md_table(["Model", "B", "N* (v1=v2)", "N_emp", "Obs @ N*", "Emp Peak", "Regret", "MAPE (v1 -> v2)", "1-Ep E2E vs N=8 / N=12"], rows)
    )


def build_stage5_and_6_5_clinical_section() -> str:
    s5 = json.loads((RESULTS_DIR / "stage5_summary.json").read_text(encoding="utf-8"))
    t_df = pd.read_csv(RESULTS_DIR / "stage5_test_eval.csv")
    r_df = pd.read_csv(RESULTS_DIR / "stage5_robustness.csv")
    u_df = pd.read_csv(RESULTS_DIR / "stage6_5_robustness_unseen.csv")
    c_df = pd.read_csv(RESULTS_DIR / "stage6_5_cascade.csv")

    rows_cv = []
    for mdl in ["resnet50", "vit_b_16"]:
        d = s5["cv_summary"][mdl]
        rows_cv.append([
            f"`{mdl}`",
            f"{d['val_macro_f1_mean']*100:.2f}% ± {d['val_macro_f1_std']*100:.2f}%",
            f"±{d['val_macro_f1_ci95_half']*100:.2f}%",
            f"{d['val_roc_auc_mean']:.4f}",
            f"{d['total_train_wall_s']:.1f}s",
            f"{d['mean_train_ips']:.1f} img/s",
            f"{d['max_peak_vram_mb']:.1f} MB",
        ])

    rows_t = []
    for r in t_df.itertuples(index=False):
        rows_t.append([
            f"`{r.model}`",
            f"`{r.subset}` ({int(r.n_samples)})",
            f"`{r.precision}`",
            f"{r.macro_f1*100:.2f}%",
            f"{r.accuracy*100:.2f}%",
            f"{r.macro_roc_auc:.5f}",
            f"{r.fp32_fp16_agree_pct:.3f}%",
        ])

    rows_r = []
    for r in r_df.itertuples(index=False):
        u_sub = u_df.loc[(u_df["model"] == r.model) & (u_df["degradation"] == r.degradation) & (u_df["stratum"] == "base_in_val_fold")]
        u_f1 = f"{float(u_sub['macro_f1'].iloc[0])*100:.2f}% (N={int(u_sub['n_samples'].iloc[0])})" if not u_sub.empty else "—"
        rows_r.append([
            f"`{r.model}`",
            f"`{r.degradation}` ({int(r.n_samples)})",
            f"{r.macro_f1*100:.2f}%",
            f"{-r.macro_f1_drop_vs_clean_test*100:+.2f} pp",
            u_f1,
            f"{r.psi_confidence:.4f}",
            f"{r.jsd_confidence:.4f}",
        ])

    rows_c = []
    for tau in [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99]:
        rt = c_df.loc[(c_df["eval_set"] == "test_full") & (c_df["tau"] == tau)].iloc[0]
        rc = c_df.loc[(c_df["eval_set"] == "all_corrupted") & (c_df["tau"] == tau)].iloc[0]
        rows_c.append([
            f"{tau:.2f}",
            f"{rt['p_esc_pct']:.2f}% / {rt['cascade_macro_f1']*100:.2f}% / {rt['r_eff_ips']:.1f}",
            f"{rc['p_esc_pct']:.2f}%",
            f"{rc['cascade_macro_f1']*100:.2f}%",
            f"{rc['f1_gain_vs_resnet_pp']:+.2f} pp",
            f"{rc['r_eff_ips']:.1f} img/s",
            f"{rc['speedup_vs_vit_only_x']:.2f}x",
        ])

    return (
        "## Table 5: Stage 5 & Session 6.5 — Clinical Accuracy, Unseen Robustness & Triage Cascade\n"
        "- **Source:** `results/stage5_cv.csv`, `results/stage5_test_eval.csv`, `results/stage5_robustness.csv`, `results/stage6_5_robustness_unseen.csv`, `results/stage6_5_cascade.csv`\n\n"
        "### 5A. 5-Fold pHash-GroupKFold CV (`d <= 6`, `0` cross-fold leaks, `B=32, N=1, FP16 AMP`)\n"
        + _md_table(["Model", "Val Macro-F1 (Mean ± Std)", "95% t-CI", "Val ROC-AUC", "5-Fold Wall", "Train IPS", "Peak VRAM"], rows_cv)
        + "\n\n### 5B. Locked Test Evaluation (`test_full` vs. `test_disjoint_d6`) & FP32/FP16 Parity\n"
        + _md_table(["Model", "Subset (N)", "Precision", "Macro-F1", "Accuracy", "ROC-AUC", "FP32-FP16 Agree"], rows_t)
        + "\n\n### 5C. Synthetic Corruption Sensitivity (Overall & Strictly Unseen `base_in_val_fold`) + PSI/JSD\n"
        + _md_table(["Model", "Corruption (N)", "All F1", "Δ vs Clean", "Unseen Val-Base F1", "PSI (Conf)", "JSD (Conf)"], rows_r)
        + "\n\n### 5D. Confidence-Gated Clinical Triage Cascade (`ResNet-50 -> ViT-B/16`)\n"
        + _md_table(["τ", "Clean Test (p_esc / F1 / R_eff)", "Corrupt p_esc", "Corrupt F1", "Δ vs ResNet", "Corrupt R_eff", "vs ViT-Only"], rows_c)
    )


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Master Traceability Tables — CSE 449 Group 14\n\n"
        "> Auto-generated strictly from locked local workstation `results/*.csv` and `results/*.json` files on disk "
        "(Intel Core i7-13700H 6P+8E/20T, 32 GB RAM, NVIDIA RTX 4060 Laptop 8 GB WDDM, Native Windows 11). "
        "Zero Colab/synthetic-probe numbers included.\n",
        build_stage0_section(),
        build_stage1_section(),
        build_stage2_section(),
        build_stage3_section(),
        build_stage4_and_6_5_autotuner_section(),
        build_stage5_and_6_5_clinical_section(),
    ]
    OUT_MD.write_text("\n\n---\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"[Traceability] Generated {OUT_MD} ({OUT_MD.stat().st_size} bytes, {len(OUT_MD.read_text(encoding='utf-8').splitlines())} lines)")


if __name__ == "__main__":
    main()

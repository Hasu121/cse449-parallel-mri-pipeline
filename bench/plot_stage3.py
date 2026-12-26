"""Generate publication-grade vector SVG figures for Stage 3 strictly from `results/stage3_gpu.csv`
and `results/stage3_concurrency.csv`."""

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import summarize_repeats

GPU_CSV_PATH = WORKSPACE_ROOT / "results" / "stage3_gpu.csv"
CONC_CSV_PATH = WORKSPACE_ROOT / "results" / "stage3_concurrency.csv"
FIG_DIR = WORKSPACE_ROOT / "figures"

MODEL_TITLES = {
    "resnet50": "ResNet-50 (CNN)",
    "vit_b_16": "ViT-B/16 (Self-Attention)",
    "unet2d": "UNet2D (4-Stage Segmentation)",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "svg.fonttype": "none",
        }
    )


def _agg(df: pd.DataFrame, group_cols: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        st = summarize_repeats(grp[metric].astype(float).tolist())
        rec = {c: v for c, v in zip(group_cols, keys)}
        rec.update(st)
        rows.append(rec)
    return pd.DataFrame.from_records(rows)


def plot_l3a_batch_precision(df_gpu: pd.DataFrame) -> None:
    sub = df_gpu.loc[(df_gpu["sub_sweep"] == "L3a_batch_precision") & (df_gpu["status"] == "OK")].copy()
    oom_sub = df_gpu.loc[(df_gpu["sub_sweep"] == "L3a_batch_precision") & (df_gpu["status"] == "OOM")].copy()

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 7.8), constrained_layout=True)
    for col_idx, mdl in enumerate(["resnet50", "vit_b_16", "unet2d"]):
        m_sub = sub.loc[sub["model"] == mdl]
        ax_ips = axes[0, col_idx]
        ax_vram = axes[1, col_idx]

        for prec, col, mk, lbl in [
            ("fp16", "#2ca02c", "o", "FP16 (Tensor Core Autocast)"),
            ("fp32", "#1f77b4", "s", "FP32 (IEEE SIMT)"),
        ]:
            part = m_sub.loc[m_sub["precision"] == prec]
            if part.empty:
                continue
            g_ips = _agg(part, ["batch_size"], "steady_state_ips").sort_values("batch_size")
            g_vram = _agg(part, ["batch_size"], "vram_alloc_mb").sort_values("batch_size")

            x = g_ips["batch_size"].to_numpy()
            y = g_ips["median"].to_numpy()
            yerr = np.vstack([y - g_ips["q25"].to_numpy(), g_ips["q75"].to_numpy() - y])
            ax_ips.errorbar(x, y, yerr=yerr, marker=mk, linewidth=1.8, capsize=3, color=col, label=lbl)
            ax_vram.plot(g_vram["batch_size"], g_vram["median"], marker=mk, linewidth=1.8, color=col, label=lbl)

        # Mark any OOM batch sizes explicitly
        m_oom = oom_sub.loc[oom_sub["model"] == mdl]
        if not m_oom.empty:
            for row in m_oom[["precision", "batch_size"]].drop_duplicates().itertuples(index=False):
                ax_vram.axvline(row.batch_size, color="#d62728", linestyle="--", linewidth=1.3, label=f"OOM ({row.precision} B={row.batch_size})")

        ax_ips.set_title(f"{MODEL_TITLES[mdl]}: Throughput")
        ax_ips.set_xscale("log", base=2)
        ax_ips.set_xticks([1, 4, 8, 16, 32, 64])
        ax_ips.set_xticklabels(["1", "4", "8", "16", "32", "64"])
        ax_ips.set_xlabel("Batch Size (B)")
        if col_idx == 0:
            ax_ips.set_ylabel("Steady-State Throughput (img/s)")
        ax_ips.legend(loc="lower right")

        ax_vram.set_title(f"{MODEL_TITLES[mdl]}: Peak Allocated VRAM")
        ax_vram.set_xscale("log", base=2)
        ax_vram.set_xticks([1, 4, 8, 16, 32, 64])
        ax_vram.set_xticklabels(["1", "4", "8", "16", "32", "64"])
        ax_vram.set_xlabel("Batch Size (B)")
        if col_idx == 0:
            ax_vram.set_ylabel("Peak Allocated VRAM (MB)")
        ax_vram.legend(loc="upper left")

    fig.suptitle("Stage 3 (L3a GPU Parallelism): Batch Size & Precision Scaling Across CNN, Transformer & U-Net (RTX 4060 8GB)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage3_l3a_batch_precision.svg", format="svg")
    plt.close(fig)


def plot_l3b_and_l3c_overlap_offload(df_gpu: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), constrained_layout=True)

    # Panel A: L3b Transfer & Dual-Stream Overlap
    b_sub = df_gpu.loc[(df_gpu["sub_sweep"] == "L3b_transfer_overlap") & (df_gpu["status"] == "OK")].copy()
    b_agg = _agg(b_sub, ["model", "transfer_mode"], "steady_state_ips")

    t_modes = ["blocking_pageable", "pinned_default_stream", "dual_stream_overlap"]
    t_labels = ["Blocking Pageable\nH2D", "Pinned Async\n(Default Stream)", "Dual-Stream\nDouble-Buffered"]
    t_cols = ["#8c564b", "#1f77b4", "#2ca02c"]
    models_b = ["resnet50", "unet2d"]
    x_b = np.arange(len(models_b))
    w = 0.25

    for idx, (tm, tl, col) in enumerate(zip(t_modes, t_labels, t_cols)):
        vals, lo, hi = [], [], []
        for m in models_b:
            row = b_agg.loc[(b_agg["model"] == m) & (b_agg["transfer_mode"] == tm)]
            if row.empty:
                vals.append(0.0); lo.append(0.0); hi.append(0.0)
            else:
                med = float(row["median"].iloc[0])
                vals.append(med)
                lo.append(med - float(row["q25"].iloc[0]))
                hi.append(float(row["q75"].iloc[0]) - med)
        axes[0].bar(x_b + (idx - 1.0) * w, vals, width=w, yerr=np.vstack([lo, hi]), capsize=3, color=col, label=tl)

    axes[0].set_xticks(x_b)
    axes[0].set_xticklabels([MODEL_TITLES[m] for m in models_b])
    axes[0].set_ylabel("Steady-State Throughput (img/s)")
    axes[0].set_title("A. L3b: Host-to-Device Transfer & Dual-Stream Overlap (B=32, FP16)")
    axes[0].legend(loc="lower right")

    # Panel B: L3c CPU float32 Normalize (19.3 MB) vs GPU uint8 Offload (4.8 MB)
    c_sub = df_gpu.loc[(df_gpu["sub_sweep"] == "L3c_preprocess_offload") & (df_gpu["status"] == "OK")].copy()
    c_agg = _agg(c_sub, ["model", "offload_mode"], "steady_state_ips")

    o_modes = ["cpu_fp32_norm_19mb", "gpu_uint8_offload_5mb"]
    o_labels = ["CPU FP32 Normalize\n(19.3 MB/batch H2D)", "GPU uint8 Offload\n(4.8 MB/batch H2D, 4x Cut)"]
    o_cols = ["#ff7f0e", "#2ca02c"]
    w_c = 0.32

    for idx, (om, ol, col) in enumerate(zip(o_modes, o_labels, o_cols)):
        vals, lo, hi = [], [], []
        for m in models_b:
            row = c_agg.loc[(c_agg["model"] == m) & (c_agg["offload_mode"] == om)]
            if row.empty:
                vals.append(0.0); lo.append(0.0); hi.append(0.0)
            else:
                med = float(row["median"].iloc[0])
                vals.append(med)
                lo.append(med - float(row["q25"].iloc[0]))
                hi.append(float(row["q75"].iloc[0]) - med)
        axes[1].bar(x_b + (idx - 0.5) * w_c, vals, width=w_c, yerr=np.vstack([lo, hi]), capsize=3, color=col, label=ol)

    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels([MODEL_TITLES[m] for m in models_b])
    axes[1].set_ylabel("Steady-State Throughput (img/s)")
    axes[1].set_title("B. L3c: CPU Normalization vs. GPU uint8 Offloading (B=32, FP16)")
    axes[1].legend(loc="lower right")

    fig.suptitle("Stage 3 (L3b & L3c): Dual-Stream Copy/Compute Overlap & 4x PCIe Payload Offload", fontweight="bold")
    fig.savefig(FIG_DIR / "stage3_l3b_l3c_overlap_offload.svg", format="svg")
    plt.close(fig)


def plot_l4_concurrency(df_conc: pd.DataFrame) -> None:
    ok = df_conc.loc[df_conc["status"] == "OK"].copy()

    # Figure 3: L4a vs L4b Aggregate Throughput across K in {1, 2, 3} for B=1 and B=32 (2x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.6), constrained_layout=True)
    for row_idx, b_sz in enumerate([1, 32]):
        for col_idx, mdl in enumerate(["resnet50", "vit_b_16", "unet2d"]):
            ax = axes[row_idx, col_idx]
            part = ok.loc[(ok["model"] == mdl) & (ok["batch_size"] == b_sz)]
            for mode, col, ls, mk, lbl in [
                ("L4b_multistream_threads", "#2ca02c", "-", "o", "L4b: 1-Process Multi-Stream Threads"),
                ("L4a_multiprocess_wddm", "#d62728", "--", "s", "L4a: Multi-Process Isolated WDDM"),
            ]:
                mp_sub = part.loc[part["concurrency_mode"] == mode]
                if mp_sub.empty:
                    continue
                g = _agg(mp_sub, ["k_workers"], "steady_state_ips").sort_values("k_workers")
                x = g["k_workers"].to_numpy()
                y = g["median"].to_numpy()
                yerr = np.vstack([y - g["q25"].to_numpy(), g["q75"].to_numpy() - y])
                ax.errorbar(x, y, yerr=yerr, linestyle=ls, marker=mk, linewidth=1.8, capsize=3, color=col, label=lbl)

            ax.set_title(f"{MODEL_TITLES[mdl]} (B={b_sz}, FP16)")
            ax.set_xticks([1, 2, 3])
            ax.set_xlabel("Concurrent Workers / Streams (K)")
            if col_idx == 0:
                ax.set_ylabel("Aggregate Throughput (img/s)")
            ax.legend(fontsize=8)

    fig.suptitle("Stage 3 (L4 Concurrency): Windows WDDM Multi-Process (L4a) vs. Shared-Context Multi-Stream (L4b) Throughput", fontweight="bold")
    fig.savefig(FIG_DIR / "stage3_l4_throughput.svg", format="svg")
    plt.close(fig)

    # Figure 4: p95 Batch Latency & System Driver VRAM Scaling across K in {1, 2, 3} (B=8 & B=32)
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.0, 7.6), constrained_layout=True)
    for col_idx, mdl in enumerate(["resnet50", "vit_b_16", "unet2d"]):
        ax_lat = axes2[0, col_idx]
        ax_mem = axes2[1, col_idx]
        part32 = ok.loc[(ok["model"] == mdl) & (ok["batch_size"] == 32)]
        for mode, col, ls, mk, lbl in [
            ("L4b_multistream_threads", "#2ca02c", "-", "o", "L4b Multi-Stream (1 Context)"),
            ("L4a_multiprocess_wddm", "#d62728", "--", "s", "L4a Multi-Process (K WDDM Contexts)"),
        ]:
            mp_sub = part32.loc[part32["concurrency_mode"] == mode]
            if mp_sub.empty:
                continue
            g_p95 = _agg(mp_sub, ["k_workers"], "p95_batch_ms").sort_values("k_workers")
            g_vram = _agg(mp_sub, ["k_workers"], "vram_driver_mb").sort_values("k_workers")
            ax_lat.plot(g_p95["k_workers"], g_p95["median"], linestyle=ls, marker=mk, linewidth=1.8, color=col, label=f"{lbl} p95")
            ax_mem.plot(g_vram["k_workers"], g_vram["median"], linestyle=ls, marker=mk, linewidth=1.8, color=col, label=lbl)

        ax_lat.set_title(f"{MODEL_TITLES[mdl]}: p95 Batch Latency (B=32)")
        ax_lat.set_xticks([1, 2, 3])
        ax_lat.set_xlabel("Concurrent Workers (K)")
        if col_idx == 0:
            ax_lat.set_ylabel("p95 Per-Batch Latency (ms)")
        ax_lat.legend(fontsize=8)

        ax_mem.set_title(f"{MODEL_TITLES[mdl]}: System Driver VRAM (B=32)")
        ax_mem.set_xticks([1, 2, 3])
        ax_mem.set_xlabel("Concurrent Workers (K)")
        if col_idx == 0:
            ax_mem.set_ylabel("NVML Driver Used VRAM (MB)")
        ax_mem.legend(fontsize=8)

    fig2.suptitle("Stage 3 (L4 Concurrency): Tail Latency Contention & Windows WDDM Per-Process Context VRAM Bloat", fontweight="bold")
    fig2.savefig(FIG_DIR / "stage3_l4_latency_and_vram.svg", format="svg")
    plt.close(fig2)


def generate_all_stage3_figures() -> list[Path]:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_gpu = pd.read_csv(GPU_CSV_PATH)
    df_conc = pd.read_csv(CONC_CSV_PATH)
    plot_l3a_batch_precision(df_gpu)
    plot_l3b_and_l3c_overlap_offload(df_gpu)
    plot_l4_concurrency(df_conc)
    created = sorted(FIG_DIR.glob("stage3_*.svg"))
    print(f"[Plot] Generated {len(created)} vector SVG figures in {FIG_DIR}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return created


if __name__ == "__main__":
    generate_all_stage3_figures()

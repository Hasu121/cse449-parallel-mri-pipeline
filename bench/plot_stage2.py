"""Generate publication-grade vector SVG figures for Stage 2 strictly from `results/stage2_pipeline.csv`."""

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

CSV_PATH = WORKSPACE_ROOT / "results" / "stage2_pipeline.csv"
FIG_DIR = WORKSPACE_ROOT / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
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


def plot_throughput_and_gpu_idle(df: pd.DataFrame) -> None:
    sub = df.loc[(df["sub_sweep"] == "A_main_l2_scaling") & (df["status"] == "OK")].copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)
    models = [("resnet50", "ResNet-50 (B=32, FP16 — Fast GPU Consumer)"), ("vit_b_16", "ViT-B/16 (B=32, FP16 — Heavy Self-Attention Consumer)")]

    for col_idx, (mdl, title_lbl) in enumerate(models):
        m_sub = sub.loc[sub["model"] == mdl]
        ax_ips = axes[0, col_idx]
        ax_idle = axes[1, col_idx]

        # 1. Sequential N=0
        seq_ips = _agg(m_sub.loc[m_sub["pipeline"] == "sequential"], ["n_workers"], "steady_state_ips")
        seq_idle = _agg(m_sub.loc[m_sub["pipeline"] == "sequential"], ["n_workers"], "gpu_idle_pct")
        if not seq_ips.empty:
            ax_ips.scatter([0], seq_ips["median"], marker="D", s=65, color="#222222", zorder=6, label="Sequential (N=0, pin=False)")
            ax_idle.scatter([0], seq_idle["median"], marker="D", s=65, color="#222222", zorder=6, label="Sequential (N=0, pin=False)")

        # 2. PyTorch DataLoader (pin=True)
        dl_p1 = m_sub.loc[(m_sub["pipeline"] == "pytorch_dataloader") & (m_sub["pin_memory"] == True)]  # noqa: E712
        g_ips = _agg(dl_p1, ["n_workers"], "steady_state_ips").sort_values("n_workers")
        g_idle = _agg(dl_p1, ["n_workers"], "gpu_idle_pct").sort_values("n_workers")
        if not g_ips.empty:
            x = g_ips["n_workers"].to_numpy()
            y = g_ips["median"].to_numpy()
            yerr = np.vstack([y - g_ips["q25"].to_numpy(), g_ips["q75"].to_numpy() - y])
            ax_ips.errorbar(x, y, yerr=yerr, marker="o", linewidth=1.9, capsize=3, color="#1f77b4", label="PyTorch DataLoader (pin=True)")
            ax_idle.plot(g_idle["n_workers"], g_idle["median"], marker="o", linewidth=1.9, color="#1f77b4", label="PyTorch DataLoader (pin=True)")

        # 3. PyTorch DataLoader (pin=False at N=0, 2)
        dl_p0 = m_sub.loc[(m_sub["pipeline"] == "pytorch_dataloader") & (m_sub["pin_memory"] == False)]  # noqa: E712
        g0_ips = _agg(dl_p0, ["n_workers"], "steady_state_ips").sort_values("n_workers")
        g0_idle = _agg(dl_p0, ["n_workers"], "gpu_idle_pct").sort_values("n_workers")
        if not g0_ips.empty:
            ax_ips.plot(g0_ips["n_workers"], g0_ips["median"], marker="^", linestyle="--", linewidth=1.5, color="#17becf", label="PyTorch DataLoader (pin=False)")
            ax_idle.plot(g0_idle["n_workers"], g0_idle["median"], marker="^", linestyle="--", linewidth=1.5, color="#17becf", label="PyTorch DataLoader (pin=False)")

        # 4. Custom SharedMemory Ring (K=4, pin=True)
        shm_p1 = m_sub.loc[(m_sub["pipeline"] == "custom_shm_ring") & (m_sub["pin_memory"] == True)]  # noqa: E712
        s_ips = _agg(shm_p1, ["n_workers"], "steady_state_ips").sort_values("n_workers")
        s_idle = _agg(shm_p1, ["n_workers"], "gpu_idle_pct").sort_values("n_workers")
        if not s_ips.empty:
            sx = s_ips["n_workers"].to_numpy()
            sy = s_ips["median"].to_numpy()
            syerr = np.vstack([sy - s_ips["q25"].to_numpy(), s_ips["q75"].to_numpy() - sy])
            ax_ips.errorbar(sx, sy, yerr=syerr, marker="s", linewidth=1.9, capsize=3, color="#2ca02c", label="Custom SharedMemory Ring (K=4, pin=True)")
            ax_idle.plot(s_idle["n_workers"], s_idle["median"], marker="s", linewidth=1.9, color="#2ca02c", label="Custom SharedMemory Ring (K=4, pin=True)")

        # 5. Custom SharedMemory Ring (N=2, pin=False)
        shm_p0 = m_sub.loc[(m_sub["pipeline"] == "custom_shm_ring") & (m_sub["pin_memory"] == False)]  # noqa: E712
        if not shm_p0.empty:
            sp0_ips = _agg(shm_p0, ["n_workers"], "steady_state_ips")
            sp0_idle = _agg(shm_p0, ["n_workers"], "gpu_idle_pct")
            ax_ips.scatter(sp0_ips["n_workers"], sp0_ips["median"], marker="P", s=70, color="#ff7f0e", zorder=6, label="Custom Shm Ring (N=2, pin=False)")
            ax_idle.scatter(sp0_idle["n_workers"], sp0_idle["median"], marker="P", s=70, color="#ff7f0e", zorder=6, label="Custom Shm Ring (N=2, pin=False)")

        ax_ips.set_title(title_lbl)
        ax_ips.set_xlabel("Producer Workers (N)")
        ax_ips.set_ylabel("Steady-State Throughput (img/s)")
        ax_ips.set_xticks([0, 1, 2, 4, 6, 8])
        ax_ips.legend(loc="lower right")

        ax_idle.set_title(f"{mdl}: GPU Data-Stall Idle Share (%)")
        ax_idle.set_xlabel("Producer Workers (N)")
        ax_idle.set_ylabel("GPU Idle Share (%)")
        ax_idle.set_xticks([0, 1, 2, 4, 6, 8])
        ax_idle.set_ylim(-2, 70)
        ax_idle.legend(loc="upper right")

    fig.suptitle("Stage 2 (L2 Pipeline Parallelism): Producer-Consumer Throughput & GPU Data-Stall Crossover (5,505 Train Scans)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage2_throughput_and_gpu_idle.svg", format="svg")
    plt.close(fig)


def plot_stage_breakdown(df: pd.DataFrame) -> None:
    sub = df.loc[(df["sub_sweep"] == "A_main_l2_scaling") & (df["status"] == "OK")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), constrained_layout=True)

    configs_order = [
        ("sequential", False, 0, "Seq\nN=0"),
        ("pytorch_dataloader", True, 0, "DL(pin)\nN=0"),
        ("pytorch_dataloader", True, 1, "DL(pin)\nN=1"),
        ("custom_shm_ring", True, 1, "Shm(pin)\nN=1"),
        ("pytorch_dataloader", False, 2, "DL(unpin)\nN=2"),
        ("pytorch_dataloader", True, 2, "DL(pin)\nN=2"),
        ("custom_shm_ring", True, 2, "Shm(pin)\nN=2"),
        ("custom_shm_ring", True, 6, "Shm(pin)\nN=6"),
    ]

    for idx, (mdl, title) in enumerate([("resnet50", "A. ResNet-50 Per-Batch Time Breakdown (B=32)"), ("vit_b_16", "B. ViT-B/16 Per-Batch Time Breakdown (B=32)")]):
        ax = axes[idx]
        m_sub = sub.loc[sub["model"] == mdl]
        labels, q_vals, h_vals, g_vals = [], [], [], []
        for pipe, pin, nw, lbl in configs_order:
            part = m_sub.loc[(m_sub["pipeline"] == pipe) & (m_sub["pin_memory"] == pin) & (m_sub["n_workers"] == nw)]
            if part.empty:
                continue
            labels.append(lbl)
            q_vals.append(summarize_repeats(part["mean_queue_wait_ms"].tolist())["median"])
            h_vals.append(summarize_repeats(part["mean_h2d_ms"].tolist())["median"])
            g_vals.append(summarize_repeats(part["mean_gpu_ms"].tolist())["median"])

        x = np.arange(len(labels))
        q_arr = np.array(q_vals)
        h_arr = np.array(h_vals)
        g_arr = np.array(g_vals)

        ax.bar(x, g_arr, width=0.58, color="#2ca02c", label="GPU Forward Compute (CUDA Event ms)")
        ax.bar(x, h_arr, width=0.58, bottom=g_arr, color="#1f77b4", label="H2D PCIe Copy (CUDA Event ms)")
        ax.bar(x, q_arr, width=0.58, bottom=g_arr + h_arr, color="#d62728", label="CPU / Queue Wait Data Stall (ms)")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Mean Time per Batch of 32 Images (ms)")
        ax.set_title(title)
        ax.legend(loc="upper right")

    fig.suptitle("Stage 2 (L2 Pipeline): Differential Batch-Latency Attribution (GPU Compute vs. H2D vs. Data Stall)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage2_stage_breakdown.svg", format="svg")
    plt.close(fig)


def plot_queue_depth_latency(df: pd.DataFrame) -> None:
    sub = df.loc[
        (df["status"] == "OK")
        & (
            (df["sub_sweep"] == "B_queue_depth")
            | (
                (df["sub_sweep"] == "A_main_l2_scaling")
                & (df["model"] == "resnet50")
                & (df["n_workers"] == 2)
                & (df["pin_memory"] == True)  # noqa: E712
                & (df["pipeline"].isin(["custom_shm_ring", "pytorch_dataloader"]))
            )
        )
    ].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), constrained_layout=True)

    for pipe, col, mk, lbl in [
        ("custom_shm_ring", "#2ca02c", "s", "Custom SharedMemory Ring"),
        ("pytorch_dataloader", "#1f77b4", "o", "PyTorch DataLoader (K = N × prefetch)"),
    ]:
        p_sub = sub.loc[sub["pipeline"] == pipe]
        g_p50 = _agg(p_sub, ["queue_depth_k"], "p50_batch_ms").sort_values("queue_depth_k")
        g_p95 = _agg(p_sub, ["queue_depth_k"], "p95_batch_ms").sort_values("queue_depth_k")
        g_p99 = _agg(p_sub, ["queue_depth_k"], "p99_batch_ms").sort_values("queue_depth_k")
        g_ips = _agg(p_sub, ["queue_depth_k"], "steady_state_ips").sort_values("queue_depth_k")
        g_rss = _agg(p_sub, ["queue_depth_k"], "rss_peak_mb").sort_values("queue_depth_k")

        if g_p50.empty:
            continue
        ks = g_p50["queue_depth_k"].to_numpy()
        axes[0].plot(ks, g_p50["median"], marker=mk, linestyle="-", linewidth=1.8, color=col, label=f"{lbl} p50")
        axes[0].plot(ks, g_p95["median"], marker=mk, linestyle="--", linewidth=1.6, color=col, alpha=0.82, label=f"{lbl} p95")
        axes[0].plot(ks, g_p99["median"], marker=mk, linestyle=":", linewidth=1.5, color=col, alpha=0.65, label=f"{lbl} p99")

        axes[1].plot(ks, g_ips["median"], marker=mk, linewidth=1.8, color=col, label=lbl)
        axes[2].plot(ks, g_rss["median"], marker=mk, linewidth=1.8, color=col, label=lbl)

    for ax in axes:
        ax.set_xlabel("Ring Slots / Prefetch Queue Capacity (K Batches)")
        ax.set_xticks([2, 4, 8, 16])

    axes[0].set_title("A. Per-Batch Latency (p50 / p95 / p99 ms)")
    axes[0].set_ylabel("Batch Latency incl. Queue Wait (ms)")
    axes[0].legend(fontsize=7.5, loc="upper right")

    axes[1].set_title("B. Steady-State Throughput vs. Queue Depth K")
    axes[1].set_ylabel("Throughput (img/s)")
    axes[1].legend(loc="lower right")

    axes[2].set_title("C. Total Process Tree Peak RAM (RSS MB)")
    axes[2].set_ylabel("Peak System RAM RSS (MB)")
    axes[2].legend(loc="upper left")

    fig.suptitle("Stage 2 (Sub-sweep B): Bounded Buffer Depth K Trade-Off (ResNet-50, N=2, B=32, FP16)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage2_queue_depth_latency.svg", format="svg")
    plt.close(fig)


def plot_cold_disk_and_startup(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), constrained_layout=True)

    # Panel A: Cold Disk vs OS Page Cache on ResNet-50 across N in {0, 1, 2, 4}
    c_sub = df.loc[
        (df["status"] == "OK")
        & (df["model"] == "resnet50")
        & (df["affinity_mode"] == "unpinned")
        & (df["n_workers"].isin([0, 1, 2, 4]))
        & (
            (df["sub_sweep"] == "C_storage_and_affinity")
            | (
                (df["sub_sweep"] == "A_main_l2_scaling")
                & (
                    ((df["pipeline"] == "sequential") & (df["n_workers"] == 0))
                    | (
                        df["pipeline"].isin(["pytorch_dataloader", "custom_shm_ring"])
                        & (df["pin_memory"] == True)  # noqa: E712
                    )
                )
            )
        )
    ].copy()

    for pipe, sm, col, ls, mk, lbl in [
        ("custom_shm_ring", "os_page_cache", "#2ca02c", "-", "s", "Custom Shm Ring (os_page_cache)"),
        ("custom_shm_ring", "cold_disk", "#2ca02c", "--", "s", "Custom Shm Ring (cold_disk NVMe)"),
        ("pytorch_dataloader", "os_page_cache", "#1f77b4", "-", "o", "PyTorch DataLoader (os_page_cache)"),
        ("pytorch_dataloader", "cold_disk", "#1f77b4", "--", "o", "PyTorch DataLoader (cold_disk NVMe)"),
    ]:
        part = c_sub.loc[(c_sub["pipeline"] == pipe) & (c_sub["storage_mode"] == sm) & (c_sub["n_workers"] >= 1)]
        if part.empty:
            continue
        g = _agg(part, ["n_workers"], "steady_state_ips").sort_values("n_workers")
        axes[0].plot(g["n_workers"], g["median"], linestyle=ls, marker=mk, linewidth=1.8, color=col, label=lbl)

    for sm, mk, col, lbl in [
        ("os_page_cache", "D", "#222222", "Sequential N=0 (os_page_cache)"),
        ("cold_disk", "X", "#d62728", "Sequential N=0 (cold_disk NVMe)"),
    ]:
        part = c_sub.loc[(c_sub["pipeline"] == "sequential") & (c_sub["storage_mode"] == sm)]
        if not part.empty:
            g = _agg(part, ["n_workers"], "steady_state_ips")
            axes[0].scatter([0], g["median"], marker=mk, s=70, color=col, zorder=6, label=lbl)

    axes[0].set_title("A. ResNet-50: Cold-Disk NVMe vs. Cached Crossover")
    axes[0].set_xlabel("Producer Workers (N)")
    axes[0].set_ylabel("Steady-State Throughput (img/s)")
    axes[0].set_xticks([0, 1, 2, 4])
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel B: Windows Spawn Startup Overhead (Custom Pure-CPU Shm Workers vs PyTorch DataLoader Workers)
    a_res = df.loc[
        (df["sub_sweep"] == "A_main_l2_scaling")
        & (df["model"] == "resnet50")
        & (df["pin_memory"] == True)  # noqa: E712
        & (df["n_workers"] >= 1)
        & (df["status"] == "OK")
    ]
    for pipe, col, mk, lbl in [
        ("pytorch_dataloader", "#d62728", "o", "PyTorch DataLoader (imports torch+CUDA in each worker)"),
        ("custom_shm_ring", "#2ca02c", "s", "Custom Shm Ring (pure NumPy/OpenCV workers, zero torch)"),
    ]:
        part = a_res.loc[a_res["pipeline"] == pipe]
        if part.empty:
            continue
        g = _agg(part, ["n_workers"], "startup_s").sort_values("n_workers")
        axes[1].plot(g["n_workers"], g["median"], marker=mk, linewidth=1.9, color=col, label=lbl)

    axes[1].set_title("B. Windows `spawn` Cold-Start Time to First GPU Batch")
    axes[1].set_xlabel("Producer Workers (N)")
    axes[1].set_ylabel("Startup Time `startup_s` (seconds)")
    axes[1].set_xticks([1, 2, 4, 6, 8])
    axes[1].legend(fontsize=8.2, loc="upper left")

    fig.suptitle("Stage 2 (L2 Pipeline): Cold-Disk NVMe Crossover & Windows Spawn DLL Tax", fontweight="bold")
    fig.savefig(FIG_DIR / "stage2_cold_disk_and_startup.svg", format="svg")
    plt.close(fig)


def generate_all_stage2_figures() -> list[Path]:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    plot_throughput_and_gpu_idle(df)
    plot_stage_breakdown(df)
    plot_queue_depth_latency(df)
    plot_cold_disk_and_startup(df)
    created = sorted(FIG_DIR.glob("stage2_*.svg"))
    print(f"[Plot] Generated {len(created)} vector SVG figures in {FIG_DIR}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return created


if __name__ == "__main__":
    generate_all_stage2_figures()

"""Generate publication-grade vector SVG figures for Stage 1 strictly from `results/stage1_cpu.csv`.

Every plotted point and error bar (median + IQR) is computed directly from CSV rows.
"""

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

from src.metrics import (
    compute_efficiency,
    compute_karp_flatt,
    compute_speedup,
    compute_weak_scaling_metrics,
    summarize_repeats,
)

CSV_PATH = WORKSPACE_ROOT / "results" / "stage1_cpu.csv"
FIG_DIR = WORKSPACE_ROOT / "figures"

PALETTE = {
    "serial": "#333333",
    "threads": "#1f77b4",
    "processes": "#ff7f0e",
    "cpp_openmp_e2e": "#2ca02c",
    "cpp_openmp_pure": "#9467bd",
}

LABELS = {
    "serial": "Python Serial (N=1)",
    "threads": "Python Threads (GIL-free OpenCV)",
    "processes": "Python Processes (Windows spawn)",
    "cpp_openmp_e2e": "C++/OpenMP End-to-End (stb_image)",
    "cpp_openmp_pure": "C++/OpenMP Pure Compute Kernel",
}


def _agg_table(df: pd.DataFrame, group_cols: list[str], metric_col: str = "steady_state_ips") -> pd.DataFrame:
    rows: list[dict] = []
    for keys, grp in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        stats = summarize_repeats(grp[metric_col].astype(float).tolist())
        startup_stats = summarize_repeats(grp["startup_s"].astype(float).tolist())
        steady_s_stats = summarize_repeats(grp["steady_state_s"].astype(float).tolist())
        rec = {col: val for col, val in zip(group_cols, keys)}
        rec.update(
            {
                "median": stats["median"],
                "iqr": stats["iqr"],
                "q25": stats["q25"],
                "q75": stats["q75"],
                "min": stats["min"],
                "max": stats["max"],
                "n_rep": stats["n"],
                "startup_median_s": startup_stats["median"],
                "steady_median_s": steady_s_stats["median"],
            }
        )
        rows.append(rec)
    return pd.DataFrame.from_records(rows)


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


def plot_strong_scaling_and_karp_flatt(df: pd.DataFrame) -> None:
    sub = df.loc[(df["sub_sweep"] == "A_strong_unpinned") & (df["status"] == "OK")].copy()
    agg = _agg_table(sub, ["backend", "n_workers"])

    # Baseline N=1 median rate for each backend (serial uses its own N=1)
    base_rates: dict[str, float] = {}
    for b in agg["backend"].unique():
        n1 = agg.loc[(agg["backend"] == b) & (agg["n_workers"] == 1), "median"]
        if len(n1) > 0:
            base_rates[b] = float(n1.iloc[0])

    # Compute speedup, efficiency, Karp-Flatt
    speedups, effs, kfs = [], [], []
    for row in agg.itertuples(index=False):
        b_rate = base_rates.get(row.backend, float("nan"))
        sp = compute_speedup(b_rate, row.median, higher_is_better=True)
        ef = 100.0 * compute_efficiency(sp, int(row.n_workers))
        kf = compute_karp_flatt(sp, int(row.n_workers))
        speedups.append(sp)
        effs.append(ef)
        kfs.append(kf)
    agg.loc[:, "speedup"] = speedups
    agg.loc[:, "efficiency_pct"] = effs
    agg.loc[:, "karp_flatt_e"] = kfs

    # Figure 1: Strong Scaling Throughput, Speedup & Efficiency (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    ns_ref = np.array([1, 2, 4, 6, 8, 12, 14, 20], dtype=float)
    axes[1].plot(ns_ref, ns_ref, "--", color="#888888", linewidth=1.2, label="Ideal Linear S(N) = N")

    for b in ["threads", "processes", "cpp_openmp_e2e", "cpp_openmp_pure"]:
        b_df = agg.loc[agg["backend"] == b].sort_values("n_workers")
        if b_df.empty:
            continue
        x = b_df["n_workers"].to_numpy()
        y = b_df["median"].to_numpy()
        yerr = np.vstack([y - b_df["q25"].to_numpy(), b_df["q75"].to_numpy() - y])
        axes[0].errorbar(x, y, yerr=yerr, marker="o", linewidth=1.8, capsize=3, color=PALETTE[b], label=LABELS[b])
        axes[1].plot(x, b_df["speedup"].to_numpy(), marker="o", linewidth=1.8, color=PALETTE[b], label=LABELS[b])
        axes[2].plot(x, b_df["efficiency_pct"].to_numpy(), marker="o", linewidth=1.8, color=PALETTE[b], label=LABELS[b])

    ser_df = agg.loc[agg["backend"] == "serial"]
    if not ser_df.empty:
        axes[0].scatter([1], ser_df["median"].to_numpy(), marker="s", s=55, color=PALETTE["serial"], zorder=5, label=LABELS["serial"])

    for ax in axes:
        ax.axvline(6, color="#d62728", linestyle=":", alpha=0.65, linewidth=1.1)
        ax.axvline(12, color="#9467bd", linestyle=":", alpha=0.65, linewidth=1.1)
        ax.set_xlabel("Workers / Threads (N)")
        ax.set_xticks([1, 2, 4, 6, 8, 12, 14, 20])

    axes[0].set_title("A. Steady-State Throughput (img/s)")
    axes[0].set_ylabel("Throughput (images / sec, median ± IQR)")
    axes[0].legend(loc="upper left")

    axes[1].set_title("B. Strong-Scaling Speedup S(N) = IPS(N)/IPS(1)")
    axes[1].set_ylabel("Speedup (x)")
    axes[1].set_ylim(0, 15)
    axes[1].text(6.15, 13.4, "6P limit", color="#d62728", fontsize=8)
    axes[1].text(12.15, 13.4, "6P+HT limit", color="#9467bd", fontsize=8)
    axes[1].legend(loc="upper left")

    axes[2].set_title("C. Parallel Efficiency E(N) = S(N)/N (%)")
    axes[2].set_ylabel("Efficiency (%)")
    axes[2].set_ylim(0, 110)

    fig.suptitle("Stage 1 (L1 CPU): Strong Scaling on Brain Tumor MRI Corpus (31,413 Images, i7-13700H 6P+8E)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage1_strong_scaling.svg", format="svg")
    plt.close(fig)

    # Figure 2: Karp-Flatt Serial Fraction e(N) + Windows Spawn Startup vs Steady-State Time
    fig2, ax2 = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for b in ["threads", "processes", "cpp_openmp_e2e", "cpp_openmp_pure"]:
        b_df = agg.loc[(agg["backend"] == b) & (agg["n_workers"] > 1)].sort_values("n_workers")
        if b_df.empty:
            continue
        ax2[0].plot(
            b_df["n_workers"].to_numpy(),
            b_df["karp_flatt_e"].to_numpy(),
            marker="o",
            linewidth=1.8,
            color=PALETTE[b],
            label=LABELS[b],
        )

    ax2[0].axvline(6, color="#d62728", linestyle=":", alpha=0.65)
    ax2[0].axvline(12, color="#9467bd", linestyle=":", alpha=0.65)
    ax2[0].set_title("A. Karp-Flatt Serial / Overhead Fraction e(N)")
    ax2[0].set_xlabel("Workers / Threads (N)")
    ax2[0].set_ylabel("Karp-Flatt e(N)")
    ax2[0].set_xticks([2, 4, 6, 8, 12, 14, 20])
    ax2[0].legend(loc="upper left")

    # Panel B: Windows spawn startup_s vs steady_state_s for processes vs threads
    proc_df = agg.loc[agg["backend"] == "processes"].sort_values("n_workers")
    thr_df = agg.loc[agg["backend"] == "threads"].sort_values("n_workers")
    if not proc_df.empty:
        ax2[1].plot(
            proc_df["n_workers"], proc_df["startup_median_s"],
            marker="s", linestyle="-", linewidth=1.8, color="#d62728", label="Processes: Windows spawn startup_s"
        )
        ax2[1].plot(
            proc_df["n_workers"], proc_df["steady_median_s"],
            marker="o", linestyle="--", linewidth=1.8, color=PALETTE["processes"], label="Processes: 31,413-img steady_state_s"
        )
    if not thr_df.empty:
        ax2[1].plot(
            thr_df["n_workers"], thr_df["startup_median_s"],
            marker="^", linestyle="-", linewidth=1.5, color=PALETTE["threads"], label="Threads: pool startup_s"
        )
    ax2[1].set_title("B. Windows Process Spawn Overhead vs. Steady-State Compute")
    ax2[1].set_xlabel("Workers (N)")
    ax2[1].set_ylabel("Wall Time (seconds)")
    ax2[1].set_xticks([1, 2, 4, 6, 8, 12, 14, 20])
    ax2[1].legend(loc="upper right")

    fig2.suptitle("Stage 1 (L1 CPU): Karp-Flatt Overhead Diagnostics & Windows Spawn Tax", fontweight="bold")
    fig2.savefig(FIG_DIR / "stage1_karp_flatt_and_startup.svg", format="svg")
    plt.close(fig2)


def plot_pcore_vs_unpinned(df: pd.DataFrame) -> None:
    sub = df.loc[
        (df["sub_sweep"].isin(["A_strong_unpinned", "B_pcore_pinned"]))
        & (df["status"] == "OK")
        & (df["n_workers"].isin([1, 2, 4, 6, 8, 12]))
        & (df["backend"].isin(["threads", "processes", "cpp_openmp_e2e"]))
    ].copy()
    agg = _agg_table(sub, ["backend", "affinity_mode", "n_workers"])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    backends = ["threads", "processes", "cpp_openmp_e2e"]
    for idx, b in enumerate(backends):
        ax = axes[idx]
        for aff, ls, mk, lbl_suffix in [
            ("p_cores_only", "-", "o", "P-Cores Pinned ([0,2,4,6,8,10] / [0..11])"),
            ("unpinned", "--", "s", "Unpinned Hybrid (OS Default 0..19)"),
        ]:
            part = agg.loc[(agg["backend"] == b) & (agg["affinity_mode"] == aff)].sort_values("n_workers")
            if part.empty:
                continue
            x = part["n_workers"].to_numpy()
            y = part["median"].to_numpy()
            yerr = np.vstack([y - part["q25"].to_numpy(), part["q75"].to_numpy() - y])
            ax.errorbar(x, y, yerr=yerr, linestyle=ls, marker=mk, linewidth=1.8, capsize=3, label=lbl_suffix)
        ax.axvline(6, color="#d62728", linestyle=":", alpha=0.65)
        ax.set_title(LABELS[b])
        ax.set_xlabel("Workers / Threads (N)")
        ax.set_xticks([1, 2, 4, 6, 8, 12])
        if idx == 0:
            ax.set_ylabel("Steady-State Throughput (img/s)")
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Stage 1 (Sub-sweep B): P-Core Affinity Pinning vs. Unpinned Hybrid Scheduling", fontweight="bold")
    fig.savefig(FIG_DIR / "stage1_pcore_vs_unpinned.svg", format="svg")
    plt.close(fig)


def plot_openmp_schedules_chunksize_and_storage(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)

    # Panel A: OpenMP schedule comparison across N in {6, 12, 20} (cpp_openmp_e2e, unpinned)
    omp_sub = df.loc[
        (df["backend"] == "cpp_openmp_e2e")
        & (df["affinity_mode"] == "unpinned")
        & (df["n_workers"].isin([6, 12, 20]))
        & (df["sub_sweep"].isin(["A_strong_unpinned", "C_omp_schedule"]))
        & (df["status"] == "OK")
    ].copy()
    omp_agg = _agg_table(omp_sub, ["omp_schedule", "n_workers"])

    sched_order = ["static", "dynamic_16", "dynamic_64", "guided"]
    sched_colors = ["#d62728", "#2ca02c", "#1f77b4", "#9467bd"]
    ns = [6, 12, 20]
    x_pos = np.arange(len(ns))
    width = 0.19
    for s_idx, (sch, col) in enumerate(zip(sched_order, sched_colors)):
        vals, errs_lo, errs_hi = [], [], []
        for n in ns:
            m = omp_agg.loc[(omp_agg["omp_schedule"] == sch) & (omp_agg["n_workers"] == n)]
            if m.empty:
                vals.append(0.0); errs_lo.append(0.0); errs_hi.append(0.0)
            else:
                med = float(m["median"].iloc[0])
                vals.append(med)
                errs_lo.append(med - float(m["q25"].iloc[0]))
                errs_hi.append(float(m["q75"].iloc[0]) - med)
        axes[0].bar(
            x_pos + (s_idx - 1.5) * width,
            vals,
            width=width,
            yerr=np.vstack([errs_lo, errs_hi]),
            capsize=2.5,
            color=col,
            label=sch,
        )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([f"N={n}" for n in ns])
    axes[0].set_title("A. C++/OpenMP Schedules (Hybrid P+E)")
    axes[0].set_ylabel("Throughput (img/s, median ± IQR)")
    axes[0].legend(title="Schedule")

    # Panel B: ProcessPoolExecutor IPC Chunksize at N=6
    chk_sub = df.loc[
        (df["backend"] == "processes")
        & (df["n_workers"] == 6)
        & (df["affinity_mode"] == "unpinned")
        & (df["sub_sweep"].isin(["A_strong_unpinned", "D_ipc_chunksize"]))
        & (df["status"] == "OK")
    ].copy()
    chk_agg = _agg_table(chk_sub, ["chunksize"]).sort_values("chunksize")
    if not chk_agg.empty:
        cx = [str(int(c)) for c in chk_agg["chunksize"]]
        cy = chk_agg["median"].to_numpy()
        cyerr = np.vstack([cy - chk_agg["q25"].to_numpy(), chk_agg["q75"].to_numpy() - cy])
        axes[1].bar(cx, cy, yerr=cyerr, capsize=3.5, color=PALETTE["processes"], width=0.55)
    axes[1].set_title("B. Python Processes IPC Chunksize (N=6)")
    axes[1].set_xlabel("ProcessPoolExecutor chunksize")
    axes[1].set_ylabel("Steady-State Throughput (img/s)")

    # Panel C: Cold Disk (FILE_FLAG_NO_BUFFERING) vs OS Page Cache vs RAM Arena (N=6)
    st_sub = df.loc[
        (df["sub_sweep"] == "F_storage_tiers")
        & (df["n_workers"] == 6)
        & (df["status"] == "OK")
    ].copy()
    st_agg = _agg_table(st_sub, ["backend", "storage_mode"])
    st_backends = ["threads", "processes", "cpp_openmp_e2e"]
    st_modes = ["cold_disk", "os_page_cache", "ram_cached"]
    st_colors = ["#8c564b", "#17becf", "#2ca02c"]
    sx = np.arange(len(st_backends))
    sw = 0.24
    for m_idx, (sm, col) in enumerate(zip(st_modes, st_colors)):
        vals = []
        for b in st_backends:
            m = st_agg.loc[(st_agg["backend"] == b) & (st_agg["storage_mode"] == sm)]
            vals.append(float(m["median"].iloc[0]) if not m.empty else 0.0)
        axes[2].bar(sx + (m_idx - 1.0) * sw, vals, width=sw, color=col, label=sm)
    axes[2].set_xticks(sx)
    axes[2].set_xticklabels(["Py Threads\n(N=6)", "Py Processes\n(N=6)", "C++/OpenMP\n(N=6)"])
    axes[2].set_title("C. Storage Tiers (10,471 Unique Scans, N=6)")
    axes[2].set_ylabel("Steady-State Throughput (img/s)")
    axes[2].legend(title="Storage Tier")

    fig.suptitle("Stage 1 (Sub-sweeps C, D, F): OpenMP Scheduling, IPC Chunking & Cold-Disk Attribution", fontweight="bold")
    fig.savefig(FIG_DIR / "stage1_schedules_chunksize_storage.svg", format="svg")
    plt.close(fig)


def plot_weak_scaling(df: pd.DataFrame) -> None:
    sub = df.loc[(df["sub_sweep"] == "E_weak_scaling") & (df["status"] == "OK")].copy()
    agg = _agg_table(sub, ["backend", "n_workers"])

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)
    ns_ref = np.array([1, 2, 4, 6, 8, 12], dtype=float)
    axes[0].plot(ns_ref, ns_ref, "--", color="#888888", linewidth=1.2, label="Ideal Gustafson S_weak(N) = N")

    for b in ["threads", "cpp_openmp_e2e", "cpp_openmp_pure"]:
        b_df = agg.loc[agg["backend"] == b].sort_values("n_workers")
        if b_df.empty:
            continue
        r1_ser = b_df.loc[b_df["n_workers"] == 1, "median"]
        if r1_ser.empty:
            continue
        r1 = float(r1_ser.iloc[0])
        xs = b_df["n_workers"].to_numpy()
        s_weak, e_weak = [], []
        for row in b_df.itertuples(index=False):
            wk = compute_weak_scaling_metrics(r1, row.median, int(row.n_workers))
            s_weak.append(wk["scaled_speedup"])
            e_weak.append(100.0 * wk["weak_efficiency"])
        axes[0].plot(xs, s_weak, marker="o", linewidth=1.8, color=PALETTE[b], label=LABELS[b])
        axes[1].plot(xs, e_weak, marker="o", linewidth=1.8, color=PALETTE[b], label=LABELS[b])

    for ax in axes:
        ax.axvline(6, color="#d62728", linestyle=":", alpha=0.65)
        ax.set_xlabel("Workers / Threads (N)  [Total Work = 1,500 × N Images]")
        ax.set_xticks([1, 2, 4, 6, 8, 12])

    axes[0].set_title("A. Gustafson Scaled Speedup S_weak(N)")
    axes[0].set_ylabel("Scaled Speedup (x)")
    axes[0].legend(loc="upper left")

    axes[1].set_title("B. Weak-Scaling Efficiency E_weak(N) (%)")
    axes[1].set_ylabel("Weak Efficiency (%)")
    axes[1].set_ylim(0, 110)

    fig.suptitle("Stage 1 (Sub-sweep E): Weak Scaling (Constant 1,500 Images / Worker)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage1_weak_scaling.svg", format="svg")
    plt.close(fig)


def generate_all_stage1_figures() -> list[Path]:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV_PATH)
    plot_strong_scaling_and_karp_flatt(df)
    plot_pcore_vs_unpinned(df)
    plot_openmp_schedules_chunksize_and_storage(df)
    plot_weak_scaling(df)
    created = sorted(FIG_DIR.glob("stage1_*.svg"))
    print(f"[Plot] Generated {len(created)} vector SVG figures in {FIG_DIR}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return created


if __name__ == "__main__":
    generate_all_stage1_figures()

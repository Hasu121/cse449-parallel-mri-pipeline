"""Generate publication-grade vector SVG figures for Stage 4 strictly from `results/stage4_*.csv`."""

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

SWEEP_CSV = WORKSPACE_ROOT / "results" / "stage4_sweep.csv"
PRED_CSV = WORKSPACE_ROOT / "results" / "stage4_autotuner_predictions.csv"
EVAL_CSV = WORKSPACE_ROOT / "results" / "stage4_autotuner_eval.csv"
FIG_DIR = WORKSPACE_ROOT / "figures"

MODEL_LABELS = {
    "resnet50": "ResNet-50 (CNN)",
    "vit_b_16": "ViT-B/16 (Transformer)",
    "unet2d": "UNet2D (Segmentation)",
}
MODEL_COLORS = {
    "resnet50": "#1f77b4",
    "vit_b_16": "#ff7f0e",
    "unet2d": "#2ca02c",
}
BATCH_COLORS = {1: "#9467bd", 8: "#1f77b4", 32: "#2ca02c"}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.0,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "svg.fonttype": "none",
        }
    )


def _agg(df: pd.DataFrame, cols: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for keys, grp in df.groupby(cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        st = summarize_repeats(grp[metric].astype(float).tolist())
        rec = {c: v for c, v in zip(cols, keys)}
        rec.update(st)
        rows.append(rec)
    return pd.DataFrame.from_records(rows)


def plot_sweep_curves(df_sw: pd.DataFrame, df_ev: pd.DataFrame) -> None:
    ok = df_sw.loc[df_sw["status"] == "OK"].copy()
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 7.8), constrained_layout=True)

    for col_idx, mdl in enumerate(["resnet50", "vit_b_16", "unet2d"]):
        m_sub = ok.loc[ok["model"] == mdl]
        ax_ips = axes[0, col_idx]
        ax_idle = axes[1, col_idx]

        for b_sz, mk in [(1, "^"), (8, "s"), (32, "o")]:
            b_sub = m_sub.loc[m_sub["batch_size"] == b_sz]
            g_ips = _agg(b_sub, ["n_workers"], "steady_state_ips").sort_values("n_workers")
            g_idle = _agg(b_sub, ["n_workers"], "gpu_idle_pct").sort_values("n_workers")
            col = BATCH_COLORS[b_sz]

            x = g_ips["n_workers"].to_numpy()
            y = g_ips["median"].to_numpy()
            yerr = np.vstack([y - g_ips["q25"].to_numpy(), g_ips["q75"].to_numpy() - y])
            ax_ips.errorbar(x, y, yerr=yerr, marker=mk, linewidth=1.8, capsize=3, color=col, label=f"B={b_sz}")
            ax_idle.plot(g_idle["n_workers"], g_idle["median"], marker=mk, linewidth=1.8, color=col, label=f"B={b_sz}")

            # Mark Auto-Tuner N*(95%) with a gold star
            ev_row = df_ev.loc[(df_ev["model"] == mdl) & (df_ev["batch_size"] == b_sz)]
            if not ev_row.empty:
                n_star = int(ev_row["optimal_n_95"].iloc[0])
                y_star = float(ev_row["obs_ips_at_n95"].iloc[0])
                ax_ips.scatter([n_star], [y_star], marker="*", s=165, color="#f1c40f", edgecolor="#222222", linewidth=0.9, zorder=10)

        ax_ips.scatter([], [], marker="*", s=130, color="#f1c40f", edgecolor="#222222", label="Auto-Tuner N*(95%)")
        ax_ips.set_title(f"{MODEL_LABELS[mdl]}: Steady-State Throughput")
        ax_ips.set_xlabel("CPU Workers (N)")
        ax_ips.set_xticks([0, 1, 2, 4, 6, 8, 12])
        if col_idx == 0:
            ax_ips.set_ylabel("Throughput (img/s, median ± IQR)")
        ax_ips.legend(loc="lower right")

        ax_idle.set_title(f"{MODEL_LABELS[mdl]}: GPU Data-Stall Idle Share (%)")
        ax_idle.set_xlabel("CPU Workers (N)")
        ax_idle.set_xticks([0, 1, 2, 4, 6, 8, 12])
        ax_idle.set_ylim(-2, 65)
        if col_idx == 0:
            ax_idle.set_ylabel("GPU Idle Share (%)")
        ax_idle.legend(loc="upper right")

    fig.suptitle("Stage 4 (189-Run Main Sweep): Steady-State Throughput, GPU Idle% & Auto-Tuner N* Selection", fontweight="bold")
    fig.savefig(FIG_DIR / "stage4_sweep_curves.svg", format="svg")
    plt.close(fig)


def plot_autotuner_parity(df_sw: pd.DataFrame, df_pr: pd.DataFrame, df_ev: pd.DataFrame) -> None:
    ok = df_sw.loc[df_sw["status"] == "OK"].copy()
    obs_agg = _agg(ok, ["model", "batch_size", "n_workers"], "steady_state_ips")
    merged = df_pr.merge(obs_agg, on=["model", "batch_size", "n_workers"], how="inner")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # Panel A: Parity scatter (Predicted R_hat vs Observed steady_state_ips across all 63 configs)
    max_val = float(max(merged["predicted_ips"].max(), merged["median"].max())) * 1.08
    axes[0].plot([0, max_val], [0, max_val], "--", color="#555555", linewidth=1.2, label="Perfect Parity (y = x)")
    axes[0].fill_between([0, max_val], [0, 0.9 * max_val], [0, 1.1 * max_val], color="#2ca02c", alpha=0.10, label="±10% Error Band")

    for mdl in ["resnet50", "vit_b_16", "unet2d"]:
        sub = merged.loc[merged["model"] == mdl]
        axes[0].scatter(
            sub["median"], sub["predicted_ips"],
            s=48, alpha=0.85, color=MODEL_COLORS[mdl], edgecolor="#222222", linewidth=0.5, label=MODEL_LABELS[mdl]
        )

    axes[0].set_xlim(0, max_val)
    axes[0].set_ylim(0, max_val)
    axes[0].set_xlabel("Observed Median Steady-State Throughput (img/s)")
    axes[0].set_ylabel("Pre-Registered Auto-Tuner Prediction R̂ (img/s)")
    axes[0].set_title("A. Auto-Tuner Prediction Parity (All 63 Configurations)")
    axes[0].legend(loc="upper left")

    # Panel B: Per-(Model, B) Regret (%) and MAPE (%)
    labels = [f"{r.model.replace('_b_16', '').replace('2d', '')}\nB={int(r.batch_size)}" for r in df_ev.itertuples(index=False)]
    x = np.arange(len(labels))
    w = 0.36
    axes[1].bar(x - w / 2, df_ev["pair_mape_pct"], width=w, color="#1f77b4", label="Stage-Rate MAPE (%)")
    axes[1].bar(x + w / 2, df_ev["regret_95_pct"], width=w, color="#d62728", label="N*(95%) Throughput Regret (%)")
    axes[1].axhline(5.0, color="#2ca02c", linestyle="--", linewidth=1.1, label="5% Regret Target")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.3)
    axes[1].set_ylabel("Error / Regret (%)")
    axes[1].set_title("B. Per-Workload Auto-Tuner MAPE & Steady-State Regret")
    axes[1].legend(loc="upper right")

    fig.suptitle("Stage 4: Pre-Registered Analytical Auto-Tuner Accuracy & Regret Analysis", fontweight="bold")
    fig.savefig(FIG_DIR / "stage4_autotuner_parity.svg", format="svg")
    plt.close(fig)


def plot_e2e_vs_steady_tax(df_sw: pd.DataFrame, df_ev: pd.DataFrame) -> None:
    ok = df_sw.loc[df_sw["status"] == "OK"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), constrained_layout=True)

    # Panel A: Windows DataLoader spawn startup_s vs N (averaged across models at B=32)
    b32 = ok.loc[ok["batch_size"] == 32]
    for mdl in ["resnet50", "vit_b_16", "unet2d"]:
        g_st = _agg(b32.loc[b32["model"] == mdl], ["n_workers"], "startup_s").sort_values("n_workers")
        axes[0].plot(g_st["n_workers"], g_st["median"], marker="o", linewidth=1.8, color=MODEL_COLORS[mdl], label=MODEL_LABELS[mdl])
    axes[0].set_title("A. Windows `spawn` Startup Overhead vs. Worker Count (B=32)")
    axes[0].set_xlabel("DataLoader Workers (N)")
    axes[0].set_ylabel("Startup Time `startup_s` (seconds)")
    axes[0].set_xticks([0, 1, 2, 4, 6, 8, 12])
    axes[0].legend(loc="upper left")

    # Panel B: Projected 1-Epoch (5,505 scans) E2E Throughput: Auto-Tuner N* vs Blind N=8 vs Blind N=12
    labels = [f"{r.model.replace('_b_16', '').replace('2d', '')}\nB={int(r.batch_size)} (N*={int(r.optimal_n_95)})" for r in df_ev.itertuples(index=False)]
    x = np.arange(len(labels))
    w = 0.26
    axes[1].bar(x - w, df_ev["epoch_e2e_ips_n95"].fillna(0.0), width=w, color="#2ca02c", label="Auto-Tuner N*(95%)")
    axes[1].bar(x, df_ev["epoch_e2e_ips_n8"].fillna(0.0), width=w, color="#ff7f0e", label="Blind N=8")
    axes[1].bar(x + w, df_ev["epoch_e2e_ips_n12"].fillna(0.0), width=w, color="#d62728", label="Blind N=12")
    for idx_bar, val_n12 in enumerate(df_ev["epoch_e2e_ips_n12"].tolist()):
        if pd.isna(val_n12):
            axes[1].text(idx_bar + w, 15, "OOM", ha="center", va="bottom", fontsize=7.5, color="#d62728", fontweight="bold", rotation=90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7.8)
    axes[1].set_ylabel("1-Epoch (5,505 scans) E2E Throughput (img/s)")
    axes[1].set_title("B. Single-Epoch E2E Speed: Auto-Tuner N* vs. Blind N=8 / N=12")
    axes[1].legend(loc="upper right")

    fig.suptitle("Stage 4: Why Minimal Auto-Tuner N* Beats Blind High Worker Counts on Windows", fontweight="bold")
    fig.savefig(FIG_DIR / "stage4_e2e_vs_steady_tax.svg", format="svg")
    plt.close(fig)


def generate_all_stage4_figures() -> list[Path]:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_sw = pd.read_csv(SWEEP_CSV)
    df_pr = pd.read_csv(PRED_CSV)
    df_ev = pd.read_csv(EVAL_CSV)
    plot_sweep_curves(df_sw, df_ev)
    plot_autotuner_parity(df_sw, df_pr, df_ev)
    plot_e2e_vs_steady_tax(df_sw, df_ev)
    created = sorted(FIG_DIR.glob("stage4_*.svg"))
    print(f"[Plot] Generated {len(created)} vector SVG figures in {FIG_DIR}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return created


if __name__ == "__main__":
    generate_all_stage4_figures()

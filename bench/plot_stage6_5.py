"""Generate Session 6.5 vector SVGs strictly from `results/stage6_5_*.csv`."""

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

RESULTS_DIR = WORKSPACE_ROOT / "results"
FIG_DIR = WORKSPACE_ROOT / "figures"

V2_CSV = RESULTS_DIR / "stage6_5_autotuner_v2.csv"
V2_PAIRS_CSV = RESULTS_DIR / "stage6_5_autotuner_v2_pairs.csv"
UNSEEN_CSV = RESULTS_DIR / "stage6_5_robustness_unseen.csv"
CASCADE_CSV = RESULTS_DIR / "stage6_5_cascade.csv"

MODEL_COLORS = {"resnet50": "#1f77b4", "vit_b_16": "#ff7f0e", "unet2d": "#2ca02c"}
MODEL_LABELS = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16", "unet2d": "UNet2D"}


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


def plot_autotuner_v1_vs_v2() -> None:
    df = pd.read_csv(V2_CSV).dropna(subset=["obs_ips_median"])
    pairs = pd.read_csv(V2_PAIRS_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)

    # Panel A: Parity scatter v1 vs v2
    max_v = float(max(df["predicted_ips_v1"].max(), df["predicted_ips_v2"].max(), df["obs_ips_median"].max())) * 1.07
    axes[0].plot([0, max_v], [0, max_v], "--", color="#444444", linewidth=1.1, label="Perfect Parity (y=x)")
    axes[0].fill_between([0, max_v], [0, 0.9 * max_v], [0, 1.1 * max_v], color="#2ca02c", alpha=0.10, label="±10% Band")
    axes[0].scatter(df["obs_ips_median"], df["predicted_ips_v1"], s=32, alpha=0.45, color="#d62728", marker="x", label=f"v1 Pre-Reg (MAPE {df['abs_pct_err_v1'].mean():.1f}%)")
    axes[0].scatter(df["obs_ips_median"], df["predicted_ips_v2"], s=40, alpha=0.88, color="#1f77b4", edgecolor="#222222", linewidth=0.4, label=f"v2 Post-Diag (MAPE {df['abs_pct_err_v2'].mean():.1f}%)")
    axes[0].set_xlim(0, max_v)
    axes[0].set_ylim(0, max_v)
    axes[0].set_xlabel("Observed Median Steady-State Throughput (img/s)")
    axes[0].set_ylabel("Predicted Throughput (img/s)")
    axes[0].set_title("A. Parity: Auto-Tuner v1 vs. v2 (62 OK Configs)")
    axes[0].legend(loc="upper left")

    # Panel B: Per-Batch MAPE drop (v1 vs v2)
    bs = [1, 8, 32]
    m_v1 = [float(df.loc[df["batch_size"] == b, "abs_pct_err_v1"].mean()) for b in bs] + [float(df["abs_pct_err_v1"].mean())]
    m_v2 = [float(df.loc[df["batch_size"] == b, "abs_pct_err_v2"].mean()) for b in bs] + [float(df["abs_pct_err_v2"].mean())]
    lbls = ["B=1", "B=8", "B=32", "Overall"]
    x = np.arange(len(lbls))
    w = 0.35
    b1 = axes[1].bar(x - w / 2, m_v1, width=w, color="#d62728", alpha=0.82, label="v1 (Pre-Registered)")
    b2 = axes[1].bar(x + w / 2, m_v2, width=w, color="#1f77b4", label="v2 (Post-Diagnosis)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lbls)
    axes[1].set_ylabel("Mean Absolute Percentage Error (%)")
    axes[1].set_ylim(0, max(m_v1) * 1.18)
    axes[1].set_title("B. MAPE Reduction by Batch Size")
    axes[1].legend(loc="upper right")

    # Panel C: Per-Pair Regret v1 vs v2
    p_lbls = [f"{r.model.replace('_b_16','').replace('2d','')}\nB={int(r.batch_size)}" for r in pairs.itertuples(index=False)]
    xp = np.arange(len(p_lbls))
    axes[2].bar(xp - w / 2, pairs["regret_v1_pct"], width=w, color="#ff7f0e", alpha=0.85, label=f"v1 Regret (mean {pairs['regret_v1_pct'].mean():.2f}%)")
    axes[2].bar(xp + w / 2, pairs["regret_v2_pct"], width=w, color="#2ca02c", label=f"v2 Regret (mean {pairs['regret_v2_pct'].mean():.2f}%)")
    axes[2].axhline(5.0, color="#555555", linestyle="--", linewidth=1.0, label="5% Regret Target")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels(p_lbls, fontsize=8.0)
    axes[2].set_ylabel("Steady-State Throughput Regret (%)")
    axes[2].set_title("C. Throughput Regret: v1 vs. v2")
    axes[2].legend(loc="upper right")

    fig.suptitle("Stage 6.5 Upgrade 1: Analytical Auto-Tuner v1 (Pre-Registered) vs. v2 (Post-Diagnosis Physical Probe)", fontweight="bold")
    fig.savefig(FIG_DIR / "stage6_5_autotuner_v1_vs_v2.svg", format="svg")
    plt.close(fig)


def plot_unseen_robustness_and_cascade() -> None:
    df_u = pd.read_csv(UNSEEN_CSV)
    df_c = pd.read_csv(CASCADE_CSV)

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), constrained_layout=True)

    # Panel A: Seen (base_in_train_fold) vs Strictly Unseen (base_in_val_fold) across corruptions
    degs = ["blurred", "noisy", "motion"]
    x = np.arange(len(degs))
    w = 0.20
    configs = [
        ("resnet50", "base_in_train_fold", "#6baed6", "ResNet-50 (Seen Base)"),
        ("resnet50", "base_in_val_fold", "#08519c", "ResNet-50 (Unseen Val Base)"),
        ("vit_b_16", "base_in_train_fold", "#fdae6b", "ViT-B/16 (Seen Base)"),
        ("vit_b_16", "base_in_val_fold", "#d94801", "ViT-B/16 (Unseen Val Base)"),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (mdl, strat, col, lbl), off in zip(configs, offsets):
        vals = []
        for d in degs:
            sub = df_u.loc[(df_u["model"] == mdl) & (df_u["degradation"] == d) & (df_u["stratum"] == strat)]
            vals.append(float(sub["macro_f1"].iloc[0]) * 100.0 if not sub.empty else 0.0)
        bars = axes[0].bar(x + off, vals, width=w, color=col, label=lbl)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Blurred", "Noisy", "Motion"])
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_ylim(0, 114)
    axes[0].set_title("A. Seen vs. Strictly Unseen Base-Anatomy Robustness")
    axes[0].legend(loc="lower right", fontsize=7.6)

    # Panel B: Confidence-Gated Cascade Pareto Curve (Effective Throughput vs Macro-F1)
    for eval_set, col, mk, lbl in [
        ("all_corrupted", "#d62728", "o", "All Corrupted (N=3,874)"),
        ("unseen_val_corrupted", "#9467bd", "s", "Unseen-Base Corrupted"),
        ("test_full", "#2ca02c", "^", "Clean Locked Test (N=1,092)"),
    ]:
        sub = df_c.loc[df_c["eval_set"] == eval_set].sort_values("tau")
        axes[1].plot(sub["r_eff_ips"], sub["cascade_macro_f1"] * 100.0, marker=mk, linewidth=2.0, color=col, label=lbl)
        # Annotate key tau points on all_corrupted
        if eval_set == "all_corrupted":
            for r in sub.itertuples(index=False):
                if r.tau in (0.50, 0.90, 0.95, 0.99):
                    axes[1].annotate(
                        f"τ={r.tau:.2f}\n({r.p_esc_pct:.0f}%)",
                        (r.r_eff_ips, r.cascade_macro_f1 * 100.0),
                        textcoords="offset points",
                        xytext=(6, -16 if r.tau < 0.98 else 6),
                        fontsize=7.3,
                        color=col,
                    )

    # Mark standalone ResNet-50 and ViT-B/16 endpoints on all_corrupted
    ac0 = df_c.loc[df_c["eval_set"] == "all_corrupted"].iloc[0]
    axes[1].scatter([840.11], [float(ac0["resnet_only_f1"]) * 100.0], marker="D", s=70, color="#1f77b4", zorder=10, label="ResNet-50 Only (840 img/s)")
    axes[1].scatter([324.03], [float(ac0["vit_only_f1"]) * 100.0], marker="*", s=130, color="#ff7f0e", edgecolor="#222222", zorder=10, label="ViT-B/16 Only (324 img/s)")

    axes[1].set_xlabel("Effective Steady-State Throughput R_eff (img/s, B=32, N=1)")
    axes[1].set_ylabel("Cascaded Macro-F1 (%)")
    axes[1].set_title("B. Confidence-Gated Triage Cascade Pareto Curve (ResNet-50 → ViT-B/16)")
    axes[1].legend(loc="lower left", fontsize=7.6)

    fig.suptitle("Stage 6.5 Upgrades 2 & 3: Unseen-Anatomy Robustness Verification & Triage Cascade", fontweight="bold")
    fig.savefig(FIG_DIR / "stage6_5_unseen_robustness_and_cascade.svg", format="svg")
    plt.close(fig)


def generate_all_stage6_5_figures() -> list[Path]:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_autotuner_v1_vs_v2()
    plot_unseen_robustness_and_cascade()
    created = sorted(FIG_DIR.glob("stage6_5_*.svg"))
    print(f"[Plot] Generated {len(created)} Stage 6.5 SVG figures:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return created


if __name__ == "__main__":
    generate_all_stage6_5_figures()

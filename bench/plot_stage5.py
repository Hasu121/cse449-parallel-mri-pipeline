"""Generate Stage 5 publication vector SVGs strictly from `results/stage5_*.csv`."""

from __future__ import annotations

import json
import math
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
from scipy import stats

CV_CSV = WORKSPACE_ROOT / "results" / "stage5_cv.csv"
TEST_CSV = WORKSPACE_ROOT / "results" / "stage5_test_eval.csv"
ROBUST_CSV = WORKSPACE_ROOT / "results" / "stage5_robustness.csv"
CONFMAT_JSON = WORKSPACE_ROOT / "results" / "stage5_confusion_matrices.json"
FIG_DIR = WORKSPACE_ROOT / "figures"

MODEL_LABELS = {"resnet50": "ResNet-50", "vit_b_16": "ViT-B/16"}
MODEL_COLORS = {"resnet50": "#1f77b4", "vit_b_16": "#ff7f0e"}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.3,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "svg.fonttype": "none",
        }
    )


def plot_cv_and_test_metrics(df_cv: pd.DataFrame, df_test: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), constrained_layout=True)

    # Panel A: 5-Fold pHash-GroupKFold CV vs Full Test vs Strict Disjoint d>6 Test (FP16)
    categories = ["5-Fold CV\n(pHash GroupKFold)", "Locked Test\nFull (N=1,092)", "Locked Test\nDisjoint d>6 (N=368)"]
    x = np.arange(len(categories))
    w = 0.34

    for idx, mdl in enumerate(["resnet50", "vit_b_16"]):
        sub_cv = df_cv.loc[df_cv["model"] == mdl, "val_macro_f1"].to_numpy()
        cv_mean = float(sub_cv.mean())
        cv_ci = float(stats.t.ppf(0.975, df=len(sub_cv) - 1) * sub_cv.std(ddof=1) / math.sqrt(len(sub_cv)))

        sub_t = df_test.loc[(df_test["model"] == mdl) & (df_test["precision"] == "fp16")]
        f1_full = float(sub_t.loc[sub_t["subset"] == "test_full", "macro_f1"].iloc[0])
        f1_disj = float(sub_t.loc[sub_t["subset"] == "test_disjoint_d6", "macro_f1"].iloc[0])

        vals = [cv_mean * 100.0, f1_full * 100.0, f1_disj * 100.0]
        errs = [cv_ci * 100.0, 0.0, 0.0]
        offset = -w / 2 if idx == 0 else w / 2
        bars = axes[0].bar(x + offset, vals, width=w, yerr=errs, capsize=4, color=MODEL_COLORS[mdl], label=MODEL_LABELS[mdl])
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_ylim(75, 102)
    axes[0].set_title("A. 5-Fold pHash-GroupKFold CV vs. Full & Strict Disjoint Test")
    axes[0].legend(loc="lower right")

    # Panel B: FP32 vs FP16 Diagnostic Parity on Full & Disjoint Test
    sub_labels = ["ResNet-50\nFull", "ResNet-50\nDisjoint d>6", "ViT-B/16\nFull", "ViT-B/16\nDisjoint d>6"]
    xb = np.arange(len(sub_labels))
    fp32_vals, fp16_vals, agree_vals = [], [], []
    for mdl in ["resnet50", "vit_b_16"]:
        for ss in ["test_full", "test_disjoint_d6"]:
            r32 = df_test.loc[(df_test["model"] == mdl) & (df_test["subset"] == ss) & (df_test["precision"] == "fp32")].iloc[0]
            r16 = df_test.loc[(df_test["model"] == mdl) & (df_test["subset"] == ss) & (df_test["precision"] == "fp16")].iloc[0]
            fp32_vals.append(float(r32["macro_f1"]) * 100.0)
            fp16_vals.append(float(r16["macro_f1"]) * 100.0)
            agree_vals.append(float(r16["fp32_fp16_agree_pct"]))

    axes[1].bar(xb - w / 2, fp32_vals, width=w, color="#4c72b0", label="IEEE FP32")
    axes[1].bar(xb + w / 2, fp16_vals, width=w, color="#55a868", label="AMP FP16 (Tensor Core)")
    for i, (v32, v16, ag) in enumerate(zip(fp32_vals, fp16_vals, agree_vals)):
        delta = v16 - v32
        axes[1].text(i, max(v32, v16) + 0.5, f"Δ={delta:+.2f}pp\nAgree:{ag:.1f}%", ha="center", va="bottom", fontsize=7.6)

    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(sub_labels)
    axes[1].set_ylabel("Macro-F1 (%)")
    axes[1].set_ylim(75, 103.5)
    axes[1].set_title("B. FP32 vs. FP16 Diagnostic Parity (Same Checkpoints)")
    axes[1].legend(loc="lower right")

    fig.suptitle("Stage 5: Clinical Classification Accuracy, Leakage Stratification & FP16 Parity", fontweight="bold")
    fig.savefig(FIG_DIR / "stage5_cv_and_test_metrics.svg", format="svg")
    plt.close(fig)


def plot_confusion_and_robustness(df_rob: pd.DataFrame, conf_data: dict) -> None:
    classes = conf_data["classes"]
    mats = conf_data["matrices"]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), constrained_layout=True)

    # Panels A & B: Normalized Confusion Matrices on Full Test (FP16)
    for idx, mdl in enumerate(["resnet50", "vit_b_16"]):
        cm = np.array(mats[f"{mdl}__test_full"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        ax = axes[idx]
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.grid(False)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(classes, rotation=22, ha="right", fontsize=8.5)
        ax.set_yticklabels(classes, fontsize=8.5)
        ax.set_xlabel("Predicted Class")
        if idx == 0:
            ax.set_ylabel("True Class")
        ax.set_title(f"{'A' if idx == 0 else 'B'}. {MODEL_LABELS[mdl]} Confusion Matrix (Test N=1,092)")
        for r in range(4):
            for c in range(4):
                val = cm_norm[r, c]
                cnt = int(cm[r, c])
                txt_col = "white" if val > 0.55 else "#111111"
                ax.text(c, r, f"{val*100:.1f}%\n({cnt})", ha="center", va="center", color=txt_col, fontsize=7.8)

    # Panel C: Synthetic Corruption Sensitivity (Macro-F1 & PSI)
    degs = ["blurred", "noisy", "motion"]
    x = np.arange(len(degs))
    w = 0.34
    axc = axes[2]
    for idx, mdl in enumerate(["resnet50", "vit_b_16"]):
        sub = df_rob.loc[df_rob["model"] == mdl].set_index("degradation")
        f1s = [float(sub.loc[d, "macro_f1"]) * 100.0 for d in degs]
        psis = [float(sub.loc[d, "psi_confidence"]) for d in degs]
        offset = -w / 2 if idx == 0 else w / 2
        bars = axc.bar(x + offset, f1s, width=w, color=MODEL_COLORS[mdl], label=MODEL_LABELS[mdl])
        for b, v, p in zip(bars, f1s, psis):
            axc.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%\nPSI:{p:.2f}", ha="center", va="bottom", fontsize=7.3)

    axc.set_xticks(x)
    axc.set_xticklabels(["Blurred\n(N=1,638)", "Noisy\n(N=1,677)", "Motion\n(N=559)"])
    axc.set_ylabel("Macro-F1 (%)")
    axc.set_ylim(0, 112)
    axc.set_title("C. Synthetic Corruption Sensitivity & PSI Shift\n(In-Distribution Corrupted, Not External Clinical)")
    axc.legend(loc="lower right")

    fig.suptitle("Stage 5: Confusion Matrices & In-Distribution Corruption Sensitivity", fontweight="bold")
    fig.savefig(FIG_DIR / "stage5_confusion_and_robustness.svg", format="svg")
    plt.close(fig)


def generate_all_stage5_figures() -> list[Path]:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df_cv = pd.read_csv(CV_CSV)
    df_test = pd.read_csv(TEST_CSV)
    df_rob = pd.read_csv(ROBUST_CSV)
    conf_data = json.loads(CONFMAT_JSON.read_text(encoding="utf-8"))
    plot_cv_and_test_metrics(df_cv, df_test)
    plot_confusion_and_robustness(df_rob, conf_data)
    created = sorted(FIG_DIR.glob("stage5_*.svg"))
    print(f"[Plot] Stage 5 SVG figures in {FIG_DIR}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
    return created


if __name__ == "__main__":
    generate_all_stage5_figures()

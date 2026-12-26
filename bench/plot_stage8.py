"""Stage 8 figures, drawn only from results/stage8_*.csv and Stage 1's CSV."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e1e0d9", "axes.axisbelow": True,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "text.color": INK, "axes.titlelocation": "left", "axes.titlesize": 11})


def _line(ax, s: pd.DataFrame, color: str, label: str, **kw) -> None:
    ax.plot(s.index, s["50%"], color=color, lw=2, marker="o", ms=6, label=label, **kw)
    ax.fill_between(s.index, s["min"], s["max"], color=color, alpha=0.15, lw=0)


def systems() -> None:
    a = pd.read_csv(RES / "stage8_affinity.csv")
    t = pd.read_csv(RES / "stage8_tuner_sweep.csv")
    r = pd.read_csv(RES / "stage8_ring.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    u = a[a.affinity_mode == "unpinned"].groupby(["backend", "n_workers"])["steady_state_ips"].describe()
    p = a[(a.affinity_mode == "p_cores_only") & (a.backend == "threads")].groupby("n_workers")["steady_state_ips"].describe()
    _line(ax[0], u.loc["processes"], BLUE, "Processes, any core")
    _line(ax[0], p, AQUA, "Threads, P-cores only")
    _line(ax[0], u.loc["threads"], ORANGE, "Threads, any core")
    ax[0].set(title="Threads lose speed past 6 workers; processes do not", xlabel="Workers", ylabel="Preprocessing (images/s)", ylim=(0, None), xticks=[6, 12, 20])
    ax[0].legend(frameon=False, loc="lower right")
    dl = t[(t.status == "OK") & (t.level == "denoise_light") & (t.model == "resnet50")].groupby("n_workers")["steady_state_ips"].describe()
    rg = r[(r.status == "OK") & (r.level == "denoise_light")].groupby("n_workers")["steady_state_ips"].describe()
    _line(ax[1], rg, BLUE, "Our shared-memory ring")
    _line(ax[1], dl, ORANGE, "PyTorch DataLoader")
    failed = sorted(t[(t.status != "OK") & (t.level == "denoise_light")].n_workers.unique())
    for n in failed:
        ax[1].plot([n], [0], marker="x", ms=9, mew=2, color=ORANGE, clip_on=False, zorder=5)
        ax[1].annotate("DataLoader did\nnot start", (n, 0), xytext=(n, 95), ha="center", fontsize=9, color=MUTED)
    ax[1].set(title="With denoising, ResNet-50 needs many workers", xlabel="Workers", ylabel="End-to-end pipeline (images/s)", ylim=(0, None), xticks=[1, 2, 4, 6, 8, 12, 16, 20])
    ax[1].legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "stage8_systems.svg")


def models() -> None:
    r = pd.read_csv(RES / "stage8_robustness_paired.csv").set_index("condition").loc[["clean", "blurred", "motion", "noisy"]]
    c = pd.read_csv(RES / "stage8_cascade_measured.csv").groupby(["input_set", "system"])["ips"].median().unstack()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    specs = [(ax[0], [("ResNet-50", 100 * r.resnet_f1.to_numpy(), BLUE), ("ViT-B/16", 100 * r.vit_f1.to_numpy(), ORANGE)],
              [f"{k.capitalize()}\n(n={n:,})" for k, n in zip(r.index, r.n)], "Macro-F1 (%)", "Same unseen images: ViT holds up better under noise", "{:.1f}"),
             (ax[1], [(lb, c.loc[["clean_test", "corrupted"], k].to_numpy(), col) for lb, k, col in
                      [("ResNet-50", "resnet50", BLUE), ("ViT-B/16", "vit_b_16", ORANGE), ("Cascade", "cascade", AQUA)]],
              ["Clean test scans", "Corrupted scans"], "Measured images/s", "Cascade speed depends on how much is escalated", "{:.0f}")]
    for axis, series, labels, ylab, title, fmt in specs:
        x, w = np.arange(len(labels)), 0.8 / len(series)
        for i, (name, vals, col) in enumerate(series):
            bars = axis.bar(x + (i - (len(series) - 1) / 2) * w, vals, w * 0.94, color=col, label=name)
            axis.bar_label(bars, fmt=lambda v: fmt.format(v), fontsize=9, color=INK, padding=2)
        axis.set(xticks=x, xticklabels=labels, ylabel=ylab, title=title)
        axis.margins(y=0.2)
        axis.legend(frameon=False, ncols=3, loc="upper right")
    fig.savefig(FIG / "stage8_models.svg")


if __name__ == "__main__":
    systems()
    models()

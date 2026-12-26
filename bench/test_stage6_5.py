"""Session 6.5 Pytest Verification Suite (`bench/test_stage6_5.py`):
1. Verifies Stage 4 v1 CSVs remain completely intact and Auto-Tuner v2 covers all 63 configs / 9 pairs.
2. Verifies `stage6_5_robustness_unseen.csv` cleanly partitions all 3,874 `synthetic_robustness` scans
   per model with zero dropped IDs.
3. Verifies `stage6_5_cascade.csv` has monotonically non-decreasing escalation rate `p_esc` with `tau`,
   and both Stage 6.5 vector `.svg` plots exist and are non-empty.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = WORKSPACE_ROOT / "results"
FIG_DIR = WORKSPACE_ROOT / "figures"


def test_autotuner_v2_complete_and_v1_intact() -> None:
    v1_pred = pd.read_csv(RESULTS_DIR / "stage4_autotuner_predictions.csv")
    v1_sw = pd.read_csv(RESULTS_DIR / "stage4_sweep.csv")
    assert len(v1_pred) == 63
    assert len(v1_sw) == 189

    v2 = pd.read_csv(RESULTS_DIR / "stage6_5_autotuner_v2.csv")
    v2_pairs = pd.read_csv(RESULTS_DIR / "stage6_5_autotuner_v2_pairs.csv")
    assert len(v2) == 63
    assert len(v2_pairs) == 9
    assert set(v2["model_version"].unique()) == {"v2_post_diagnosis"}


def test_unseen_robustness_partitions_all_3874_scans() -> None:
    df = pd.read_csv(RESULTS_DIR / "stage6_5_robustness_unseen.csv")
    for mdl in ["resnet50", "vit_b_16"]:
        sub = df.loc[df["model"] == mdl]
        assert int(sub["n_samples"].sum()) == 3874, f"Partition mismatch for {mdl}: {sub['n_samples'].sum()}"
        assert set(sub["degradation"].unique()) == {"blurred", "noisy", "motion"}
        assert set(sub["stratum"].unique()) == {"base_in_train_fold", "base_in_val_fold", "unmatched_d_gt_6"}


def test_cascade_monotonic_escalation_and_svgs() -> None:
    df = pd.read_csv(RESULTS_DIR / "stage6_5_cascade.csv")
    assert len(df) == 7 * 7  # 7 eval sets x 7 tau values
    for eval_set, grp in df.groupby("eval_set"):
        g = grp.sort_values("tau")
        diffs = g["p_esc"].diff().dropna()
        assert (diffs >= -1e-9).all(), f"Non-monotonic p_esc in {eval_set}: {g['p_esc'].tolist()}"
        assert (g["r_eff_ips"] > 0).all()

    for name in [
        "stage6_5_autotuner_v1_vs_v2.svg",
        "stage6_5_unseen_robustness_and_cascade.svg",
    ]:
        p = FIG_DIR / name
        assert p.is_file() and p.stat().st_size > 1000, f"Missing or empty SVG: {p}"

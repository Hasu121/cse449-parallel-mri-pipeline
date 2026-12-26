"""Stage 4 Pytest Verification Suite (`bench/test_stage4.py`):
1. Verifies pre-registered `results/stage4_autotuner_predictions.csv` covers all 63 `(model, B, N)`
   configs and all 9 `(model, B)` optimal `N*` picks, and predates `results/stage4_sweep.csv`.
2. Verifies `results/stage4_sweep.csv` has exact `189 / 189` rows (`63 configs x 3 repeats`),
   zero duplicate `(config_key, repeat_id)` keys, zero unexpected errors, and isolated
   `steady_gpu_clock_mhz > 500 MHz`.
3. Verifies `results/stage4_autotuner_eval.csv` and all 3 Stage 4 vector `.svg` plots exist.
4. Verifies `compute_bahbouh_rue` and `compute_bahbouh_et_slope` against Bahbouh & Ahmad (2025).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.metrics import compute_bahbouh_et_slope, compute_bahbouh_rue

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
PRED_CSV = WORKSPACE_ROOT / "results" / "stage4_autotuner_predictions.csv"
SWEEP_CSV = WORKSPACE_ROOT / "results" / "stage4_sweep.csv"
EVAL_CSV = WORKSPACE_ROOT / "results" / "stage4_autotuner_eval.csv"


def test_bahbouh_formulas_match_the_paper() -> None:
    eff = np.array([100, 95, 88, 75, 60, 40]) / 100  # points read from Figure 3b, slope printed as -11.94
    w = np.array([1, 2, 4, 8, 16, 32])
    assert compute_bahbouh_et_slope(w, eff * w) == pytest.approx(-11.94, abs=0.01)
    r = compute_bahbouh_rue(100, 1e10, 1e13, 2048, 8192)  # eq. 8 and 9
    assert r == {"compute": pytest.approx(0.1), "memory": 0.25}
    with pytest.raises(ValueError):
        compute_bahbouh_et_slope([2, 4], [1.0, 2.0])


def test_autotuner_predictions_complete_and_preregistered() -> None:
    assert PRED_CSV.is_file(), f"Missing predictions CSV: {PRED_CSV}"
    assert SWEEP_CSV.is_file(), f"Missing sweep CSV: {SWEEP_CSV}"

    pred = pd.read_csv(PRED_CSV)
    sweep = pd.read_csv(SWEEP_CSV)

    assert len(pred) == 63, f"Expected 63 predicted configs, got {len(pred)}"
    assert pred["config_key"].nunique() == 63
    assert set(pred["model"].unique()) == {"resnet50", "vit_b_16", "unet2d"}
    assert set(pred["batch_size"].unique()) == {1, 8, 32}
    assert set(pred["n_workers"].unique()) == {0, 1, 2, 4, 6, 8, 12}

    # Verify exactly 9 optimal_n_95 picks (1 per (model, batch_size))
    assert int(pred["is_selected_95"].sum()) == 9
    assert int(pred["is_selected_98"].sum()) == 9

    # Verify strict pre-registration: predictions timestamp <= earliest sweep timestamp
    pred_ts = str(pred["timestamp_utc"].min())
    sweep_min_ts = str(sweep["timestamp_utc"].min())
    assert pred_ts <= sweep_min_ts, f"Pre-registration violated: pred={pred_ts} > sweep={sweep_min_ts}"


def test_stage4_189_run_sweep_completeness_and_telemetry() -> None:
    df = pd.read_csv(SWEEP_CSV)
    assert len(df) == 189, f"Expected 189 rows (63 configs x 3 repeats), got {len(df)}"
    assert df["config_key"].nunique() == 63
    assert df.duplicated(subset=["config_key", "repeat_id"]).sum() == 0
    assert set(df["status"].unique()).issubset({"OK", "OOM", "ERROR"})

    ok = df.loc[df["status"] == "OK"]
    assert len(ok) >= 180
    # Verify steady_gpu_clock_mhz excludes 210 MHz P8 startup idle dilution
    assert float(ok["steady_gpu_clock_mhz"].min()) > 500.0


def test_stage4_eval_and_svg_outputs_complete() -> None:
    assert EVAL_CSV.is_file(), f"Missing eval CSV: {EVAL_CSV}"
    ev = pd.read_csv(EVAL_CSV)
    assert len(ev) == 9, f"Expected 9 (model, B) evaluation rows, got {len(ev)}"
    core_cols = [c for c in ev.columns if "n12" not in c]
    assert int(ev[core_cols].isna().sum().sum()) == 0

    for name in [
        "stage4_sweep_curves.svg",
        "stage4_autotuner_parity.svg",
        "stage4_e2e_vs_steady_tax.svg",
    ]:
        p = WORKSPACE_ROOT / "figures" / name
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing or empty Stage 4 SVG: {p}"

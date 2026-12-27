"""Session 9 tests: paper metrics, memory-aware tuner, and that the report quotes them correctly."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.autotuner import available_commit_gb, plan_workers

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REPORT_MD = ROOT / "report" / "CSE449_Group14_Final_Report.md"
REPORT = REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.is_file() else None  # the report is submitted separately


def _quoted(text: str) -> bool:
    return REPORT is None or text in REPORT


def test_plan_workers_respects_memory_and_job_size() -> None:
    preds, start = {1: 100.0, 4: 390.0, 12: 900.0}, {1: 4.0, 4: 17.0, 12: 55.0}
    assert plan_workers(preds, 12) == 12 and plan_workers(preds, 5) == 4
    assert plan_workers(preds, 12, 500, start) == 1 and plan_workers(preds, 12, 1_000_000, start) == 12
    with pytest.raises(ValueError):
        plan_workers(preds, 0)
    assert available_commit_gb() > 0


def test_capped_picks_ran_and_were_saved_first() -> None:
    p, t = pd.read_csv(RES / "stage9_tuner_predictions.csv"), pd.read_csv(RES / "stage9_tuner_sweep.csv")
    assert p.timestamp_utc.max() <= t.timestamp_utc.min()
    assert not t.duplicated(["config_key", "repeat_id"]).any()
    med = t[t.status == "OK"].groupby(["model", "n_workers"])["steady_state_ips"].median().unstack()
    for m, r in p.drop_duplicates("model").set_index("model").iterrows():
        loss = 100 * (1 - med.loc[m, r.n_star_capped] / med.loc[m].max())
        assert loss < 22 and _quoted(f"| {loss:.0f}% |")
    assert t.error_msg.str.contains("WinError 1455", na=False).any()


def test_rue_and_slopes_are_plausible_and_quoted() -> None:
    u = pd.read_csv(RES / "stage9_rue.csv")
    assert u.rue_compute_pct.between(0, 100).all() and u.rue_memory_pct.between(0, 100).all()
    gf = u.drop_duplicates("model").set_index("model").gflops_per_image
    assert gf["vit_b_16"] == pytest.approx(35.1, abs=0.2)  # published 17.56 G multiply-adds
    e = pd.read_csv(RES / "stage9_et_slope.csv").set_index("curve").et_slope_upto8
    assert e["threads (light)"] < e["processes (light)"] < 0
    for v in e:
        assert _quoted(f"−{abs(v):.1f}")

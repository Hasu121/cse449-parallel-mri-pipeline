"""Session 8 tests: the corrected claims must hold in the data, and the report must quote them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.denoise import DENOISE_LEVELS, preprocess_with_denoise

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REPORT_MD = ROOT / "report" / "CSE449_Group14_Final_Report.md"
REPORT = REPORT_MD.read_text(encoding="utf-8") if REPORT_MD.is_file() else None  # the report is submitted separately


def _quoted(text: str) -> bool:
    return REPORT is None or text in REPORT


def _median(csv: str, col: str = "steady_state_ips", **where) -> float:
    d = pd.read_csv(RES / csv)
    for k, v in where.items():
        d = d[d[k] == v]
    assert len(d) >= 3
    return float(d[col].median())


def test_processes_scale_but_unpinned_threads_do_not() -> None:
    p20 = _median("stage8_affinity.csv", backend="processes", n_workers=20)
    p6 = _median("stage8_affinity.csv", backend="processes", n_workers=6)
    t6 = _median("stage8_affinity.csv", backend="threads", n_workers=6, affinity_mode="unpinned")
    t12 = _median("stage8_affinity.csv", backend="threads", n_workers=12, affinity_mode="unpinned")
    assert p20 > 1.4 * p6 and t12 < 0.75 * t6
    assert _quoted(f"{p20:,.0f}")


def test_stream_overlap_gain_respects_physical_bound() -> None:
    p = pd.read_csv(RES / "stage8_overlap.csv").pivot(index="repeat_id", columns="transfer_mode", values="steady_state_ips")
    gain = 100 * (p["dual_stream_overlap"] / p["pinned_default_stream"] - 1).median()
    assert 0 < gain < 6 and _quoted(f"{gain:.1f}%")


def test_tuner_registered_first_and_failures_logged() -> None:
    p, t = pd.read_csv(RES / "stage8_tuner_predictions.csv"), pd.read_csv(RES / "stage8_tuner_sweep.csv")
    assert p.timestamp_utc.max() <= t.timestamp_utc.min()
    assert len(t) == 108 and not t.duplicated(["config_key", "repeat_id"]).any()
    assert (t.loc[t.n_workers == 12, "status"] == "ERROR").all() and (t.loc[t.n_workers < 12, "status"] == "OK").all()
    med = t[t.status == "OK"].groupby(["level", "model", "n_workers"])["steady_state_ips"].median().unstack()
    for key, n in p.groupby(["level", "model"])["n_star"].first().items():
        if n in med.columns:
            assert med.loc[key, n] >= 0.98 * med.loc[key].max()


def test_ring_runs_where_dataloader_fails() -> None:
    r = pd.read_csv(RES / "stage8_ring.csv")
    assert (r.status == "OK").all() and {12, 20} <= set(r.n_workers)


def test_robustness_is_paired_and_unseen() -> None:
    d = pd.read_csv(RES / "stage8_probs.csv")
    o = d[d.set == "oof_corrupted"]
    a, b = (set(zip(g.image_id, g.fold)) for _, g in o.groupby("model"))
    assert a == b and len(a) == o.image_id.nunique()
    r = pd.read_csv(RES / "stage8_robustness_paired.csv").set_index("condition")
    assert r.loc["noisy", "ci95_lo"] > 20 and _quoted(f"+{r.loc['noisy', 'vit_minus_resnet_pp']:.1f}")


def test_denoise_output_is_valid_and_deterministic() -> None:
    path = str(ROOT / pd.read_csv(ROOT / "data" / "manifest.csv", nrows=1).rel_path[0])
    for level in DENOISE_LEVELS:
        x = preprocess_with_denoise(path, level)
        assert x.shape == (3, 224, 224) and x.dtype == np.float32 and np.array_equal(x, preprocess_with_denoise(path, level))


@pytest.mark.skipif(REPORT is None, reason="report is submitted separately")
def test_retracted_claims_and_wrong_citation_are_gone() -> None:
    slides = (ROOT / "report" / "CSE449_Group14_Presentation_Script.md").read_text(encoding="utf-8")
    for doc in (REPORT, slides):
        for bad in ("Bahbouh, N. M.", "Resource utilization efficiency and execution-time", "clinically lossless", "strictly superior", "due to LLC pressure"):
            assert bad.lower() not in doc.lower()
    assert "10.1145/3743642.3743649" in REPORT

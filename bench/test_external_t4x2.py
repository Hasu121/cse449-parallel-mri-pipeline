"""Checks for the supplementary Kaggle two-GPU data (`results/external_t4x2/`), which is kept apart from the laptop study."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "external_t4x2" / "ddp_scaling_power.csv"
REPORT = ROOT / "report" / "CSE449_Group14_Final_Report.md"


def _medians() -> pd.DataFrame:
    return pd.read_csv(CSV).groupby("config_key")[["ips", "power_w_total", "mem_util_mean_pct"]].median()


def test_all_runs_present_and_consistent() -> None:
    d = pd.read_csv(CSV)
    assert len(d) == 24 and (d["status"] == "OK").all() and not d["smoke_test"].any()
    assert d.groupby("config_key")["repeat_id"].apply(sorted).tolist() == [[1, 2, 3]] * 8
    assert (d["n_images"] == d["global_batch"] * d["timed_steps"]).all()
    assert (d["ips"] / (d["n_images"] / d["wall_s"]) - 1).abs().max() < 1e-3


def test_gpus_stay_in_sync_only_when_gradients_are_shared() -> None:
    two = pd.read_csv(CSV).query("n_gpus == 2")
    assert (two["weights_match"].astype(str) == two["grad_sync"].astype(str)).all()


@pytest.mark.skipif(not REPORT.is_file(), reason="report is submitted separately")
@pytest.mark.parametrize("row", range(4))
def test_report_table_matches_csv(row: int) -> None:
    section = REPORT.read_text(encoding="utf-8").split("## 9. Supplementary")[1].split("## 10.")[0]
    cells = [c.strip() for c in re.findall(r"^\| (?:ResNet|ViT).*$", section, re.M)[row].strip("|").split("|")]
    model = {"ResNet-50": "resnet50", "ViT-B/16": "vit_b_16"}[cells[0]]
    m = _medians()
    one = m.loc[f"{model}__gpus1__b{64 if cells[1] == 'Strong' else 32}__sync"]
    two = m.loc[f"{model}__gpus2__b32__sync"]
    speedup, power = two["ips"] / one["ips"], two["power_w_total"] / one["power_w_total"]
    want = [one["ips"], two["ips"], speedup, 50 * speedup, speedup / power, two["mem_util_mean_pct"] / one["mem_util_mean_pct"] / power]
    for shown, value, tol in zip(cells[2:], want, [0.051, 0.051, 0.0051, 0.51, 0.0051, 0.0051]):
        assert abs(float(shown.strip("×%")) - value) <= tol, (cells, value)


def test_cloud_rows_never_enter_laptop_results() -> None:
    for p in (ROOT / "results").glob("stage*.csv"):
        assert "Tesla T4" not in p.read_text(encoding="utf-8"), p.name

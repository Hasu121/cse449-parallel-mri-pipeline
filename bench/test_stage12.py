"""Stage 12 tests: the corrected tuner's pass mark, checked on the saved runs."""

from __future__ import annotations

import pandas as pd

from bench.stage12_tuner import PRED, SWEEP, pick, summary


def test_pick_prefers_fewest_workers_within_five_percent() -> None:
    assert pick({(4, 1): 96.0, (8, 2): 100.0, (4, 0): 90.0}) == (4, 1)


def test_picks_saved_first_and_all_runs_logged() -> None:
    p, s = pd.read_csv(PRED), pd.read_csv(SWEEP)
    assert p.timestamp_utc.max() <= s.timestamp_utc.min()
    assert len(s) == 168 and not s.duplicated(["config_key", "repeat_id"]).any()
    assert s.ocl_device.str.contains("Intel").all()


def test_pass_mark_set_in_advance() -> None:
    x = summary()
    assert (x.new_loss_pct <= 10).all() and x.new_loss_pct.mean() < x.old_loss_pct.mean()

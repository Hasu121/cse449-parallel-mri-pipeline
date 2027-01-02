"""Stage 11: does the "slowest step" rule say correctly when more workers help?

Uses only saved files. The speed predictions were written before the runs (Stages 4, 8 and 9), but
this way of scoring them was chosen afterwards. Each step compares one tested worker count with the
next for the same model and workload. A step "helps" if median speed rises by more than 5%.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
SETS = [("light", "stage4_autotuner_predictions", "stage4_sweep", ["model", "batch_size"]),
        ("denoise (Stage 8)", "stage8_tuner_predictions", "stage8_tuner_sweep", ["level", "model"]),
        ("denoise (Stage 9)", "stage9_tuner_predictions", "stage9_tuner_sweep", ["level", "model"])]


def steps(threshold: float = 0.05) -> pd.DataFrame:
    rows = []
    for name, pred, sweep, keys in SETS:
        s = pd.read_csv(RES / f"{sweep}.csv")
        by = keys + ["n_workers"]
        med = s[s.status == "OK"].groupby(by).steady_state_ips.median().rename("ips").reset_index()
        d = pd.read_csv(RES / f"{pred}.csv").merge(med, on=by, how="left")
        for g, x in d.groupby(keys):
            x = x.sort_values("n_workers").to_dict("records")
            for a, b in zip(x, x[1:]):
                pg, mg = b["predicted_ips"] / a["predicted_ips"] - 1, b["ips"] / a["ips"] - 1
                ran = mg == mg
                rows.append({"set": name, "case": "/".join(map(str, g)), "from_workers": a["n_workers"], "to_workers": b["n_workers"],
                             "predicted_gain_pct": round(100 * pg, 1), "measured_gain_pct": round(100 * mg, 1) if ran else None,
                             "outcome": "could not run" if not ran else "helps" if mg > threshold else "slower" if mg < -threshold else "little change",
                             "rule_correct": (pg > threshold) == (mg > threshold) if ran else None})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = steps()
    df.to_csv(RES / "stage11_rule_check.csv", index=False, lineterminator="\n")
    print(df.groupby(["set", "outcome"]).size().unstack(fill_value=0))
    for t in (0.03, 0.05, 0.10):
        r = steps(t).dropna(subset="rule_correct")
        print(t, int(r.rule_correct.sum()), "of", len(r), "correct;", "always-helps rule:", int((r.measured_gain_pct > 100 * t).sum()))
    sys.exit(0)

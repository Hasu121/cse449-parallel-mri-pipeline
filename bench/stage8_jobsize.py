"""Stage 8: does the best worker count depend on job size? (analysis of existing CSVs, no new runs)

Stage 4 chose N on steady-state speed only and never compared its pick with N=0 or with a fixed N.
Total time for a job of J images is startup(N) + J / rate(N). The predictor uses only the Stage 4
calibration (made before the sweep) and Stage 2 DataLoader start-up times, then is judged on the
Stage 4 sweep. The fixed-N rows are the baselines a tuner has to beat.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
JOBS = [1_000, 5_505, 20_000, 100_000, 1_000_000]
NS = [0, 1, 2, 4, 6, 8]


def main() -> None:
    s2 = pd.read_csv(RES / "stage2_pipeline.csv")
    s2 = s2[(s2.pipeline == "pytorch_dataloader") & (s2.n_workers > 0)]
    per_worker, base = np.polyfit(s2.n_workers, s2.startup_s, 1)
    pred = pd.read_csv(RES / "stage4_autotuner_predictions.csv").pivot(index=["model", "batch_size"], columns="n_workers", values="predicted_ips")[NS]
    sw = pd.read_csv(RES / "stage4_sweep.csv")
    sw = sw[sw.status == "OK"].groupby(["model", "batch_size", "n_workers"])[["steady_state_ips", "startup_s"]].median().unstack()
    rate, start = sw["steady_state_ips"][NS], sw["startup_s"][NS]
    st_hat = pd.Series({n: 0.0 if n == 0 else base + per_worker * n for n in NS})
    rows = []
    for j in JOBS:
        true = start + j / rate
        pick = (st_hat + j / pred).idxmin(axis=1)
        regret = lambda ns: 100 * (np.array([true.loc[k, n] for k, n in ns.items()]) / true.min(axis=1).to_numpy() - 1)
        policies = {"job_size_aware": pick} | {f"fixed_N{n}": pd.Series(n, index=true.index) for n in NS}
        policies["stage4_autotuner_v1"] = policies["fixed_N1"]  # v1 picked N=1 for all nine pairs
        for name, p in policies.items():
            r = regret(p)
            rows.append({"job_images": j, "policy": name, "mean_regret_pct": r.mean(), "max_regret_pct": r.max(),
                         "picks": " ".join(map(str, p)), "true_best": " ".join(map(str, true.idxmin(axis=1)))})
    df = pd.DataFrame(rows).round(2)
    df.to_csv(RES / "stage8_jobsize.csv", index=False, lineterminator="\n")
    be = start[1].sub(start[0]) / (1 / rate[0] - 1 / rate[1])
    be = be.where(rate[1] > rate[0]).rename("break_even_images_N1_vs_N0").round(0)
    be.to_csv(RES / "stage8_break_even.csv", lineterminator="\n")
    print(f"startup ~ {base:.2f} + {per_worker:.2f} N s")
    print(df.pivot(index="policy", columns="job_images", values="mean_regret_pct"))
    print(df[df.policy == "job_size_aware"][["job_images", "picks", "true_best"]].to_string())
    print(be)


if __name__ == "__main__":
    main()

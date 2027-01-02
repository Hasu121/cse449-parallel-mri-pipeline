"""Stage 12: does measuring the CPU and integrated GPU together fix the tuner?

Rethink gate
  Problem (Stage 11, denoise_heavy): adding the separate CPU and iGPU speeds ignored that they slow
  each other down, and the ResNet-50 pick lost 19%.
  Fix: measure preparation with both running together, then predict min(joint rate, RTX rate) and pick
  the fewest workers within 5% of the best prediction. No pipeline run is used.
  Test: two workloads not used to design the fix (denoise_light, denoise_medium). All picks are saved
  before any pipeline run.
  Pass mark, set in advance: the new pick loses at most 10% against the best tested setting in all four
  cases, and less on average than the old pick.
  Simple rivals: `copy` (best Stage 11 setting, 8+2) and `all` (every worker, 20+2).
  Failure modes guarded: as in Stage 11. Joint rates are the mean of two passes in shuffled order.

Usage: python bench/stage12_tuner.py predict|pipeline|all  (--smoke: short code test outside results/)
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":  # before cv2 is imported; spawned workers inherit it
    os.environ["CSE449_OCL_VENDOR"] = "Intel"
    os.environ["OPENCV_OPENCL_DEVICE"] = "Intel:GPU:"

import numpy as np

import bench.stage11_igpu as s11
from src.denoise import opencl_device_name

PRED, SWEEP = (s11.OUT / f"stage12_{n}.csv" for n in ("predictions", "pipeline"))
LEVELS = ("denoise_light", "denoise_medium")
CPU_N, IGPU_K = ((0, 4), (0, 1)) if s11.SMOKE else ((0, 4, 8, 12, 20), (0, 1, 2))
CONFIGS = [(c, k) for c in CPU_N for k in IGPU_K if c + k]
COPY, ALL = ((4, 1), (4, 1)) if s11.SMOKE else ((8, 2), (20, 2))


def pick(pred: dict[tuple[int, int], float]) -> tuple[int, int]:
    """Fewest workers within 5% of the best predicted speed."""
    best = max(pred.values())
    return min((x for x in pred if pred[x] >= 0.95 * best), key=lambda x: (sum(x), x[1]))


def predict(paths: list[str]) -> None:
    if PRED.exists():
        return
    import pandas as pd
    import torch
    from src.autotuner import calibrate_gpu_and_h2d_rates
    from src.preprocess import preprocess_file_path

    cells = [(lv, *x) for lv in LEVELS for x in CONFIGS] * (1 if s11.SMOKE else 2)
    random.Random(s11.SEED).shuffle(cells)
    got: dict[tuple, list] = {}
    for lv, c, k in cells:
        got.setdefault((lv, c, k), []).append(s11.prep_rates(c, k, paths, lv))
    rate = {key: np.mean(v, axis=0) for key, v in got.items()}
    pool = torch.from_numpy(np.stack([preprocess_file_path(p) for p in paths[:64]])).pin_memory()
    h2d, gpu = calibrate_gpu_and_h2d_rates(pool, list(s11.MODELS), [32])
    rows = []
    for lv in LEVELS:
        for m in s11.MODELS:
            dev = 1 / (1 / h2d[32] + 1 / gpu[m, 32])
            old = {(c, k): min((rate[lv, c, 0][0] if c else 0) + (rate[lv, 0, k][1] if k else 0), dev) for c, k in CONFIGS}
            new = {(c, k): min(sum(rate[lv, c, k]), dev) for c, k in CONFIGS}
            picks = {"old": pick(old), "new": pick(new), "copy": COPY, "all": ALL}
            rows += [{"level": lv, "model": m, "cpu_workers": c, "igpu_workers": k, "joint_cpu_rate": rate[lv, c, k][0], "joint_igpu_rate": rate[lv, c, k][1],
                      "rtx_rate": dev, "old_predicted_ips": old[c, k], "new_predicted_ips": new[c, k],
                      **{f"picked_{n}": (c, k) == v for n, v in picks.items()}, "timestamp_utc": s11._now()} for c, k in CONFIGS]
            print(lv, m, {n: v for n, v in picks.items()}, flush=True)
    pd.DataFrame(rows).round(2).to_csv(PRED, index=False, lineterminator="\n")


def pipeline(paths: list[str]) -> None:
    from bench.harness import GpuMonitor, ResumableCsvCheckpoint
    from src.models import build_inference_model
    from src.pipeline import run_custom_shm_ring_l2

    ck = ResumableCsvCheckpoint(SWEEP, ["config_key", "repeat_id", "level", "model", "cpu_workers", "igpu_workers", "ocl_device", "n_items",
                                        "startup_s", "steady_state_s", "steady_state_ips", "gpu_idle_pct", "gpu_temp_end_c", "status", "error_msg", "timestamp_utc"])
    dev, items, mon = opencl_device_name(), list(enumerate(paths[:s11.N_ITEMS])), GpuMonitor()
    models = {m: build_inference_model(m) for m in s11.MODELS}
    for r in range(1, s11.REPEATS + 1):
        cells = [(lv, m, c, k) for lv in LEVELS for m in s11.MODELS for c, k in CONFIGS]
        random.Random(s11.SEED + 100 + r).shuffle(cells)
        for lv, m, c, k in cells:
            key = f"S12__{lv}__{m}__C{c}__I{k}"
            if ck.is_done(key, r):
                continue
            mon.enforce_thermal_gate()
            row = {"config_key": key, "repeat_id": r, "level": lv, "model": m, "cpu_workers": c, "igpu_workers": k, "ocl_device": dev, "n_items": len(items)}
            try:
                res = run_custom_shm_ring_l2(models[m], items, warmup_items=items[:64], n_workers=c + k, ring_slots=max(2, 2 * (c + k)),
                                             queue_timeout_s=60.0, worker_modes=s11._modes(c, k, lv))
                row |= {x: round(res[x], 4) for x in ("startup_s", "steady_state_s", "gpu_idle_pct")}
                row |= {"steady_state_ips": round(len(items) / res["steady_state_s"], 2), "status": "OK"}
            except Exception as exc:  # logged, never hidden (Hard Rule 4)
                row |= {"status": "ERROR", "error_msg": repr(exc)[:300]}
            ck.append_row(row | {"gpu_temp_end_c": mon.query_snapshot()["temp_c"], "timestamp_utc": s11._now()})
            print(r, key, row.get("steady_state_ips"), row["status"], flush=True)
    mon.shutdown()


def summary():
    """Loss of each pick against the best tested setting, in percent."""
    import pandas as pd
    p, s = pd.read_csv(PRED), pd.read_csv(SWEEP)
    keys = ["level", "model", "cpu_workers", "igpu_workers"]
    d = p.merge(s[s.status == "OK"].groupby(keys).steady_state_ips.median().rename("ips").reset_index(), on=keys, how="left")
    rows = []
    for (lv, m), x in d.groupby(["level", "model"]):
        b = x.loc[x.ips.idxmax()]
        row = {"level": lv, "model": m, "best": f"{b.cpu_workers}+{b.igpu_workers}", "best_ips": b.ips, "best_cpu_only_ips": x[x.igpu_workers == 0].ips.max()}
        for n in ("old", "new", "copy", "all"):
            y = x[x[f"picked_{n}"]].iloc[0]
            row |= {f"{n}_pick": f"{y.cpu_workers}+{y.igpu_workers}", f"{n}_loss_pct": round(100 * (1 - y.ips / b.ips), 1)}
        row |= {f"{n}_error_pct": round(100 * (x[f"{n}_predicted_ips"] / x.ips - 1).abs().mean(), 1) for n in ("old", "new")}
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    s11.OUT.mkdir(exist_ok=True)
    todo = [a for a in sys.argv[1:] if a != "--smoke"] or ["all"]
    for name, fn in {"predict": predict, "pipeline": pipeline}.items():
        if name in todo or todo == ["all"]:
            print(f"== {name}", flush=True)
            fn(s11._paths())
    if SWEEP.exists():
        summary().to_csv(s11.OUT / "stage12_summary.csv", index=False, lineterminator="\n")
        print(summary().T.to_string())

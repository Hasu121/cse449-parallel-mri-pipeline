"""Stage 11: can the integrated GPU help a pipeline that already has a discrete GPU?

Rethink gate
  Rule under test: a processor helps only if it speeds up the slowest step. Denoising runs on CPU
  workers, integrated-GPU workers or both, which pull batches from one queue; the RTX runs the model.
  Prediction (saved before any pipeline run): speed = min(CPU rate + iGPU rate, RTX rate). So the
  iGPU should help ResNet-50, whose CPU step is slowest, but not ViT-B/16 once the CPU keeps up.
  The sum ignores contention for RAM, power and heat. `contention` measures that separately.
Failure modes guarded: OpenCV silently using the RTX (device vendor is checked in every worker);
OpenCL kernels compiling inside the timed window (all workers warm up, then start together).
Old results came from discrete-only mode, so the CPU-only baseline is repeated here.

Usage: python bench/stage11_igpu.py check|predict|pipeline|contention|all   (add --smoke to test the
code on any OpenCL device; smoke output goes to a temporary folder, never to results/)
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SMOKE = "--smoke" in sys.argv
if __name__ == "__main__":  # must happen before cv2 is imported; spawned workers inherit it
    os.environ["CSE449_OCL_VENDOR"] = "NVIDIA" if SMOKE else "Intel"
    os.environ["OPENCV_OPENCL_DEVICE"] = os.environ["CSE449_OCL_VENDOR"] + ":GPU:"

import numpy as np

from src.denoise import IGPU_SUFFIX, opencl_device_name, preprocess_with_denoise
from src.preprocess import ALL_LOGICAL_CPUS, apply_process_affinity, enforce_single_thread

OUT = Path(tempfile.gettempdir()) / "cse449_smoke" if SMOKE else ROOT / "results"
PRED, SWEEP, CONT, CHECK = (OUT / f"stage11_{n}.csv" for n in ("predictions", "pipeline", "contention", "check"))
LEVEL, MODELS, SEED = "denoise_heavy", ("resnet50", "vit_b_16"), 44914
CPU_N, IGPU_K = ((4,), (1,)) if SMOKE else ((4, 8, 12, 20), (1, 2, 4))
CONFIGS = [(c, k) for c in (0, *CPU_N) for k in (0, *IGPU_K) if c + k]
N_ITEMS, REPEATS, WINDOW_S = (256, 1, 1.0) if SMOKE else (2048, 3, 4.0)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _modes(c: int, k: int, level: str = LEVEL) -> list[str]:
    return [level] * c + [level + IGPU_SUFFIX] * k


def _paths() -> list[str]:
    import pandas as pd
    m = pd.read_csv(ROOT / "data" / "manifest.csv")
    return [str(ROOT / p) for p in m.loc[m["split"] == "train", "rel_path"]]


def _prep_worker(mode: str, paths: list[str], barrier, seconds: float, out) -> None:
    try:
        enforce_single_thread()
        apply_process_affinity(ALL_LOGICAL_CPUS)
        for p in paths[:3]:
            preprocess_with_denoise(p, mode)
        barrier.wait(timeout=120)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            preprocess_with_denoise(paths[n % len(paths)], mode)
            n += 1
        out.put((mode, n / (time.perf_counter() - t0), ""))
    except BaseException as exc:
        barrier.abort()
        out.put((mode, 0.0, repr(exc)))


def prep_rates(c: int, k: int, paths: list[str], level: str = LEVEL) -> tuple[float, float]:
    """Images/s prepared by the CPU workers and by the iGPU workers, running at the same time."""
    ctx = mp.get_context("spawn")
    modes, barrier, out = _modes(c, k, level), ctx.Barrier(c + k), ctx.Queue()
    procs = [ctx.Process(target=_prep_worker, args=(m, paths[i::c + k][:64], barrier, WINDOW_S, out)) for i, m in enumerate(modes)]
    for p in procs:
        p.start()
    got = [out.get(timeout=180) for _ in procs]
    for p in procs:
        p.join()
    errors = [e for *_, e in got if e and "BrokenBarrier" not in e]
    if errors:
        raise RuntimeError(errors[0])
    return tuple(sum(r for m, r, _ in got if m.endswith(IGPU_SUFFIX) == g) for g in (False, True))


def check(paths: list[str]) -> None:
    """Same images on both devices, plus the time of each part of an iGPU call."""
    import cv2
    import pandas as pd
    from src.preprocess import brain_contour_crop_rgb, decode_jpeg_bytes_to_rgb
    from src.denoise import DENOISE_LEVELS

    enforce_single_thread()
    dev, (tw, sw), rows = opencl_device_name(), DENOISE_LEVELS[LEVEL], []
    for i, p in enumerate(paths[::40][:20 if SMOKE else 130]):
        g = cv2.cvtColor(brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(Path(p).read_bytes())), cv2.COLOR_RGB2GRAY)
        t = [time.perf_counter()]
        a = cv2.fastNlMeansDenoising(g, None, 10, tw, sw); t.append(time.perf_counter())
        u = cv2.UMat(g); cv2.ocl.finish(); t.append(time.perf_counter())
        v = cv2.fastNlMeansDenoising(u, None, 10, tw, sw); cv2.ocl.finish(); t.append(time.perf_counter())
        b = v.get(); t.append(time.perf_counter())
        d, ms = np.abs(a.astype(int) - b.astype(int)), np.diff(t) * 1e3
        rows.append({"device": dev, "image": i, "cpu_ms": ms[0], "copy_in_ms": ms[1], "igpu_ms": ms[2], "copy_out_ms": ms[3],
                     "max_pixel_diff": d.max(), "mean_pixel_diff": d.mean(), "timestamp_utc": _now()})
    df = pd.DataFrame(rows[2:])  # the first calls compile the kernels
    if not CHECK.exists():
        df.round(4).to_csv(CHECK, index=False, lineterminator="\n")
    print(dev, df.drop(columns=["device", "image", "timestamp_utc"]).describe().loc[["50%", "max"]].round(3).to_string(), sep="\n")


def predict(paths: list[str]) -> None:
    if PRED.exists():
        return
    import pandas as pd
    solo = {(c, k): prep_rates(c, k, paths) for c, k in CONFIGS if c == 0 or k == 0}
    import torch
    from src.autotuner import calibrate_gpu_and_h2d_rates
    from src.preprocess import preprocess_file_path
    pool = torch.from_numpy(np.stack([preprocess_file_path(p) for p in paths[:64]])).pin_memory()
    h2d, gpu = calibrate_gpu_and_h2d_rates(pool, list(MODELS), [32])
    rows = []
    for m in MODELS:
        dev = 1 / (1 / h2d[32] + 1 / gpu[m, 32])
        pred = {(c, k): min((solo[c, 0][0] if c else 0) + (solo[0, k][1] if k else 0), dev) for c, k in CONFIGS}
        best = max(pred.values())
        star = min((x for x in CONFIGS if pred[x] >= 0.95 * best), key=lambda x: (sum(x), x[1]))
        rows += [{"model": m, "cpu_workers": c, "igpu_workers": k, "cpu_rate": solo[c, 0][0] if c else 0.0, "igpu_rate": solo[0, k][1] if k else 0.0,
                  "rtx_rate": dev, "predicted_ips": pred[c, k], "slowest_step": "rtx" if pred[c, k] >= dev else "preparation",
                  "picked": (c, k) == star, "timestamp_utc": _now()} for c, k in CONFIGS]
    pd.DataFrame(rows).round(2).to_csv(PRED, index=False, lineterminator="\n")
    print(pd.DataFrame(rows).round(1).drop(columns="timestamp_utc").to_string())


def pipeline(paths: list[str]) -> None:
    from bench.harness import GpuMonitor, ResumableCsvCheckpoint
    from src.models import build_inference_model
    from src.pipeline import run_custom_shm_ring_l2

    ck = ResumableCsvCheckpoint(SWEEP, ["config_key", "repeat_id", "level", "model", "cpu_workers", "igpu_workers", "ocl_device", "n_items",
                                        "startup_s", "steady_state_s", "steady_state_ips", "gpu_idle_pct", "gpu_temp_end_c", "status", "error_msg", "timestamp_utc"])
    dev, items, mon = opencl_device_name(), list(enumerate(paths[:N_ITEMS])), GpuMonitor()
    models = {m: build_inference_model(m) for m in MODELS}
    for r in range(1, REPEATS + 1):
        cells = [(m, c, k) for m in MODELS for c, k in CONFIGS]
        random.Random(SEED + r).shuffle(cells)
        for m, c, k in cells:
            key = f"S11__{LEVEL}__{m}__C{c}__I{k}"
            if ck.is_done(key, r):
                continue
            mon.enforce_thermal_gate()
            row = {"config_key": key, "repeat_id": r, "level": LEVEL, "model": m, "cpu_workers": c, "igpu_workers": k, "ocl_device": dev, "n_items": len(items)}
            try:
                res = run_custom_shm_ring_l2(models[m], items, warmup_items=items[:64], n_workers=c + k, ring_slots=2 * (c + k),
                                             queue_timeout_s=60.0, worker_modes=_modes(c, k))
                row |= {x: round(res[x], 4) for x in ("startup_s", "steady_state_s", "gpu_idle_pct")}
                row |= {"steady_state_ips": round(len(items) / res["steady_state_s"], 2), "status": "OK"}
            except Exception as exc:  # logged, never hidden (Hard Rule 4)
                row |= {"status": "ERROR", "error_msg": repr(exc)[:300]}
            ck.append_row(row | {"gpu_temp_end_c": mon.query_snapshot()["temp_c"], "timestamp_utc": _now()})
            print(r, key, row.get("steady_state_ips"), row["status"], flush=True)
    mon.shutdown()


def contention(paths: list[str]) -> None:
    """Preparation only, RTX idle: each side's speed alone and while the other side is working."""
    from bench.harness import ResumableCsvCheckpoint
    ck = ResumableCsvCheckpoint(CONT, ["config_key", "repeat_id", "cpu_workers", "igpu_workers", "cpu_ips", "igpu_ips", "total_ips", "status", "error_msg", "timestamp_utc"])
    for r in range(1, REPEATS + 1):
        cells = list(CONFIGS)
        random.Random(SEED - r).shuffle(cells)
        for c, k in cells:
            key = f"S11C__{LEVEL}__C{c}__I{k}"
            if ck.is_done(key, r):
                continue
            row = {"config_key": key, "repeat_id": r, "cpu_workers": c, "igpu_workers": k}
            try:
                a, b = prep_rates(c, k, paths)
                row |= {"cpu_ips": round(a, 2), "igpu_ips": round(b, 2), "total_ips": round(a + b, 2), "status": "OK"}
            except Exception as exc:
                row |= {"status": "ERROR", "error_msg": repr(exc)[:300]}
            ck.append_row(row | {"timestamp_utc": _now()})
            print(r, key, row.get("total_ips"), row["status"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    steps = {"check": check, "predict": predict, "pipeline": pipeline, "contention": contention}
    todo = [a for a in sys.argv[1:] if a != "--smoke"] or ["all"]
    for name in steps if todo == ["all"] else todo:
        print(f"== {name}", flush=True)
        steps[name](_paths())

"""Stage 8 (Session 8) systems re-checks. New CSVs only; earlier stages are never modified.

Rethink gate
  (The CPU affinity re-check lives in bench/stage8_affinity.py, which must stay torch-free.)
  overlap  : Stage 3 compared dual-stream against *pageable* transfers. Overlap can hide at most
             the H2D time (~1.6 of ~35 ms = ~5%). Compare pinned vs dual interleaved after a soak.
  tuner    : Give the unchanged v1 rule a CPU-heavy workload where N*=1 is wrong. Predictions are
             written before any pipeline run, and compared with fixed-N baselines.
Failure modes guarded: thermal drift (soak + shuffled/interleaved order), DataLoader prefetch
bias (2N warm-up batches discarded and 2N extra batches queued beyond the timed window).
Usage: python bench/stage8_systems.py overlap|tuner
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bench.harness import GpuMonitor, ResumableCsvCheckpoint
from src.autotuner import calibrate_gpu_and_h2d_rates, predict_throughput, select_optimal_workers
from src.gpu_bench import run_l3b_transfer_mode
from src.models import build_inference_model, forward_fp16
from src.preprocess import enforce_single_thread, preprocess_file_path
from src.denoise import denoise_checksum
from src.workloads import DenoiseDataset, barrier_init, wait_ready, worker_init

RES = ROOT / "results"
SEED = 44914


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _paths(split: str | None = None) -> list[str]:
    m = pd.read_csv(ROOT / "data" / "manifest.csv")
    if split:
        m = m[m["split"] == split]
    return [str(ROOT / p) for p in m["rel_path"]]


def overlap(repeats: int = 12) -> None:
    ck = ResumableCsvCheckpoint(RES / "stage8_overlap.csv", [
        "config_key", "repeat_id", "transfer_mode", "n_items", "steady_state_ips", "mean_h2d_ms", "mean_gpu_ms",
        "gpu_clock_end_mhz", "gpu_temp_end_c", "status", "timestamp_utc"])
    enforce_single_thread()
    mon = GpuMonitor()
    x = np.stack([preprocess_file_path(p) for p in _paths("train")[:256]])
    pageable = [torch.from_numpy(x[(i % 8) * 32:(i % 8) * 32 + 32].copy()) for i in range(64)]
    pinned = [t.pin_memory() for t in pageable]
    model = build_inference_model("resnet50")
    modes = ["blocking_pageable", "pinned_default_stream", "dual_stream_overlap"]
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 20:  # reach a warm steady clock before any timed run
        run_l3b_transfer_mode(model, pageable, pinned, transfer_mode=modes[1])
    for r in range(1, repeats + 1):
        random.Random(SEED + r).shuffle(modes)
        for m in modes:
            key = f"S8O__resnet50__B32__{m}"
            if ck.is_done(key, r):
                continue
            res = run_l3b_transfer_mode(model, pageable, pinned, transfer_mode=m)
            s = mon.query_snapshot()
            ck.append_row({"config_key": key, "repeat_id": r, "transfer_mode": m, "n_items": 2048,
                           "steady_state_ips": round(2048 / res["steady_state_s"], 2), "mean_h2d_ms": res["mean_h2d_ms"],
                           "mean_gpu_ms": res["mean_gpu_ms"], "gpu_clock_end_mhz": s["clock_mhz"], "gpu_temp_end_c": s["temp_c"],
                           "status": "OK", "timestamp_utc": _now()})
    mon.shutdown()


TUNER_N = [1, 2, 4, 6, 8, 12]
TUNER_MODELS = ["resnet50", "vit_b_16", "unet2d"]


STAGE8_LEVELS = ("denoise_light", "denoise_heavy")  # denoise_medium is reserved for Stage 9


def _calibrate_and_register(paths: list[str]) -> None:
    out = RES / "stage8_tuner_predictions.csv"
    if out.exists():
        return
    t0 = time.perf_counter()
    cpu: dict[tuple[str, int], float] = {}
    for lv in STAGE8_LEVELS:
        for n in TUNER_N:
            jobs = [(p, lv) for p in paths[:128]] * (1 if n < 4 else 4)
            ctx = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(n, mp_context=ctx, initializer=barrier_init, initargs=(ctx.Barrier(n),)) as ex:
                list(ex.map(wait_ready, range(n)))  # every worker is up before timing starts
                t = time.perf_counter()
                list(ex.map(denoise_checksum, jobs, chunksize=4))
                cpu[lv, n] = len(jobs) / (time.perf_counter() - t)
    pool = torch.from_numpy(np.stack([preprocess_file_path(p) for p in paths[:64]])).pin_memory()
    h2d, gpu = calibrate_gpu_and_h2d_rates(pool, TUNER_MODELS, [32])
    cal_s = time.perf_counter() - t0
    rows = []
    for lv in STAGE8_LEVELS:
        for m in TUNER_MODELS:
            pred = {n: predict_throughput({k: cpu[lv, k] for k in TUNER_N}, h2d[32], gpu[m, 32], n) for n in TUNER_N}
            star = select_optimal_workers({n: v[0] for n, v in pred.items()})
            rows += [{"level": lv, "model": m, "n_workers": n, "r_cpu_ips": round(cpu[lv, n], 2), "r_gpu_ips": round(gpu[m, 32], 2),
                      "predicted_ips": round(pred[n][0], 2), "predicted_bottleneck": pred[n][1], "n_star": star,
                      "calibration_s": round(cal_s, 2), "timestamp_utc": _now()} for n in TUNER_N]
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")
    print(f"registered predictions in {cal_s:.1f}s")


def _tuner_checkpoint() -> ResumableCsvCheckpoint:
    return ResumableCsvCheckpoint(RES / "stage8_tuner_sweep.csv", [
        "config_key", "repeat_id", "level", "model", "n_workers", "batch_size", "n_items", "startup_s", "steady_state_s",
        "steady_state_ips", "queue_wait_pct", "gpu_clock_end_mhz", "gpu_temp_end_c", "status", "error_msg", "timestamp_utc"])


def tuner(repeats: int = 3) -> None:
    """Run each (level, N) cell in its own process with a time limit, so a stuck cell is logged."""
    _calibrate_and_register(_paths("train")[::11])
    grid = [(lv, n) for lv in STAGE8_LEVELS for n in TUNER_N]
    random.Random(SEED).shuffle(grid)
    for lv, n in grid:
        proc = subprocess.Popen([sys.executable, __file__, "cell", lv, str(n)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            log = proc.communicate(timeout=300)[0]
            reason = f"exit {proc.returncode}"
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            log, reason = proc.communicate()[0], "no progress for 300 s"
        if "WinError 1455" in log:
            reason += "; WinError 1455 (Windows commit limit) while spawning workers"
        ck = _tuner_checkpoint()
        for m in TUNER_MODELS:
            for r in range(1, repeats + 1):
                key = f"S8T__{lv}__{m}__N{n}"
                if not ck.is_done(key, r):
                    ck.append_row({"config_key": key, "repeat_id": r, "level": lv, "model": m, "n_workers": n, "batch_size": 32,
                                   "status": "ERROR", "error_msg": reason, "timestamp_utc": _now()})
        print(lv, n, reason, flush=True)


def tuner_cell(only_lv: str, only_n: int, repeats: int = 3, timed_batches: int = 32) -> None:
    enforce_single_thread()
    paths = _paths("train")[::11]
    ck = _tuner_checkpoint()
    mon = GpuMonitor()
    if all(ck.is_done(f"S8T__{only_lv}__{m}__N{only_n}", r) for m in TUNER_MODELS for r in range(1, repeats + 1)):
        return
    models = {m: build_inference_model(m) for m in TUNER_MODELS}
    for m in models.values():
        for _ in range(3):
            forward_fp16(m, torch.zeros((32, 3, 224, 224), device="cuda"))
    for lv, n in [(only_lv, only_n)]:
        jobs = [(m, r) for r in range(1, repeats + 1) for m in TUNER_MODELS]
        random.Random(SEED + n).shuffle(jobs)
        jobs = [(m, r) for m, r in jobs if not ck.is_done(f"S8T__{lv}__{m}__N{n}", r)]
        if not jobs:
            continue
        pad = 2 * n  # full prefetch depth: discarded before, and still queued after, the timed window
        loader = DataLoader(DenoiseDataset(paths, lv, (2 * pad + timed_batches) * 32), batch_size=32, num_workers=n,
                            pin_memory=True, prefetch_factor=2, persistent_workers=True, worker_init_fn=worker_init,
                            multiprocessing_context="spawn", timeout=120)
        startup = None
        for m, r in jobs:
            mon.enforce_thermal_gate()
            row = {"config_key": f"S8T__{lv}__{m}__N{n}", "repeat_id": r, "level": lv, "model": m, "n_workers": n,
                   "batch_size": 32, "n_items": timed_batches * 32}
            try:
                t_i = time.perf_counter()
                it = iter(loader)
                wait = 0.0
                for b in range(pad + timed_batches):
                    if b == pad:
                        torch.cuda.synchronize()
                        t0, wait = time.perf_counter(), 0.0
                    tq = time.perf_counter()
                    x = next(it)
                    wait += time.perf_counter() - tq
                    if startup is None:
                        startup = time.perf_counter() - t_i
                    forward_fp16(models[m], x.to("cuda", non_blocking=True)).float().cpu()
                dt = time.perf_counter() - t0
                for _ in it:
                    pass
                s = mon.query_snapshot()
                row |= {"startup_s": round(startup, 3), "steady_state_s": round(dt, 4), "steady_state_ips": round(timed_batches * 32 / dt, 2),
                        "queue_wait_pct": round(100 * wait / dt, 2), "gpu_clock_end_mhz": s["clock_mhz"], "gpu_temp_end_c": s["temp_c"], "status": "OK"}
            except Exception as exc:  # logged, never hidden (Hard Rule 4)
                row |= {"status": "OOM" if isinstance(exc, torch.OutOfMemoryError) else "ERROR", "error_msg": repr(exc)[:300]}
            ck.append_row(row | {"timestamp_utc": _now()})
            if row["status"] != "OK":
                break
        if loader._iterator is not None:
            loader._iterator._shutdown_workers()
        del loader
        print(lv, n, "done", flush=True)
    mon.shutdown()


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        tuner_cell(sys.argv[2], int(sys.argv[3]))
    else:
        {"overlap": overlap, "tuner": tuner}[sys.argv[1]]()

"""Stage 9: test the memory- and job-size-aware tuner on a workload it has not seen (denoise_medium).

Rethink gate
  Hypothesis: capping N by free commit memory removes the picks that could not run in Stage 8.
  Failure mode: Windows can grow the page file, so the cap may be too strict. N=12 is still
  attempted, so a cap that is too strict shows up as lost speed.
Picks are written to stage9_tuner_predictions.csv before any pipeline run.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil
import torch
from torch.utils.data import DataLoader

import bench.stage8_systems as s8
from src.autotuner import available_commit_gb, calibrate_gpu_and_h2d_rates, plan_workers, predict_throughput, select_optimal_workers
from src.denoise import denoise_checksum
from src.preprocess import preprocess_file_path
from src.workloads import DenoiseDataset, barrier_init, wait_ready, worker_init

LEVEL, NS, RESERVE_GB = "denoise_medium", s8.TUNER_N, 1.0
PRED, SWEEP = ROOT / "results" / "stage9_tuner_predictions.csv", ROOT / "results" / "stage9_tuner_sweep.csv"
JOBS = [1_000, 5_505, 100_000]


def _checkpoint() -> s8.ResumableCsvCheckpoint:
    return s8.ResumableCsvCheckpoint(SWEEP, [
        "config_key", "repeat_id", "level", "model", "n_workers", "batch_size", "n_items", "startup_s", "steady_state_s",
        "steady_state_ips", "queue_wait_pct", "gpu_clock_end_mhz", "gpu_temp_end_c", "status", "error_msg", "timestamp_utc"])


s8._tuner_checkpoint = _checkpoint


def _worker_commit_gb(paths: list[str]) -> float:
    """Private (committed) memory of one real DataLoader worker."""
    it = iter(DataLoader(DenoiseDataset(paths, LEVEL, 64), batch_size=32, num_workers=1, pin_memory=True,
                         worker_init_fn=worker_init, multiprocessing_context="spawn", timeout=120))
    next(it)
    size = max(c.memory_info().private for c in psutil.Process().children(recursive=True)) / 2**30
    it._shutdown_workers()
    return size


def register(paths: list[str]) -> None:
    cpu = {}
    for n in NS:
        jobs = [(p, LEVEL) for p in paths[:128]] * (1 if n < 4 else 4)
        ctx = mp.get_context("spawn")
        with cf.ProcessPoolExecutor(n, mp_context=ctx, initializer=barrier_init, initargs=(ctx.Barrier(n),)) as ex:
            list(ex.map(wait_ready, range(n)))
            t = time.perf_counter()
            list(ex.map(denoise_checksum, jobs, chunksize=4))
            cpu[n] = len(jobs) / (time.perf_counter() - t)
    pool = torch.from_numpy(np.stack([preprocess_file_path(p) for p in paths[:64]])).pin_memory()
    h2d, gpu = calibrate_gpu_and_h2d_rates(pool, s8.TUNER_MODELS, [32])
    each, free = _worker_commit_gb(paths), available_commit_gb()
    cap = int((free - RESERVE_GB) / each)
    t8 = pd.read_csv(ROOT / "results" / "stage8_tuner_sweep.csv").query("status == 'OK'")
    slope, base = np.polyfit(t8.n_workers, t8.startup_s, 1)
    startup = {n: base + slope * n for n in NS}
    rows = []
    for m in s8.TUNER_MODELS:
        pred = {n: predict_throughput(cpu, h2d[32], gpu[m, 32], n)[0] for n in NS}
        picks = {"n_star_old": select_optimal_workers(pred), "n_star_capped": plan_workers(pred, cap)}
        picks |= {f"n_star_job_{j}": plan_workers(pred, cap, j, startup) for j in JOBS}
        rows += [{"level": LEVEL, "model": m, "n_workers": n, "r_cpu_ips": round(cpu[n], 2), "r_gpu_ips": round(gpu[m, 32], 2),
                  "predicted_ips": round(pred[n], 2), "predicted_startup_s": round(startup[n], 2), "commit_per_worker_gb": round(each, 3),
                  "free_commit_gb": round(free, 2), "max_workers": cap, **picks, "timestamp_utc": s8._now()} for n in NS]
    pd.DataFrame(rows).to_csv(PRED, index=False, lineterminator="\n")
    print(pd.DataFrame(rows).drop_duplicates("model").T, flush=True)


def main(repeats: int = 3) -> None:
    if not PRED.exists():
        # Separate process, so calibration memory is released before the sweep.
        subprocess.run([sys.executable, __file__, "register"], check=True)
    for n in (6, 2, 12, 1, 8, 4):
        proc = subprocess.Popen([sys.executable, __file__, "cell", str(n)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            log = proc.communicate(timeout=300)[0]
            reason = f"exit {proc.returncode}"
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            log, reason = proc.communicate()[0], "no progress for 300 s"
        if "1455" in log:
            reason += "; WinError 1455 (Windows commit limit)"
        ck = _checkpoint()
        for m in s8.TUNER_MODELS:
            for r in range(1, repeats + 1):
                key = f"S8T__{LEVEL}__{m}__N{n}"
                if not ck.is_done(key, r):
                    ck.append_row({"config_key": key, "repeat_id": r, "level": LEVEL, "model": m, "n_workers": n, "batch_size": 32,
                                   "status": "ERROR", "error_msg": reason, "timestamp_utc": s8._now()})
        print(n, reason, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "register":
        register(s8._paths("train")[::11])
    else:
        s8.tuner_cell(LEVEL, int(sys.argv[2]))

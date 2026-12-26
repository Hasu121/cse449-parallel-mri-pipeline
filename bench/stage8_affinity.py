"""Stage 8 re-check of the thread collapse beyond N=6 (torch-free so spawned workers start fast).

Rethink gate
  Hypothesis: if threads collapse at N=12 while *processes* with negligible IPC (coarse chunks) do
  not, the cause is something shared inside one process (GIL / allocator), not slow E-cores alone.
  Failure mode: `ProcessPoolExecutor` may hand all warm-up tasks to the first worker that is ready,
  so late workers start inside the timed window. A barrier guarantees all N are running first.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import (
    JpegSharedArena, _process_arena_index_checksum, _process_worker_init, resolve_affinity_cpus, run_threads_ram,
)

_BARRIER = None


def _init(barrier, *args) -> None:
    global _BARRIER
    _process_worker_init(*args)
    _BARRIER = barrier


def _ready(_: int) -> None:
    _BARRIER.wait(timeout=60)


def _processes(arena, idx, n, affinity, chunk) -> float:
    ctx = mp.get_context("spawn")
    args = (ctx.Barrier(n), resolve_affinity_cpus(affinity, n), arena.shm.name, arena.offsets, arena.lengths)
    with cf.ProcessPoolExecutor(n, mp_context=ctx, initializer=_init, initargs=args) as ex:
        list(ex.map(_ready, range(n)))
        sum(ex.map(_process_arena_index_checksum, idx[:1024], chunksize=32))
        t0 = time.perf_counter()
        sum(ex.map(_process_arena_index_checksum, idx, chunksize=chunk))
        return time.perf_counter() - t0


def main(repeats: int = 5) -> None:
    import pandas as pd

    from bench.harness import ResumableCsvCheckpoint

    ck = ResumableCsvCheckpoint(ROOT / "results" / "stage8_affinity.csv", [
        "config_key", "repeat_id", "backend", "n_workers", "affinity_mode", "chunksize", "n_items",
        "steady_state_s", "steady_state_ips", "status", "timestamp_utc"])
    paths = [str(ROOT / p) for p in pd.read_csv(ROOT / "data" / "manifest.csv")["rel_path"]]
    arena = JpegSharedArena(paths)
    idx = list(range(arena.count))
    cfgs = [("threads", n, a, 32) for n, a in
            [(6, "unpinned"), (6, "p_cores_only"), (12, "unpinned"), (12, "p_cores_only"), (8, "e_cores_only")]]
    cfgs += [("processes", n, a, 64) for n, a in
             [(6, "unpinned"), (12, "unpinned"), (12, "p_cores_only"), (8, "e_cores_only"), (20, "unpinned")]]
    try:
        for r in range(1, repeats + 1):
            random.Random(44914 + r).shuffle(cfgs)
            for b, n, a, c in cfgs:
                key = f"S8A__{b}__N{n}__{a}__c{c}"
                if ck.is_done(key, r):
                    continue
                s = (run_threads_ram(arena, idx, n, a, warmup_indices=idx[:1024])["steady_state_s"]
                     if b == "threads" else _processes(arena, idx, n, a, c))
                ck.append_row({"config_key": key, "repeat_id": r, "backend": b, "n_workers": n, "affinity_mode": a,
                               "chunksize": c, "n_items": len(idx), "steady_state_s": round(s, 4),
                               "steady_state_ips": round(len(idx) / s, 2), "status": "OK",
                               "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    finally:
        arena.close_and_unlink()


if __name__ == "__main__":
    main()

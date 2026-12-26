"""Stage 9: clean strong-scaling curve (1, 2, 4, 8, 16 workers) for ET_slope, all workers ready before timing."""

from __future__ import annotations

import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stage8_affinity import _processes
from src.preprocess import JpegSharedArena, run_threads_ram

LEVELS = (1, 2, 4, 8, 16)


def main(repeats: int = 3) -> None:
    import pandas as pd

    from bench.harness import ResumableCsvCheckpoint

    ck = ResumableCsvCheckpoint(ROOT / "results" / "stage9_scaling.csv", [
        "config_key", "repeat_id", "backend", "n_workers", "n_items", "steady_state_s", "steady_state_ips", "status", "timestamp_utc"])
    arena = JpegSharedArena([str(ROOT / p) for p in pd.read_csv(ROOT / "data" / "manifest.csv")["rel_path"]])
    idx = list(range(arena.count))
    grid = [(b, n) for b in ("threads", "processes") for n in LEVELS]
    try:
        for r in range(1, repeats + 1):
            random.Random(44914 + r).shuffle(grid)
            for b, n in grid:
                key = f"S9A__{b}__N{n}"
                if ck.is_done(key, r):
                    continue
                s = (run_threads_ram(arena, idx, n, "unpinned", warmup_indices=idx[:1024])["steady_state_s"]
                     if b == "threads" else _processes(arena, idx, n, "unpinned", 64))
                ck.append_row({"config_key": key, "repeat_id": r, "backend": b, "n_workers": n, "n_items": len(idx),
                               "steady_state_s": round(s, 4), "steady_state_ips": round(len(idx) / s, 2), "status": "OK",
                               "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    finally:
        arena.close_and_unlink()


if __name__ == "__main__":
    main()

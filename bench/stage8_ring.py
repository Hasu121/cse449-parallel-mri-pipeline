"""Stage 8: the shared-memory ring on the CPU-heavy workload, at worker counts DataLoader cannot reach.

Rethink gate: each DataLoader worker loads CUDA and commits ~1 GB, so N=12 can exceed the Windows
commit limit. Ring workers are torch-free and should run at N=12 to 20. Torch is imported inside
main() because spawned workers re-import this file. Failures are logged as rows.
"""

from __future__ import annotations

import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(repeats: int = 3) -> None:
    import pandas as pd

    from bench.harness import GpuMonitor, ResumableCsvCheckpoint
    from src.models import build_inference_model
    from src.pipeline import run_custom_shm_ring_l2

    ck = ResumableCsvCheckpoint(ROOT / "results" / "stage8_ring.csv", [
        "config_key", "repeat_id", "level", "model", "n_workers", "ring_slots", "n_items", "startup_s", "steady_state_s",
        "steady_state_ips", "gpu_idle_pct", "status", "error_msg", "timestamp_utc"])
    man = pd.read_csv(ROOT / "data" / "manifest.csv")
    items = [(i, str(ROOT / p)) for i, p in enumerate(man.loc[man["split"] == "train", "rel_path"][:2048])]
    model, mon = build_inference_model("resnet50"), GpuMonitor()
    for r in range(1, repeats + 1):
        cells = [("denoise_light", n) for n in (6, 8, 12, 16, 20)] + [("denoise_heavy", n) for n in (8, 12, 20)]
        random.Random(44914 + r).shuffle(cells)
        for lv, n in cells:
            key = f"S8R__{lv}__resnet50__N{n}"
            if ck.is_done(key, r):
                continue
            mon.enforce_thermal_gate()
            row = {"config_key": key, "repeat_id": r, "level": lv, "model": "resnet50", "n_workers": n, "ring_slots": 2 * n, "n_items": len(items)}
            try:
                res = run_custom_shm_ring_l2(model, items, warmup_items=items[:64], n_workers=n, ring_slots=2 * n,
                                             storage_mode=lv, queue_timeout_s=30.0)
                row |= {k: round(res[k], 4) for k in ("startup_s", "steady_state_s", "gpu_idle_pct")}
                row |= {"steady_state_ips": round(len(items) / res["steady_state_s"], 2), "status": "OK"}
            except Exception as exc:  # logged, never hidden (Hard Rule 4)
                row |= {"status": "ERROR", "error_msg": repr(exc)[:300]}
            ck.append_row(row | {"timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
    mon.shutdown()


if __name__ == "__main__":
    main()

"""Stage 3 (L4 Single-GPU Concurrency): L4a Multi-Process WDDM vs. L4b Multi-Stream Threads.

IMPORTANT DESIGN INVARIANT:
The parent orchestrator process intentionally NEVER initializes a PyTorch CUDA context!
- `L4a_multiprocess_wddm` spawns exact `K` worker processes (`K` isolated WDDM CUDA contexts).
- `L4b_multistream_threads` spawns `1` clean server child process running `K` threads + `K` CUDA streams
  (`1` shared CUDA context).
This guarantees system-wide NVML `vram_driver_mb` measures the TRUE `K`-context vs `1`-context VRAM
footprint with ZERO parent-process CUDA context pollution, and ensures 100% OS-level GPU memory
reclamation after every single run (including any OOM).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import tempfile
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
import pandas as pd

from bench.harness import (
    BenchmarkSpec,
    CpuTelemetrySampler,
    ResumableCsvCheckpoint,
    execute_randomized_sweep,
)
from src.gpu_bench import run_l4a_multiprocess_wddm, run_l4b_multistream_threads
from src.metrics import summarize_repeats
from src.preprocess import (
    ALL_LOGICAL_CPUS,
    apply_process_affinity,
    brain_contour_crop_rgb,
    decode_jpeg_bytes_to_rgb,
    normalize_rgb_to_chw,
)

MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
CSV_OUT_PATH = WORKSPACE_ROOT / "results" / "stage3_concurrency.csv"
SUMMARY_OUT_PATH = WORKSPACE_ROOT / "results" / "stage3_concurrency_summary.json"

CSV_FIELDS = [
    "config_key",
    "repeat_id",
    "concurrency_mode",
    "model",
    "k_workers",
    "batch_size",
    "precision",
    "status",
    "error_msg",
    "n_items",
    "n_batches",
    "startup_s",
    "steady_state_s",
    "teardown_s",
    "total_wall_s",
    "steady_state_ips",
    "per_worker_ips",
    "e2e_ips",
    "overlap_ratio",
    "p50_batch_ms",
    "p95_batch_ms",
    "p99_batch_ms",
    "sum_worker_vram_alloc_mb",
    "checksum",
    "thermal_throttled",
    "cooldown_waited_s",
    "cpu_util_mean_pct",
    "cpu_util_peak_pct",
    "cpu_freq_mean_mhz",
    "rss_peak_mb",
    "gpu_temp_start_c",
    "gpu_temp_peak_c",
    "steady_gpu_temp_peak_c",
    "gpu_clock_mean_mhz",
    "steady_gpu_clock_mhz",
    "gpu_clock_peak_mhz",
    "gpu_util_nvml_pct",
    "vram_alloc_mb",
    "vram_reserved_mb",
    "vram_driver_mb",
    "timestamp_utc",
]


def _l4b_isolated_server_entry(
    model_name: str,
    sample_npy_path: str,
    k_workers: int,
    batch_size: int,
    n_batches_per_worker: int,
    warmup_batches: int,
    steady_evt: Any,
    out_q: Any,
) -> None:
    """Single-process multi-stream server executed in 1 isolated child so parent holds 0 MB VRAM."""
    import torch
    from src.models import build_inference_model

    try:
        raw_np = np.load(sample_npy_path)
        pinned_pool = torch.from_numpy(raw_np).pin_memory()
        model = build_inference_model(model_name, device="cuda:0", seed=44914)

        class _EventProxy:
            def mark_steady_start(self) -> None:
                steady_evt.set()

        res = run_l4b_multistream_threads(
            model,
            pinned_pool,
            k_workers=k_workers,
            batch_size=batch_size,
            n_batches_per_worker=n_batches_per_worker,
            warmup_batches=warmup_batches,
            sampler=_EventProxy(),  # type: ignore[arg-type]
        )
        out_q.put(("OK", res))
    except BaseException as exc:
        is_oom = "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()
        out_q.put(("OOM" if is_oom else "ERROR", f"{type(exc).__name__}: {exc}"))


class ChildCudaOutOfMemoryError(RuntimeError):
    """Propagates child-process CUDA OOM so `bench/harness.py` records `status='OOM'`."""


def _run_l4b_via_clean_child(
    model_name: str,
    sample_npy_path: str,
    *,
    k_workers: int,
    batch_size: int,
    n_batches_per_worker: int,
    warmup_batches: int = 4,
    sampler: CpuTelemetrySampler | None = None,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    steady_evt = ctx.Event()
    out_q = ctx.Queue()
    p = ctx.Process(
        target=_l4b_isolated_server_entry,
        args=(
            model_name,
            sample_npy_path,
            k_workers,
            batch_size,
            n_batches_per_worker,
            warmup_batches,
            steady_evt,
            out_q,
        ),
    )
    p.start()
    try:
        while not steady_evt.wait(timeout=0.12):
            if not p.is_alive():
                break
        if sampler is not None and steady_evt.is_set():
            sampler.mark_steady_start()
        status, payload = out_q.get(timeout=180.0)
    finally:
        p.join(timeout=10.0)
        if p.is_alive():
            p.terminate()
            p.join(timeout=3.0)
        try:
            out_q.close()
            out_q.join_thread()
        except Exception:
            pass

    if status == "OOM":
        raise ChildCudaOutOfMemoryError(str(payload))
    if status != "OK":
        raise RuntimeError(str(payload))
    return payload


def build_l4_specs(sample_npy_path: str) -> list[BenchmarkSpec]:
    batches_for_b = {1: 160, 8: 64, 32: 24}
    warmup_for_b = {1: 10, 8: 5, 32: 3}
    specs: list[BenchmarkSpec] = []

    for mode in ["L4a_multiprocess_wddm", "L4b_multistream_threads"]:
        for mdl in ["resnet50", "vit_b_16", "unet2d"]:
            for b_sz in [1, 8, 32]:
                nb = batches_for_b[b_sz]
                wb = warmup_for_b[b_sz]
                for k in [1, 2, 3]:
                    tot_items = k * nb * b_sz

                    if mode == "L4a_multiprocess_wddm":
                        def _runner(
                            sampler: CpuTelemetrySampler | None = None,
                            m_name: str = mdl,
                            kw: int = k,
                            bv: int = b_sz,
                            nbv: int = nb,
                            wbv: int = wb,
                        ) -> dict[str, Any]:
                            return run_l4a_multiprocess_wddm(
                                m_name,
                                sample_npy_path,
                                k_workers=kw,
                                batch_size=bv,
                                n_batches_per_worker=nbv,
                                warmup_batches=wbv,
                                sampler=sampler,
                            )
                    else:
                        def _runner(
                            sampler: CpuTelemetrySampler | None = None,
                            m_name: str = mdl,
                            kw: int = k,
                            bv: int = b_sz,
                            nbv: int = nb,
                            wbv: int = wb,
                        ) -> dict[str, Any]:
                            return _run_l4b_via_clean_child(
                                m_name,
                                sample_npy_path,
                                k_workers=kw,
                                batch_size=bv,
                                n_batches_per_worker=nbv,
                                warmup_batches=wbv,
                                sampler=sampler,
                            )

                    specs.append(
                        BenchmarkSpec(
                            config_key=f"{mode}__{mdl}__B{b_sz}__K{k}__fp16",
                            metadata={
                                "concurrency_mode": mode,
                                "model": mdl,
                                "k_workers": k,
                                "batch_size": b_sz,
                                "precision": "fp16",
                            },
                            n_items=tot_items,
                            runner=_runner,  # type: ignore[arg-type]
                        )
                    )
    return specs


def summarize_stage3_concurrency_csv(csv_path: Path, summary_path: Path) -> None:
    df = pd.read_csv(csv_path)
    ok_df = df.loc[df["status"] == "OK"].copy()
    oom_df = df.loc[df["status"] == "OOM"].copy()

    rows: list[dict[str, Any]] = []
    group_cols = ["concurrency_mode", "model", "batch_size", "k_workers"]
    for keys, grp in ok_df.groupby(group_cols, dropna=False):
        ips = summarize_repeats(grp["steady_state_ips"].astype(float).tolist())
        pw_ips = summarize_repeats(grp["per_worker_ips"].astype(float).tolist())
        st = summarize_repeats(grp["startup_s"].astype(float).tolist())
        ovl = summarize_repeats(grp["overlap_ratio"].astype(float).tolist())
        p50 = summarize_repeats(grp["p50_batch_ms"].astype(float).tolist())
        p95 = summarize_repeats(grp["p95_batch_ms"].astype(float).tolist())
        p99 = summarize_repeats(grp["p99_batch_ms"].astype(float).tolist())
        v_sum = summarize_repeats(grp["sum_worker_vram_alloc_mb"].astype(float).tolist())
        v_drv = summarize_repeats(grp["vram_driver_mb"].astype(float).tolist())
        s_clk = summarize_repeats(grp["steady_gpu_clock_mhz"].astype(float).tolist())
        s_tmp = summarize_repeats(grp["steady_gpu_temp_peak_c"].astype(float).tolist())

        rec = {c: v for c, v in zip(group_cols, keys)}
        rec.update(
            {
                "n_repeats": ips["n"],
                "agg_ips_median": round(ips["median"], 2),
                "agg_ips_iqr": round(ips["iqr"], 2),
                "per_worker_ips_median": round(pw_ips["median"], 2),
                "startup_s_median": round(st["median"], 3),
                "overlap_ratio_median": round(ovl["median"], 4),
                "p50_ms_median": round(p50["median"], 2),
                "p95_ms_median": round(p95["median"], 2),
                "p99_ms_median": round(p99["median"], 2),
                "sum_worker_vram_alloc_mb_median": round(v_sum["median"], 1),
                "vram_driver_mb_median": round(v_drv["median"], 1),
                "steady_gpu_clock_mhz_median": round(s_clk["median"], 1),
                "steady_gpu_temp_peak_c_max": round(s_tmp["max"], 1),
            }
        )
        rows.append(rec)

    summary = {
        "total_csv_rows": int(len(df)),
        "ok_rows": int(len(ok_df)),
        "oom_rows": int(len(oom_df)),
        "error_rows": int((~df["status"].isin(["OK", "OOM"])).sum()),
        "oom_configs": sorted(oom_df["config_key"].unique().tolist()) if not oom_df.empty else [],
        "L4_concurrency_table": rows,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 3 L4] Wrote aggregated summary -> {summary_path} ({len(df)} CSV rows, OOMs={len(oom_df)})")


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH)
    sample_paths = [WORKSPACE_ROOT / p for p in manifest.loc[manifest["split"] == "train", "rel_path"].head(256).tolist()]
    print(f"[Stage 3 L4] Pre-building 256-scan normalized CHW pool on CPU (0 MB parent CUDA context)...")
    chw_256 = np.stack(
        [normalize_rgb_to_chw(brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(p.read_bytes()))) for p in sample_paths],
        axis=0,
    )

    with tempfile.TemporaryDirectory() as td:
        npy_path = Path(td) / "l4_pool256.npy"
        np.save(npy_path, chw_256)
        del chw_256

        specs = build_l4_specs(str(npy_path))
        print(f"[Stage 3 L4] Prepared {len(specs)} unique configs x 3 randomized repeats = {len(specs)*3} runs")

        ckpt = ResumableCsvCheckpoint(CSV_OUT_PATH, CSV_FIELDS)
        try:
            stats = execute_randomized_sweep(
                specs,
                ckpt,
                n_repeats=3,
                seed=44934,
                progress_every=12,
                enable_gpu_telemetry=True,
                thermal_limit_c=80.0,
                thermal_cool_target_c=70.0,
            )
            print("[Stage 3 L4] Sweep stats:", stats)
        finally:
            apply_process_affinity(ALL_LOGICAL_CPUS)

    summarize_stage3_concurrency_csv(CSV_OUT_PATH, SUMMARY_OUT_PATH)


if __name__ == "__main__":
    main()

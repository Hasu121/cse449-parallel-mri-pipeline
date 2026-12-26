"""Stage 2 (L2 Producer-Consumer Pipeline Parallelism): Benchmark Runner (Sub-sweeps A–C).

Runs >=3 randomized repeats per configuration across `ResNet-50` and `ViT-B/16` (B=32, FP16)
over the full 5,505-image clean `train` split (173 batches per repeat, after discarding 3
warmup batches from the separate `test` split), with live NVML GPU telemetry and >80°C
thermal cooldown gating via `bench/harness.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import pandas as pd
import torch

from bench.harness import BenchmarkSpec, ResumableCsvCheckpoint, execute_randomized_sweep
from src.metrics import summarize_repeats
from src.models import build_inference_model
from src.pipeline import (
    run_custom_shm_ring_l2,
    run_pytorch_dataloader_l2,
    run_sequential_l2,
)
from src.preprocess import ALL_LOGICAL_CPUS, apply_process_affinity

MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
CSV_OUT_PATH = WORKSPACE_ROOT / "results" / "stage2_pipeline.csv"
SUMMARY_OUT_PATH = WORKSPACE_ROOT / "results" / "stage2_summary.json"

BATCH_SIZE = 32

CSV_FIELDS = [
    "config_key",
    "repeat_id",
    "sub_sweep",
    "model",
    "pipeline",
    "n_workers",
    "queue_depth_k",
    "prefetch_factor",
    "batch_size",
    "pin_memory",
    "storage_mode",
    "affinity_mode",
    "status",
    "error_msg",
    "n_items",
    "n_batches",
    "startup_s",
    "steady_state_s",
    "teardown_s",
    "total_wall_s",
    "steady_state_ips",
    "e2e_ips",
    "p50_batch_ms",
    "p95_batch_ms",
    "p99_batch_ms",
    "mean_queue_wait_ms",
    "mean_h2d_ms",
    "mean_gpu_ms",
    "gpu_idle_pct",
    "queue_stall_pct",
    "ring_mb",
    "checksum",
    "thermal_throttled",
    "cooldown_waited_s",
    "cpu_util_mean_pct",
    "cpu_util_peak_pct",
    "cpu_freq_mean_mhz",
    "rss_peak_mb",
    "gpu_temp_start_c",
    "gpu_temp_peak_c",
    "gpu_clock_mean_mhz",
    "gpu_clock_peak_mhz",
    "gpu_util_nvml_pct",
    "vram_alloc_mb",
    "vram_reserved_mb",
    "vram_driver_mb",
    "timestamp_utc",
]


class ExclusiveGpuModelManager:
    """Keeps inactive models on CPU so peak VRAM reflects ONLY the active model under test."""

    def __init__(self) -> None:
        self._cpu_models = {
            "resnet50": build_inference_model("resnet50", device="cpu", seed=44914),
            "vit_b_16": build_inference_model("vit_b_16", device="cpu", seed=44914),
        }
        self._active_name: str | None = None

    def activate(self, model_name: str) -> torch.nn.Module:
        if self._active_name != model_name:
            if self._active_name is not None:
                self._cpu_models[self._active_name].to("cpu")
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._cpu_models[model_name].to("cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._active_name = model_name
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return self._cpu_models[model_name]


def build_stage2_specs(
    mgr: ExclusiveGpuModelManager,
    target_items: list[tuple[int, str]],
    warmup_items: list[tuple[int, str]],
) -> list[BenchmarkSpec]:
    n_target = len(target_items)
    specs: list[BenchmarkSpec] = []

    def add_spec(
        *,
        config_key: str,
        sub_sweep: str,
        model_name: str,
        pipeline: str,
        n_workers: int,
        queue_depth_k: int,
        prefetch_factor: int,
        pin_memory: bool,
        storage_mode: str,
        affinity_mode: str,
    ) -> None:
        def _runner() -> dict[str, Any]:
            mdl = mgr.activate(model_name)
            if pipeline == "sequential":
                res = run_sequential_l2(
                    mdl,
                    target_items,
                    warmup_items=warmup_items,
                    batch_size=BATCH_SIZE,
                    pin_memory=pin_memory,
                    storage_mode=storage_mode,
                    affinity_mode=affinity_mode,
                )
                res.setdefault("ring_mb", 0.0)
                return res
            if pipeline == "pytorch_dataloader":
                res = run_pytorch_dataloader_l2(
                    mdl,
                    target_items,
                    warmup_items=warmup_items,
                    n_workers=n_workers,
                    batch_size=BATCH_SIZE,
                    pin_memory=pin_memory,
                    prefetch_factor=prefetch_factor,
                    storage_mode=storage_mode,
                    affinity_mode=affinity_mode,
                )
                res.setdefault("ring_mb", 0.0)
                return res
            if pipeline == "custom_shm_ring":
                res = run_custom_shm_ring_l2(
                    mdl,
                    target_items,
                    warmup_items=warmup_items,
                    n_workers=n_workers,
                    ring_slots=queue_depth_k,
                    batch_size=BATCH_SIZE,
                    pin_memory=pin_memory,
                    storage_mode=storage_mode,
                    affinity_mode=affinity_mode,
                )
                # Strip non-CSV transient keys
                res.pop("data_shm_name", None)
                res.pop("ids_shm_name", None)
                res.pop("forced_terminations", None)
                return res
            raise ValueError(f"Unknown pipeline: {pipeline}")

        specs.append(
            BenchmarkSpec(
                config_key=config_key,
                metadata={
                    "sub_sweep": sub_sweep,
                    "model": model_name,
                    "pipeline": pipeline,
                    "n_workers": n_workers,
                    "queue_depth_k": queue_depth_k,
                    "prefetch_factor": prefetch_factor,
                    "batch_size": BATCH_SIZE,
                    "pin_memory": pin_memory,
                    "storage_mode": storage_mode,
                    "affinity_mode": affinity_mode,
                },
                n_items=n_target,
                runner=_runner,
            )
        )

    # -----------------------------------------------------------------------
    # Sub-sweep A: Main L2 Scaling (os_page_cache, B=32, FP16, unpinned)
    # -----------------------------------------------------------------------
    for mdl in ["resnet50", "vit_b_16"]:
        add_spec(
            config_key=f"A__{mdl}__seq__N0__pin0__cache",
            sub_sweep="A_main_l2_scaling",
            model_name=mdl,
            pipeline="sequential",
            n_workers=0,
            queue_depth_k=1,
            prefetch_factor=0,
            pin_memory=False,
            storage_mode="os_page_cache",
            affinity_mode="unpinned",
        )
        for n in [0, 1, 2, 4, 6, 8]:
            add_spec(
                config_key=f"A__{mdl}__dl__N{n}__pin1__pf2__cache",
                sub_sweep="A_main_l2_scaling",
                model_name=mdl,
                pipeline="pytorch_dataloader",
                n_workers=n,
                queue_depth_k=(2 * n if n > 0 else 1),
                prefetch_factor=(2 if n > 0 else 0),
                pin_memory=True,
                storage_mode="os_page_cache",
                affinity_mode="unpinned",
            )
        for n in [0, 2]:
            add_spec(
                config_key=f"A__{mdl}__dl__N{n}__pin0__pf2__cache",
                sub_sweep="A_main_l2_scaling",
                model_name=mdl,
                pipeline="pytorch_dataloader",
                n_workers=n,
                queue_depth_k=(2 * n if n > 0 else 1),
                prefetch_factor=(2 if n > 0 else 0),
                pin_memory=False,
                storage_mode="os_page_cache",
                affinity_mode="unpinned",
            )
        for n in [1, 2, 4, 6, 8]:
            add_spec(
                config_key=f"A__{mdl}__shm__N{n}__K4__pin1__cache",
                sub_sweep="A_main_l2_scaling",
                model_name=mdl,
                pipeline="custom_shm_ring",
                n_workers=n,
                queue_depth_k=4,
                prefetch_factor=0,
                pin_memory=True,
                storage_mode="os_page_cache",
                affinity_mode="unpinned",
            )
        add_spec(
            config_key=f"A__{mdl}__shm__N2__K4__pin0__cache",
            sub_sweep="A_main_l2_scaling",
            model_name=mdl,
            pipeline="custom_shm_ring",
            n_workers=2,
            queue_depth_k=4,
            prefetch_factor=0,
            pin_memory=False,
            storage_mode="os_page_cache",
            affinity_mode="unpinned",
        )

    # -----------------------------------------------------------------------
    # Sub-sweep B: Queue Depth / Back-Pressure (resnet50, N=2, K in {2,4,8,16})
    # Note: K=4 (shm K=4 and dl N=2,pf=2 -> K_eff=4) already in Sub-sweep A
    # -----------------------------------------------------------------------
    for k in [2, 8, 16]:
        add_spec(
            config_key=f"B__resnet50__shm__N2__K{k}__pin1__cache",
            sub_sweep="B_queue_depth",
            model_name="resnet50",
            pipeline="custom_shm_ring",
            n_workers=2,
            queue_depth_k=k,
            prefetch_factor=0,
            pin_memory=True,
            storage_mode="os_page_cache",
            affinity_mode="unpinned",
        )
        pf = k // 2  # For N=2, prefetch_factor in {1, 4, 8} -> total queue depth K_eff = {2, 8, 16}
        add_spec(
            config_key=f"B__resnet50__dl__N2__K{k}__pf{pf}__pin1__cache",
            sub_sweep="B_queue_depth",
            model_name="resnet50",
            pipeline="pytorch_dataloader",
            n_workers=2,
            queue_depth_k=k,
            prefetch_factor=pf,
            pin_memory=True,
            storage_mode="os_page_cache",
            affinity_mode="unpinned",
        )

    # -----------------------------------------------------------------------
    # Sub-sweep C: Storage (cold_disk vs os_page_cache) & P-Core Affinity
    # -----------------------------------------------------------------------
    add_spec(
        config_key="C__resnet50__seq__N0__pin0__cold",
        sub_sweep="C_storage_and_affinity",
        model_name="resnet50",
        pipeline="sequential",
        n_workers=0,
        queue_depth_k=1,
        prefetch_factor=0,
        pin_memory=False,
        storage_mode="cold_disk",
        affinity_mode="unpinned",
    )
    for n in [1, 2, 4]:
        add_spec(
            config_key=f"C__resnet50__dl__N{n}__pin1__cold",
            sub_sweep="C_storage_and_affinity",
            model_name="resnet50",
            pipeline="pytorch_dataloader",
            n_workers=n,
            queue_depth_k=2 * n,
            prefetch_factor=2,
            pin_memory=True,
            storage_mode="cold_disk",
            affinity_mode="unpinned",
        )
        add_spec(
            config_key=f"C__resnet50__shm__N{n}__K4__pin1__cold",
            sub_sweep="C_storage_and_affinity",
            model_name="resnet50",
            pipeline="custom_shm_ring",
            n_workers=n,
            queue_depth_k=4,
            prefetch_factor=0,
            pin_memory=True,
            storage_mode="cold_disk",
            affinity_mode="unpinned",
        )

    for n in [2, 6]:
        add_spec(
            config_key=f"C__resnet50__dl__N{n}__pin1__pcores",
            sub_sweep="C_storage_and_affinity",
            model_name="resnet50",
            pipeline="pytorch_dataloader",
            n_workers=n,
            queue_depth_k=2 * n,
            prefetch_factor=2,
            pin_memory=True,
            storage_mode="os_page_cache",
            affinity_mode="p_cores_only",
        )
        add_spec(
            config_key=f"C__resnet50__shm__N{n}__K4__pin1__pcores",
            sub_sweep="C_storage_and_affinity",
            model_name="resnet50",
            pipeline="custom_shm_ring",
            n_workers=n,
            queue_depth_k=4,
            prefetch_factor=0,
            pin_memory=True,
            storage_mode="os_page_cache",
            affinity_mode="p_cores_only",
        )

    return specs


def summarize_stage2_csv(csv_path: Path, summary_path: Path) -> None:
    df = pd.read_csv(csv_path)
    ok_df = df.loc[df["status"] == "OK"].copy()

    def agg_group(sub: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for keys, grp in sub.groupby(cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            ips = summarize_repeats(grp["steady_state_ips"].astype(float).tolist())
            e2e = summarize_repeats(grp["e2e_ips"].astype(float).tolist())
            st = summarize_repeats(grp["startup_s"].astype(float).tolist())
            idle = summarize_repeats(grp["gpu_idle_pct"].astype(float).tolist())
            qstall = summarize_repeats(grp["queue_stall_pct"].astype(float).tolist())
            p50 = summarize_repeats(grp["p50_batch_ms"].astype(float).tolist())
            p95 = summarize_repeats(grp["p95_batch_ms"].astype(float).tolist())
            p99 = summarize_repeats(grp["p99_batch_ms"].astype(float).tolist())
            qw = summarize_repeats(grp["mean_queue_wait_ms"].astype(float).tolist())
            h2d = summarize_repeats(grp["mean_h2d_ms"].astype(float).tolist())
            gpu = summarize_repeats(grp["mean_gpu_ms"].astype(float).tolist())
            rss = summarize_repeats(grp["rss_peak_mb"].astype(float).tolist())
            vram = summarize_repeats(grp["vram_alloc_mb"].astype(float).tolist())
            gtemp = summarize_repeats(grp["gpu_temp_peak_c"].astype(float).tolist())
            gclk = summarize_repeats(grp["gpu_clock_mean_mhz"].astype(float).tolist())

            rec = {c: v for c, v in zip(cols, keys)}
            rec.update(
                {
                    "n_repeats": ips["n"],
                    "ips_median": round(ips["median"], 2),
                    "ips_iqr": round(ips["iqr"], 2),
                    "e2e_ips_median": round(e2e["median"], 2),
                    "startup_s_median": round(st["median"], 4),
                    "gpu_idle_pct_median": round(idle["median"], 2),
                    "gpu_idle_pct_iqr": round(idle["iqr"], 2),
                    "queue_stall_pct_median": round(qstall["median"], 2),
                    "p50_ms_median": round(p50["median"], 2),
                    "p95_ms_median": round(p95["median"], 2),
                    "p99_ms_median": round(p99["median"], 2),
                    "queue_wait_ms_median": round(qw["median"], 2),
                    "h2d_ms_median": round(h2d["median"], 2),
                    "gpu_ms_median": round(gpu["median"], 2),
                    "rss_peak_mb_median": round(rss["median"], 1),
                    "vram_alloc_mb_median": round(vram["median"], 1),
                    "gpu_temp_peak_c_max": round(gtemp["max"], 1),
                    "gpu_clock_mhz_median": round(gclk["median"], 1),
                    "any_throttled": bool(grp["thermal_throttled"].astype(bool).any()),
                }
            )
            out.append(rec)
        return out

    a_rows = agg_group(
        ok_df.loc[ok_df["sub_sweep"] == "A_main_l2_scaling"],
        ["model", "pipeline", "pin_memory", "n_workers"],
    )

    # Combine K=4 from A with K in {2,8,16} from B for resnet50 N=2
    b_df = ok_df.loc[
        (ok_df["sub_sweep"] == "B_queue_depth")
        | (
            (ok_df["sub_sweep"] == "A_main_l2_scaling")
            & (ok_df["model"] == "resnet50")
            & (ok_df["n_workers"] == 2)
            & (ok_df["pin_memory"] == True)  # noqa: E712
            & (ok_df["pipeline"].isin(["custom_shm_ring", "pytorch_dataloader"]))
        )
    ]
    b_rows = agg_group(b_df, ["pipeline", "queue_depth_k"])

    # Combine os_page_cache N in {0,1,2,4} and unpinned N in {2,6} from A with C
    c_df = ok_df.loc[
        (ok_df["sub_sweep"] == "C_storage_and_affinity")
        | (
            (ok_df["sub_sweep"] == "A_main_l2_scaling")
            & (ok_df["model"] == "resnet50")
            & (
                ((ok_df["pipeline"] == "sequential") & (ok_df["n_workers"] == 0))
                | (
                    ok_df["pipeline"].isin(["pytorch_dataloader", "custom_shm_ring"])
                    & (ok_df["pin_memory"] == True)  # noqa: E712
                    & (ok_df["n_workers"].isin([1, 2, 4, 6]))
                )
            )
        )
    ]
    c_rows = agg_group(c_df, ["pipeline", "storage_mode", "affinity_mode", "n_workers"])

    summary = {
        "total_csv_rows": int(len(df)),
        "ok_rows": int((df["status"] == "OK").sum()),
        "error_rows": int((df["status"] != "OK").sum()),
        "unique_configs": int(df["config_key"].nunique()),
        "thermal_throttled_rows": int(ok_df["thermal_throttled"].astype(bool).sum()),
        "max_gpu_temp_c": float(ok_df["gpu_temp_peak_c"].astype(float).max()),
        "A_main_l2_scaling": a_rows,
        "B_queue_depth": b_rows,
        "C_storage_and_affinity": c_rows,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 2] Wrote aggregated summary -> {summary_path} ({len(df)} CSV rows)")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Stage 2 pipeline benchmark")

    manifest = pd.read_csv(MANIFEST_PATH)
    train_df = manifest.loc[manifest["split"] == "train"].reset_index(drop=True)
    test_df = manifest.loc[manifest["split"] == "test"].reset_index(drop=True)

    # Full 5,505-image clean training split (173 batches @ B=32) + 96 separate warmup scans (3 batches @ B=32)
    target_items = [(idx, str(WORKSPACE_ROOT / p)) for idx, p in enumerate(train_df["rel_path"].tolist())]
    warmup_items = [(idx, str(WORKSPACE_ROOT / p)) for idx, p in enumerate(test_df["rel_path"].head(96).tolist())]

    print(
        f"[Stage 2] Loaded {len(target_items)} target train scans + {len(warmup_items)} separate warmup scans"
    )
    mgr = ExclusiveGpuModelManager()
    specs = build_stage2_specs(mgr, target_items, warmup_items)
    print(f"[Stage 2] Prepared {len(specs)} unique configurations x 3 randomized repeats = {len(specs)*3} runs")

    ckpt = ResumableCsvCheckpoint(CSV_OUT_PATH, CSV_FIELDS)
    try:
        stats = execute_randomized_sweep(
            specs,
            ckpt,
            n_repeats=3,
            seed=44914,
            progress_every=10,
            enable_gpu_telemetry=True,
            thermal_limit_c=80.0,
            thermal_cool_target_c=70.0,
        )
        print("[Stage 2] Sweep stats:", stats)
    finally:
        apply_process_affinity(ALL_LOGICAL_CPUS)

    summarize_stage2_csv(CSV_OUT_PATH, SUMMARY_OUT_PATH)


if __name__ == "__main__":
    main()

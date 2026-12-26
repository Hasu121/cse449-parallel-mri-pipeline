"""Stage 3 (L3 GPU Parallelism): Batch Size, Precision, Async Stream Overlap & GPU Offload Runner.

Executes >=3 randomized repeats across `ResNet-50`, `ViT-B/16`, and `UNet2D` into
resumable `results/stage3_gpu.csv` and writes `results/stage3_gpu_summary.json`.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
import pandas as pd
import torch

from bench.harness import (
    BenchmarkSpec,
    CpuTelemetrySampler,
    ResumableCsvCheckpoint,
    execute_randomized_sweep,
)
from src.gpu_bench import (
    run_l3a_batch_precision,
    run_l3b_transfer_mode,
    run_l3c_preprocess_offload,
)
from src.metrics import summarize_repeats
from src.models import build_inference_model
from src.preprocess import (
    ALL_LOGICAL_CPUS,
    apply_process_affinity,
    brain_contour_crop_rgb,
    decode_jpeg_bytes_to_rgb,
    normalize_rgb_to_chw,
)

MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
CSV_OUT_PATH = WORKSPACE_ROOT / "results" / "stage3_gpu.csv"
SUMMARY_OUT_PATH = WORKSPACE_ROOT / "results" / "stage3_gpu_summary.json"

CSV_FIELDS = [
    "config_key",
    "repeat_id",
    "sub_sweep",
    "model",
    "batch_size",
    "precision",
    "transfer_mode",
    "offload_mode",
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
    "mean_cpu_prep_ms",
    "mean_h2d_ms",
    "mean_gpu_ms",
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


class ExclusiveStage3ModelManager:
    """Keeps only the active model on GPU so peak VRAM measurements are strictly single-model."""

    def __init__(self) -> None:
        self._cpu_models = {
            "resnet50": build_inference_model("resnet50", device="cpu", seed=44914),
            "vit_b_16": build_inference_model("vit_b_16", device="cpu", seed=44914),
            "unet2d": build_inference_model("unet2d", device="cpu", seed=44914),
        }
        self._active: str | None = None

    def activate(self, name: str) -> torch.nn.Module:
        if self._active != name:
            if self._active is not None:
                self._cpu_models[self._active].to("cpu")
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self._cpu_models[name].to("cuda")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._active = name
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return self._cpu_models[name]


def build_l3_specs(
    mgr: ExclusiveStage3ModelManager,
    pinned_pool_2048: torch.Tensor,
    pageable_batches_32: list[torch.Tensor],
    pinned_batches_32: list[torch.Tensor],
    cropped_u8_2048: np.ndarray,
) -> list[BenchmarkSpec]:
    specs: list[BenchmarkSpec] = []

    # -----------------------------------------------------------------------
    # L3a: Batch Size (1, 4, 8, 16, 32, 64) x Precision (fp32, fp16)
    # -----------------------------------------------------------------------
    items_for_batch = {1: 256, 4: 512, 8: 1024, 16: 1024, 32: 2048, 64: 2048}
    warmup_for_batch = {1: 12, 4: 8, 8: 6, 16: 4, 32: 4, 64: 3}

    for mdl in ["resnet50", "vit_b_16", "unet2d"]:
        for prec in ["fp32", "fp16"]:
            for b_sz in [1, 4, 8, 16, 32, 64]:
                n_it = items_for_batch[b_sz]
                wb = warmup_for_batch[b_sz]

                def _run_a(
                    sampler: CpuTelemetrySampler | None = None,
                    m_name: str = mdl,
                    b_val: int = b_sz,
                    p_val: str = prec,
                    ni: int = n_it,
                    w_b: int = wb,
                ) -> dict[str, Any]:
                    m = mgr.activate(m_name)
                    res = run_l3a_batch_precision(
                        m,
                        pinned_pool_2048,
                        batch_size=b_val,
                        precision=p_val,
                        n_items=ni,
                        warmup_batches=w_b,
                        sampler=sampler,
                    )
                    res.setdefault("mean_cpu_prep_ms", 0.0)
                    return res

                specs.append(
                    BenchmarkSpec(
                        config_key=f"L3a__{mdl}__B{b_sz}__{prec}",
                        metadata={
                            "sub_sweep": "L3a_batch_precision",
                            "model": mdl,
                            "batch_size": b_sz,
                            "precision": prec,
                            "transfer_mode": "pinned_default_stream",
                            "offload_mode": "cpu_fp32_precomputed",
                        },
                        n_items=n_it,
                        runner=_run_a,  # type: ignore[arg-type]
                    )
                )

    # -----------------------------------------------------------------------
    # L3b: H2D Transfer & Dual-Stream Overlap (B=32, FP16, 2048 items = 64 batches)
    # -----------------------------------------------------------------------
    for mdl in ["resnet50", "unet2d"]:
        for t_mode in ["blocking_pageable", "pinned_default_stream", "dual_stream_overlap"]:
            def _run_b(
                sampler: CpuTelemetrySampler | None = None,
                m_name: str = mdl,
                tm: str = t_mode,
            ) -> dict[str, Any]:
                m = mgr.activate(m_name)
                res = run_l3b_transfer_mode(
                    m,
                    pageable_batches_32,
                    pinned_batches_32,
                    transfer_mode=tm,
                    precision="fp16",
                    warmup_batches=4,
                    sampler=sampler,
                )
                res.setdefault("mean_cpu_prep_ms", 0.0)
                return res

            specs.append(
                BenchmarkSpec(
                    config_key=f"L3b__{mdl}__B32__fp16__{t_mode}",
                    metadata={
                        "sub_sweep": "L3b_transfer_overlap",
                        "model": mdl,
                        "batch_size": 32,
                        "precision": "fp16",
                        "transfer_mode": t_mode,
                        "offload_mode": "cpu_fp32_precomputed",
                    },
                    n_items=2048,
                    runner=_run_b,  # type: ignore[arg-type]
                )
            )

    # -----------------------------------------------------------------------
    # L3c: CPU float32 Normalize (19.3 MB/batch) vs GPU uint8 Offload (4.8 MB/batch)
    # -----------------------------------------------------------------------
    for mdl in ["resnet50", "unet2d"]:
        for o_mode in ["cpu_fp32_norm_19mb", "gpu_uint8_offload_5mb"]:
            def _run_c(
                sampler: CpuTelemetrySampler | None = None,
                m_name: str = mdl,
                om: str = o_mode,
            ) -> dict[str, Any]:
                m = mgr.activate(m_name)
                return run_l3c_preprocess_offload(
                    m,
                    cropped_u8_2048,
                    offload_mode=om,
                    batch_size=32,
                    warmup_batches=4,
                    sampler=sampler,
                )

            specs.append(
                BenchmarkSpec(
                    config_key=f"L3c__{mdl}__B32__fp16__{o_mode}",
                    metadata={
                        "sub_sweep": "L3c_preprocess_offload",
                        "model": mdl,
                        "batch_size": 32,
                        "precision": "fp16",
                        "transfer_mode": "pinned_default_stream",
                        "offload_mode": o_mode,
                    },
                    n_items=2048,
                    runner=_run_c,  # type: ignore[arg-type]
                )
            )

    return specs


def summarize_stage3_gpu_csv(csv_path: Path, summary_path: Path) -> None:
    df = pd.read_csv(csv_path)
    ok_df = df.loc[df["status"] == "OK"].copy()
    oom_df = df.loc[df["status"] == "OOM"].copy()

    def agg_group(sub: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for keys, grp in sub.groupby(cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            ips = summarize_repeats(grp["steady_state_ips"].astype(float).tolist())
            h2d = summarize_repeats(grp["mean_h2d_ms"].astype(float).tolist())
            gpu = summarize_repeats(grp["mean_gpu_ms"].astype(float).tolist())
            cprep = summarize_repeats(grp["mean_cpu_prep_ms"].astype(float).tolist())
            p50 = summarize_repeats(grp["p50_batch_ms"].astype(float).tolist())
            p95 = summarize_repeats(grp["p95_batch_ms"].astype(float).tolist())
            p99 = summarize_repeats(grp["p99_batch_ms"].astype(float).tolist())
            v_alloc = summarize_repeats(grp["vram_alloc_mb"].astype(float).tolist())
            v_drv = summarize_repeats(grp["vram_driver_mb"].astype(float).tolist())
            s_clk = summarize_repeats(grp["steady_gpu_clock_mhz"].astype(float).tolist())
            s_tmp = summarize_repeats(grp["steady_gpu_temp_peak_c"].astype(float).tolist())

            rec = {c: v for c, v in zip(cols, keys)}
            rec.update(
                {
                    "n_repeats": ips["n"],
                    "ips_median": round(ips["median"], 2),
                    "ips_iqr": round(ips["iqr"], 2),
                    "h2d_ms_median": round(h2d["median"], 3),
                    "gpu_ms_median": round(gpu["median"], 3),
                    "cpu_prep_ms_median": round(cprep["median"], 3),
                    "p50_ms_median": round(p50["median"], 2),
                    "p95_ms_median": round(p95["median"], 2),
                    "p99_ms_median": round(p99["median"], 2),
                    "vram_alloc_mb_median": round(v_alloc["median"], 1),
                    "vram_driver_mb_median": round(v_drv["median"], 1),
                    "steady_gpu_clock_mhz_median": round(s_clk["median"], 1),
                    "steady_gpu_temp_peak_c_max": round(s_tmp["max"], 1),
                }
            )
            rows.append(rec)
        return rows

    summary = {
        "total_csv_rows": int(len(df)),
        "ok_rows": int(len(ok_df)),
        "oom_rows": int(len(oom_df)),
        "error_rows": int((~df["status"].isin(["OK", "OOM"])).sum()),
        "oom_configs": sorted(oom_df["config_key"].unique().tolist()) if not oom_df.empty else [],
        "L3a_batch_precision": agg_group(
            ok_df.loc[ok_df["sub_sweep"] == "L3a_batch_precision"],
            ["model", "precision", "batch_size"],
        ),
        "L3b_transfer_overlap": agg_group(
            ok_df.loc[ok_df["sub_sweep"] == "L3b_transfer_overlap"],
            ["model", "transfer_mode"],
        ),
        "L3c_preprocess_offload": agg_group(
            ok_df.loc[ok_df["sub_sweep"] == "L3c_preprocess_offload"],
            ["model", "offload_mode"],
        ),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 3 L3] Wrote aggregated summary -> {summary_path} ({len(df)} CSV rows, OOMs={len(oom_df)})")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Stage 3 L3 benchmark")

    manifest = pd.read_csv(MANIFEST_PATH)
    train_paths = [WORKSPACE_ROOT / p for p in manifest.loc[manifest["split"] == "train", "rel_path"].head(2048).tolist()]
    print(f"[Stage 3 L3] Pre-decoding & cropping {len(train_paths)} real train MRI scans into RAM...")

    cropped_list = [brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(p.read_bytes())) for p in train_paths]
    cropped_u8_2048 = np.stack(cropped_list, axis=0)  # (2048, 224, 224, 3) uint8
    chw_f32_2048 = np.stack([normalize_rgb_to_chw(img) for img in cropped_list], axis=0)
    del cropped_list

    pinned_pool_2048 = torch.from_numpy(chw_f32_2048).pin_memory()
    pageable_batches_32 = [torch.from_numpy(chw_f32_2048[i : i + 32].copy()) for i in range(0, 2048, 32)]
    pinned_batches_32 = [b.pin_memory() for b in pageable_batches_32]

    mgr = ExclusiveStage3ModelManager()
    specs = build_l3_specs(mgr, pinned_pool_2048, pageable_batches_32, pinned_batches_32, cropped_u8_2048)
    print(f"[Stage 3 L3] Prepared {len(specs)} unique configs x 3 randomized repeats = {len(specs)*3} runs")

    ckpt = ResumableCsvCheckpoint(CSV_OUT_PATH, CSV_FIELDS)
    try:
        stats = execute_randomized_sweep(
            specs,
            ckpt,
            n_repeats=3,
            seed=44931,
            progress_every=12,
            enable_gpu_telemetry=True,
            thermal_limit_c=80.0,
            thermal_cool_target_c=70.0,
        )
        print("[Stage 3 L3] Sweep stats:", stats)
    finally:
        apply_process_affinity(ALL_LOGICAL_CPUS)

    summarize_stage3_gpu_csv(CSV_OUT_PATH, SUMMARY_OUT_PATH)


if __name__ == "__main__":
    main()

"""Stage 4: 189-Run Full Main Matrix Sweep & Auto-Tuner Evaluation (`bench/stage4_sweep.py`).

Executes Plan Audit §7.1 exact matrix:
  - 3 Models: `resnet50`, `vit_b_16`, `unet2d`
  - 7 CPU worker counts: `N in {0, 1, 2, 4, 6, 8, 12}`
  - 3 Batch sizes: `B in {1, 8, 32}`
  - 3 Shuffled repeats = 189 runs (FP16 inference, `pin_memory=True`, `os_page_cache`)

Saves append-only resumable rows to `results/stage4_sweep.csv`, then evaluates against the
pre-registered `results/stage4_autotuner_predictions.csv` to write `results/stage4_autotuner_eval.csv`
and `results/stage4_summary.json`.
"""

from __future__ import annotations

import gc
import json
import sys
import time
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
from src.metrics import summarize_repeats
from src.models import build_inference_model
from src.pipeline import run_pytorch_dataloader_l2
from src.preprocess import ALL_LOGICAL_CPUS, apply_process_affinity

MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
PRED_CSV_PATH = WORKSPACE_ROOT / "results" / "stage4_autotuner_predictions.csv"
CALIB_JSON_PATH = WORKSPACE_ROOT / "results" / "stage4_autotuner_calibration.json"
SWEEP_CSV_PATH = WORKSPACE_ROOT / "results" / "stage4_sweep.csv"
EVAL_CSV_PATH = WORKSPACE_ROOT / "results" / "stage4_autotuner_eval.csv"
SUMMARY_JSON_PATH = WORKSPACE_ROOT / "results" / "stage4_summary.json"

MODELS = ["resnet50", "vit_b_16", "unet2d"]
BATCH_SIZES = [1, 8, 32]
WORKER_COUNTS = [0, 1, 2, 4, 6, 8, 12]
FULL_EPOCH_SCANS = 5505

CSV_FIELDS = [
    "config_key",
    "repeat_id",
    "model",
    "batch_size",
    "n_workers",
    "precision",
    "pin_memory",
    "storage_mode",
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


class ExclusiveStage4ModelManager:
    """Ensures only one model resides on GPU at any time so VRAM telemetry is strictly isolated."""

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


def build_stage4_specs(
    mgr: ExclusiveStage4ModelManager,
    train_items_2048: list[tuple[int, str]],
    test_warmup_96: list[tuple[int, str]],
) -> list[BenchmarkSpec]:
    # Exact batch-divisible item counts keeping every steady-state run in ~2s-12s window
    items_for_b = {1: 512, 8: 1024, 32: 2048}
    warm_for_b = {1: 16, 8: 32, 32: 96}  # 16, 4, 3 warmup batches respectively

    specs: list[BenchmarkSpec] = []
    for mdl in MODELS:
        for b_sz in BATCH_SIZES:
            target_slice = train_items_2048[: items_for_b[b_sz]]
            warm_slice = test_warmup_96[: warm_for_b[b_sz]]
            for n_w in WORKER_COUNTS:
                def _runner(
                    sampler: CpuTelemetrySampler | None = None,
                    m_name: str = mdl,
                    bv: int = b_sz,
                    nw: int = n_w,
                    t_sl: list[tuple[int, str]] = target_slice,
                    w_sl: list[tuple[int, str]] = warm_slice,
                ) -> dict[str, Any]:
                    m = mgr.activate(m_name)
                    return run_pytorch_dataloader_l2(
                        m,
                        t_sl,
                        warmup_items=w_sl,
                        n_workers=nw,
                        batch_size=bv,
                        pin_memory=True,
                        prefetch_factor=2,
                        storage_mode="os_page_cache",
                        affinity_mode="unpinned",
                        sampler=sampler,
                    )

                specs.append(
                    BenchmarkSpec(
                        config_key=f"S4__{mdl}__B{b_sz}__N{n_w}",
                        metadata={
                            "model": mdl,
                            "batch_size": b_sz,
                            "n_workers": n_w,
                            "precision": "fp16",
                            "pin_memory": True,
                            "storage_mode": "os_page_cache",
                        },
                        n_items=len(target_slice),
                        runner=_runner,  # type: ignore[arg-type]
                    )
                )
    return specs


def evaluate_autotuner_vs_sweep(
    sweep_csv: Path,
    pred_csv: Path,
    eval_csv: Path,
    summary_json: Path,
    *,
    sweep_wall_s: float | None = None,
) -> dict[str, Any]:
    df = pd.read_csv(sweep_csv)
    pred_df = pd.read_csv(pred_csv)
    ok_df = df.loc[df["status"] == "OK"].copy()

    # Aggregate 3 repeats per (model, batch_size, n_workers)
    agg_rows: list[dict[str, Any]] = []
    for (mdl, b_sz, n_w), grp in ok_df.groupby(["model", "batch_size", "n_workers"]):
        ips = summarize_repeats(grp["steady_state_ips"].astype(float).tolist())
        e2e = summarize_repeats(grp["e2e_ips"].astype(float).tolist())
        st = summarize_repeats(grp["startup_s"].astype(float).tolist())
        idle = summarize_repeats(grp["gpu_idle_pct"].astype(float).tolist())
        p50 = summarize_repeats(grp["p50_batch_ms"].astype(float).tolist())
        p95 = summarize_repeats(grp["p95_batch_ms"].astype(float).tolist())
        p99 = summarize_repeats(grp["p99_batch_ms"].astype(float).tolist())
        v_alloc = summarize_repeats(grp["vram_alloc_mb"].astype(float).tolist())
        v_drv = summarize_repeats(grp["vram_driver_mb"].astype(float).tolist())
        s_clk = summarize_repeats(grp["steady_gpu_clock_mhz"].astype(float).tolist())
        s_tmp = summarize_repeats(grp["steady_gpu_temp_peak_c"].astype(float).tolist())

        # Projected 1-epoch (5,505 scans) E2E wall time & throughput
        epoch_wall_s = st["median"] + (FULL_EPOCH_SCANS / max(ips["median"], 1e-6))
        epoch_e2e_ips = FULL_EPOCH_SCANS / epoch_wall_s

        agg_rows.append(
            {
                "config_key": f"S4__{mdl}__B{int(b_sz)}__N{int(n_w)}",
                "model": mdl,
                "batch_size": int(b_sz),
                "n_workers": int(n_w),
                "n_repeats": ips["n"],
                "obs_ips_median": round(ips["median"], 2),
                "obs_ips_iqr": round(ips["iqr"], 2),
                "obs_e2e_ips_median": round(e2e["median"], 2),
                "startup_s_median": round(st["median"], 3),
                "epoch_5505_wall_s": round(epoch_wall_s, 3),
                "epoch_5505_e2e_ips": round(epoch_e2e_ips, 2),
                "gpu_idle_pct_median": round(idle["median"], 2),
                "p50_ms_median": round(p50["median"], 2),
                "p95_ms_median": round(p95["median"], 2),
                "p99_ms_median": round(p99["median"], 2),
                "vram_alloc_mb_median": round(v_alloc["median"], 1),
                "vram_driver_mb_median": round(v_drv["median"], 1),
                "steady_gpu_clock_mhz_median": round(s_clk["median"], 1),
                "steady_gpu_temp_peak_c_max": round(s_tmp["max"], 1),
            }
        )

    agg_df = pd.DataFrame.from_records(agg_rows)
    merged = pred_df.merge(
        agg_df,
        on=["config_key", "model", "batch_size", "n_workers"],
        how="inner",
    )
    merged.loc[:, "abs_pct_err"] = (
        100.0 * (merged["predicted_ips"] - merged["obs_ips_median"]).abs() / merged["obs_ips_median"].clip(lower=1e-6)
    ).round(2)

    overall_mape = float(merged["abs_pct_err"].mean())
    per_model_mape = {
        str(m): round(float(g["abs_pct_err"].mean()), 2)
        for m, g in merged.groupby("model")
    }
    per_batch_mape = {
        f"B{int(b)}": round(float(g["abs_pct_err"].mean()), 2)
        for b, g in merged.groupby("batch_size")
    }
    per_n_mape = {
        f"N{int(n)}": round(float(g["abs_pct_err"].mean()), 2)
        for n, g in merged.groupby("n_workers")
    }

    # Pair-level Auto-Tuner evaluation across all 9 (model, batch_size) pairs
    pair_eval_rows: list[dict[str, Any]] = []
    for (mdl, b_sz), grp in merged.groupby(["model", "batch_size"]):
        grp = grp.sort_values("n_workers")
        n_star_95 = int(grp["optimal_n_95"].iloc[0])
        n_star_98 = int(grp["optimal_n_98"].iloc[0])

        best_row = grp.loc[grp["obs_ips_median"].idxmax()]
        n_emp = int(best_row["n_workers"])
        emp_peak_ips = float(best_row["obs_ips_median"])

        row_95 = grp.loc[grp["n_workers"] == n_star_95].iloc[0]
        row_98 = grp.loc[grp["n_workers"] == n_star_98].iloc[0]
        row_n8_df = grp.loc[grp["n_workers"] == 8]
        row_n12_df = grp.loc[grp["n_workers"] == 12]
        row_n0 = grp.loc[grp["n_workers"] == 0].iloc[0]

        has_n8 = not row_n8_df.empty
        has_n12 = not row_n12_df.empty
        startup_n8_s = float(row_n8_df.iloc[0]["startup_s_median"]) if has_n8 else float("nan")
        startup_n12_s = float(row_n12_df.iloc[0]["startup_s_median"]) if has_n12 else float("nan")
        e2e_n8 = float(row_n8_df.iloc[0]["epoch_5505_e2e_ips"]) if has_n8 else float("nan")
        e2e_n12 = float(row_n12_df.iloc[0]["epoch_5505_e2e_ips"]) if has_n12 else float("nan")

        regret_95_pct = max(0.0, 100.0 * (emp_peak_ips - float(row_95["obs_ips_median"])) / emp_peak_ips)
        regret_98_pct = max(0.0, 100.0 * (emp_peak_ips - float(row_98["obs_ips_median"])) / emp_peak_ips)

        pair_eval_rows.append(
            {
                "model": mdl,
                "batch_size": int(b_sz),
                "optimal_n_95": n_star_95,
                "optimal_n_98": n_star_98,
                "empirical_best_n": n_emp,
                "n0_ips": float(row_n0["obs_ips_median"]),
                "pred_ips_at_n95": float(row_95["predicted_ips"]),
                "obs_ips_at_n95": float(row_95["obs_ips_median"]),
                "emp_peak_ips": emp_peak_ips,
                "regret_95_pct": round(regret_95_pct, 2),
                "regret_98_pct": round(regret_98_pct, 2),
                "pair_mape_pct": round(float(grp["abs_pct_err"].mean()), 2),
                "startup_n95_s": float(row_95["startup_s_median"]),
                "startup_n8_s": startup_n8_s,
                "startup_n12_s": startup_n12_s,
                "startup_saved_vs_n8_s": round(startup_n8_s - float(row_95["startup_s_median"]), 2) if has_n8 else float("nan"),
                "startup_saved_vs_n12_s": round(startup_n12_s - float(row_95["startup_s_median"]), 2) if has_n12 else float("nan"),
                "epoch_e2e_ips_n95": float(row_95["epoch_5505_e2e_ips"]),
                "epoch_e2e_ips_n8": e2e_n8,
                "epoch_e2e_ips_n12": e2e_n12,
                "epoch_e2e_speedup_vs_n8": round(float(row_95["epoch_5505_e2e_ips"]) / max(e2e_n8, 1e-6), 3) if has_n8 else float("nan"),
                "epoch_e2e_speedup_vs_n12": round(float(row_95["epoch_5505_e2e_ips"]) / max(e2e_n12, 1e-6), 3) if has_n12 else float("nan"),
                "n12_status": "OK" if has_n12 else "HOST_COMMIT_OOM",
                "workers_saved_vs_n8": 8 - n_star_95,
                "workers_saved_vs_n12": 12 - n_star_95,
                "gpu_idle_at_n95_pct": float(row_95["gpu_idle_pct_median"]),
            }
        )

    eval_df = pd.DataFrame.from_records(pair_eval_rows)
    eval_csv.parent.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(eval_csv, index=False, lineterminator="\n")

    cal_s = float(pred_df["calibration_s"].iloc[0]) if "calibration_s" in pred_df.columns else 0.0
    total_run_wall_s = float(ok_df["total_wall_s"].astype(float).sum())
    summary = {
        "total_csv_rows": int(len(df)),
        "ok_rows": int(len(ok_df)),
        "oom_rows": int((df["status"] == "OOM").sum()),
        "error_rows": int((~df["status"].isin(["OK", "OOM"])).sum()),
        "unique_configs": int(df["config_key"].nunique()),
        "calibration_s": round(cal_s, 2),
        "sweep_sum_run_wall_s": round(total_run_wall_s, 2),
        "sweep_measured_wall_s": round(sweep_wall_s, 2) if sweep_wall_s is not None else round(total_run_wall_s, 2),
        "calibration_vs_sweep_speedup_x": round(total_run_wall_s / max(cal_s, 1e-6), 1),
        "overall_mape_pct": round(overall_mape, 2),
        "per_model_mape_pct": per_model_mape,
        "per_batch_mape_pct": per_batch_mape,
        "per_n_mape_pct": per_n_mape,
        "mean_regret_95_pct": round(float(eval_df["regret_95_pct"].mean()), 2),
        "max_regret_95_pct": round(float(eval_df["regret_95_pct"].max()), 2),
        "mean_regret_98_pct": round(float(eval_df["regret_98_pct"].mean()), 2),
        "mean_startup_saved_vs_n8_s": round(float(eval_df["startup_saved_vs_n8_s"].dropna().mean()), 2),
        "mean_startup_saved_vs_n12_s": round(float(eval_df["startup_saved_vs_n12_s"].dropna().mean()), 2),
        "mean_epoch_e2e_speedup_vs_n8": round(float(eval_df["epoch_e2e_speedup_vs_n8"].dropna().mean()), 3),
        "mean_epoch_e2e_speedup_vs_n12": round(float(eval_df["epoch_e2e_speedup_vs_n12"].dropna().mean()), 3),
        "thermal_throttled_rows": int(ok_df["thermal_throttled"].astype(bool).sum()),
        "max_steady_gpu_temp_c": round(float(ok_df["steady_gpu_temp_peak_c"].astype(float).max()), 1),
        "min_steady_gpu_clock_mhz": round(float(ok_df["steady_gpu_clock_mhz"].astype(float).min()), 1),
        "median_steady_gpu_clock_mhz": round(float(ok_df["steady_gpu_clock_mhz"].astype(float).median()), 1),
        "pair_evaluation": pair_eval_rows,
        "full_63_config_table": merged.to_dict(orient="records"),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Stage 4] Evaluation saved -> {eval_csv} & {summary_json} | "
        f"Overall MAPE={overall_mape:.2f}% | Mean Regret(95%)={summary['mean_regret_95_pct']:.2f}%"
    )
    return summary


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Stage 4 sweep")
    if not PRED_CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Pre-registered Auto-Tuner predictions missing ({PRED_CSV_PATH}). "
            "Run `python src/autotuner.py` FIRST before launching Stage 4 sweep!"
        )

    manifest = pd.read_csv(MANIFEST_PATH)
    train_paths = manifest.loc[manifest["split"] == "train", "rel_path"].head(2048).tolist()
    test_paths = manifest.loc[manifest["split"] == "test", "rel_path"].head(96).tolist()

    train_items_2048 = [(idx, str(WORKSPACE_ROOT / p)) for idx, p in enumerate(train_paths)]
    test_warmup_96 = [(idx, str(WORKSPACE_ROOT / p)) for idx, p in enumerate(test_paths)]

    mgr = ExclusiveStage4ModelManager()
    specs = build_stage4_specs(mgr, train_items_2048, test_warmup_96)
    print(f"[Stage 4] Prepared {len(specs)} unique configs x 3 randomized repeats = {len(specs)*3} runs")

    ckpt = ResumableCsvCheckpoint(SWEEP_CSV_PATH, CSV_FIELDS)
    t_sweep0 = time.perf_counter()
    try:
        stats = execute_randomized_sweep(
            specs,
            ckpt,
            n_repeats=3,
            seed=44940,
            progress_every=15,
            enable_gpu_telemetry=True,
            thermal_limit_c=80.0,
            thermal_cool_target_c=70.0,
        )
        print("[Stage 4] Sweep stats:", stats)
    finally:
        apply_process_affinity(ALL_LOGICAL_CPUS)

    sweep_wall_s = time.perf_counter() - t_sweep0
    evaluate_autotuner_vs_sweep(
        SWEEP_CSV_PATH,
        PRED_CSV_PATH,
        EVAL_CSV_PATH,
        SUMMARY_JSON_PATH,
        sweep_wall_s=sweep_wall_s,
    )


if __name__ == "__main__":
    main()

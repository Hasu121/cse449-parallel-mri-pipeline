"""Stage 4 Analytical Stage-Rate Auto-Tuner (`src/autotuner.py`).

Calibrates isolated stage rates on a fast micro-probe of real `data/manifest.csv` scans:
  1. `R_cpu(N)`: CPU decode + brain-contour crop + resize + float32 normalize (`os_page_cache`)
     across `N in {1, 2, 4, 6, 8, 12}` via `ProcessPoolExecutor` (`spawn`, `chunksize=8`)
  2. `R_h2d(B)`: Pinned host-to-device PCIe DMA transfer rate across `B in {1, 8, 32}`
  3. `R_gpu(M, B)`: Pure GPU FP16 inference forward rate for `M in {resnet50, vit_b_16, unet2d}`
     and `B in {1, 8, 32}`

Predicts steady-state pipeline throughput for all 63 `(M, B, N)` configurations:
  - `N = 0` (serialized):   R_hat(M, B, 0) = (1 / R_cpu(1) + 1 / R_h2d(B) + 1 / R_gpu(M, B))^-1
  - `N >= 1` (overlapped):  R_hat(M, B, N) = min(R_cpu(N), (1 / R_h2d(B) + 1 / R_gpu(M, B))^-1)

Selects the smallest `N*` achieving >= 95% (and logs >= 98% for sensitivity) of `max_N R_hat(M, B, N)`
and writes strictly pre-registered predictions to `results/stage4_autotuner_predictions.csv` BEFORE
the 189-run sweep executes.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
import pandas as pd
import torch

from src.models import build_inference_model, forward_model
from src.preprocess import (
    ALL_LOGICAL_CPUS,
    apply_process_affinity,
    brain_contour_crop_rgb,
    decode_jpeg_bytes_to_rgb,
    enforce_single_thread,
    normalize_rgb_to_chw,
    run_storage_mode_pass,
)

MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
PRED_CSV_PATH = WORKSPACE_ROOT / "results" / "stage4_autotuner_predictions.csv"
CALIB_JSON_PATH = WORKSPACE_ROOT / "results" / "stage4_autotuner_calibration.json"

MODELS = ["resnet50", "vit_b_16", "unet2d"]
BATCH_SIZES = [1, 8, 32]
WORKER_COUNTS = [0, 1, 2, 4, 6, 8, 12]


def calibrate_cpu_rates(probe_paths: list[str], worker_counts: list[int]) -> dict[int, float]:
    """Measure isolated CPU decode/crop/normalize rate `R_cpu(N)` (img/s, `os_page_cache`)."""
    rates: dict[int, float] = {}
    # Warm OS page cache on the tiny probe slice once
    _ = run_storage_mode_pass(probe_paths[:32], "serial", 1, "os_page_cache")

    # N=1 baseline (serial main thread)
    r_ser = run_storage_mode_pass(probe_paths, "serial", 1, "os_page_cache")
    rates[1] = len(probe_paths) / r_ser["steady_state_s"]

    for n in worker_counts:
        if n <= 1:
            continue
        # Use chunksize=8 (Stage 1 Sub-sweep D optimal) on the tiny probe slice
        r_p = run_storage_mode_pass(probe_paths, "processes", n, "os_page_cache", chunksize=8)
        rates[n] = len(probe_paths) / r_p["steady_state_s"]

    apply_process_affinity(ALL_LOGICAL_CPUS)
    return rates


def calibrate_gpu_and_h2d_rates(
    pinned_pool: torch.Tensor,
    models: list[str],
    batch_sizes: list[int],
) -> tuple[dict[int, float], dict[tuple[str, int], float]]:
    """Measure isolated pinned H2D rate `R_h2d(B)` and FP16 GPU compute rate `R_gpu(M, B)`."""
    device = torch.device("cuda")
    h2d_rates: dict[int, float] = {}
    gpu_rates: dict[tuple[str, int], float] = {}

    # 1. Isolated H2D transfer rate across B in {1, 8, 32}
    for b in batch_sizes:
        n_iters = 64 if b == 1 else (24 if b == 8 else 12)
        for _ in range(4):
            _ = pinned_pool[:b].to(device, non_blocking=True)
        torch.cuda.synchronize(device)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_iters):
            _ = pinned_pool[:b].to(device, non_blocking=True)
        ev1.record()
        torch.cuda.synchronize(device)
        elapsed_s = float(ev0.elapsed_time(ev1)) / 1000.0
        h2d_rates[b] = (n_iters * b) / max(elapsed_s, 1e-6)

    # 2. Isolated GPU FP16 compute rate for each (model, B)
    for mdl_name in models:
        model = build_inference_model(mdl_name, device=device, seed=44914)
        for b in batch_sizes:
            n_iters = 48 if b == 1 else (16 if b == 8 else 10)
            x_gpu = pinned_pool[:b].to(device, non_blocking=False)
            for _ in range(4):
                _ = forward_model(model, x_gpu, precision="fp16")
            torch.cuda.synchronize(device)

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_iters):
                _ = forward_model(model, x_gpu, precision="fp16")
            ev1.record()
            torch.cuda.synchronize(device)
            elapsed_s = float(ev0.elapsed_time(ev1)) / 1000.0
            gpu_rates[(mdl_name, b)] = (n_iters * b) / max(elapsed_s, 1e-6)

        del model
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    return h2d_rates, gpu_rates


def predict_throughput(
    r_cpu_by_n: dict[int, float],
    r_h2d: float,
    r_gpu: float,
    n_workers: int,
) -> tuple[float, str]:
    """Analytical bottleneck throughput model returning `(predicted_ips, predicted_bottleneck)`."""
    r_dev = 1.0 / ((1.0 / r_h2d) + (1.0 / r_gpu))
    if n_workers == 0:
        r_hat = 1.0 / ((1.0 / r_cpu_by_n[1]) + (1.0 / r_dev))
        return r_hat, "serialized_cpu_plus_gpu"
    r_c = r_cpu_by_n[n_workers]
    if r_c < r_dev:
        return r_c, "cpu_bound"
    return r_dev, "gpu_bound"


def select_optimal_workers(
    preds_by_n: dict[int, float],
    threshold: float = 0.95,
) -> int:
    """Choose smallest N achieving >= `threshold` of `max_N predicted_ips`."""
    peak = max(preds_by_n.values())
    for n in sorted(preds_by_n.keys()):
        if preds_by_n[n] >= threshold * peak:
            return int(n)
    return max(preds_by_n.keys())


def available_commit_gb() -> float:
    """Memory Windows can still promise to programs (RAM plus page file), in GB."""
    import ctypes

    class _Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (k, ctypes.c_ulonglong) for k in ("phys", "avail_phys", "commit", "avail_commit", "virt", "avail_virt", "ext")]

    st = _Status()
    st.length = ctypes.sizeof(st)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise ctypes.WinError()
    return st.avail_commit / 2**30


def plan_workers(
    preds_by_n: dict[int, float],
    max_workers: int,
    job_images: int | None = None,
    startup_s_by_n: dict[int, float] | None = None,
) -> int:
    """Pick N among counts that fit in memory: least total time if the job size is known, else the 95% rule."""
    ok = {n: r for n, r in preds_by_n.items() if n <= max_workers}
    if not ok:
        raise ValueError("no worker count fits in memory")
    if job_images is None:
        return select_optimal_workers(ok)
    if startup_s_by_n is None:
        raise ValueError("job_images needs startup_s_by_n")
    return min(sorted(ok), key=lambda n: startup_s_by_n[n] + job_images / ok[n])


def run_autotuner_calibration(
    *,
    n_probe_images: int = 128,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full pre-registered calibration probe and produce all 63 `(M, B, N)` predictions."""
    enforce_single_thread()
    torch.set_num_threads(1)

    t0 = time.perf_counter()
    manifest = pd.read_csv(MANIFEST_PATH)
    # Use a small deterministic calibration slice from the `train` split (128 real MRI scans)
    probe_paths = [
        str(WORKSPACE_ROOT / p)
        for p in manifest.loc[manifest["split"] == "train", "rel_path"].head(n_probe_images).tolist()
    ]

    print(f"[AutoTuner] Calibrating CPU stage rates on {len(probe_paths)} real scans...")
    t_cpu0 = time.perf_counter()
    cpu_rates = calibrate_cpu_rates(probe_paths, WORKER_COUNTS)
    cpu_cal_s = time.perf_counter() - t_cpu0

    print("[AutoTuner] Pre-staging 64 real scans into pinned RAM for H2D/GPU calibration...")
    chw_64 = np.stack(
        [
            normalize_rgb_to_chw(brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(Path(p).read_bytes())))
            for p in probe_paths[:64]
        ],
        axis=0,
    )
    pinned_64 = torch.from_numpy(chw_64).pin_memory()

    t_gpu0 = time.perf_counter()
    h2d_rates, gpu_rates = calibrate_gpu_and_h2d_rates(pinned_64, MODELS, BATCH_SIZES)
    gpu_cal_s = time.perf_counter() - t_gpu0
    total_cal_s = time.perf_counter() - t0
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rows: list[dict[str, Any]] = []
    optimal_picks: dict[str, dict[str, Any]] = {}

    for mdl in MODELS:
        for b in BATCH_SIZES:
            r_h2d = h2d_rates[b]
            r_gpu = gpu_rates[(mdl, b)]
            r_dev = 1.0 / ((1.0 / r_h2d) + (1.0 / r_gpu))

            preds_for_pair: dict[int, float] = {}
            bneck_for_pair: dict[int, str] = {}
            for n in WORKER_COUNTS:
                r_hat, bneck = predict_throughput(cpu_rates, r_h2d, r_gpu, n)
                preds_for_pair[n] = r_hat
                bneck_for_pair[n] = bneck

            n_star_95 = select_optimal_workers(preds_for_pair, threshold=0.95)
            n_star_98 = select_optimal_workers(preds_for_pair, threshold=0.98)
            optimal_picks[f"{mdl}__B{b}"] = {
                "model": mdl,
                "batch_size": b,
                "optimal_n_95": n_star_95,
                "optimal_n_98": n_star_98,
                "pred_ips_at_n95": round(preds_for_pair[n_star_95], 2),
                "pred_peak_ips": round(max(preds_for_pair.values()), 2),
                "r_h2d_ips": round(r_h2d, 2),
                "r_gpu_ips": round(r_gpu, 2),
                "r_dev_ips": round(r_dev, 2),
            }

            for n in WORKER_COUNTS:
                rows.append(
                    {
                        "config_key": f"S4__{mdl}__B{b}__N{n}",
                        "model": mdl,
                        "batch_size": b,
                        "n_workers": n,
                        "r_cpu_ips": round(cpu_rates[1] if n == 0 else cpu_rates[n], 2),
                        "r_h2d_ips": round(r_h2d, 2),
                        "r_gpu_ips": round(r_gpu, 2),
                        "r_dev_ips": round(r_dev, 2),
                        "predicted_ips": round(preds_for_pair[n], 2),
                        "predicted_bottleneck": bneck_for_pair[n],
                        "optimal_n_95": n_star_95,
                        "optimal_n_98": n_star_98,
                        "is_selected_95": bool(n == n_star_95),
                        "is_selected_98": bool(n == n_star_98),
                        "calibration_s": round(total_cal_s, 3),
                        "timestamp_utc": ts_utc,
                    }
                )

    pred_df = pd.DataFrame.from_records(rows)
    cal_meta = {
        "timestamp_utc": ts_utc,
        "n_probe_images": n_probe_images,
        "cpu_calibration_s": round(cpu_cal_s, 3),
        "gpu_calibration_s": round(gpu_cal_s, 3),
        "total_calibration_s": round(total_cal_s, 3),
        "cpu_rates_ips": {str(k): round(v, 2) for k, v in cpu_rates.items()},
        "h2d_rates_ips": {str(k): round(v, 2) for k, v in h2d_rates.items()},
        "gpu_rates_ips": {f"{m}__B{b}": round(v, 2) for (m, b), v in gpu_rates.items()},
        "optimal_picks": optimal_picks,
    }

    if save_outputs:
        PRED_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(PRED_CSV_PATH, index=False, lineterminator="\n")
        CALIB_JSON_PATH.write_text(json.dumps(cal_meta, indent=2), encoding="utf-8")
        print(f"[AutoTuner] Saved {len(pred_df)} pre-registered predictions -> {PRED_CSV_PATH} in {total_cal_s:.2f}s")
        for k, v in optimal_picks.items():
            print(
                f"  {k:16s} | N*(95%)={v['optimal_n_95']} | N*(98%)={v['optimal_n_98']} | "
                f"pred_ips={v['pred_ips_at_n95']:.1f} (R_gpu={v['r_gpu_ips']:.1f}, R_h2d={v['r_h2d_ips']:.1f})"
            )

    return pred_df, cal_meta


def measure_v2_physical_constants(
    sustained_warmup_s: float = 10.0,
    n_sync_iters: int = 128,
) -> dict[str, float]:
    """Standalone physical probe for Auto-Tuner v2 (post-diagnosis refinement).

    Measures two physical constants directly on hardware WITHOUT reading `stage4_sweep.csv`:
      1. `t_host_sync_ms`: per-batch host Python + DataLoader/pin + synchronous D2H `cpu().numpy()`
         dispatch overhead at `B=1` (difference between full loop wall time and pure CUDA event time).
      2. `thermal_clock_ratio`: ratio of sustained-load GPU clock (after `sustained_warmup_s` of
         continuous `UNet2D B=32` FP16 load) to cold-burst boost clock.
    """
    from bench.harness import GpuMonitor
    from src.models import build_inference_model, forward_model

    t_probe0 = time.perf_counter()
    device = torch.device("cuda")
    gpu_mon = GpuMonitor()

    try:
        # 1. Measure cold-burst GPU clock (0.5s light ResNet-50 B=32 burst)
        m_res = build_inference_model("resnet50", device="cuda", seed=44914)
        x_b32 = torch.randn((32, 3, 224, 224), dtype=torch.float32, device=device)
        for _ in range(5):
            _ = forward_model(m_res, x_b32, precision="fp16")
        torch.cuda.synchronize(device)

        cold_clks: list[float] = []
        t_c0 = time.perf_counter()
        while (time.perf_counter() - t_c0) < 0.6:
            _ = forward_model(m_res, x_b32, precision="fp16")
            torch.cuda.synchronize(device)
            c = gpu_mon.query_snapshot()["clock_mhz"]
            if c == c and c > 500.0:
                cold_clks.append(c)

        # 2. Measure per-batch host + synchronous D2H dispatch overhead at B=1 (`t_host_sync_ms`)
        x_b1_pin = torch.randn((1, 3, 224, 224), dtype=torch.float32).pin_memory()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(16):
            lg = forward_model(m_res, x_b1_pin.to(device, non_blocking=True), precision="fp16")
            _ = lg.float().cpu().numpy()
        torch.cuda.synchronize(device)

        gpu_ms_list: list[float] = []
        wall_ms_list: list[float] = []
        for _ in range(n_sync_iters):
            tw0 = time.perf_counter()
            ev0.record()
            x_g = x_b1_pin.to(device, non_blocking=True)
            lg = forward_model(m_res, x_g, precision="fp16")
            ev1.record()
            torch.cuda.synchronize(device)
            _ = lg.float().cpu().numpy()
            tw1 = time.perf_counter()
            wall_ms_list.append((tw1 - tw0) * 1000.0)
            gpu_ms_list.append(float(ev0.elapsed_time(ev1)))

        del m_res
        torch.cuda.empty_cache()

        # Difference between full synchronous loop per-batch time and pure GPU H2D+kernel event time,
        # plus per-batch DataLoader queue/iterator overhead measured on a dummy 1-element tensor loader
        t_sync_d2h_ms = max(0.0, float(np.median(wall_ms_list) - np.median(gpu_ms_list)))

        # Measure per-batch Python DataLoader overhead at B=1
        from torch.utils.data import DataLoader, TensorDataset
        dummy_ds = TensorDataset(torch.zeros((n_sync_iters + 16, 1), dtype=torch.float32))
        dummy_ldr = DataLoader(dummy_ds, batch_size=1, num_workers=0, pin_memory=True)
        it = iter(dummy_ldr)
        for _ in range(16):
            _ = next(it)
        td0 = time.perf_counter()
        for _ in range(n_sync_iters):
            _ = next(it)
        t_iter_ms = ((time.perf_counter() - td0) / n_sync_iters) * 1000.0
        t_host_sync_ms = t_sync_d2h_ms + t_iter_ms

        # 3. Measure sustained-load GPU clock after `sustained_warmup_s` of UNet2D B=32 FP16
        m_unet = build_inference_model("unet2d", device="cuda", seed=44914)
        t_s0 = time.perf_counter()
        sust_clks: list[float] = []
        while (time.perf_counter() - t_s0) < sustained_warmup_s:
            _ = forward_model(m_unet, x_b32, precision="fp16")
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_s0
            if elapsed >= sustained_warmup_s * 0.65:
                c = gpu_mon.query_snapshot()["clock_mhz"]
                if c == c and c > 500.0:
                    sust_clks.append(c)

        del m_unet
        torch.cuda.empty_cache()

        cold_clk_med = float(np.median(cold_clks)) if cold_clks else 2550.0
        sust_clk_med = float(np.median(sust_clks)) if sust_clks else cold_clk_med * 0.88
        raw_ratio = sust_clk_med / max(cold_clk_med, 1.0)
        thermal_ratio = float(np.clip(raw_ratio, 0.75, 1.00))
        probe_wall_s = time.perf_counter() - t_probe0

        return {
            "t_sync_d2h_ms": round(t_sync_d2h_ms, 4),
            "t_iter_ms": round(t_iter_ms, 4),
            "t_host_sync_ms": round(t_host_sync_ms, 4),
            "cold_burst_clock_mhz": round(cold_clk_med, 1),
            "sustained_clock_mhz": round(sust_clk_med, 1),
            "thermal_clock_ratio": round(thermal_ratio, 4),
            "ipc_safety_factor": 0.85,
            "v2_probe_wall_s": round(probe_wall_s, 2),
        }
    finally:
        gpu_mon.shutdown()


def predict_throughput_v2(
    cpu_rates: dict[int, float],
    r_h2d: float,
    r_gpu_cold: float,
    batch_size: int,
    n_workers: int,
    *,
    t_host_sync_ms: float,
    thermal_clock_ratio: float,
    ipc_safety_factor: float = 0.85,
) -> tuple[float, str]:
    """Post-diagnosis v2 stage-rate throughput model incorporating thermal derating,
    per-batch host-sync dispatch overhead (`t_host_sync_ms`), and `DataLoader` IPC safety factor.
    """
    r_gpu_sust = r_gpu_cold * thermal_clock_ratio
    t_batch_dev_s = (batch_size / r_h2d) + (batch_size / r_gpu_sust) + (t_host_sync_ms / 1000.0)
    r_dev_v2 = batch_size / t_batch_dev_s

    if n_workers == 0:
        r_cpu_0 = cpu_rates[1]
        r_hat = 1.0 / ((1.0 / r_cpu_0) + (1.0 / r_dev_v2))
        return r_hat, "serialized_cpu_gpu"

    r_cpu_eff = cpu_rates[n_workers] * ipc_safety_factor
    if r_cpu_eff < r_dev_v2:
        return r_cpu_eff, "cpu_bound"
    return r_dev_v2, "gpu_bound"


if __name__ == "__main__":
    run_autotuner_calibration(n_probe_images=128, save_outputs=True)

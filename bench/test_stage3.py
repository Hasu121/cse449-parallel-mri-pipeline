"""Stage 3 Pytest Verification Suite (`bench/test_stage3.py`):
1. `UNet2D` forward output shape `(B, 1, 224, 224)` in both `FP32` and `FP16` without NaNs/Infs.
2. Numerical equivalence between CPU `float32` CHW preprocessing and GPU-offloaded `uint8` HWC
   preprocessing (`<= 5e-3` FP16 tolerance).
3. Numerical equivalence between `blocking_pageable`, `pinned_default_stream`, and `dual_stream_overlap`.
4. `L4a` (`mp.Barrier` multi-process WDDM) and `L4b` (`threading.Barrier` multi-stream shared context)
   synchronization overlap & multi-stream thread-safety equivalence, plus `steady_gpu_clock_mhz` telemetry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from bench.harness import CpuTelemetrySampler, GpuMonitor
from src.gpu_bench import (
    run_l3b_transfer_mode,
    run_l3c_preprocess_offload,
    run_l4a_multiprocess_wddm,
    run_l4b_multistream_threads,
)
from src.models import UNet2D, build_inference_model, forward_model, gpu_normalize_uint8_hwc
from src.preprocess import brain_contour_crop_rgb, decode_jpeg_bytes_to_rgb, normalize_rgb_to_chw

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"


@pytest.fixture(scope="module")
def sample_cropped_u8() -> np.ndarray:
    df = pd.read_csv(MANIFEST_PATH)
    paths = [WORKSPACE_ROOT / p for p in df.loc[df["split"] == "train", "rel_path"].head(64).tolist()]
    cropped = [brain_contour_crop_rgb(decode_jpeg_bytes_to_rgb(p.read_bytes())) for p in paths]
    return np.stack(cropped, axis=0)  # (64, 224, 224, 3) uint8


def test_unet2d_shapes_and_precisions() -> None:
    assert torch.cuda.is_available()
    unet = build_inference_model("unet2d", device="cuda", seed=44914)
    assert isinstance(unet, UNet2D)
    n_params = sum(p.numel() for p in unet.parameters())
    assert n_params > 30_000_000, f"Unexpected UNet2D param count: {n_params}"

    x = torch.randn((4, 3, 224, 224), device="cuda", dtype=torch.float32)
    y32 = forward_model(unet, x, precision="fp32")
    y16 = forward_model(unet, x, precision="fp16")
    torch.cuda.synchronize()

    assert y32.shape == (4, 1, 224, 224) and y32.dtype == torch.float32
    assert y16.shape == (4, 1, 224, 224)
    assert torch.isfinite(y32).all() and torch.isfinite(y16).all()


def test_l3c_gpu_uint8_offload_numerical_equivalence(sample_cropped_u8: np.ndarray) -> None:
    # 1. Direct tensor normalization equivalence (FP32 and FP16)
    cpu_chw = np.stack([normalize_rgb_to_chw(img) for img in sample_cropped_u8[:16]], axis=0)
    u8_gpu = torch.from_numpy(sample_cropped_u8[:16]).to("cuda")

    gpu_f32 = gpu_normalize_uint8_hwc(u8_gpu, out_dtype=torch.float32).cpu().numpy()
    gpu_f16 = gpu_normalize_uint8_hwc(u8_gpu, out_dtype=torch.float16).float().cpu().numpy()

    assert float(np.max(np.abs(cpu_chw - gpu_f32))) <= 1e-5
    assert float(np.max(np.abs(cpu_chw - gpu_f16))) <= 3e-3

    # 2. End-to-end ResNet-50 FP16 logit equivalence
    resnet = build_inference_model("resnet50", device="cuda", seed=44914)
    r_cpu = run_l3c_preprocess_offload(
        resnet, sample_cropped_u8, offload_mode="cpu_fp32_norm_19mb", batch_size=16, warmup_batches=1, collect_outputs=True
    )
    r_gpu = run_l3c_preprocess_offload(
        resnet, sample_cropped_u8, offload_mode="gpu_uint8_offload_5mb", batch_size=16, warmup_batches=1, collect_outputs=True
    )
    max_diff = float(np.max(np.abs(r_cpu["outputs"] - r_gpu["outputs"])))
    assert max_diff <= 5e-3, f"CPU norm vs GPU uint8 offload logit diff too high: {max_diff}"
    assert np.array_equal(r_cpu["outputs"].argmax(axis=1), r_gpu["outputs"].argmax(axis=1))


def test_l3b_dual_stream_overlap_equivalence(sample_cropped_u8: np.ndarray) -> None:
    resnet = build_inference_model("resnet50", device="cuda", seed=44914)
    chw_np = np.stack([normalize_rgb_to_chw(img) for img in sample_cropped_u8], axis=0)
    pageable_batches = [torch.from_numpy(chw_np[i : i + 16].copy()) for i in range(0, 64, 16)]
    pinned_batches = [b.pin_memory() for b in pageable_batches]

    r_blk = run_l3b_transfer_mode(
        resnet, pageable_batches, pinned_batches, transfer_mode="blocking_pageable", warmup_batches=1, collect_outputs=True
    )
    r_pin = run_l3b_transfer_mode(
        resnet, pageable_batches, pinned_batches, transfer_mode="pinned_default_stream", warmup_batches=1, collect_outputs=True
    )
    r_ovl = run_l3b_transfer_mode(
        resnet, pageable_batches, pinned_batches, transfer_mode="dual_stream_overlap", warmup_batches=1, collect_outputs=True
    )

    assert float(np.max(np.abs(r_blk["outputs"] - r_pin["outputs"]))) == 0.0
    assert float(np.max(np.abs(r_blk["outputs"] - r_ovl["outputs"]))) == 0.0


def test_l4a_and_l4b_barriers_and_steady_clock_telemetry(
    sample_cropped_u8: np.ndarray,
    tmp_path: Path,
) -> None:
    chw_np = np.stack([normalize_rgb_to_chw(img) for img in sample_cropped_u8], axis=0)
    npy_file = tmp_path / "pool64.npy"
    np.save(npy_file, chw_np)
    pinned_pool = torch.from_numpy(chw_np).pin_memory()

    resnet = build_inference_model("resnet50", device="cuda", seed=44914)
    mon = GpuMonitor(0)
    try:
        # 1. Verify L4b K=1 vs K=2 thread-safety & output equivalence on worker 0
        r_b1 = run_l4b_multistream_threads(
            resnet, pinned_pool, k_workers=1, batch_size=8, n_batches_per_worker=6, warmup_batches=2, collect_worker0_outputs=True
        )
        sampler = CpuTelemetrySampler(interval_s=0.05, gpu_monitor=mon)
        sampler.start()
        r_b2 = run_l4b_multistream_threads(
            resnet, pinned_pool, k_workers=2, batch_size=8, n_batches_per_worker=6, warmup_batches=2, sampler=sampler, collect_worker0_outputs=True
        )
        telem = sampler.stop()
        assert float(np.max(np.abs(r_b1["worker0_outputs"] - r_b2["worker0_outputs"]))) <= 1e-3
        assert r_b2["overlap_ratio"] > 0.5
        assert telem.get("steady_gpu_clock_mhz", 0.0) > 200.0

        # 2. Verify L4a K=2 multi-process WDDM barrier synchronization & clean context teardown
        r_a2 = run_l4a_multiprocess_wddm(
            "resnet50", str(npy_file), k_workers=2, batch_size=8, n_batches_per_worker=6, warmup_batches=2
        )
        assert r_a2["n_items"] == 2 * 6 * 8
        assert r_a2["overlap_ratio"] > 0.5
    finally:
        mon.shutdown()


def test_stage3_csvs_and_svgs_complete() -> None:
    gpu_csv = WORKSPACE_ROOT / "results" / "stage3_gpu.csv"
    conc_csv = WORKSPACE_ROOT / "results" / "stage3_concurrency.csv"
    assert gpu_csv.is_file() and conc_csv.is_file()

    df_gpu = pd.read_csv(gpu_csv)
    df_conc = pd.read_csv(conc_csv)

    assert len(df_gpu) == 138, f"Expected 138 L3 rows (46 configs x 3 repeats), got {len(df_gpu)}"
    assert len(df_conc) == 162, f"Expected 162 L4 rows (54 configs x 3 repeats), got {len(df_conc)}"
    assert set(df_gpu["status"].unique()).issubset({"OK", "OOM"})
    assert set(df_conc["status"].unique()).issubset({"OK", "OOM"})
    assert df_gpu.duplicated(subset=["config_key", "repeat_id"]).sum() == 0
    assert df_conc.duplicated(subset=["config_key", "repeat_id"]).sum() == 0

    expected_svgs = [
        "stage3_l3a_batch_precision.svg",
        "stage3_l3b_l3c_overlap_offload.svg",
        "stage3_l4_throughput.svg",
        "stage3_l4_latency_and_vram.svg",
    ]
    for name in expected_svgs:
        p = WORKSPACE_ROOT / "figures" / name
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing or empty Stage 3 SVG: {p}"


"""Stage 2 Pytest Verification Suite (`bench/test_stage2.py`):
1. Exact-once unique image ID accounting across `sequential`, `pytorch_dataloader`, and `custom_shm_ring`
   (including partial tail batches, e.g., 100 items at B=32 -> 32, 32, 32, 4).
2. Numerical output equivalence (FP16 autocast logits & class predictions) across all 3 L2 pipelines,
   even when `custom_shm_ring` batches arrive out-of-order across multiple workers.
3. Clean sentinel shutdown on normal completion AND simulated early consumer stop (`max_batches=2`),
   verifying zero forced worker terminations and **zero leaked `SharedMemory` blocks** on Windows.
4. NVML GPU telemetry & thermal gate verification via `GpuMonitor` and `CpuTelemetrySampler`.
"""

from __future__ import annotations

from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from bench.harness import CpuTelemetrySampler, GpuMonitor
from src.models import build_inference_model
from src.pipeline import (
    run_custom_shm_ring_l2,
    run_pytorch_dataloader_l2,
    run_sequential_l2,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"


@pytest.fixture(scope="module")
def sample_l2_items() -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    df = pd.read_csv(MANIFEST_PATH)
    # 64 warmup items from 'test', 100 target items from 'train' (3x32 + partial tail batch of 4!)
    warm_df = df.loc[df["split"] == "test"].head(64)
    targ_df = df.loc[df["split"] == "train"].head(100)
    warm_items = [(idx, str(WORKSPACE_ROOT / p)) for idx, p in enumerate(warm_df["rel_path"].tolist())]
    targ_items = [(1000 + idx, str(WORKSPACE_ROOT / p)) for idx, p in enumerate(targ_df["rel_path"].tolist())]
    return warm_items, targ_items


@pytest.fixture(scope="module")
def resnet_gpu() -> torch.nn.Module:
    assert torch.cuda.is_available(), "CUDA GPU is required for Stage 2 L2 verification"
    return build_inference_model("resnet50", device="cuda", seed=44914)


def _assert_shm_unlinked(shm_name: str) -> None:
    """Confirm Windows kernel destroyed the SharedMemory block (zero leaked handles)."""
    with pytest.raises(FileNotFoundError):
        leak = shared_memory.SharedMemory(name=shm_name, create=False)
        leak.close()


def test_gpu_telemetry_nvml_sampler() -> None:
    mon = GpuMonitor(0)
    try:
        assert mon.enabled, "NVML GpuMonitor failed to initialize (is nvidia-ml-py installed?)"
        snap = mon.query_snapshot()
        assert 20.0 <= snap["temp_c"] <= 95.0, f"Unexpected GPU temp: {snap}"
        assert snap["clock_mhz"] > 0.0

        sampler = CpuTelemetrySampler(interval_s=0.05, gpu_monitor=mon)
        sampler.start()
        x = torch.randn((16, 3, 224, 224), device="cuda", dtype=torch.float16)
        _ = (x * 2.0).sum()
        torch.cuda.synchronize()
        telem = sampler.stop()
        assert "gpu_temp_peak_c" in telem and telem["gpu_temp_peak_c"] >= 20.0
        assert "vram_alloc_mb" in telem and telem["vram_alloc_mb"] > 0.0
        assert "vram_driver_mb" in telem and telem["vram_driver_mb"] > 0.0
    finally:
        mon.shutdown()


def test_all_three_pipelines_exact_once_and_numerical_equivalence(
    resnet_gpu: torch.nn.Module,
    sample_l2_items: tuple[list[tuple[int, str]], list[tuple[int, str]]],
) -> None:
    warm_items, targ_items = sample_l2_items
    expected_ids = [item_id for item_id, _ in targ_items]

    res_seq = run_sequential_l2(
        resnet_gpu,
        targ_items,
        warmup_items=warm_items,
        batch_size=32,
        pin_memory=False,
        collect_outputs=True,
    )
    res_dl = run_pytorch_dataloader_l2(
        resnet_gpu,
        targ_items,
        warmup_items=warm_items,
        n_workers=2,
        batch_size=32,
        pin_memory=True,
        collect_outputs=True,
    )
    res_ring = run_custom_shm_ring_l2(
        resnet_gpu,
        targ_items,
        warmup_items=warm_items,
        n_workers=3,
        ring_slots=3,
        batch_size=32,
        pin_memory=True,
        collect_outputs=True,
    )

    # 1. Exact-once ID accounting across all 3 pipelines
    for name, res in [("sequential", res_seq), ("dataloader", res_dl), ("custom_shm_ring", res_ring)]:
        assert res["n_items"] == 100, f"{name} processed {res['n_items']} != 100"
        assert res["n_batches"] == 4, f"{name} batches {res['n_batches']} != 4"
        assert sorted(res["seen_ids"]) == expected_ids, f"{name} dropped or duplicated IDs!"

    # 2. Zero leaked SharedMemory blocks after normal completion
    assert res_ring["forced_terminations"] == 0
    _assert_shm_unlinked(res_ring["data_shm_name"])
    _assert_shm_unlinked(res_ring["ids_shm_name"])

    # 3. Numerical equivalence per image_id (handles multi-worker batch reordering in custom_shm_ring)
    seq_mat = np.stack([res_seq["logits_by_id"][i] for i in expected_ids], axis=0)
    dl_mat = np.stack([res_dl["logits_by_id"][i] for i in expected_ids], axis=0)
    ring_mat = np.stack([res_ring["logits_by_id"][i] for i in expected_ids], axis=0)

    max_diff_dl = float(np.max(np.abs(seq_mat - dl_mat)))
    max_diff_ring = float(np.max(np.abs(seq_mat - ring_mat)))
    # Note: custom_shm_ring may batch an item in a 32-item batch vs 4-item tail batch if workers overtake,
    # causing tiny ~1e-3 FP16 GEMM reduction rounding differences; verify <= 5e-3 and argmax agreement!
    assert max_diff_dl <= 5e-3, f"Sequential vs DataLoader logit diff too high: {max_diff_dl}"
    assert max_diff_ring <= 5e-3, f"Sequential vs CustomShmRing logit diff too high: {max_diff_ring}"
    assert np.array_equal(seq_mat.argmax(axis=1), dl_mat.argmax(axis=1))
    assert np.array_equal(seq_mat.argmax(axis=1), ring_mat.argmax(axis=1))


def test_custom_shm_ring_early_stop_clean_shutdown_and_zero_leaks(
    resnet_gpu: torch.nn.Module,
    sample_l2_items: tuple[list[tuple[int, str]], list[tuple[int, str]]],
) -> None:
    warm_items, targ_items = sample_l2_items
    # Stop early after consuming only 2 batches while 3 workers & 2 ring slots are actively producing!
    res_early = run_custom_shm_ring_l2(
        resnet_gpu,
        targ_items,
        warmup_items=warm_items[:32],
        n_workers=3,
        ring_slots=2,
        batch_size=16,
        pin_memory=True,
        max_batches=2,
    )
    assert res_early["n_batches"] == 2
    assert res_early["n_items"] == 32
    assert res_early["forced_terminations"] == 0, "Workers hung on early stop and required terminate()!"
    _assert_shm_unlinked(res_early["data_shm_name"])
    _assert_shm_unlinked(res_early["ids_shm_name"])


def test_stage2_csv_and_svg_outputs_complete() -> None:
    csv_path = WORKSPACE_ROOT / "results" / "stage2_pipeline.csv"
    assert csv_path.is_file(), f"Missing Stage 2 CSV: {csv_path}"
    df = pd.read_csv(csv_path)
    assert len(df) == 141, f"Expected 141 rows (47 configs x 3 repeats), got {len(df)}"
    assert int((df["status"] == "OK").sum()) == 141, "Non-OK rows present in stage2_pipeline.csv"
    assert int((df["n_items"] == 5505).sum()) == 141, "Every row must process all 5,505 train scans exactly once"
    assert df.duplicated(subset=["config_key", "repeat_id"]).sum() == 0, "Duplicate (config_key, repeat_id) keys!"

    expected_sweeps = {"A_main_l2_scaling", "B_queue_depth", "C_storage_and_affinity"}
    assert set(df["sub_sweep"].unique()) == expected_sweeps

    expected_svgs = [
        "stage2_throughput_and_gpu_idle.svg",
        "stage2_stage_breakdown.svg",
        "stage2_queue_depth_latency.svg",
        "stage2_cold_disk_and_startup.svg",
    ]
    for name in expected_svgs:
        p = WORKSPACE_ROOT / "figures" / name
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing or empty Stage 2 SVG: {p}"


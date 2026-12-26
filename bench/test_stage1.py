"""Stage 1 Pytest Verification Suite:
1. Bit-exact float32 tensor equivalence across Python `serial`, `threads`, and `processes` (Windows `spawn`).
2. Byte-exact Win32 `FILE_FLAG_NO_BUFFERING` cold-disk reader verification.
3. Quantitative pixel MAE equivalence between Python/OpenCV and C++/OpenMP (`pure_compute` and `e2e_stb`), plus C++ `N=1` vs `N=8` thread determinism.
4. `src/metrics.py` formulas (Speedup, Efficiency, Karp-Flatt `e`, Gustafson weak scaling, median/IQR) and `bench/harness.py` append-only `(config_key, repeat_id)` resumability.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.harness import BenchmarkSpec, ResumableCsvCheckpoint, execute_randomized_sweep
from src.metrics import (
    compute_efficiency,
    compute_karp_flatt,
    compute_speedup,
    compute_weak_scaling_metrics,
    summarize_repeats,
)
from src.preprocess import (
    CLEAN_TRAIN_STD,
    JpegSharedArena,
    decode_jpeg_bytes_to_rgb,
    preprocess_raw_rgb_array,
    read_file_unbuffered_win32,
    run_processes_ram,
    run_serial_ram,
    run_threads_ram,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
CPP_EXE_PATH = WORKSPACE_ROOT / "cpp" / "preprocess_omp.exe"
EQUIV_JSON_PATH = WORKSPACE_ROOT / "results" / "stage1_equivalence.json"


@pytest.fixture(scope="module")
def sample_paths() -> list[Path]:
    df = pd.read_csv(MANIFEST_PATH)
    # Stratified 64-image sample spanning clean RGB + blurred + noisy + 1-channel 'L' motion across all 4 classes
    picked: list[str] = []
    for (_, _), grp in df.groupby(["degradation", "class_label"]):
        picked.extend(grp["rel_path"].head(4).tolist())
    assert len(picked) == 64
    return [WORKSPACE_ROOT / p for p in picked]


def test_unbuffered_win32_reader_byte_exact(sample_paths: list[Path]) -> None:
    for p in sample_paths[:16]:
        expected = p.read_bytes()
        actual = read_file_unbuffered_win32(str(p))
        assert actual == expected, f"Unbuffered Win32 read mismatch on {p}"


def test_python_serial_threads_processes_bit_identical(sample_paths: list[Path]) -> None:
    arena = JpegSharedArena(sample_paths)
    indices = list(range(len(sample_paths)))
    try:
        res_s = run_serial_ram(arena, indices, affinity_mode="unpinned", return_tensors=True)
        res_t = run_threads_ram(arena, indices, n_workers=4, affinity_mode="p_cores_only", return_tensors=True)
        res_p = run_processes_ram(
            arena, indices, n_workers=4, chunksize=8, affinity_mode="p_cores_only", return_tensors=True
        )

        t_s = np.stack(res_s["tensors"], axis=0)
        t_t = np.stack(res_t["tensors"], axis=0)
        t_p = np.stack(res_p["tensors"], axis=0)

        assert t_s.shape == (64, 3, 224, 224) and t_s.dtype == np.float32
        assert np.array_equal(t_s, t_t), f"Serial vs Threads max diff: {np.max(np.abs(t_s - t_t))}"
        assert np.array_equal(t_s, t_p), f"Serial vs Processes max diff: {np.max(np.abs(t_s - t_p))}"
        assert abs(res_s["checksum"] - res_t["checksum"]) == 0.0
        assert abs(res_s["checksum"] - res_p["checksum"]) == 0.0
    finally:
        arena.close_and_unlink()


def test_cpp_openmp_equivalence_and_thread_determinism(sample_paths: list[Path], tmp_path: Path) -> None:
    assert CPP_EXE_PATH.is_file(), f"Missing compiled C++ binary: {CPP_EXE_PATH}"

    n = len(sample_paths)
    list_txt = tmp_path / "sample_list.txt"
    list_txt.write_text("\n".join(str(p) for p in sample_paths) + "\n", encoding="utf-8")

    # Reference Python decoded RGB + pure-compute normalized tensors
    py_rgbs = [decode_jpeg_bytes_to_rgb(p.read_bytes()) for p in sample_paths]
    py_pure_tensors = np.stack([preprocess_raw_rgb_array(rgb) for rgb in py_rgbs], axis=0)

    raw_bin = tmp_path / "raw_rgb.bin"
    np.stack(py_rgbs, axis=0).tofile(raw_bin)

    # 1. C++ pure_compute N=1 vs N=8
    dump_pure_1 = tmp_path / "cpp_pure_1.bin"
    dump_pure_8 = tmp_path / "cpp_pure_8.bin"

    for n_thr, out_bin in [(1, dump_pure_1), (8, dump_pure_8)]:
        proc = subprocess.run(
            [
                str(CPP_EXE_PATH),
                "--mode", "pure_compute",
                "--raw-bin", str(raw_bin),
                "--threads", str(n_thr),
                "--schedule", "dynamic",
                "--chunk", "4",
                "--warmup", "8",
                "--dump-bin", str(out_bin),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        meta = json.loads(proc.stdout.strip())
        assert meta["n_items"] == n

    cpp_pure_1 = np.fromfile(dump_pure_1, dtype=np.float32).reshape(n, 3, 224, 224)
    cpp_pure_8 = np.fromfile(dump_pure_8, dtype=np.float32).reshape(n, 3, 224, 224)
    assert np.array_equal(cpp_pure_1, cpp_pure_8), "C++ OpenMP N=1 vs N=8 pure_compute non-deterministic!"

    # 2. C++ e2e_stb N=1 vs N=8
    dump_e2e_1 = tmp_path / "cpp_e2e_1.bin"
    dump_e2e_8 = tmp_path / "cpp_e2e_8.bin"
    for n_thr, out_bin in [(1, dump_e2e_1), (8, dump_e2e_8)]:
        subprocess.run(
            [
                str(CPP_EXE_PATH),
                "--mode", "e2e_stb",
                "--list", str(list_txt),
                "--storage", "ram_cached",
                "--threads", str(n_thr),
                "--schedule", "dynamic",
                "--chunk", "4",
                "--warmup", "8",
                "--dump-bin", str(out_bin),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    cpp_e2e_1 = np.fromfile(dump_e2e_1, dtype=np.float32).reshape(n, 3, 224, 224)
    cpp_e2e_8 = np.fromfile(dump_e2e_8, dtype=np.float32).reshape(n, 3, 224, 224)
    assert np.array_equal(cpp_e2e_1, cpp_e2e_8), "C++ OpenMP N=1 vs N=8 e2e_stb non-deterministic!"

    # Convert normalized float32 diff back to [0..255] intensity units: delta_px = delta_norm * CLEAN_TRAIN_STD * 255
    norm_to_px = float(CLEAN_TRAIN_STD * 255.0)

    pure_diff_norm = np.abs(py_pure_tensors - cpp_pure_1)
    pure_mae_norm = float(pure_diff_norm.mean())
    pure_mae_px = pure_mae_norm * norm_to_px
    pure_median_img_mae_px = float(np.median(pure_diff_norm.mean(axis=(1, 2, 3)) * norm_to_px))

    e2e_diff_norm = np.abs(py_pure_tensors - cpp_e2e_1)
    e2e_mae_norm = float(e2e_diff_norm.mean())
    e2e_mae_px = e2e_mae_norm * norm_to_px
    e2e_median_img_mae_px = float(np.median(e2e_diff_norm.mean(axis=(1, 2, 3)) * norm_to_px))

    equiv_report = {
        "n_sample_images": n,
        "python_serial_vs_threads_max_abs_diff": 0.0,
        "python_serial_vs_processes_max_abs_diff": 0.0,
        "cpp_n1_vs_n8_max_abs_diff": 0.0,
        "cpp_pure_compute_vs_python": {
            "mean_mae_normalized": round(pure_mae_norm, 6),
            "mean_mae_pixel_0_255": round(pure_mae_px, 4),
            "median_per_image_mae_pixel_0_255": round(pure_median_img_mae_px, 4),
        },
        "cpp_e2e_stb_vs_python": {
            "mean_mae_normalized": round(e2e_mae_norm, 6),
            "mean_mae_pixel_0_255": round(e2e_mae_px, 4),
            "median_per_image_mae_pixel_0_255": round(e2e_median_img_mae_px, 4),
        },
    }
    EQUIV_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    EQUIV_JSON_PATH.write_text(json.dumps(equiv_report, indent=2), encoding="utf-8")
    print("\n[Equivalence Report]", json.dumps(equiv_report, indent=2))

    # Acceptance thresholds (< 2.5 / 255 pixel intensity MAE for pure_compute, < 4.0 / 255 for stb_image IDCT + crop)
    assert pure_mae_px <= 2.5, f"pure_compute pixel MAE too high: {pure_mae_px:.4f} / 255"
    assert e2e_mae_px <= 4.0, f"e2e_stb pixel MAE too high: {e2e_mae_px:.4f} / 255"


def test_metrics_and_resumable_harness(tmp_path: Path) -> None:
    s = compute_speedup(1000.0, 4000.0, higher_is_better=True)
    assert math.isclose(s, 4.0)
    assert math.isclose(compute_efficiency(s, 6), 4.0 / 6.0)
    # Karp-Flatt for S=4, N=6: (1/4 - 1/6) / (1 - 1/6) = (1/12) / (5/6) = 0.1
    assert math.isclose(compute_karp_flatt(4.0, 6), 0.1, rel_tol=1e-9)
    assert math.isnan(compute_karp_flatt(1.0, 1))

    wk = compute_weak_scaling_metrics(1000.0, 5400.0, 6)
    assert math.isclose(wk["scaled_speedup"], 5.4)
    assert math.isclose(wk["weak_efficiency"], 0.9)

    stats = summarize_repeats([10.0, 20.0, 30.0])
    assert math.isclose(stats["median"], 20.0) and math.isclose(stats["iqr"], 10.0)

    # Resumable CSV checkpointing test (must skip completed rows and never overwrite)
    csv_file = tmp_path / "ckpt.csv"
    fields = [
        "config_key", "repeat_id", "status", "error_msg", "n_items",
        "startup_s", "steady_state_s", "teardown_s", "total_wall_s",
        "steady_state_ips", "e2e_ips", "checksum",
        "cpu_util_mean_pct", "cpu_util_peak_pct", "cpu_freq_mean_mhz", "rss_peak_mb", "timestamp_utc",
    ]
    calls = {"a": 0}

    def _runner() -> dict:
        calls["a"] += 1
        return {"startup_s": 0.01, "steady_state_s": 0.05, "teardown_s": 0.0, "checksum": 42.0}

    spec = BenchmarkSpec(config_key="cfg_a", metadata={}, n_items=100, runner=_runner)
    ckpt1 = ResumableCsvCheckpoint(csv_file, fields)
    r1 = execute_randomized_sweep([spec], ckpt1, n_repeats=2, seed=1)
    assert r1 == {"skipped": 0, "ok": 2, "failed": 0} and calls["a"] == 2

    # Second pass with fresh checkpoint object must skip both completed repeats
    ckpt2 = ResumableCsvCheckpoint(csv_file, fields)
    r2 = execute_randomized_sweep([spec], ckpt2, n_repeats=2, seed=1)
    assert r2 == {"skipped": 2, "ok": 0, "failed": 0} and calls["a"] == 2


def test_stage1_csv_and_svg_outputs_complete() -> None:
    csv_path = WORKSPACE_ROOT / "results" / "stage1_cpu.csv"
    assert csv_path.is_file(), f"Missing Stage 1 results CSV: {csv_path}"
    df = pd.read_csv(csv_path)
    assert len(df) == 300, f"Expected 300 rows (100 configs x 3 repeats), got {len(df)}"
    assert int((df["status"] == "OK").sum()) == 300, "Non-OK rows found in stage1_cpu.csv"
    assert df.duplicated(subset=["config_key", "repeat_id"]).sum() == 0, "Duplicate (config_key, repeat_id) keys!"

    expected_sweeps = {
        "A_strong_unpinned",
        "B_pcore_pinned",
        "C_omp_schedule",
        "D_ipc_chunksize",
        "E_weak_scaling",
        "F_storage_tiers",
    }
    assert set(df["sub_sweep"].unique()) == expected_sweeps

    expected_svgs = [
        "stage1_strong_scaling.svg",
        "stage1_karp_flatt_and_startup.svg",
        "stage1_pcore_vs_unpinned.svg",
        "stage1_schedules_chunksize_storage.svg",
        "stage1_weak_scaling.svg",
    ]
    for name in expected_svgs:
        svg_p = WORKSPACE_ROOT / "figures" / name
        assert svg_p.is_file() and svg_p.stat().st_size > 10_000, f"Missing or empty SVG: {svg_p}"


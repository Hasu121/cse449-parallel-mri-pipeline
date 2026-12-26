"""Stage 1 (L1 CPU Data Parallelism): Full Benchmark Runner (Sub-sweeps A–F).

Executes >=3 randomized repeats per configuration using `bench/harness.py` and saves
resumable append-only rows to `results/stage1_cpu.csv`, plus an aggregated median+IQR
summary in `results/stage1_summary.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
import pandas as pd

from bench.harness import BenchmarkSpec, ResumableCsvCheckpoint, execute_randomized_sweep
from src.metrics import (
    compute_efficiency,
    compute_karp_flatt,
    compute_speedup,
    compute_weak_scaling_metrics,
    summarize_repeats,
)
from src.preprocess import (
    ALL_LOGICAL_CPUS,
    JpegSharedArena,
    apply_process_affinity,
    decode_jpeg_bytes_to_rgb,
    run_processes_ram,
    run_serial_ram,
    run_storage_mode_pass,
    run_threads_ram,
)

MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
CPP_EXE_PATH = WORKSPACE_ROOT / "cpp" / "preprocess_omp.exe"
CSV_OUT_PATH = WORKSPACE_ROOT / "results" / "stage1_cpu.csv"
SUMMARY_OUT_PATH = WORKSPACE_ROOT / "results" / "stage1_summary.json"

CSV_FIELDS = [
    "config_key",
    "repeat_id",
    "sub_sweep",
    "backend",
    "n_workers",
    "affinity_mode",
    "omp_schedule",
    "chunksize",
    "storage_mode",
    "status",
    "error_msg",
    "n_items",
    "startup_s",
    "steady_state_s",
    "teardown_s",
    "total_wall_s",
    "steady_state_ips",
    "e2e_ips",
    "checksum",
    "cpu_util_mean_pct",
    "cpu_util_peak_pct",
    "cpu_freq_mean_mhz",
    "rss_peak_mb",
    "timestamp_utc",
]


def _run_cpp(
    *,
    mode: str,
    n_threads: int,
    affinity: str,
    schedule: str,
    chunk: int,
    storage: str,
    list_path: Path,
    raw_bin_path: Path,
    tiles: int = 1,
    limit: int = -1,
    warmup: int = 256,
) -> dict[str, Any]:
    cmd = [
        str(CPP_EXE_PATH),
        "--mode", mode,
        "--threads", str(n_threads),
        "--affinity", affinity,
        "--schedule", schedule,
        "--chunk", str(chunk),
        "--storage", storage,
        "--tiles", str(tiles),
        "--warmup", str(warmup),
    ]
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    if mode == "pure_compute":
        cmd.extend(["--raw-bin", str(raw_bin_path)])
    else:
        cmd.extend(["--list", str(list_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def build_all_specs(
    arena: JpegSharedArena,
    abs_paths_str: list[str],
    list_path: Path,
    raw_bin_path: Path,
) -> list[BenchmarkSpec]:
    n_unique = len(abs_paths_str)
    indices_1x = list(range(n_unique))
    indices_3x = indices_1x * 3
    n_3x = len(indices_3x)
    warmup_256 = indices_1x[:256]
    warmup_128 = indices_1x[:128]

    specs: list[BenchmarkSpec] = []

    def add_spec(
        *,
        config_key: str,
        sub_sweep: str,
        backend: str,
        n_workers: int,
        affinity_mode: str,
        omp_schedule: str,
        chunksize: int,
        storage_mode: str,
        n_items: int,
        runner,
    ) -> None:
        specs.append(
            BenchmarkSpec(
                config_key=config_key,
                metadata={
                    "sub_sweep": sub_sweep,
                    "backend": backend,
                    "n_workers": n_workers,
                    "affinity_mode": affinity_mode,
                    "omp_schedule": omp_schedule,
                    "chunksize": chunksize,
                    "storage_mode": storage_mode,
                },
                n_items=n_items,
                runner=runner,
            )
        )

    # -----------------------------------------------------------------------
    # Sub-sweep A: Strong Scaling (Unpinned, 3x = 31,413 images, ram_cached)
    # -----------------------------------------------------------------------
    add_spec(
        config_key="A__serial__N1__unpinned__ram3x",
        sub_sweep="A_strong_unpinned",
        backend="serial",
        n_workers=1,
        affinity_mode="unpinned",
        omp_schedule="none",
        chunksize=1,
        storage_mode="ram_cached",
        n_items=n_3x,
        runner=lambda: (
            run_serial_ram(arena, warmup_256, "unpinned"),
            run_serial_ram(arena, indices_3x, "unpinned"),
        )[1],
    )

    for n in [1, 2, 4, 6, 8, 12, 14, 20]:
        add_spec(
            config_key=f"A__threads__N{n}__unpinned__ram3x",
            sub_sweep="A_strong_unpinned",
            backend="threads",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="none",
            chunksize=1,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: run_threads_ram(arena, indices_3x, n_w, "unpinned", warmup_indices=warmup_256),
        )
        add_spec(
            config_key=f"A__processes__N{n}__chk32__unpinned__ram3x",
            sub_sweep="A_strong_unpinned",
            backend="processes",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="none",
            chunksize=32,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: run_processes_ram(arena, indices_3x, n_w, 32, "unpinned", warmup_indices=warmup_256),
        )
        add_spec(
            config_key=f"A__cpp_e2e__N{n}__dyn16__unpinned__ram3x",
            sub_sweep="A_strong_unpinned",
            backend="cpp_openmp_e2e",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="dynamic_16",
            chunksize=16,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: _run_cpp(
                mode="e2e_stb", n_threads=n_w, affinity="unpinned", schedule="dynamic", chunk=16,
                storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=3, warmup=256
            ),
        )
        add_spec(
            config_key=f"A__cpp_pure__N{n}__dyn16__unpinned__ram3x",
            sub_sweep="A_strong_unpinned",
            backend="cpp_openmp_pure",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="dynamic_16",
            chunksize=16,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: _run_cpp(
                mode="pure_compute", n_threads=n_w, affinity="unpinned", schedule="dynamic", chunk=16,
                storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=3, warmup=256
            ),
        )

    # -----------------------------------------------------------------------
    # Sub-sweep B: P-Core Pinned ([0,2,4,6,8,10] for N<=6, [0..11] for N=8,12)
    # -----------------------------------------------------------------------
    for n in [1, 2, 4, 6, 8, 12]:
        add_spec(
            config_key=f"B__threads__N{n}__pcores__ram3x",
            sub_sweep="B_pcore_pinned",
            backend="threads",
            n_workers=n,
            affinity_mode="p_cores_only",
            omp_schedule="none",
            chunksize=32,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: run_threads_ram(arena, indices_3x, n_w, "p_cores_only", warmup_indices=warmup_256),
        )
        add_spec(
            config_key=f"B__processes__N{n}__chk32__pcores__ram3x",
            sub_sweep="B_pcore_pinned",
            backend="processes",
            n_workers=n,
            affinity_mode="p_cores_only",
            omp_schedule="none",
            chunksize=32,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: run_processes_ram(arena, indices_3x, n_w, 32, "p_cores_only", warmup_indices=warmup_256),
        )
        add_spec(
            config_key=f"B__cpp_e2e__N{n}__dyn16__pcores__ram3x",
            sub_sweep="B_pcore_pinned",
            backend="cpp_openmp_e2e",
            n_workers=n,
            affinity_mode="p_cores_only",
            omp_schedule="dynamic_16",
            chunksize=16,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda n_w=n: _run_cpp(
                mode="e2e_stb", n_threads=n_w, affinity="p_cores_only", schedule="dynamic", chunk=16,
                storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=3, warmup=256
            ),
        )

    # -----------------------------------------------------------------------
    # Sub-sweep C: OpenMP Schedules (static, dynamic_64, guided; dynamic_16 in A)
    # -----------------------------------------------------------------------
    extra_schedules = [
        ("static", "static", 0),
        ("dynamic_64", "dynamic", 64),
        ("guided", "guided", 16),
    ]
    for n in [6, 12, 20]:
        for sched_label, sched_arg, chk in extra_schedules:
            add_spec(
                config_key=f"C__cpp_e2e__N{n}__{sched_label}__unpinned__ram3x",
                sub_sweep="C_omp_schedule",
                backend="cpp_openmp_e2e",
                n_workers=n,
                affinity_mode="unpinned",
                omp_schedule=sched_label,
                chunksize=chk,
                storage_mode="ram_cached",
                n_items=n_3x,
                runner=lambda n_w=n, sa=sched_arg, c=chk: _run_cpp(
                    mode="e2e_stb", n_threads=n_w, affinity="unpinned", schedule=sa, chunk=c,
                    storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=3, warmup=256
                ),
            )
    for sched_label, sched_arg, chk in extra_schedules:
        add_spec(
            config_key=f"C__cpp_pure__N20__{sched_label}__unpinned__ram3x",
            sub_sweep="C_omp_schedule",
            backend="cpp_openmp_pure",
            n_workers=20,
            affinity_mode="unpinned",
            omp_schedule=sched_label,
            chunksize=chk,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda sa=sched_arg, c=chk: _run_cpp(
                mode="pure_compute", n_threads=20, affinity="unpinned", schedule=sa, chunk=c,
                storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=3, warmup=256
            ),
        )

    # Control point: static on homogeneous physical P-cores (N=6, p_cores_only)
    add_spec(
        config_key="C__cpp_e2e__N6__static__pcores__ram3x",
        sub_sweep="C_omp_schedule",
        backend="cpp_openmp_e2e",
        n_workers=6,
        affinity_mode="p_cores_only",
        omp_schedule="static",
        chunksize=0,
        storage_mode="ram_cached",
        n_items=n_3x,
        runner=lambda: _run_cpp(
            mode="e2e_stb", n_threads=6, affinity="p_cores_only", schedule="static", chunk=0,
            storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=3, warmup=256
        ),
    )

    # -----------------------------------------------------------------------
    # Sub-sweep D: ProcessPoolExecutor IPC Chunksize at N=6 (1, 8, 64; 32 in A)
    # -----------------------------------------------------------------------
    for chk in [1, 8, 64]:
        add_spec(
            config_key=f"D__processes__N6__chk{chk}__unpinned__ram3x",
            sub_sweep="D_ipc_chunksize",
            backend="processes",
            n_workers=6,
            affinity_mode="unpinned",
            omp_schedule="none",
            chunksize=chk,
            storage_mode="ram_cached",
            n_items=n_3x,
            runner=lambda c=chk: run_processes_ram(arena, indices_3x, 6, c, "unpinned", warmup_indices=warmup_256),
        )

    # -----------------------------------------------------------------------
    # Sub-sweep E: Weak Scaling / Gustafson (1,500 * N images across N=1..12)
    # -----------------------------------------------------------------------
    for n in [1, 2, 4, 6, 8, 12]:
        w_items = 1500 * n
        w_indices = [i % n_unique for i in range(w_items)]
        add_spec(
            config_key=f"E__threads__N{n}__weak{w_items}__unpinned",
            sub_sweep="E_weak_scaling",
            backend="threads",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="none",
            chunksize=1,
            storage_mode="ram_cached",
            n_items=w_items,
            runner=lambda n_w=n, wi=w_indices: run_threads_ram(arena, wi, n_w, "unpinned", warmup_indices=warmup_128),
        )
        add_spec(
            config_key=f"E__cpp_e2e__N{n}__weak{w_items}__unpinned",
            sub_sweep="E_weak_scaling",
            backend="cpp_openmp_e2e",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="dynamic_16",
            chunksize=16,
            storage_mode="ram_cached",
            n_items=w_items,
            runner=lambda n_w=n, lim=w_items: _run_cpp(
                mode="e2e_stb", n_threads=n_w, affinity="unpinned", schedule="dynamic", chunk=16,
                storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=2, limit=lim, warmup=128
            ),
        )
        add_spec(
            config_key=f"E__cpp_pure__N{n}__weak{w_items}__unpinned",
            sub_sweep="E_weak_scaling",
            backend="cpp_openmp_pure",
            n_workers=n,
            affinity_mode="unpinned",
            omp_schedule="dynamic_16",
            chunksize=16,
            storage_mode="ram_cached",
            n_items=w_items,
            runner=lambda n_w=n, lim=w_items: _run_cpp(
                mode="pure_compute", n_threads=n_w, affinity="unpinned", schedule="dynamic", chunk=16,
                storage="ram_cached", list_path=list_path, raw_bin_path=raw_bin_path, tiles=2, limit=lim, warmup=128
            ),
        )

    # -----------------------------------------------------------------------
    # Sub-sweep F: Cold-Disk (Win32 NO_BUFFERING) vs OS Page Cache vs RAM (1x = 10,471)
    # -----------------------------------------------------------------------
    storage_targets = [
        ("serial", 1),
        ("threads", 6),
        ("processes", 6),
        ("cpp_openmp_e2e", 1),
        ("cpp_openmp_e2e", 6),
    ]
    for backend, n in storage_targets:
        for sm in ["cold_disk", "os_page_cache", "ram_cached"]:
            if backend == "cpp_openmp_e2e":
                wm = 128 if sm == "ram_cached" else 0
                runner_fn = lambda n_w=n, s_mode=sm, w_cnt=wm: _run_cpp(
                    mode="e2e_stb", n_threads=n_w, affinity="unpinned", schedule="dynamic", chunk=16,
                    storage=s_mode, list_path=list_path, raw_bin_path=raw_bin_path, tiles=1, warmup=w_cnt
                )
            elif sm == "ram_cached":
                if backend == "serial":
                    runner_fn = lambda: run_serial_ram(arena, indices_1x, "unpinned")
                elif backend == "threads":
                    runner_fn = lambda n_w=n: run_threads_ram(arena, indices_1x, n_w, "unpinned", warmup_indices=warmup_128)
                else:
                    runner_fn = lambda n_w=n: run_processes_ram(arena, indices_1x, n_w, 32, "unpinned", warmup_indices=warmup_128)
            else:
                runner_fn = lambda b_name=backend, n_w=n, s_mode=sm: run_storage_mode_pass(
                    abs_paths_str, b_name, n_w, s_mode, chunksize=32, affinity_mode="unpinned"
                )

            add_spec(
                config_key=f"F__{backend}__N{n}__{sm}__1x",
                sub_sweep="F_storage_tiers",
                backend=backend,
                n_workers=n,
                affinity_mode="unpinned",
                omp_schedule="dynamic_16" if backend == "cpp_openmp_e2e" else "none",
                chunksize=16 if backend == "cpp_openmp_e2e" else (32 if backend == "processes" else 1),
                storage_mode=sm,
                n_items=n_unique,
                runner=runner_fn,
            )

    return specs


def summarize_stage1_csv(csv_path: Path, summary_path: Path) -> None:
    df = pd.read_csv(csv_path)
    ok_df = df.loc[df["status"] == "OK"].copy()

    def agg_group(sub: pd.DataFrame, cols: list[str]) -> list[dict]:
        out = []
        for keys, grp in sub.groupby(cols, dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            ips_st = summarize_repeats(grp["steady_state_ips"].astype(float).tolist())
            e2e_st = summarize_repeats(grp["e2e_ips"].astype(float).tolist())
            start_st = summarize_repeats(grp["startup_s"].astype(float).tolist())
            steady_st = summarize_repeats(grp["steady_state_s"].astype(float).tolist())
            cpu_st = summarize_repeats(grp["cpu_util_mean_pct"].astype(float).tolist())
            freq_st = summarize_repeats(grp["cpu_freq_mean_mhz"].astype(float).tolist())
            rec = {c: v for c, v in zip(cols, keys)}
            rec.update(
                {
                    "n_repeats": ips_st["n"],
                    "ips_median": round(ips_st["median"], 2),
                    "ips_iqr": round(ips_st["iqr"], 2),
                    "ips_min": round(ips_st["min"], 2),
                    "ips_max": round(ips_st["max"], 2),
                    "e2e_ips_median": round(e2e_st["median"], 2),
                    "startup_s_median": round(start_st["median"], 4),
                    "steady_s_median": round(steady_st["median"], 4),
                    "cpu_util_median_pct": round(cpu_st["median"], 1),
                    "cpu_freq_median_mhz": round(freq_st["median"], 1),
                }
            )
            out.append(rec)
        return out

    # Strong scaling A with Speedup, Efficiency, Karp-Flatt
    strong_rows = agg_group(ok_df.loc[ok_df["sub_sweep"] == "A_strong_unpinned"], ["backend", "n_workers"])
    base_map = {r["backend"]: r["ips_median"] for r in strong_rows if r["n_workers"] == 1}
    for r in strong_rows:
        b_ips = base_map.get(r["backend"], float("nan"))
        sp = compute_speedup(b_ips, r["ips_median"], higher_is_better=True)
        ef = compute_efficiency(sp, int(r["n_workers"]))
        kf = compute_karp_flatt(sp, int(r["n_workers"]))
        r["speedup"] = round(sp, 4) if not np.isnan(sp) else None
        r["efficiency_pct"] = round(100.0 * ef, 2) if not np.isnan(ef) else None
        r["karp_flatt_e"] = round(kf, 5) if not np.isnan(kf) else None

    # P-core pinned B with Speedup & Efficiency relative to each backend's N=1 p_cores_only
    pcore_rows = agg_group(ok_df.loc[ok_df["sub_sweep"] == "B_pcore_pinned"], ["backend", "n_workers"])
    pbase_map = {r["backend"]: r["ips_median"] for r in pcore_rows if r["n_workers"] == 1}
    for r in pcore_rows:
        b_ips = pbase_map.get(r["backend"], float("nan"))
        sp = compute_speedup(b_ips, r["ips_median"], higher_is_better=True)
        ef = compute_efficiency(sp, int(r["n_workers"]))
        kf = compute_karp_flatt(sp, int(r["n_workers"]))
        r["speedup_vs_pcore_n1"] = round(sp, 4) if not np.isnan(sp) else None
        r["efficiency_pct"] = round(100.0 * ef, 2) if not np.isnan(ef) else None
        r["karp_flatt_e"] = round(kf, 5) if not np.isnan(kf) else None

    # OpenMP schedules (combine A dynamic_16 at N in 6,12,20 with C)
    omp_df = ok_df.loc[
        (ok_df["sub_sweep"] == "C_omp_schedule")
        | (
            (ok_df["sub_sweep"] == "A_strong_unpinned")
            & (ok_df["backend"].isin(["cpp_openmp_e2e", "cpp_openmp_pure"]))
            & (ok_df["n_workers"].isin([6, 12, 20]))
        )
    ]
    omp_rows = agg_group(omp_df, ["backend", "affinity_mode", "n_workers", "omp_schedule"])

    # IPC chunksize (combine A chunksize=32 at N=6 with D)
    chk_df = ok_df.loc[
        (ok_df["sub_sweep"] == "D_ipc_chunksize")
        | (
            (ok_df["sub_sweep"] == "A_strong_unpinned")
            & (ok_df["backend"] == "processes")
            & (ok_df["n_workers"] == 6)
        )
    ]
    chk_rows = agg_group(chk_df, ["backend", "n_workers", "chunksize"])

    # Weak scaling E
    weak_rows = agg_group(ok_df.loc[ok_df["sub_sweep"] == "E_weak_scaling"], ["backend", "n_workers"])
    wbase_map = {r["backend"]: r["ips_median"] for r in weak_rows if r["n_workers"] == 1}
    for r in weak_rows:
        wk = compute_weak_scaling_metrics(wbase_map.get(r["backend"], 0.0), r["ips_median"], int(r["n_workers"]))
        r["scaled_speedup"] = round(wk["scaled_speedup"], 4)
        r["weak_efficiency_pct"] = round(100.0 * wk["weak_efficiency"], 2)

    # Storage tiers F
    storage_rows = agg_group(ok_df.loc[ok_df["sub_sweep"] == "F_storage_tiers"], ["backend", "n_workers", "storage_mode"])

    summary = {
        "total_csv_rows": int(len(df)),
        "ok_rows": int((df["status"] == "OK").sum()),
        "error_rows": int((df["status"] != "OK").sum()),
        "unique_configs": int(df["config_key"].nunique()),
        "A_strong_unpinned": strong_rows,
        "B_pcore_pinned": pcore_rows,
        "C_omp_schedules": omp_rows,
        "D_ipc_chunksize": chk_rows,
        "E_weak_scaling": weak_rows,
        "F_storage_tiers": storage_rows,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 1] Wrote aggregated summary -> {summary_path} ({len(df)} CSV rows)")


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH)
    abs_paths = [WORKSPACE_ROOT / p for p in manifest["rel_path"].tolist()]
    abs_paths_str = [str(p) for p in abs_paths]

    print(f"[Stage 1] Building in-RAM JPEG SharedMemory arena ({len(abs_paths)} unique scans)...")
    arena = JpegSharedArena(abs_paths)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_p = Path(tmp_dir)
        list_path = tmp_p / "manifest_paths.txt"
        list_path.write_text("\n".join(abs_paths_str) + "\n", encoding="utf-8")

        raw_bin_path = tmp_p / "decoded_rgb_10471.bin"
        print(f"[Stage 1] Writing temporary pre-decoded RGB buffer for C++ pure_compute -> {raw_bin_path}...")
        with raw_bin_path.open("wb") as bf:
            for idx in range(len(abs_paths)):
                rgb = decode_jpeg_bytes_to_rgb(arena.get_view(idx))
                bf.write(rgb.tobytes())

        try:
            specs = build_all_specs(arena, abs_paths_str, list_path, raw_bin_path)
            print(f"[Stage 1] Prepared {len(specs)} unique configurations x 3 randomized repeats = {len(specs)*3} runs")
            ckpt = ResumableCsvCheckpoint(CSV_OUT_PATH, CSV_FIELDS)
            stats = execute_randomized_sweep(specs, ckpt, n_repeats=3, seed=44914, progress_every=15)
            print("[Stage 1] Sweep stats:", stats)
        finally:
            apply_process_affinity(ALL_LOGICAL_CPUS)
            arena.close_and_unlink()

    summarize_stage1_csv(CSV_OUT_PATH, SUMMARY_OUT_PATH)


if __name__ == "__main__":
    main()

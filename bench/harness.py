"""Reusable HPC Benchmark Harness for CSE 449 Group 14.

Implements `hpc-benchmark-standards`:
- Resumable append-only `(config_key, repeat_id)` CSV checkpointing (never overwrites completed rows)
- Randomized `(config_key, repeat_id)` execution shuffling across repeats to eliminate thermal drift
- Background CPU (`psutil`) + GPU (`pynvml` / `torch.cuda`) telemetry sampler
- Mandatory GPU thermal cooldown gate: pauses before runs if GPU temp > 80.0°C until < 70.0°C
- Explicit separation of `startup_s`, `steady_state_s`, `teardown_s`, and `steady_state_ips`
- Structured error/OOM row logging (never silently drops failures)
"""

from __future__ import annotations

import csv
import gc
import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import psutil

try:
    import pynvml  # provided by nvidia-ml-py
    _HAS_NVML = True
except Exception:
    pynvml = None  # type: ignore[assignment]
    _HAS_NVML = False


class GpuMonitor:
    """Thread-safe NVML wrapper for RTX 4060 Laptop GPU telemetry and >80C thermal guard."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self.enabled = False
        self._handle = None
        if _HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
                self.enabled = True
            except Exception:
                self.enabled = False

    def query_snapshot(self) -> dict[str, float]:
        if not self.enabled or self._handle is None:
            return {"temp_c": float("nan"), "clock_mhz": float("nan"), "util_pct": float("nan"), "driver_vram_mb": float("nan")}
        try:
            temp = float(pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU))
            clk = float(pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_GRAPHICS))
            util = float(pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
            mem = float(pynvml.nvmlDeviceGetMemoryInfo(self._handle).used) / (1024.0 * 1024.0)
            return {"temp_c": temp, "clock_mhz": clk, "util_pct": util, "driver_vram_mb": mem}
        except Exception:
            return {"temp_c": float("nan"), "clock_mhz": float("nan"), "util_pct": float("nan"), "driver_vram_mb": float("nan")}

    def enforce_thermal_gate(
        self,
        *,
        trigger_temp_c: float = 80.0,
        cool_target_c: float = 70.0,
        max_wait_s: float = 120.0,
    ) -> tuple[float, bool, float]:
        """If GPU temp > `trigger_temp_c`, pause until `< cool_target_c` (up to `max_wait_s`).

        Returns `(start_temp_c, thermal_throttled_flag, cooldown_waited_s)`.
        """
        snap = self.query_snapshot()
        temp_c = snap["temp_c"]
        if not self.enabled or temp_c != temp_c or temp_c <= trigger_temp_c:
            return temp_c, False, 0.0

        print(f"  [ThermalGate] GPU temp {temp_c:.1f}C > {trigger_temp_c:.1f}C; cooling down to < {cool_target_c:.1f}C...")
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < max_wait_s:
            time.sleep(2.0)
            temp_c = self.query_snapshot()["temp_c"]
            if temp_c < cool_target_c:
                waited = time.perf_counter() - t0
                print(f"  [ThermalGate] Cooled to {temp_c:.1f}C after {waited:.1f}s.")
                return temp_c, False, waited

        waited = time.perf_counter() - t0
        print(f"  [ThermalGate] WARN: GPU temp still {temp_c:.1f}C after {waited:.1f}s; marking thermal_throttled=True")
        return temp_c, True, waited

    def shutdown(self) -> None:
        if self.enabled and _HAS_NVML:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self.enabled = False


class CpuTelemetrySampler:
    """Lightweight background sampler polling CPU (`psutil`) and optional GPU (`GpuMonitor`) telemetry."""

    def __init__(self, interval_s: float = 0.15, gpu_monitor: GpuMonitor | None = None) -> None:
        self.interval_s = interval_s
        self.gpu_monitor = gpu_monitor
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.cpu_samples: list[float] = []
        self.freq_samples: list[float] = []
        self.rss_peak_mb: float = 0.0
        self.gpu_temps: list[float] = []
        self.gpu_clocks: list[float] = []
        self.gpu_utils: list[float] = []
        self.steady_gpu_temps: list[float] = []
        self.steady_gpu_clocks: list[float] = []
        self._in_steady_window: bool = False
        self.gpu_driver_vram_peak_mb: float = 0.0
        self.gpu_temp_start_c: float = float("nan")
        self._proc = psutil.Process()

    def mark_steady_start(self) -> None:
        """Reset steady-window GPU clock/temp accumulators so startup P8 idle clocks are excluded."""
        self.steady_gpu_temps.clear()
        self.steady_gpu_clocks.clear()
        self._in_steady_window = True
        self._poll_gpu_once()

    def _poll_gpu_once(self) -> None:
        if self.gpu_monitor is not None and self.gpu_monitor.enabled:
            snap = self.gpu_monitor.query_snapshot()
            if snap["temp_c"] == snap["temp_c"]:
                self.gpu_temps.append(snap["temp_c"])
                if self._in_steady_window:
                    self.steady_gpu_temps.append(snap["temp_c"])
            if snap["clock_mhz"] == snap["clock_mhz"]:
                self.gpu_clocks.append(snap["clock_mhz"])
                if self._in_steady_window:
                    self.steady_gpu_clocks.append(snap["clock_mhz"])
            if snap["util_pct"] == snap["util_pct"]:
                self.gpu_utils.append(snap["util_pct"])
            if snap["driver_vram_mb"] == snap["driver_vram_mb"] and snap["driver_vram_mb"] > self.gpu_driver_vram_peak_mb:
                self.gpu_driver_vram_peak_mb = snap["driver_vram_mb"]

    def _loop(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop_evt.wait(self.interval_s):
            try:
                self.cpu_samples.append(float(psutil.cpu_percent(interval=None)))
                freq = psutil.cpu_freq()
                if freq is not None and freq.current > 0:
                    self.freq_samples.append(float(freq.current))
                rss_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
                for child in self._proc.children(recursive=True):
                    try:
                        rss_mb += float(child.memory_info().rss) / (1024.0 * 1024.0)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                if rss_mb > self.rss_peak_mb:
                    self.rss_peak_mb = rss_mb
                self._poll_gpu_once()
            except Exception:
                pass

    def start(self) -> None:
        self.cpu_samples.clear()
        self.freq_samples.clear()
        self.gpu_temps.clear()
        self.gpu_clocks.clear()
        self.gpu_utils.clear()
        self.steady_gpu_temps.clear()
        self.steady_gpu_clocks.clear()
        self._in_steady_window = False
        self.gpu_driver_vram_peak_mb = 0.0
        self.rss_peak_mb = float(self._proc.memory_info().rss) / (1024.0 * 1024.0)
        if self.gpu_monitor is not None and self.gpu_monitor.enabled:
            snap = self.gpu_monitor.query_snapshot()
            self.gpu_temp_start_c = snap["temp_c"]
            self._poll_gpu_once()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.reset_peak_memory_stats()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._poll_gpu_once()
        if not self.cpu_samples:
            self.cpu_samples.append(float(psutil.cpu_percent(interval=None)))
        if not self.freq_samples:
            freq = psutil.cpu_freq()
            if freq is not None and freq.current > 0:
                self.freq_samples.append(float(freq.current))
        cpu_mean = sum(self.cpu_samples) / len(self.cpu_samples) if self.cpu_samples else 0.0
        cpu_peak = max(self.cpu_samples) if self.cpu_samples else 0.0
        freq_mean = sum(self.freq_samples) / len(self.freq_samples) if self.freq_samples else 0.0

        out: dict[str, Any] = {
            "cpu_util_mean_pct": round(cpu_mean, 2),
            "cpu_util_peak_pct": round(cpu_peak, 2),
            "cpu_freq_mean_mhz": round(freq_mean, 1),
            "rss_peak_mb": round(self.rss_peak_mb, 2),
        }
        if self.gpu_monitor is not None and self.gpu_monitor.enabled:
            t_peak = max(self.gpu_temps) if self.gpu_temps else self.gpu_temp_start_c
            clk_mean = sum(self.gpu_clocks) / len(self.gpu_clocks) if self.gpu_clocks else 0.0
            clk_peak = max(self.gpu_clocks) if self.gpu_clocks else 0.0
            g_util = sum(self.gpu_utils) / len(self.gpu_utils) if self.gpu_utils else 0.0
            st_clks = self.steady_gpu_clocks if self.steady_gpu_clocks else self.gpu_clocks
            st_tmps = self.steady_gpu_temps if self.steady_gpu_temps else self.gpu_temps
            steady_clk_mean = sum(st_clks) / len(st_clks) if st_clks else clk_mean
            steady_t_peak = max(st_tmps) if st_tmps else t_peak

            vram_alloc_mb = 0.0
            vram_reserved_mb = 0.0
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                vram_alloc_mb = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                vram_reserved_mb = float(torch_mod.cuda.max_memory_reserved()) / (1024.0 * 1024.0)

            out.update(
                {
                    "gpu_temp_start_c": round(self.gpu_temp_start_c, 1),
                    "gpu_temp_peak_c": round(t_peak, 1),
                    "steady_gpu_temp_peak_c": round(steady_t_peak, 1),
                    "gpu_clock_mean_mhz": round(clk_mean, 1),
                    "steady_gpu_clock_mhz": round(steady_clk_mean, 1),
                    "gpu_clock_peak_mhz": round(clk_peak, 1),
                    "gpu_util_nvml_pct": round(g_util, 1),
                    "vram_alloc_mb": round(vram_alloc_mb, 2),
                    "vram_reserved_mb": round(vram_reserved_mb, 2),
                    "vram_driver_mb": round(self.gpu_driver_vram_peak_mb, 2),
                }
            )
        return out


class ResumableCsvCheckpoint:
    """Append-only CSV writer indexed by `(config_key, repeat_id)`."""

    def __init__(self, csv_path: Path | str, fieldnames: Sequence[str]) -> None:
        self.csv_path = Path(csv_path)
        self.fieldnames = list(fieldnames)
        if "config_key" not in self.fieldnames or "repeat_id" not in self.fieldnames:
            raise ValueError("fieldnames must include 'config_key' and 'repeat_id'")
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.completed: set[tuple[str, int]] = self._load_completed()

    def _load_completed(self) -> set[tuple[str, int]]:
        done: set[tuple[str, int]] = set()
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return done
        with self.csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ck = row.get("config_key")
                rid = row.get("repeat_id")
                status = row.get("status", "OK")
                if ck is not None and rid is not None and status in {"OK", "OOM", "ERROR"}:
                    done.add((ck, int(rid)))
        return done

    def is_done(self, config_key: str, repeat_id: int) -> bool:
        return (config_key, int(repeat_id)) in self.completed

    def append_row(self, row: dict[str, Any]) -> None:
        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        clean_row = {k: row.get(k, "") for k in self.fieldnames}
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, lineterminator="\n")
            if write_header:
                writer.writeheader()
            writer.writerow(clean_row)
            f.flush()
            os.fsync(f.fileno())
        status = str(clean_row.get("status", "OK"))
        if status in {"OK", "OOM", "ERROR"}:
            self.completed.add((str(clean_row["config_key"]), int(clean_row["repeat_id"])))


@dataclass(frozen=True)
class BenchmarkSpec:
    """Single configuration specification to be repeated `n_repeats` times in shuffled order."""

    config_key: str
    metadata: dict[str, Any]
    n_items: int
    runner: Callable[[], dict[str, Any]]


def execute_randomized_sweep(
    specs: Sequence[BenchmarkSpec],
    checkpoint: ResumableCsvCheckpoint,
    *,
    n_repeats: int = 3,
    seed: int = 44914,
    progress_every: int = 10,
    enable_gpu_telemetry: bool = False,
    thermal_limit_c: float = 80.0,
    thermal_cool_target_c: float = 70.0,
) -> dict[str, int]:
    """Run all pending `(spec, repeat_id)` tasks in deterministic pseudo-random order."""
    tasks: list[tuple[BenchmarkSpec, int]] = []
    skipped = 0
    for spec in specs:
        for rep in range(1, n_repeats + 1):
            if checkpoint.is_done(spec.config_key, rep):
                skipped += 1
            else:
                tasks.append((spec, rep))

    rng = random.Random(seed)
    rng.shuffle(tasks)

    total_pending = len(tasks)
    print(
        f"[Harness] Total tasks={total_pending + skipped} | Skipped (already checkpointed)={skipped} | Pending={total_pending}"
    )

    gpu_mon = GpuMonitor(0) if enable_gpu_telemetry else None
    executed_ok = 0
    executed_err = 0
    t_sweep0 = time.perf_counter()

    try:
        for idx, (spec, rep) in enumerate(tasks, start=1):
            throttled = False
            cooldown_s = 0.0
            if gpu_mon is not None and gpu_mon.enabled:
                _, throttled, cooldown_s = gpu_mon.enforce_thermal_gate(
                    trigger_temp_c=thermal_limit_c,
                    cool_target_c=thermal_cool_target_c,
                )

            sampler = CpuTelemetrySampler(interval_s=0.10, gpu_monitor=gpu_mon)
            ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            sampler.start()
            try:
                try:
                    res = spec.runner(sampler)  # type: ignore[call-arg]
                except TypeError:
                    res = spec.runner()
                telem = sampler.stop()
                if gpu_mon is not None and gpu_mon.enabled and telem.get("gpu_temp_peak_c", 0.0) > thermal_limit_c:
                    throttled = True

                startup_s = float(res.get("startup_s", 0.0))
                steady_s = float(res["steady_state_s"])
                teardown_s = float(res.get("teardown_s", 0.0))
                total_s = startup_s + steady_s + teardown_s
                actual_items = int(res.get("n_items", spec.n_items))
                steady_ips = float(actual_items) / steady_s if steady_s > 0 else 0.0
                e2e_ips = float(actual_items) / total_s if total_s > 0 else 0.0

                extra_fields = {
                    k: v
                    for k, v in res.items()
                    if k not in {"startup_s", "steady_state_s", "teardown_s", "checksum", "n_items"}
                }

                row = {
                    **spec.metadata,
                    **extra_fields,
                    "config_key": spec.config_key,
                    "repeat_id": rep,
                    "status": "OK",
                    "error_msg": "",
                    "n_items": actual_items,
                    "startup_s": round(startup_s, 6),
                    "steady_state_s": round(steady_s, 6),
                    "teardown_s": round(teardown_s, 6),
                    "total_wall_s": round(total_s, 6),
                    "steady_state_ips": round(steady_ips, 3),
                    "e2e_ips": round(e2e_ips, 3),
                    "checksum": round(float(res.get("checksum", 0.0)), 4),
                    "thermal_throttled": throttled,
                    "cooldown_waited_s": round(cooldown_s, 2),
                    **telem,
                    "timestamp_utc": ts_utc,
                }
                checkpoint.append_row(row)
                executed_ok += 1
            except Exception as exc:
                telem = sampler.stop()
                torch_mod = sys.modules.get("torch")
                is_oom = "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()
                gc.collect()
                if torch_mod is not None and torch_mod.cuda.is_available():
                    try:
                        torch_mod.cuda.synchronize()
                    except Exception:
                        pass
                    torch_mod.cuda.empty_cache()
                status = "OOM" if is_oom else "ERROR"
                row = {
                    **spec.metadata,
                    "config_key": spec.config_key,
                    "repeat_id": rep,
                    "status": status,
                    "error_msg": f"{type(exc).__name__}: {exc}",
                    "n_items": spec.n_items,
                    "startup_s": "",
                    "steady_state_s": "",
                    "teardown_s": "",
                    "total_wall_s": "",
                    "steady_state_ips": "",
                    "e2e_ips": "",
                    "checksum": "",
                    "thermal_throttled": throttled,
                    "cooldown_waited_s": round(cooldown_s, 2),
                    **telem,
                    "timestamp_utc": ts_utc,
                }
                checkpoint.append_row(row)
                executed_err += 1
                print(f"  [WARN] {spec.config_key} rep={rep} -> {status}: {exc}")

            if idx % progress_every == 0 or idx == total_pending:
                elapsed = time.perf_counter() - t_sweep0
                g_str = ""
                if gpu_mon is not None and gpu_mon.enabled:
                    snap = gpu_mon.query_snapshot()
                    g_str = f" | GPU={snap['temp_c']:.0f}C@{snap['clock_mhz']:.0f}MHz"
                print(f"  [Harness] {idx}/{total_pending} done ({elapsed:.1f}s){g_str} | last={spec.config_key} rep={rep}")
    finally:
        if gpu_mon is not None:
            gpu_mon.shutdown()

    return {"skipped": skipped, "ok": executed_ok, "failed": executed_err}

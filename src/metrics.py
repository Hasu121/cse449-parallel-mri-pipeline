"""Parallel systems & statistical metrics for CSE 449 benchmarks.

Implements:
- Strong-scaling Speedup S(N) = T(1)/T(N) = IPS(N)/IPS(1)
- Parallel Efficiency E(N) = S(N)/N
- Karp-Flatt experimentally determined serial fraction:
      e(N) = (1/S(N) - 1/N) / (1 - 1/N)   for N > 1
- Gustafson / Weak-scaling Efficiency & Scaled Speedup:
      E_weak(N) = IPS(N) / (N * IPS_weak(1)),  S_weak(N) = IPS(N) / IPS_weak(1)
- Robust repeat aggregation: median, IQR (Q75 - Q25), min, max, mean, std.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def compute_speedup(baseline_rate_or_time: float, current_rate_or_time: float, *, higher_is_better: bool = True) -> float:
    """Compute speedup S(N).

    If `higher_is_better=True` (throughput img/s), S(N) = current / baseline.
    If `higher_is_better=False` (elapsed seconds for fixed workload), S(N) = baseline / current.
    """
    if baseline_rate_or_time <= 0.0 or current_rate_or_time <= 0.0:
        return float("nan")
    if higher_is_better:
        return float(current_rate_or_time / baseline_rate_or_time)
    return float(baseline_rate_or_time / current_rate_or_time)


def compute_efficiency(speedup: float, n_workers: int) -> float:
    """Compute parallel efficiency E(N) = S(N) / N."""
    if n_workers <= 0 or math.isnan(speedup):
        return float("nan")
    return float(speedup / float(n_workers))


def compute_karp_flatt(speedup: float, n_workers: int) -> float:
    """Compute Karp-Flatt experimentally determined serial fraction e(N) for N > 1.

    Formula: e(N) = (1 / S(N) - 1 / N) / (1 - 1 / N).
    Rising e(N) with N diagnoses parallel overhead, contention, or heterogeneous core stragglers;
    constant e(N) indicates pure Amdahl serial limitation.
    """
    if n_workers <= 1 or speedup <= 0.0 or math.isnan(speedup):
        return float("nan")
    inv_n = 1.0 / float(n_workers)
    return float(((1.0 / speedup) - inv_n) / (1.0 - inv_n))


def compute_weak_scaling_metrics(rate_1: float, rate_n: float, n_workers: int) -> dict[str, float]:
    """Compute Gustafson / weak-scaling scaled speedup and weak efficiency when work W(N) = N * W(1)."""
    if n_workers <= 0 or rate_1 <= 0.0 or rate_n <= 0.0:
        return {"scaled_speedup": float("nan"), "weak_efficiency": float("nan")}
    scaled_speedup = float(rate_n / rate_1)
    weak_eff = float(scaled_speedup / float(n_workers))
    return {"scaled_speedup": scaled_speedup, "weak_efficiency": weak_eff}


def summarize_repeats(values: Sequence[float]) -> dict[str, float]:
    """Return robust summary statistics (median, IQR, quartiles, min/max spread, mean, std)."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "median": float("nan"),
            "iqr": float("nan"),
            "q25": float("nan"),
            "q75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
        }
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "n": int(arr.size),
        "median": float(median),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def compute_bahbouh_rue(
    images_per_s: float, flops_per_image: float, peak_flops: float, peak_memory_mb: float, total_memory_mb: float
) -> dict[str, float]:
    """Resource Utilization Efficiency, Bahbouh & Ahmad (2025), eq. 8 and 9, as fractions.

    RUE_compute = achieved FLOP/s / theoretical peak FLOP/s; RUE_memory = peak memory used / total memory.
    The paper normalises to the smallest partition that fits the task (such as a MIG slice). A laptop GPU
    cannot be partitioned, so here the partition is the whole GPU.
    """
    if min(images_per_s, flops_per_image, peak_flops, peak_memory_mb, total_memory_mb) <= 0:
        raise ValueError("all inputs must be positive")
    return {"compute": images_per_s * flops_per_image / peak_flops, "memory": peak_memory_mb / total_memory_mb}


def compute_bahbouh_et_slope(workers: Sequence[int], rates: Sequence[float]) -> float:
    """Efficiency-trend slope, Bahbouh & Ahmad (2025), section 4.4: percentage points per doubling.

    Linear regression of strong-scaling efficiency (%) on scale level, where levels are 1, 2, 4, 8, ...
    The paper's Figure 3b (slope -11.94) is reproduced only when levels are equally spaced, that is,
    log2(workers). The first entry must be the 1-worker rate. Closer to zero is better.
    """
    w, r = np.asarray(workers, dtype=float), np.asarray(rates, dtype=float)
    if len(w) < 2 or len(w) != len(r) or w[0] != 1 or (r <= 0).any():
        raise ValueError("need matching workers and positive rates, starting at 1 worker")
    return float(np.polyfit(np.log2(w), 100 * r / (r[0] * w), 1)[0])

"""Stage 9: RUE and ET_slope (Bahbouh & Ahmad, 2025) from measured CSVs. No timing is done here.

Peak FLOP/s: 24 SMs x 128 FP32 lanes x 2 (multiply-add) x clock. NVIDIA's Ada whitepaper (Table 2, RTX 4090)
gives dense FP16 Tensor peak = 330.3 TFLOPS against 82.6 for FP32, that is 4x, and both scale with SM count.
Clock = highest one logged in Stage 3 (2,580 MHz).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from src.metrics import compute_bahbouh_et_slope, compute_bahbouh_rue
from src.models import build_inference_model

RES = ROOT / "results"
SMS, LANES, TOTAL_MB = 24, 128, 8188


def flops_per_image(name: str) -> float:
    """Multiply and add count as two. Plain-math attention is forced because the fused CPU kernel is not counted."""
    model = build_inference_model(name, device="cpu")
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, 3, 224, 224, requires_grad=True))
    return float(fc.get_total_flops())


def rue() -> None:
    g = pd.read_csv(RES / "stage3_gpu.csv")
    c = pd.read_csv(RES / "stage3_concurrency.csv")
    fp32 = SMS * LANES * 2 * g.gpu_clock_peak_mhz.max() * 1e6
    peak = {"fp32": fp32, "fp16": 4 * fp32}
    flops = {m: flops_per_image(m) for m in ("resnet50", "vit_b_16", "unet2d")}
    rows = []

    def add(kind, m, b, k, prec, ips, mem, mem_kind):
        r = compute_bahbouh_rue(ips, flops[m], peak[prec], mem, TOTAL_MB)
        rows.append({"setting": kind, "model": m, "batch_size": b, "k_workers": k, "precision": prec, "gflops_per_image": round(flops[m] / 1e9, 2),
                     "median_ips": round(ips, 2), "achieved_tflops": round(ips * flops[m] / 1e12, 2), "peak_tflops": round(peak[prec] / 1e12, 2),
                     "rue_compute_pct": round(100 * r["compute"], 2), "peak_mem_mb": round(mem, 1), "mem_source": mem_kind,
                     "rue_memory_pct": round(100 * r["memory"], 2)})

    ok = g[(g.status == "OK") & (g.sub_sweep == "L3a_batch_precision")]
    for (m, p, b), d in ok.groupby(["model", "precision", "batch_size"]):
        add("single_stream", m, b, 1, p, d.steady_state_ips.median(), d.vram_alloc_mb.max(), "pytorch_peak_allocated")
    ok = c[(c.status == "OK") & (c.batch_size == 32)]
    for (mode, m, k), d in ok.groupby(["concurrency_mode", "model", "k_workers"]):
        add(mode, m, 32, k, "fp16", d.steady_state_ips.median(), d.vram_driver_mb.max(), "whole_gpu_driver")
    pd.DataFrame(rows).to_csv(RES / "stage9_rue.csv", index=False, lineterminator="\n")


def et_slope() -> None:
    a = pd.read_csv(RES / "stage9_scaling.csv").query("status == 'OK'").groupby(["backend", "n_workers"]).steady_state_ips.median()
    s1 = pd.read_csv(RES / "stage1_cpu.csv")
    s1 = s1[s1.sub_sweep.str.startswith("A") & (s1.status == "OK")].groupby(["backend", "n_workers"]).steady_state_ips.median()
    t = pd.read_csv(RES / "stage8_tuner_sweep.csv").query("status == 'OK' and model == 'resnet50'").groupby(["level", "n_workers"]).steady_state_ips.median()
    curves = {("threads (light)", "stage9_scaling"): a["threads"], ("processes (light)", "stage9_scaling"): a["processes"],
              ("C++/OpenMP (light)", "stage1_cpu"): s1["cpp_openmp_e2e"]}
    curves |= {(f"ResNet-50 DataLoader, {lv}", "stage8_tuner_sweep"): t[lv] for lv in ("denoise_light", "denoise_heavy")}
    rows = []
    for (name, src), s in curves.items():
        s = s[[n for n in (1, 2, 4, 8, 16) if n in s.index]]
        eff = 100 * s / (s.iloc[0] * s.index)
        rows.append({"curve": name, "levels": " ".join(map(str, s.index)), "efficiency_pct": " ".join(f"{e:.1f}" for e in eff),
                     "et_slope_upto8": round(compute_bahbouh_et_slope(list(s.index[s.index <= 8]), s[s.index <= 8]), 2),
                     "et_slope_all_levels": round(compute_bahbouh_et_slope(list(s.index), s), 2),
                     "scale_coverage_of_6_levels": round(len(s) / 6, 2), "source": src})
    pd.DataFrame(rows).to_csv(RES / "stage9_et_slope.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    rue()
    et_slope()
    print(pd.read_csv(RES / "stage9_rue.csv").to_string())
    print(pd.read_csv(RES / "stage9_et_slope.csv").to_string())

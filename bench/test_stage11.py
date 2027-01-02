"""Stage 11 tests: integrated-GPU guard, mixed-worker ring, and the slowest-step rule check."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

import src.denoise as dn
from bench.stage11_rule_check import RES, steps

ROOT = Path(__file__).resolve().parents[1]


def test_rule_check_matches_saved_file() -> None:
    df = steps()
    ran = df.dropna(subset="rule_correct")
    assert (len(df), len(ran), int(ran.rule_correct.sum())) == (99, 86, 79)
    assert ran[ran.set != "light"].rule_correct.all()
    saved = pd.read_csv(RES / "stage11_rule_check.csv")
    assert saved.outcome.tolist() == df.outcome.tolist()


def test_wrong_opencl_device_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(dn.OCL_VENDOR_ENV, "NoSuchVendor")
    monkeypatch.setattr(dn, "_ocl_checked", False)
    with pytest.raises(RuntimeError, match="expected NoSuchVendor"):
        dn._denoise(np.zeros((224, 224), np.uint8), 5, 11, igpu=True)


@pytest.mark.skipif(not cv2.ocl.haveOpenCL(), reason="no OpenCL")
def test_opencl_denoise_matches_cpu(monkeypatch) -> None:
    monkeypatch.setenv(dn.OCL_VENDOR_ENV, cv2.ocl.Device.getDefault().name().split()[0].split("(")[0])
    g = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (224, 224), np.uint8), (5, 5), 0)
    a, b = (dn._denoise(g, 5, 11, igpu=x).astype(int) for x in (False, True))
    assert np.abs(a - b).max() <= 2


def test_mixed_ring_processes_every_image_once() -> None:
    from src.models import build_inference_model
    from src.pipeline import run_custom_shm_ring_l2
    m = pd.read_csv(ROOT / "data" / "manifest.csv")
    items = list(enumerate(str(ROOT / p) for p in m.loc[m.split == "train", "rel_path"][:70]))
    res = run_custom_shm_ring_l2(build_inference_model("resnet50"), items, warmup_items=items[:64], n_workers=2, ring_slots=4,
                                 queue_timeout_s=60.0, worker_modes=["denoise_heavy", "denoise_light"], collect_outputs=True)
    assert sorted(res["logits_by_id"]) == list(range(70))
    with pytest.raises(ValueError, match="one entry per worker"):
        run_custom_shm_ring_l2(None, items, n_workers=2, worker_modes=["denoise_heavy"])


@pytest.mark.skipif(not (RES / "stage11_pipeline.csv").exists(), reason="integrated GPU not measured yet")
def test_igpu_predictions_saved_first_on_intel() -> None:
    p, s = pd.read_csv(RES / "stage11_predictions.csv"), pd.read_csv(RES / "stage11_pipeline.csv")
    assert p.timestamp_utc.max() <= s.timestamp_utc.min()
    assert s.ocl_device.str.contains("Intel").all() and not s.duplicated(["config_key", "repeat_id"]).any()

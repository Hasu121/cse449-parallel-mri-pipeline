"""Stage 5 Pytest Verification Suite (`bench/test_stage5.py`):
1. Verifies zero pHash (`d <= 6`) cluster leakage across any pair of folds in `data/cv_folds.csv`.
2. Verifies zero `test` image IDs appear in `data/cv_folds.csv` and exact `N=368` strict `d > 6` disjoint count.
3. Verifies complete `results/stage5_cv.csv` (`10` rows = `5` folds x `2` models),
   `results/stage5_test_eval.csv` (`8` rows = `2` models x `2` subsets x `2` precisions),
   and `results/stage5_robustness.csv` (`6` rows = `2` models x `3` corruptions).
4. Verifies all 3 Stage 5 vector `.svg` figures exist and are non-empty.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.splits import hex_phashes_to_uint64, popcount_u64

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_CSV = WORKSPACE_ROOT / "data" / "manifest.csv"
CV_FOLDS_CSV = WORKSPACE_ROOT / "data" / "cv_folds.csv"
TEST_STRAT_CSV = WORKSPACE_ROOT / "data" / "test_stratification.csv"
STAGE5_CV_CSV = WORKSPACE_ROOT / "results" / "stage5_cv.csv"
STAGE5_TEST_CSV = WORKSPACE_ROOT / "results" / "stage5_test_eval.csv"
STAGE5_ROBUST_CSV = WORKSPACE_ROOT / "results" / "stage5_robustness.csv"


def test_zero_phash_d6_leakage_across_cv_folds() -> None:
    assert CV_FOLDS_CSV.is_file(), f"Missing {CV_FOLDS_CSV}"
    cv = pd.read_csv(CV_FOLDS_CSV)
    assert len(cv) == 5505
    assert set(cv["fold"].unique()) == {0, 1, 2, 3, 4}

    hashes = hex_phashes_to_uint64(cv["phash"])
    folds = cv["fold"].to_numpy(dtype=np.int64)
    leaks = 0
    chunk = 256
    for start in range(0, len(hashes), chunk):
        end = min(start + chunk, len(hashes))
        dist = popcount_u64(hashes[start:end, None] ^ hashes[None, :])
        diff_fold = folds[start:end, None] != folds[None, :]
        leaks += int(((dist <= 6) & diff_fold).sum())
    assert leaks == 0, f"Detected {leaks} cross-fold pHash d<=6 leaks!"


def test_zero_test_leakage_and_exact_disjoint_d6_count() -> None:
    manifest = pd.read_csv(MANIFEST_CSV)
    cv = pd.read_csv(CV_FOLDS_CSV)
    ts = pd.read_csv(TEST_STRAT_CSV)

    test_ids = set(manifest.loc[manifest["split"] == "test", "image_id"])
    cv_ids = set(cv["image_id"])
    assert len(test_ids & cv_ids) == 0, "Test image IDs leaked into cv_folds.csv!"
    assert len(ts) == 1092
    assert int(ts["is_phash_disjoint_d6"].astype(bool).sum()) == 368


def test_stage5_csvs_and_svg_outputs_complete() -> None:
    cv_res = pd.read_csv(STAGE5_CV_CSV)
    assert len(cv_res) == 10, f"Expected 10 CV rows (5 folds x 2 models), got {len(cv_res)}"
    assert set(cv_res["model"].unique()) == {"resnet50", "vit_b_16"}
    assert cv_res.duplicated(subset=["model", "fold"]).sum() == 0

    t_res = pd.read_csv(STAGE5_TEST_CSV)
    assert len(t_res) == 8, f"Expected 8 test rows (2 models x 2 subsets x 2 precisions), got {len(t_res)}"
    assert set(t_res["subset"].unique()) == {"test_full", "test_disjoint_d6"}
    assert set(t_res["precision"].unique()) == {"fp32", "fp16"}

    r_res = pd.read_csv(STAGE5_ROBUST_CSV)
    assert len(r_res) == 6, f"Expected 6 robustness rows (2 models x 3 corruptions), got {len(r_res)}"
    assert set(r_res["degradation"].unique()) == {"blurred", "noisy", "motion"}

    for name in [
        "stage5_cv_and_test_metrics.svg",
        "stage5_confusion_and_robustness.svg",
        "stage5_explainability.svg",
    ]:
        p = WORKSPACE_ROOT / "figures" / name
        assert p.is_file() and p.stat().st_size > 1000, f"Missing or empty SVG: {p}"

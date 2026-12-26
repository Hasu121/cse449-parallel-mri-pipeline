"""Pytest verification suite for Stage 0 (`data/manifest.csv` and `results/stage0_summary.json`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
SUMMARY_PATH = WORKSPACE_ROOT / "results" / "stage0_summary.json"


@pytest.fixture(scope="module")
def manifest_df() -> pd.DataFrame:
    assert MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}"
    df = pd.read_csv(MANIFEST_PATH)
    assert len(df) > 0, "manifest.csv is empty"
    return df


@pytest.fixture(scope="module")
def summary_data() -> dict:
    assert SUMMARY_PATH.exists(), f"Missing summary JSON: {SUMMARY_PATH}"
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def test_schema_and_no_nulls(manifest_df: pd.DataFrame) -> None:
    expected_cols = {
        "image_id",
        "rel_path",
        "raw_group",
        "raw_folder",
        "split",
        "degradation",
        "class_label",
        "file_bytes",
        "width",
        "height",
        "channels",
        "pil_mode",
        "md5",
        "phash",
        "black_pct_raw_le10",
        "black_pct_crop_le10",
    }
    assert expected_cols.issubset(set(manifest_df.columns))
    assert int(manifest_df.isna().sum().sum()) == 0, "Null values present in manifest.csv"


def test_all_paths_workspace_relative_and_resolve_on_disk(manifest_df: pd.DataFrame) -> None:
    paths = manifest_df["rel_path"].tolist()
    sizes = manifest_df["file_bytes"].tolist()

    for rel_p, expected_bytes in zip(paths, sizes):
        assert isinstance(rel_p, str) and rel_p.startswith("data/raw/"), f"Non-workspace path: {rel_p}"
        assert "\\" not in rel_p, f"Backslash in POSIX path: {rel_p}"
        assert ".cache" not in rel_p.lower() and ":" not in rel_p, f"External/cache path leak: {rel_p}"
        full_p = WORKSPACE_ROOT / rel_p
        assert full_p.is_file(), f"Missing file on disk: {full_p}"
        assert full_p.stat().st_size == expected_bytes, f"File size mismatch for {rel_p}"


def test_zero_md5_duplicates_and_zero_split_overlap(manifest_df: pd.DataFrame) -> None:
    assert manifest_df["md5"].is_unique, "Duplicate MD5 hashes exist in manifest.csv"
    assert manifest_df["image_id"].is_unique, "Duplicate image_id values exist in manifest.csv"

    train_md5 = set(manifest_df.loc[manifest_df["split"] == "train", "md5"])
    test_md5 = set(manifest_df.loc[manifest_df["split"] == "test", "md5"])
    synth_md5 = set(manifest_df.loc[manifest_df["split"] == "synthetic_robustness", "md5"])

    assert len(train_md5) > 0 and len(test_md5) > 0 and len(synth_md5) > 0
    assert train_md5.isdisjoint(test_md5), "MD5 leak detected between train and test!"
    assert train_md5.isdisjoint(synth_md5), "MD5 overlap detected between train and synthetic_robustness!"
    assert test_md5.isdisjoint(synth_md5), "MD5 overlap detected between test and synthetic_robustness!"


def test_split_labels_and_count_reconciliation(manifest_df: pd.DataFrame, summary_data: dict) -> None:
    assert set(manifest_df["split"].unique()) == {"train", "test", "synthetic_robustness"}
    assert set(manifest_df["class_label"].unique()) == {"glioma", "meningioma", "no_tumor", "pituitary"}
    assert set(manifest_df["degradation"].unique()) == {"clean", "blurred", "noisy", "motion"}

    # Clean splits must carry 'clean' degradation; degraded must carry 'synthetic_robustness'
    clean_rows = manifest_df.loc[manifest_df["split"].isin(["train", "test"])]
    synth_rows = manifest_df.loc[manifest_df["split"] == "synthetic_robustness"]
    assert set(clean_rows["degradation"].unique()) == {"clean"}
    assert set(synth_rows["degradation"].unique()) == {"blurred", "noisy", "motion"}

    split_counts = manifest_df["split"].value_counts().to_dict()
    assert sum(split_counts.values()) == len(manifest_df)

    counts = summary_data["counts"]
    assert counts["corrupt_files"] == 0
    assert counts["cross_class_md5_conflicts"] == 0
    assert counts["unique_total"] == len(manifest_df)
    assert counts["raw_total"] == counts["unique_total"] + counts["exact_md5_duplicates_removed"]
    assert counts["unique_by_split"] == split_counts


def test_cryptographic_spot_check(manifest_df: pd.DataFrame) -> None:
    sample_df = manifest_df.iloc[::500]
    for row in sample_df.itertuples(index=False):
        digest = hashlib.md5((WORKSPACE_ROOT / row.rel_path).read_bytes()).hexdigest()
        assert digest == row.md5, f"MD5 mismatch on disk for {row.rel_path}"

"""Deterministic pHash-Cluster StratifiedGroupKFold (`d <= 6`) & Test Disjoint Tagging (`src/splits.py`).

Prevents adjacent patient MRI slices / near-duplicate re-encodes from crossing CV folds:
1. Clusters all `train` (`N=5,505`) images by connected components of 64-bit pHash Hamming
   distance `d <= 6` using exact vectorized `uint64` XOR + popcount + Union-Find.
2. Assigns 5 stratified group folds via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=44914)`
   and saves `data/cv_folds.csv` (strictly excluding all `test` rows).
3. Computes exact `min_d_to_train` for all `test` (`N=1,092`) rows and tags
   `is_phash_disjoint_d6 = (min_d_to_train > 6)` -> saves `data/test_stratification.csv`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
CV_FOLDS_PATH = WORKSPACE_ROOT / "data" / "cv_folds.csv"
TEST_STRAT_PATH = WORKSPACE_ROOT / "data" / "test_stratification.csv"
SPLIT_SUMMARY_PATH = WORKSPACE_ROOT / "results" / "stage5_split_summary.json"

PHASH_THRESHOLD: int = 6
N_FOLDS: int = 5
SEED: int = 44914

CLASS_NAMES: list[str] = ["glioma", "meningioma", "no_tumor", "pituitary"]
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}

# Precomputed 8-bit popcount lookup table for fast exact 64-bit Hamming distance
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hex_phashes_to_uint64(hex_series: pd.Series) -> np.ndarray:
    """Convert 16-char hex 64-bit pHash strings to a contiguous `uint64` array."""
    return np.array([int(str(h).strip(), 16) for h in hex_series], dtype=np.uint64)


def popcount_u64(arr: np.ndarray) -> np.ndarray:
    """Exact bit count for arbitrary-shape `uint64` NumPy array using byte LUT."""
    bytes_view = arr.view(np.uint8).reshape(arr.shape + (8,))
    return _POPCOUNT_LUT[bytes_view].sum(axis=-1, dtype=np.uint8)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def build_phash_clusters(hashes_u64: np.ndarray, threshold: int = PHASH_THRESHOLD) -> tuple[np.ndarray, int]:
    """Compute connected components of `d(h_i, h_j) <= threshold` via chunked XOR + Union-Find."""
    n = len(hashes_u64)
    uf = _UnionFind(n)
    edge_count = 0
    chunk = 256

    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        xor_mat = hashes_u64[start:end, None] ^ hashes_u64[None, :]
        dist_mat = popcount_u64(xor_mat)
        local_i, local_j = np.where(dist_mat <= threshold)
        for li, lj in zip(local_i.tolist(), local_j.tolist()):
            gi = start + li
            if lj > gi:
                uf.union(gi, lj)
                edge_count += 1

    roots = [uf.find(i) for i in range(n)]
    unique_roots: dict[int, int] = {}
    cluster_ids = np.empty(n, dtype=np.int64)
    for i, r in enumerate(roots):
        if r not in unique_roots:
            unique_roots[r] = len(unique_roots)
        cluster_ids[i] = unique_roots[r]
    return cluster_ids, edge_count


def compute_min_hamming_to_ref(query_u64: np.ndarray, ref_u64: np.ndarray) -> np.ndarray:
    """Compute exact minimum 64-bit Hamming distance from each query hash to `ref_u64`."""
    n = len(query_u64)
    min_d = np.full(n, 64, dtype=np.int32)
    chunk = 256
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        xor_mat = query_u64[start:end, None] ^ ref_u64[None, :]
        dist_mat = popcount_u64(xor_mat)
        min_d[start:end] = dist_mat.min(axis=1)
    return min_d


def generate_stage5_splits(
    manifest_path: Path = MANIFEST_PATH,
    cv_folds_path: Path = CV_FOLDS_PATH,
    test_strat_path: Path = TEST_STRAT_PATH,
    summary_path: Path = SPLIT_SUMMARY_PATH,
    threshold: int = PHASH_THRESHOLD,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Generate and persist `data/cv_folds.csv` and `data/test_stratification.csv`."""
    df = pd.read_csv(manifest_path)
    train_df = df.loc[df["split"] == "train"].reset_index(drop=True).copy()
    test_df = df.loc[df["split"] == "test"].reset_index(drop=True).copy()

    train_u64 = hex_phashes_to_uint64(train_df["phash"])
    test_u64 = hex_phashes_to_uint64(test_df["phash"])

    cluster_ids, edge_count = build_phash_clusters(train_u64, threshold=threshold)
    cluster_counts = pd.Series(cluster_ids).value_counts()

    train_df.loc[:, "phash_cluster_id"] = cluster_ids
    train_df.loc[:, "cluster_size"] = pd.Series(cluster_ids).map(cluster_counts).to_numpy(dtype=np.int64)
    train_df.loc[:, "class_idx"] = train_df["class_label"].map(CLASS_TO_IDX).astype(np.int64)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(train_df), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(train_df, train_df["class_idx"], groups=cluster_ids)):
        folds[val_idx] = fold_idx
    assert (folds >= 0).all(), "Unassigned fold rows detected!"
    train_df.loc[:, "fold"] = folds

    # Verify zero cross-fold d <= threshold leakage
    cross_fold_leaks = 0
    chunk = 256
    for start in range(0, len(train_u64), chunk):
        end = min(start + chunk, len(train_u64))
        dist_mat = popcount_u64(train_u64[start:end, None] ^ train_u64[None, :])
        diff_fold = folds[start:end, None] != folds[None, :]
        cross_fold_leaks += int(((dist_mat <= threshold) & diff_fold).sum())
    assert cross_fold_leaks == 0, f"Detected {cross_fold_leaks} cross-fold pHash leaks!"

    # Tag locked test split with exact min_d_to_train and strict d > 6 disjoint indicator
    min_d_test = compute_min_hamming_to_ref(test_u64, train_u64)
    test_df.loc[:, "class_idx"] = test_df["class_label"].map(CLASS_TO_IDX).astype(np.int64)
    test_df.loc[:, "min_d_to_train"] = min_d_test
    test_df.loc[:, "is_phash_disjoint_d6"] = min_d_test > threshold

    cv_cols = [
        "image_id",
        "rel_path",
        "class_label",
        "class_idx",
        "phash",
        "phash_cluster_id",
        "cluster_size",
        "fold",
    ]
    test_cols = [
        "image_id",
        "rel_path",
        "class_label",
        "class_idx",
        "phash",
        "min_d_to_train",
        "is_phash_disjoint_d6",
    ]

    cv_folds_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    train_df[cv_cols].to_csv(cv_folds_path, index=False, lineterminator="\n")
    test_df[test_cols].to_csv(test_strat_path, index=False, lineterminator="\n")

    fold_stats = {}
    for f in range(n_folds):
        sub = train_df.loc[train_df["fold"] == f]
        fold_stats[f"fold_{f}"] = {
            "n_images": int(len(sub)),
            "n_clusters": int(sub["phash_cluster_id"].nunique()),
            "class_counts": {k: int(v) for k, v in sub["class_label"].value_counts().sort_index().items()},
        }

    disjoint_df = test_df.loc[test_df["is_phash_disjoint_d6"]]
    summary = {
        "phash_threshold": threshold,
        "n_train": int(len(train_df)),
        "n_train_clusters": int(train_df["phash_cluster_id"].nunique()),
        "max_cluster_size": int(train_df["cluster_size"].max()),
        "singleton_clusters": int((cluster_counts == 1).sum()),
        "phash_edges_le_threshold": int(edge_count),
        "cross_fold_leaks_verified": int(cross_fold_leaks),
        "n_test_full": int(len(test_df)),
        "n_test_disjoint_d6": int(len(disjoint_df)),
        "n_test_near_dup_d6": int(len(test_df) - len(disjoint_df)),
        "test_disjoint_class_counts": {
            k: int(v) for k, v in disjoint_df["class_label"].value_counts().sort_index().items()
        },
        "fold_stats": fold_stats,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Splits] train={len(train_df)} -> {summary['n_train_clusters']} pHash clusters (d<={threshold}, "
        f"max_size={summary['max_cluster_size']}, cross_fold_leaks=0) | "
        f"test={len(test_df)} (disjoint d>{threshold}: {len(disjoint_df)}, near-dup: {len(test_df)-len(disjoint_df)})"
    )
    return summary


if __name__ == "__main__":
    generate_stage5_splits()

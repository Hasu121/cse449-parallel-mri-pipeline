"""Stage 0: Dataset Discovery, Cryptographic & Perceptual Hash Audit, Dead-Black Margin Verification, and Immutable Split Lock.

Strictly enforces:
- Single-threaded OpenCV (`cv2.setNumThreads(1)`, OpenCL disabled)
- Pandas 3.0 Copy-on-Write safe table construction (list-of-dicts + `.loc` only)
- Workspace-relative POSIX paths under `data/raw/` (zero external cache paths)
- Explicit `synthetic_robustness` split label for degraded subsets (`blurred`, `noisy`, `motion`)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = WORKSPACE_ROOT / "data" / "raw"
MANIFEST_PATH = WORKSPACE_ROOT / "data" / "manifest.csv"
SUMMARY_JSON_PATH = WORKSPACE_ROOT / "results" / "stage0_summary.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CLASS_MAP = {
    "glioma": "glioma",
    "meningioma": "meningioma",
    "no-tumor": "no_tumor",
    "notumor": "no_tumor",
    "no_tumor": "no_tumor",
    "pituitary": "pituitary",
}

FOLDER_META = {
    "Training": ("BT-MRI", "train", "clean", 0),
    "Testing": ("BT-MRI", "test", "clean", 1),
    "Blurred Dataset": ("Challenging", "synthetic_robustness", "blurred", 2),
    "Noisy Dataset": ("Challenging", "synthetic_robustness", "noisy", 3),
    "Patient Motion Artifact Dataset": ("Challenging", "synthetic_robustness", "motion", 4),
}

CROP_SIZE = 224
BLACK_THRESH_PRIMARY = 10  # Pixel grayscale intensity <= 10 (absorbs JPEG 0..10 ringing in dark MRI background)


def brain_contour_crop_rgb(rgb: np.ndarray, out_size: int = CROP_SIZE) -> np.ndarray:
    """Deterministic OpenCV brain-contour crop + resize to (out_size, out_size, 3) uint8 RGB.

    1. Convert RGB -> Grayscale and apply (5, 5) Gaussian blur to suppress JPEG block noise.
    2. Binary threshold at intensity > 15 + 2-iter erode/dilate to strip isolated corner artifacts.
    3. Extract largest external contour bounding box (fallback to full frame if contour area < 1% of image).
    4. Resize cropped ROI to `out_size x out_size` with `cv2.INTER_AREA` (shrinking) or `cv2.INTER_LINEAR`.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    min_area = 0.01 * float(h * w)

    cropped = rgb
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= min_area:
            x, y, bw, bh = cv2.boundingRect(largest)
            cropped = rgb[y : y + bh, x : x + bw]

    ch, cw = cropped.shape[:2]
    interp = cv2.INTER_AREA if (ch >= out_size and cw >= out_size) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (out_size, out_size), interpolation=interp)


def popcount_lut() -> np.ndarray:
    return np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def min_hamming_distances(
    query_hashes: np.ndarray,
    ref_hashes: np.ndarray,
    query_labels: np.ndarray | None = None,
    ref_labels: np.ndarray | None = None,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact minimum 64-bit Hamming distance from each query hash to all ref hashes.

    Returns:
        min_any: shape (len(query_hashes),) uint8 min distance across all ref_hashes
        min_same_class: shape (len(query_hashes),) uint8 min distance restricted to matching class_label
    """
    lut = popcount_lut()
    q_bytes = query_hashes.view(np.uint8).reshape(-1, 8)
    r_bytes = ref_hashes.view(np.uint8).reshape(-1, 8)

    n_q = q_bytes.shape[0]
    min_any = np.full(n_q, 64, dtype=np.uint8)
    min_same = np.full(n_q, 64, dtype=np.uint8) if (query_labels is not None and ref_labels is not None) else None

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        xor_b = np.bitwise_xor(q_bytes[start:end, None, :], r_bytes[None, :, :])  # (B, R, 8)
        dists = lut[xor_b].sum(axis=2, dtype=np.uint8)  # (B, R)
        min_any[start:end] = dists.min(axis=1)

        if min_same is not None:
            same_mask = query_labels[start:end, None] == ref_labels[None, :]
            masked = np.where(same_mask, dists, np.uint8(64))
            min_same[start:end] = masked.min(axis=1)

    return min_any, min_same


def inspect_single_image(path: Path) -> dict:
    rel_path = path.relative_to(WORKSPACE_ROOT).as_posix()
    parts = path.relative_to(RAW_ROOT).parts
    if len(parts) < 2:
        raise ValueError(f"Unexpected directory depth for {rel_path}")

    class_raw = parts[-2].strip().lower()
    folder_raw = parts[-3].strip() if len(parts) >= 3 else ""
    if class_raw not in CLASS_MAP:
        raise ValueError(f"Unrecognized class folder '{parts[-2]}' in {rel_path}")
    if folder_raw not in FOLDER_META:
        raise ValueError(f"Unrecognized split folder '{folder_raw}' in {rel_path}")

    raw_group, split_name, degradation, priority = FOLDER_META[folder_raw]
    class_label = CLASS_MAP[class_raw]

    raw_bytes = path.read_bytes()
    file_bytes = len(raw_bytes)
    md5_hex = hashlib.md5(raw_bytes).hexdigest()

    # Decode and verify integrity with both PIL (mode + phash) and OpenCV (contour crop)
    with Image.open(path) as pil_im:
        pil_im.load()
        pil_mode = pil_im.mode
        width, height = pil_im.size
        pil_rgb = pil_im.convert("RGB")
        phash_obj = imagehash.phash(pil_rgb)
        phash_hex = str(phash_obj)

    arr_unchanged = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr_unchanged is None:
        raise ValueError(f"OpenCV failed to decode {rel_path}")

    if arr_unchanged.ndim == 2:
        channels = 1
        rgb = cv2.cvtColor(arr_unchanged, cv2.COLOR_GRAY2RGB)
        gray_raw = arr_unchanged
    elif arr_unchanged.ndim == 3 and arr_unchanged.shape[2] == 3:
        channels = 3
        rgb = cv2.cvtColor(arr_unchanged, cv2.COLOR_BGR2RGB)
        gray_raw = cv2.cvtColor(arr_unchanged, cv2.COLOR_BGR2GRAY)
    elif arr_unchanged.ndim == 3 and arr_unchanged.shape[2] == 4:
        channels = 4
        rgb = cv2.cvtColor(arr_unchanged, cv2.COLOR_BGRA2RGB)
        gray_raw = cv2.cvtColor(arr_unchanged, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported array shape {arr_unchanged.shape} for {rel_path}")

    cropped_rgb = brain_contour_crop_rgb(rgb, out_size=CROP_SIZE)
    gray_crop = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2GRAY)

    raw_total_px = int(gray_raw.size)
    crop_total_px = int(gray_crop.size)

    # Dead-black counts across thresholds (0, <=5, <=10, <=15) + RGB min-channel/mean-channel check
    raw_le0 = int(np.count_nonzero(gray_raw == 0))
    raw_le5 = int(np.count_nonzero(gray_raw <= 5))
    raw_le10 = int(np.count_nonzero(gray_raw <= BLACK_THRESH_PRIMARY))
    raw_le15 = int(np.count_nonzero(gray_raw <= 15))

    crop_le0 = int(np.count_nonzero(gray_crop == 0))
    crop_le5 = int(np.count_nonzero(gray_crop <= 5))
    crop_le10 = int(np.count_nonzero(gray_crop <= BLACK_THRESH_PRIMARY))
    crop_le15 = int(np.count_nonzero(gray_crop <= 15))

    # Also record cropped float [0,1] sum and sum-of-squares for clean train normalization stats (mu, sigma)
    crop_f = cropped_rgb.astype(np.float64) / 255.0
    rgb_sum = float(crop_f.sum())
    rgb_sq_sum = float(np.square(crop_f).sum())

    return {
        "rel_path": rel_path,
        "raw_group": raw_group,
        "raw_folder": folder_raw,
        "split": split_name,
        "degradation": degradation,
        "priority": priority,
        "class_label": class_label,
        "file_bytes": file_bytes,
        "width": width,
        "height": height,
        "channels": channels,
        "pil_mode": pil_mode,
        "md5": md5_hex,
        "phash": phash_hex,
        "phash_u64": int(phash_hex, 16),
        "raw_total_px": raw_total_px,
        "crop_total_px": crop_total_px,
        "raw_le0": raw_le0,
        "raw_le5": raw_le5,
        "raw_le10": raw_le10,
        "raw_le15": raw_le15,
        "crop_le0": crop_le0,
        "crop_le5": crop_le5,
        "crop_le10": crop_le10,
        "crop_le15": crop_le15,
        "black_pct_raw_le10": round(100.0 * raw_le10 / raw_total_px, 4),
        "black_pct_crop_le10": round(100.0 * crop_le10 / crop_total_px, 4),
        "rgb_sum": rgb_sum,
        "rgb_sq_sum": rgb_sq_sum,
    }


def main() -> None:
    t0 = time.perf_counter()
    if not RAW_ROOT.exists():
        raise FileNotFoundError(f"Raw dataset directory missing: {RAW_ROOT}")

    all_files = sorted(
        [p for p in RAW_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.relative_to(WORKSPACE_ROOT).as_posix(),
    )
    print(f"[Stage 0] Discovered {len(all_files)} candidate image files under {RAW_ROOT}")

    records: list[dict] = []
    corrupt_files: list[dict] = []

    for idx, fpath in enumerate(all_files, start=1):
        try:
            rec = inspect_single_image(fpath)
            records.append(rec)
        except Exception as exc:
            corrupt_files.append(
                {"rel_path": fpath.relative_to(WORKSPACE_ROOT).as_posix(), "error": f"{type(exc).__name__}: {exc}"}
            )
        if idx % 2500 == 0 or idx == len(all_files):
            print(f"  Processed {idx}/{len(all_files)} files ({time.perf_counter() - t0:.1f}s)")

    if corrupt_files:
        raise RuntimeError(f"Corrupt files encountered ({len(corrupt_files)}): {corrupt_files[:5]}")

    raw_df = pd.DataFrame.from_records(records)

    # 1. Cross-class MD5 label conflict check across ALL raw files
    label_nunique = raw_df.groupby("md5")["class_label"].nunique()
    cross_class_conflicts = int((label_nunique > 1).sum())
    if cross_class_conflicts > 0:
        bad_hashes = label_nunique[label_nunique > 1].index.tolist()
        raise RuntimeError(f"Found {cross_class_conflicts} cross-class MD5 conflicts: {bad_hashes[:5]}")

    # 2. Pre-deduplication raw counts & overlap diagnostics
    raw_split_counts = raw_df["split"].value_counts().to_dict()
    raw_folder_counts = raw_df["raw_folder"].value_counts().to_dict()
    raw_channel_counts = raw_df.groupby(["raw_folder", "pil_mode", "channels"]).size().reset_index(name="count")

    train_raw_md5 = set(raw_df.loc[raw_df["split"] == "train", "md5"])
    test_raw_md5 = set(raw_df.loc[raw_df["split"] == "test", "md5"])
    synth_raw_md5 = set(raw_df.loc[raw_df["split"] == "synthetic_robustness", "md5"])

    intra_train_dups = int((raw_df["split"] == "train").sum() - len(train_raw_md5))
    intra_test_dups = int((raw_df["split"] == "test").sum() - len(test_raw_md5))
    train_test_shared_unique_md5 = len(train_raw_md5 & test_raw_md5)
    train_test_leaked_test_rows = int(
        raw_df.loc[raw_df["split"] == "test", "md5"].isin(train_raw_md5).sum()
    )
    synth_shared_with_clean_rows = int(
        raw_df.loc[raw_df["split"] == "synthetic_robustness", "md5"].isin(train_raw_md5 | test_raw_md5).sum()
    )

    # 3. Deterministic deduplication & train-test leak purge:
    # Priority order: train (0) -> test (1) -> blurred (2) -> noisy (3) -> motion (4), tie-broken by rel_path
    sorted_df = raw_df.sort_values(by=["priority", "rel_path"], ascending=[True, True]).reset_index(drop=True)
    unique_df = sorted_df.drop_duplicates(subset=["md5"], keep="first").copy()
    unique_df = unique_df.sort_values(
        by=["priority", "class_label", "rel_path"], ascending=[True, True, True]
    ).reset_index(drop=True)
    unique_df.loc[:, "image_id"] = [f"MRI_{i:05d}" for i in range(len(unique_df))]

    exact_dups_removed = len(raw_df) - len(unique_df)

    # Verify zero MD5 overlap between resulting splits
    u_train_md5 = set(unique_df.loc[unique_df["split"] == "train", "md5"])
    u_test_md5 = set(unique_df.loc[unique_df["split"] == "test", "md5"])
    u_synth_md5 = set(unique_df.loc[unique_df["split"] == "synthetic_robustness", "md5"])
    assert len(u_train_md5 & u_test_md5) == 0, "Train/Test MD5 leak survived!"
    assert len(u_train_md5 & u_synth_md5) == 0, "Train/Synth MD5 overlap survived!"
    assert len(u_test_md5 & u_synth_md5) == 0, "Test/Synth MD5 overlap survived!"

    # 4. Perceptual hash (imagehash.phash) near-duplicate audit
    train_sub = unique_df.loc[unique_df["split"] == "train"]
    test_sub = unique_df.loc[unique_df["split"] == "test"]
    synth_sub = unique_df.loc[unique_df["split"] == "synthetic_robustness"]

    train_h = train_sub["phash_u64"].to_numpy(dtype=np.uint64)
    train_lbl = train_sub["class_label"].to_numpy()
    test_h = test_sub["phash_u64"].to_numpy(dtype=np.uint64)
    test_lbl = test_sub["class_label"].to_numpy()
    synth_h = synth_sub["phash_u64"].to_numpy(dtype=np.uint64)
    synth_lbl = synth_sub["class_label"].to_numpy()
    synth_deg = synth_sub["degradation"].to_numpy()

    # Query = synthetic_robustness against Ref = clean train
    s2tr_any, s2tr_same = min_hamming_distances(synth_h, train_h, synth_lbl, train_lbl)
    # Reverse view: how many train images have >=1 synthetic match
    tr2s_any, tr2s_same = min_hamming_distances(train_h, synth_h, train_lbl, synth_lbl)
    # Query = synthetic_robustness against Ref = clean test
    s2te_any, s2te_same = min_hamming_distances(synth_h, test_h, synth_lbl, test_lbl)
    # Query = clean test against Ref = clean train
    te2tr_any, te2tr_same = min_hamming_distances(test_h, train_h, test_lbl, train_lbl)

    def summarize_thresholds(d_any: np.ndarray, d_same: np.ndarray) -> dict:
        n = int(len(d_any))
        out = {"total_queries": n}
        for thr in (0, 2, 4, 6, 8, 10):
            c_any = int(np.count_nonzero(d_any <= thr))
            c_same = int(np.count_nonzero(d_same <= thr))
            out[f"d_le_{thr}_any"] = c_any
            out[f"d_le_{thr}_any_pct"] = round(100.0 * c_any / n, 2) if n else 0.0
            out[f"d_le_{thr}_same_class"] = c_same
            out[f"d_le_{thr}_same_class_pct"] = round(100.0 * c_same / n, 2) if n else 0.0
        return out

    phash_audit = {
        "synth_vs_train_overall": summarize_thresholds(s2tr_any, s2tr_same),
        "train_with_synth_match": summarize_thresholds(tr2s_any, tr2s_same),
        "synth_vs_test_overall": summarize_thresholds(s2te_any, s2te_same),
        "test_vs_train_clean": summarize_thresholds(te2tr_any, te2tr_same),
        "synth_vs_train_by_degradation": {},
    }
    for deg in ("blurred", "noisy", "motion"):
        mask = synth_deg == deg
        phash_audit["synth_vs_train_by_degradation"][deg] = summarize_thresholds(
            s2tr_any[mask], s2tr_same[mask]
        )

    # 5. Dead-black background statistics across unique corpus (10,471) and raw corpus (10,936)
    def compute_black_stats(df: pd.DataFrame) -> dict:
        tot_raw_px = int(df["raw_total_px"].sum())
        tot_crop_px = int(df["crop_total_px"].sum())
        res = {}
        for thr in (0, 5, 10, 15):
            r_col = f"raw_le{thr}"
            c_col = f"crop_le{thr}"
            per_img_raw_mean = float((100.0 * df[r_col] / df["raw_total_px"]).mean())
            per_img_crop_mean = float((100.0 * df[c_col] / df["crop_total_px"]).mean())
            px_weighted_raw = 100.0 * float(df[r_col].sum()) / tot_raw_px
            px_weighted_crop = 100.0 * float(df[c_col].sum()) / tot_crop_px
            res[f"le_{thr}"] = {
                "per_image_mean_raw_pct": round(per_img_raw_mean, 4),
                "per_image_mean_crop_pct": round(per_img_crop_mean, 4),
                "pixel_weighted_raw_pct": round(px_weighted_raw, 4),
                "pixel_weighted_crop_pct": round(px_weighted_crop, 4),
                "delta_per_image_pp": round(per_img_crop_mean - per_img_raw_mean, 4),
            }
        return res

    black_stats_unique = compute_black_stats(unique_df)
    black_stats_raw = compute_black_stats(raw_df)
    black_stats_clean_bt = compute_black_stats(unique_df.loc[unique_df["split"].isin(["train", "test"])])

    # Clean train RGB mean & std after 224x224 crop
    train_rgb_pixels = float(len(train_sub) * CROP_SIZE * CROP_SIZE * 3)
    train_mu = float(train_sub["rgb_sum"].sum()) / train_rgb_pixels
    train_var = (float(train_sub["rgb_sq_sum"].sum()) / train_rgb_pixels) - (train_mu ** 2)
    train_sigma = float(np.sqrt(max(train_var, 0.0)))

    # 6. Export immutable data/manifest.csv
    manifest_cols = [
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
    ]
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest_df = unique_df.loc[:, manifest_cols].copy()
    manifest_df.to_csv(MANIFEST_PATH, index=False, lineterminator="\n")

    manifest_md5 = hashlib.md5(MANIFEST_PATH.read_bytes()).hexdigest()

    # Class x Split breakdown
    split_class_table = (
        manifest_df.groupby(["split", "degradation", "class_label"])
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )

    # Resolution & file-size summary on unique corpus
    res_summary = {
        "unique_resolutions_count": int(
            manifest_df.loc[:, ["width", "height"]].drop_duplicates().shape[0]
        ),
        "top_5_resolutions": (
            manifest_df.groupby(["width", "height"])
            .size()
            .sort_values(ascending=False)
            .head(5)
            .reset_index(name="count")
            .to_dict(orient="records")
        ),
        "file_bytes_min": int(manifest_df["file_bytes"].min()),
        "file_bytes_median": float(manifest_df["file_bytes"].median()),
        "file_bytes_p95": float(manifest_df["file_bytes"].quantile(0.95)),
        "file_bytes_max": int(manifest_df["file_bytes"].max()),
        "total_unique_mb": round(float(manifest_df["file_bytes"].sum()) / (1024 ** 2), 2),
    }

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_seconds": elapsed_s,
        "manifest_path": MANIFEST_PATH.relative_to(WORKSPACE_ROOT).as_posix(),
        "manifest_sha_md5": manifest_md5,
        "counts": {
            "raw_total": int(len(raw_df)),
            "corrupt_files": len(corrupt_files),
            "cross_class_md5_conflicts": cross_class_conflicts,
            "exact_md5_duplicates_removed": int(exact_dups_removed),
            "unique_total": int(len(manifest_df)),
            "raw_by_folder": raw_folder_counts,
            "raw_by_split": raw_split_counts,
            "intra_train_exact_dups": intra_train_dups,
            "intra_test_exact_dups": intra_test_dups,
            "train_test_shared_unique_md5": train_test_shared_unique_md5,
            "train_test_leaked_test_rows_purged": train_test_leaked_test_rows,
            "synth_exact_md5_shared_with_clean": synth_shared_with_clean_rows,
            "unique_by_split": manifest_df["split"].value_counts().to_dict(),
            "unique_by_degradation": manifest_df["degradation"].value_counts().to_dict(),
            "unique_by_class": manifest_df["class_label"].value_counts().to_dict(),
            "split_degradation_class": split_class_table,
        },
        "channels": {
            "raw_channel_breakdown": raw_channel_counts.to_dict(orient="records"),
            "unique_channel_breakdown": (
                manifest_df.groupby(["split", "degradation", "pil_mode", "channels"])
                .size()
                .reset_index(name="count")
                .to_dict(orient="records")
            ),
        },
        "dead_black_background": {
            "primary_definition": "Grayscale pixel intensity <= 10 (uint8 0..255), per-image mean percentage across unique corpus (N=10,471) before vs. after OpenCV brain-contour crop + 224x224 resize",
            "unique_corpus_all_thresholds": black_stats_unique,
            "raw_corpus_all_thresholds": black_stats_raw,
            "unique_clean_bt_only_all_thresholds": black_stats_clean_bt,
            "clean_train_cropped_rgb_mean": round(train_mu, 4),
            "clean_train_cropped_rgb_std": round(train_sigma, 4),
        },
        "phash_near_duplicate_audit": phash_audit,
        "resolution_and_size_profile": res_summary,
    }

    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[Stage 0] Completed in {elapsed_s}s -> {MANIFEST_PATH} (MD5={manifest_md5})")
    print("  Unique splits:", summary["counts"]["unique_by_split"])
    print("  Unique degradations:", summary["counts"]["unique_by_degradation"])
    print(
        "  Authoritative Dead-Black (<=10, unique N=10471 per-image mean):",
        black_stats_unique["le_10"]["per_image_mean_raw_pct"],
        "% ->",
        black_stats_unique["le_10"]["per_image_mean_crop_pct"],
        "%",
    )
    print("  pHash synth vs train:", phash_audit["synth_vs_train_overall"])


if __name__ == "__main__":
    main()

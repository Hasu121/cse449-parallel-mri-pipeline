"""Stage 5: Clinical Accuracy, 5-Fold pHash-GroupKFold CV, FP32/FP16 Parity,
Synthetic Corruption Sensitivity & Pure-PyTorch Explainability (`bench/stage5_train_eval.py`).

Uses Stage 4 Auto-Tuner configuration: `B=32`, `N=1` DataLoader worker, `pin_memory=True`,
`FP16` AMP (`torch.amp.autocast('cuda')` + `torch.amp.GradScaler('cuda')`), `cv2.setNumThreads(1)`.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

from bench.harness import GpuMonitor
from src.explain import render_explainability_svg
from src.preprocess import (
    CROP_SIZE,
    brain_contour_crop_rgb,
    enforce_single_thread,
    normalize_rgb_to_chw,
)
from src.splits import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    CV_FOLDS_PATH,
    MANIFEST_PATH,
    TEST_STRAT_PATH,
    generate_stage5_splits,
)

RESULTS_DIR = WORKSPACE_ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
CV_CSV_PATH = RESULTS_DIR / "stage5_cv.csv"
TEST_EVAL_CSV_PATH = RESULTS_DIR / "stage5_test_eval.csv"
ROBUST_CSV_PATH = RESULTS_DIR / "stage5_robustness.csv"
CONFMAT_JSON_PATH = RESULTS_DIR / "stage5_confusion_matrices.json"
SUMMARY_JSON_PATH = RESULTS_DIR / "stage5_summary.json"
EXPLAIN_SVG_PATH = WORKSPACE_ROOT / "figures" / "stage5_explainability.svg"

BATCH_SIZE: int = 32
N_WORKERS: int = 1
N_EPOCHS: int = 5
SEED: int = 44914


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    enforce_single_thread()
    torch.set_num_threads(1)
    np.random.seed(SEED + worker_id)


def _augment_mri_rgb(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light, clinically valid MRI spatial/intensity augmentations on `224x224x3` uint8."""
    img = rgb
    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1, :])
    if rng.random() < 0.7:
        angle = float(rng.uniform(-12.0, 12.0))
        mat = cv2.getRotationMatrix2D((CROP_SIZE / 2.0, CROP_SIZE / 2.0), angle, 1.0)
        img = cv2.warpAffine(img, mat, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if rng.random() < 0.5:
        alpha = float(rng.uniform(0.90, 1.10))
        beta = float(rng.uniform(-10.0, 10.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
    return img


class Stage5MriDataset(Dataset):
    """Loads workspace-relative MRI paths, applies canonical brain-contour crop + optional train aug."""

    def __init__(self, rel_paths: list[str], labels: list[int], train: bool = False, seed: int = SEED) -> None:
        self.abs_paths = [str(WORKSPACE_ROOT / p) for p in rel_paths]
        self.labels = [int(y) for y in labels]
        self.train = bool(train)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.abs_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        raw = Path(self.abs_paths[idx]).read_bytes()
        buf = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode image: {self.abs_paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cropped = brain_contour_crop_rgb(rgb)
        if self.train:
            rng = np.random.default_rng()
            cropped = _augment_mri_rgb(cropped, rng)
        chw = normalize_rgb_to_chw(cropped)
        return torch.from_numpy(chw), self.labels[idx]


def build_finetune_model(model_name: str, num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Instantiate pretrained `resnet50` or `vit_b_16` with fresh 4-class linear head."""
    key = model_name.strip().lower()
    if key == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tvm.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if key == "vit_b_16":
        weights = tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported Stage 5 model: {model_name!r}")


def _make_loader(
    rel_paths: list[str],
    labels: list[int],
    *,
    train: bool,
    batch_size: int = BATCH_SIZE,
    n_workers: int = N_WORKERS,
) -> DataLoader:
    ds = Stage5MriDataset(rel_paths, labels, train=train)
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": train,
        "num_workers": n_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": False,
    }
    if n_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["worker_init_fn"] = _worker_init_fn
        kwargs["multiprocessing_context"] = "spawn"
        kwargs["timeout"] = 60.0
    return DataLoader(ds, **kwargs)


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    precision: str = "fp16",
) -> dict[str, Any]:
    """Run deterministic inference in `fp32` (IEEE) or `fp16` (AMP) and return logits, probs, metrics."""
    model.eval()
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"

    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    t0 = time.perf_counter()

    for x_cpu, y_cpu in loader:
        x_gpu = x_cpu.to(device, non_blocking=True)
        if precision == "fp16" and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x_gpu)
        else:
            logits = model(x_gpu.float())
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y_cpu.numpy())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    # Numerically stable softmax in FP64 -> FP32
    shifted = logits_np - logits_np.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs_np = exp_l / exp_l.sum(axis=1, keepdims=True)
    preds_np = probs_np.argmax(axis=1)

    macro_f1 = float(f1_score(labels_np, preds_np, average="macro"))
    acc = float(accuracy_score(labels_np, preds_np))
    per_class_f1 = f1_score(labels_np, preds_np, average=None, labels=[0, 1, 2, 3])
    roc_auc = float(roc_auc_score(labels_np, probs_np, multi_class="ovr", average="macro"))
    cm = confusion_matrix(labels_np, preds_np, labels=[0, 1, 2, 3])

    return {
        "n_samples": int(len(labels_np)),
        "wall_s": round(wall_s, 3),
        "eval_ips": round(len(labels_np) / max(wall_s, 1e-6), 2),
        "macro_f1": macro_f1,
        "accuracy": acc,
        "macro_roc_auc": roc_auc,
        "per_class_f1": {CLASS_NAMES[i]: float(per_class_f1[i]) for i in range(4)},
        "confusion_matrix": cm.tolist(),
        "logits": logits_np,
        "probs": probs_np,
        "preds": preds_np,
        "labels": labels_np,
    }


def compute_psi(expected_vals: np.ndarray, actual_vals: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) between reference (`expected`) and shifted (`actual`) 1D distributions."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e_cnt, _ = np.histogram(expected_vals, bins=edges)
    a_cnt, _ = np.histogram(actual_vals, bins=edges)
    eps = 1e-6
    e_pct = np.maximum(e_cnt / max(len(expected_vals), 1), eps)
    a_pct = np.maximum(a_cnt / max(len(actual_vals), 1), eps)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def compute_jsd_hist(expected_vals: np.ndarray, actual_vals: np.ndarray, n_bins: int = 10) -> float:
    """Jensen-Shannon Divergence (base-2, bounded in `[0, 1]`) on 10-bin confidence histograms."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    e_cnt, _ = np.histogram(expected_vals, bins=edges)
    a_cnt, _ = np.histogram(actual_vals, bins=edges)
    eps = 1e-8
    p = (e_cnt + eps) / (e_cnt.sum() + eps * n_bins)
    q = (a_cnt + eps) / (a_cnt.sum() + eps * n_bins)
    # scipy jensenshannon returns JS distance (sqrt of JSD); square it for JSD in [0, 1]
    d = float(jensenshannon(p, q, base=2.0))
    return float(d * d)


def _load_done_cv_keys(csv_path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return done
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            done.add((str(row["model"]), int(row["fold"])))
    return done


def _append_cv_row(csv_path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    write_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        if write_hdr:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fieldnames})
        f.flush()
        os.fsync(f.fileno())


def train_single_fold(
    model_name: str,
    fold_idx: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Fine-tune `model_name` for `N_EPOCHS` on one pHash-GroupKFold split using FP16 AMP."""
    _set_seed(SEED + fold_idx * 101)
    model = build_finetune_model(model_name, num_classes=4, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    if model_name == "resnet50":
        base_lr = 3e-4
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-6)
    else:
        # ViT-B/16: 1-epoch linear warmup + 4-epoch cosine decay
        base_lr = 1e-4
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-2)

        def _vit_lr_lambda(epoch_idx: int) -> float:
            if epoch_idx == 0:
                return 0.25
            progress = (epoch_idx - 1) / max(N_EPOCHS - 1, 1)
            return max(0.02, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_vit_lr_lambda)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_loader = _make_loader(train_df["rel_path"].tolist(), train_df["class_idx"].tolist(), train=True)
    va_loader = _make_loader(val_df["rel_path"].tolist(), val_df["class_idx"].tolist(), train=False)

    best_val_f1 = -1.0
    best_val_metrics: dict[str, Any] = {}
    best_epoch = 0
    best_state: dict[str, torch.Tensor] = {}

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t_fold0 = time.perf_counter()
    total_train_samples = 0
    total_train_s = 0.0

    try:
        for epoch in range(1, N_EPOCHS + 1):
            model.train()
            t_ep0 = time.perf_counter()
            running_loss = 0.0
            n_seen = 0
            for x_cpu, y_cpu in tr_loader:
                x_gpu = x_cpu.to(device, non_blocking=True)
                y_gpu = y_cpu.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits = model(x_gpu)
                    loss = criterion(logits, y_gpu)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                bs = int(y_gpu.size(0))
                running_loss += float(loss.item()) * bs
                n_seen += bs

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_s = time.perf_counter() - t_ep0
            total_train_samples += n_seen
            total_train_s += ep_s
            scheduler.step()

            val_res = evaluate_loader(model, va_loader, device, precision="fp16")
            if val_res["macro_f1"] > best_val_f1:
                best_val_f1 = val_res["macro_f1"]
                best_epoch = epoch
                best_val_metrics = val_res
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            print(
                f"  [{model_name} | Fold {fold_idx} | Ep {epoch}/{N_EPOCHS}] "
                f"loss={running_loss/max(n_seen,1):.4f} | val_F1={val_res['macro_f1']:.4f} | "
                f"val_Acc={val_res['accuracy']:.4f} | val_AUC={val_res['macro_roc_auc']:.4f} | "
                f"ep_s={ep_s:.1f}s ({n_seen/max(ep_s,1e-6):.1f} img/s)"
            )
    finally:
        for ldr in (tr_loader, va_loader):
            if hasattr(ldr, "_iterator") and ldr._iterator is not None and hasattr(ldr._iterator, "_shutdown_workers"):
                ldr._iterator._shutdown_workers()  # type: ignore[attr-defined]
        del tr_loader, va_loader
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    fold_wall_s = time.perf_counter() - t_fold0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

    row = {
        "model": model_name,
        "fold": int(fold_idx),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "epochs": N_EPOCHS,
        "best_epoch": int(best_epoch),
        "batch_size": BATCH_SIZE,
        "n_workers": N_WORKERS,
        "precision": "fp16_amp",
        "fold_wall_s": round(fold_wall_s, 2),
        "train_ips": round(total_train_samples / max(total_train_s, 1e-6), 2),
        "peak_vram_alloc_mb": round(peak_vram_mb, 1),
        "val_macro_f1": round(best_val_metrics["macro_f1"], 5),
        "val_accuracy": round(best_val_metrics["accuracy"], 5),
        "val_macro_roc_auc": round(best_val_metrics["macro_roc_auc"], 5),
        "val_f1_glioma": round(best_val_metrics["per_class_f1"]["glioma"], 5),
        "val_f1_meningioma": round(best_val_metrics["per_class_f1"]["meningioma"], 5),
        "val_f1_no_tumor": round(best_val_metrics["per_class_f1"]["no_tumor"], 5),
        "val_f1_pituitary": round(best_val_metrics["per_class_f1"]["pituitary"], 5),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return row, best_state


def _ci95_t(values: list[float]) -> tuple[float, float, float]:
    arr = np.array(values, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) > 1:
        t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
        half_w = t_crit * std / math.sqrt(len(arr))
    else:
        half_w = 0.0
    return mean, std, half_w


def run_stage5() -> None:
    enforce_single_thread()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Ensure deterministic pHash-cluster GroupKFold & test stratification files exist
    if not CV_FOLDS_PATH.exists() or not TEST_STRAT_PATH.exists():
        generate_stage5_splits()

    cv_df = pd.read_csv(CV_FOLDS_PATH)
    test_df = pd.read_csv(TEST_STRAT_PATH)
    manifest_df = pd.read_csv(MANIFEST_PATH)
    synth_df = manifest_df.loc[manifest_df["split"] == "synthetic_robustness"].reset_index(drop=True).copy()
    synth_df.loc[:, "class_idx"] = synth_df["class_label"].map(CLASS_TO_IDX).astype(np.int64)

    cv_fields = [
        "model", "fold", "n_train", "n_val", "epochs", "best_epoch",
        "batch_size", "n_workers", "precision", "fold_wall_s", "train_ips",
        "peak_vram_alloc_mb", "val_macro_f1", "val_accuracy", "val_macro_roc_auc",
        "val_f1_glioma", "val_f1_meningioma", "val_f1_no_tumor", "val_f1_pituitary",
        "timestamp_utc",
    ]
    done_keys = _load_done_cv_keys(CV_CSV_PATH)
    gpu_mon = GpuMonitor()

    try:
        # 2. 5-Fold pHash-GroupKFold CV for ResNet-50 and ViT-B/16
        for model_name in ["resnet50", "vit_b_16"]:
            best_ckpt_path = CKPT_DIR / f"{model_name}_best.pt"
            best_fold_f1 = -1.0
            if CV_CSV_PATH.exists():
                prev = pd.read_csv(CV_CSV_PATH)
                sub_prev = prev.loc[prev["model"] == model_name]
                if not sub_prev.empty:
                    best_fold_f1 = float(sub_prev["val_macro_f1"].max())

            print(f"\n[Stage 5] === 5-Fold pHash-GroupKFold CV: {model_name} ===")
            for fold_idx in range(5):
                if (model_name, fold_idx) in done_keys:
                    print(f"  [{model_name} | Fold {fold_idx}] Already checkpointed -> skipping.")
                    continue
                gpu_mon.enforce_thermal_gate(trigger_temp_c=80.0, cool_target_c=70.0)
                tr_sub = cv_df.loc[cv_df["fold"] != fold_idx].reset_index(drop=True)
                va_sub = cv_df.loc[cv_df["fold"] == fold_idx].reset_index(drop=True)
                row, fold_state = train_single_fold(model_name, fold_idx, tr_sub, va_sub, device)
                _append_cv_row(CV_CSV_PATH, cv_fields, row)
                done_keys.add((model_name, fold_idx))

                if row["val_macro_f1"] > best_fold_f1 or not best_ckpt_path.exists():
                    best_fold_f1 = row["val_macro_f1"]
                    torch.save(
                        {"model_name": model_name, "fold": fold_idx, "val_macro_f1": best_fold_f1, "state_dict": fold_state},
                        best_ckpt_path,
                    )
                    print(f"  [Checkpoint] Saved new best {model_name} (Fold {fold_idx}, val_F1={best_fold_f1:.4f}) -> {best_ckpt_path.name}")

        # 3. Locked Test Evaluation (Full N=1,092 + Strict d>6 Disjoint N=368) in FP32 and FP16
        print("\n[Stage 5] === Locked Test Evaluation (FP32 vs. FP16) & Synthetic Corruption Sensitivity ===")
        test_loader_full = _make_loader(test_df["rel_path"].tolist(), test_df["class_idx"].tolist(), train=False, n_workers=0)
        disjoint_mask = test_df["is_phash_disjoint_d6"].astype(bool).to_numpy()

        test_rows: list[dict[str, Any]] = []
        robust_rows: list[dict[str, Any]] = []
        confmats: dict[str, Any] = {}
        loaded_models: dict[str, nn.Module] = {}
        test_preds_by_model: dict[str, np.ndarray] = {}

        for model_name in ["resnet50", "vit_b_16"]:
            ckpt = torch.load(CKPT_DIR / f"{model_name}_best.pt", map_location="cpu", weights_only=False)
            model = build_finetune_model(model_name, num_classes=4, pretrained=False)
            model.load_state_dict(ckpt["state_dict"])
            model.to(device).eval()
            loaded_models[model_name] = model

            res_fp32 = evaluate_loader(model, test_loader_full, device, precision="fp32")
            res_fp16 = evaluate_loader(model, test_loader_full, device, precision="fp16")
            test_preds_by_model[model_name] = res_fp16["preds"]

            agree_full = float((res_fp32["preds"] == res_fp16["preds"]).mean() * 100.0)
            agree_disj = float((res_fp32["preds"][disjoint_mask] == res_fp16["preds"][disjoint_mask]).mean() * 100.0)
            max_logit_diff = float(np.abs(res_fp32["logits"] - res_fp16["logits"]).max())

            for prec, res in [("fp32", res_fp32), ("fp16", res_fp16)]:
                # Full test (N=1,092)
                test_rows.append(
                    {
                        "model": model_name,
                        "subset": "test_full",
                        "precision": prec,
                        "n_samples": res["n_samples"],
                        "macro_f1": round(res["macro_f1"], 5),
                        "accuracy": round(res["accuracy"], 5),
                        "macro_roc_auc": round(res["macro_roc_auc"], 5),
                        "f1_glioma": round(res["per_class_f1"]["glioma"], 5),
                        "f1_meningioma": round(res["per_class_f1"]["meningioma"], 5),
                        "f1_no_tumor": round(res["per_class_f1"]["no_tumor"], 5),
                        "f1_pituitary": round(res["per_class_f1"]["pituitary"], 5),
                        "fp32_fp16_agree_pct": round(agree_full, 3),
                        "fp32_fp16_max_logit_diff": round(max_logit_diff, 5),
                        "eval_ips": res["eval_ips"],
                    }
                )
                # Strict pHash-disjoint d>6 subset (N=368)
                y_d = res["labels"][disjoint_mask]
                p_d = res["preds"][disjoint_mask]
                pr_d = res["probs"][disjoint_mask]
                f1_d = float(f1_score(y_d, p_d, average="macro"))
                acc_d = float(accuracy_score(y_d, p_d))
                auc_d = float(roc_auc_score(y_d, pr_d, multi_class="ovr", average="macro"))
                pcf1_d = f1_score(y_d, p_d, average=None, labels=[0, 1, 2, 3])
                cm_d = confusion_matrix(y_d, p_d, labels=[0, 1, 2, 3])
                test_rows.append(
                    {
                        "model": model_name,
                        "subset": "test_disjoint_d6",
                        "precision": prec,
                        "n_samples": int(len(y_d)),
                        "macro_f1": round(f1_d, 5),
                        "accuracy": round(acc_d, 5),
                        "macro_roc_auc": round(auc_d, 5),
                        "f1_glioma": round(float(pcf1_d[0]), 5),
                        "f1_meningioma": round(float(pcf1_d[1]), 5),
                        "f1_no_tumor": round(float(pcf1_d[2]), 5),
                        "f1_pituitary": round(float(pcf1_d[3]), 5),
                        "fp32_fp16_agree_pct": round(agree_disj, 3),
                        "fp32_fp16_max_logit_diff": round(max_logit_diff, 5),
                        "eval_ips": res["eval_ips"],
                    }
                )
                if prec == "fp16":
                    confmats[f"{model_name}__test_full"] = res["confusion_matrix"]
                    confmats[f"{model_name}__test_disjoint_d6"] = cm_d.tolist()

            # 4. In-Distribution Synthetic Corruption Sensitivity (blurred, noisy, motion)
            clean_conf = res_fp16["probs"].max(axis=1)
            clean_mean_prob = res_fp16["probs"].mean(axis=0)
            clean_f1 = res_fp16["macro_f1"]

            for deg in ["blurred", "noisy", "motion"]:
                sub_s = synth_df.loc[synth_df["degradation"] == deg].reset_index(drop=True)
                s_ldr = _make_loader(sub_s["rel_path"].tolist(), sub_s["class_idx"].tolist(), train=False, n_workers=0)
                s_res = evaluate_loader(model, s_ldr, device, precision="fp16")
                s_conf = s_res["probs"].max(axis=1)
                s_mean_prob = s_res["probs"].mean(axis=0)

                psi_conf = compute_psi(clean_conf, s_conf, n_bins=10)
                jsd_conf = compute_jsd_hist(clean_conf, s_conf, n_bins=10)
                jsd_cls = float(jensenshannon(clean_mean_prob, s_mean_prob, base=2.0) ** 2)

                robust_rows.append(
                    {
                        "model": model_name,
                        "eval_type": "synthetic_corruption_sensitivity_not_external_clinical",
                        "degradation": deg,
                        "n_samples": s_res["n_samples"],
                        "macro_f1": round(s_res["macro_f1"], 5),
                        "accuracy": round(s_res["accuracy"], 5),
                        "macro_roc_auc": round(s_res["macro_roc_auc"], 5),
                        "macro_f1_drop_vs_clean_test": round(clean_f1 - s_res["macro_f1"], 5),
                        "mean_confidence": round(float(s_conf.mean()), 5),
                        "psi_confidence": round(psi_conf, 5),
                        "jsd_confidence": round(jsd_conf, 5),
                        "jsd_class_probs": round(jsd_cls, 5),
                    }
                )
                print(
                    f"  [{model_name} | {deg:7s}] F1={s_res['macro_f1']:.4f} "
                    f"(drop={clean_f1 - s_res['macro_f1']:+.4f}) | PSI={psi_conf:.4f} | JSD_conf={jsd_conf:.4f}"
                )

        pd.DataFrame.from_records(test_rows).to_csv(TEST_EVAL_CSV_PATH, index=False, lineterminator="\n")
        pd.DataFrame.from_records(robust_rows).to_csv(ROBUST_CSV_PATH, index=False, lineterminator="\n")
        CONFMAT_JSON_PATH.write_text(json.dumps({"classes": CLASS_NAMES, "matrices": confmats}, indent=2), encoding="utf-8")

        # 5. Pure-PyTorch Explainability (Grad-CAM + Attention Rollout) on 4 classes + 1 failure case
        print("\n[Stage 5] === Generating Pure-PyTorch Explainability Panel (Grad-CAM + Attention Rollout) ===")
        selected_explain: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for cls_lbl in CLASS_NAMES:
            cand = test_df.loc[(test_df["class_label"] == cls_lbl) & (test_df["is_phash_disjoint_d6"])]
            if cand.empty:
                cand = test_df.loc[test_df["class_label"] == cls_lbl]
            rec = cand.iloc[0].to_dict()
            rec["panel_tag"] = "[Rep]"
            selected_explain.append(rec)
            used_ids.add(str(rec["image_id"]))

        # Add 1 failure case (preferring a strict d>6 scan where at least one model erred)
        y_true_all = test_df["class_idx"].to_numpy()
        err_mask = (test_preds_by_model["resnet50"] != y_true_all) | (test_preds_by_model["vit_b_16"] != y_true_all)
        fail_df = test_df.loc[err_mask & disjoint_mask]
        if fail_df.empty:
            fail_df = test_df.loc[err_mask]
        for _, frow in fail_df.iterrows():
            if str(frow["image_id"]) not in used_ids:
                rec = frow.to_dict()
                rec["panel_tag"] = "[Failure Case]"
                selected_explain.append(rec)
                break

        render_explainability_svg(
            loaded_models["resnet50"],
            loaded_models["vit_b_16"],
            selected_explain,
            EXPLAIN_SVG_PATH,
            device,
        )
        print(f"[Explain] Saved {len(selected_explain)}-row Grad-CAM + Attention Rollout panel -> {EXPLAIN_SVG_PATH}")

        # 6. Aggregate 5-Fold Summary JSON (mean +/- std & 95% Student-t CI)
        cv_done_df = pd.read_csv(CV_CSV_PATH)
        cv_summary: dict[str, Any] = {}
        for mdl in ["resnet50", "vit_b_16"]:
            sub = cv_done_df.loc[cv_done_df["model"] == mdl]
            f1_m, f1_s, f1_ci = _ci95_t(sub["val_macro_f1"].tolist())
            acc_m, acc_s, acc_ci = _ci95_t(sub["val_accuracy"].tolist())
            auc_m, auc_s, auc_ci = _ci95_t(sub["val_macro_roc_auc"].tolist())
            cv_summary[mdl] = {
                "n_folds": int(len(sub)),
                "val_macro_f1_mean": round(f1_m, 5),
                "val_macro_f1_std": round(f1_s, 5),
                "val_macro_f1_ci95_half": round(f1_ci, 5),
                "val_accuracy_mean": round(acc_m, 5),
                "val_accuracy_std": round(acc_s, 5),
                "val_accuracy_ci95_half": round(acc_ci, 5),
                "val_roc_auc_mean": round(auc_m, 5),
                "val_roc_auc_std": round(auc_s, 5),
                "val_roc_auc_ci95_half": round(auc_ci, 5),
                "total_train_wall_s": round(float(sub["fold_wall_s"].sum()), 2),
                "mean_train_ips": round(float(sub["train_ips"].mean()), 2),
                "max_peak_vram_mb": round(float(sub["peak_vram_alloc_mb"].max()), 1),
            }

        summary = {
            "cv_summary": cv_summary,
            "test_evaluation": test_rows,
            "robustness_evaluation": robust_rows,
            "explainability_panels": [
                {"image_id": r["image_id"], "class_label": r["class_label"], "is_disjoint_d6": bool(r["is_phash_disjoint_d6"]), "tag": r["panel_tag"]}
                for r in selected_explain
            ],
        }
        SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n[Stage 5] Complete! Summary saved -> {SUMMARY_JSON_PATH}")
    finally:
        gpu_mon.shutdown()


if __name__ == "__main__":
    run_stage5()

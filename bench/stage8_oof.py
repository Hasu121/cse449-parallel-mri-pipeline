"""Stage 8 (Session 8): fair ResNet-50 vs ViT-B/16 robustness, 5-fold test spread, measured cascade.

Rethink gate
  Problem 1: Session 6.5 scored ResNet-50 on corrupted copies of fold 1 and ViT-B/16 on copies of
    fold 3, so its "unseen anatomy" gap compared different images. Here both models are trained on
    the same five folds and every corrupted scan is scored by the fold model that never saw its
    base image. A scan qualifies only if its nearest train scan is within d<=6 AND no scan from
    the fold model's training data is within d<=6.
  Problem 2: the cascade threshold was picked on test results. Here tau comes from out-of-fold
    training scans only, then is applied once to test.
  Problem 3: cascade throughput was a formula. `cascade` runs the real pipeline and times it.
Usage: python bench/stage8_oof.py train|analyze|cascade
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import f1_score

from bench.harness import GpuMonitor
from bench.stage5_train_eval import (
    CKPT_DIR, _append_cv_row, _load_done_cv_keys, _make_loader, build_finetune_model, evaluate_loader, train_single_fold,
)
from src.preprocess import enforce_single_thread
from src.splits import CLASS_TO_IDX, CV_FOLDS_PATH, MANIFEST_PATH, TEST_STRAT_PATH, hex_phashes_to_uint64, popcount_u64

RES = ROOT / "results"
CV_CSV = RES / "stage8_cv.csv"
PROBS = RES / "stage8_probs.csv"
MODELS = ["resnet50", "vit_b_16"]
DEV = torch.device("cuda")
SEED = 44914


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv, test, man = pd.read_csv(CV_FOLDS_PATH), pd.read_csv(TEST_STRAT_PATH), pd.read_csv(MANIFEST_PATH)
    syn = man[man["split"] == "synthetic_robustness"].reset_index(drop=True).copy()
    syn["class_idx"] = syn["class_label"].map(CLASS_TO_IDX).astype(int)
    tr, sy = hex_phashes_to_uint64(cv["phash"]), hex_phashes_to_uint64(syn["phash"])
    folds = cv["fold"].to_numpy()
    fold_min = np.full((len(syn), 5), 64)
    for s in range(0, len(syn), 256):
        d = popcount_u64(sy[s:s + 256, None] ^ tr[None, :])
        for f in range(5):
            fold_min[s:s + 256, f] = d[:, folds == f].min(axis=1)
    best = fold_min.argmin(axis=1)
    others = np.where(np.arange(5)[None, :] == best[:, None], 64, fold_min).min(axis=1)
    syn["fold"] = np.where((fold_min.min(axis=1) <= 6) & (others > 6), best, -1)
    return cv, test, syn


def train() -> None:
    enforce_single_thread()
    torch.set_num_threads(1)
    cv, test, syn = load_frames()
    print("corrupted scans with a clean unseen fold:", (syn.fold >= 0).sum(), "of", len(syn), flush=True)
    done, mon = _load_done_cv_keys(CV_CSV), GpuMonitor()
    for m in MODELS:
        for f in range(5):
            if (m, f) in done:
                continue
            mon.enforce_thermal_gate()
            row, state = train_single_fold(m, f, cv[cv.fold != f].reset_index(drop=True), cv[cv.fold == f].reset_index(drop=True), DEV)
            torch.save({"model_name": m, "fold": f, "state_dict": state}, CKPT_DIR / f"stage8_{m}_fold{f}.pt")
            net = build_finetune_model(m, pretrained=False)
            net.load_state_dict(state)
            net.to(DEV).eval()
            out = []
            for name, df in [("oof_clean", cv[cv.fold == f]), ("oof_corrupted", syn[syn.fold == f]), ("test", test)]:
                r = evaluate_loader(net, _make_loader(df["rel_path"].tolist(), df["class_idx"].tolist(), train=False, n_workers=0), DEV)
                part = pd.DataFrame(r["probs"].round(6), columns=["p0", "p1", "p2", "p3"])
                part.insert(0, "y", r["labels"])
                part.insert(0, "degradation", df["degradation"].to_numpy() if "degradation" in df else "clean")
                part.insert(0, "image_id", df["image_id"].to_numpy())
                part.insert(0, "set", name)
                part.insert(0, "fold", f)
                part.insert(0, "model", m)
                out.append(part)
            pd.concat(out).to_csv(PROBS, mode="a", header=not PROBS.exists(), index=False, lineterminator="\n")
            _append_cv_row(CV_CSV, list(row), row)
            del net
            torch.cuda.empty_cache()
    mon.shutdown()


def _f1(y, p) -> float:
    return float(f1_score(y, p, average="macro"))


def _wide() -> pd.DataFrame:
    """One row per (set, fold, image) with both models' predictions side by side."""
    d = pd.read_csv(PROBS)
    p = d[["p0", "p1", "p2", "p3"]].to_numpy()
    d["pred"], d["conf"] = p.argmax(1), p.max(1)
    w = d.pivot(index=["set", "fold", "image_id", "degradation", "y"], columns="model", values=["pred", "conf"])
    w.columns = [f"{a}_{'r' if b == 'resnet50' else 'v'}" for a, b in w.columns]
    return w.reset_index()


def choose_tau(w: pd.DataFrame) -> float:
    """Smallest tau whose cascade F1 is within 1 pp of ViT-only on out-of-fold data (clean + corrupted)."""
    o = w[w.set.isin(["oof_clean", "oof_corrupted"])]
    target = _f1(o.y, o.pred_v)
    for t in np.round(np.arange(0.50, 1.0, 0.01), 2):
        if _f1(o.y, np.where(o.conf_r < t, o.pred_v, o.pred_r)) >= target - 0.01:
            return float(t)
    return 0.99


def analyze() -> None:
    w, rng, rows = _wide(), np.random.default_rng(SEED), []
    corr = w[w.set == "oof_corrupted"]
    for deg, g in [*corr.groupby("degradation"), ("all_corrupted", corr), ("clean", w[w.set == "oof_clean"])]:
        y, r, v = (g[c].to_numpy() for c in ("y", "pred_r", "pred_v"))
        gaps = []
        for _ in range(1000):
            i = rng.integers(0, len(g), len(g))
            gaps.append(100 * (_f1(y[i], v[i]) - _f1(y[i], r[i])))
        per_fold = [100 * (_f1(k.y, k.pred_v) - _f1(k.y, k.pred_r)) for _, k in g.groupby("fold")]
        b, c = int(((r == y) & (v != y)).sum()), int(((r != y) & (v == y)).sum())
        rows.append({"condition": deg, "n": len(g), "resnet_f1": _f1(y, r), "vit_f1": _f1(y, v), "vit_minus_resnet_pp": 100 * (_f1(y, v) - _f1(y, r)),
                     "ci95_lo": np.percentile(gaps, 2.5), "ci95_hi": np.percentile(gaps, 97.5), "fold_gap_min": min(per_fold), "fold_gap_max": max(per_fold),
                     "mcnemar_p": stats.binomtest(b, b + c).pvalue if b + c else 1.0})
    pd.DataFrame(rows).round(5).to_csv(RES / "stage8_robustness_paired.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).round(4).to_string())

    strat = pd.read_csv(TEST_STRAT_PATH).set_index("image_id")["is_phash_disjoint_d6"].astype(bool)
    tau, t = choose_tau(w), w[w.set == "test"].copy()
    t["disjoint"] = t.image_id.map(strat)
    t["casc"] = np.where(t.conf_r < tau, t.pred_v, t.pred_r)
    rows = []
    for sub, g0 in [("test_full", t), ("test_disjoint_d6", t[t.disjoint])]:
        for name, col in [("resnet50", "pred_r"), ("vit_b_16", "pred_v"), ("cascade", "casc")]:
            f = [100 * _f1(g.y, g[col]) for _, g in g0.groupby("fold")]
            rows.append({"subset": sub, "system": name, "tau": tau if name == "cascade" else np.nan, "n_images": g0.image_id.nunique(),
                         "f1_mean_5folds": np.mean(f), "f1_std": np.std(f, ddof=1), "f1_min": min(f), "f1_max": max(f),
                         "escalated_pct": 100 * (g0.conf_r < tau).mean() if name == "cascade" else np.nan})
    o = corr
    for name, p in [("resnet50", o.pred_r), ("vit_b_16", o.pred_v), ("cascade", np.where(o.conf_r < tau, o.pred_v, o.pred_r))]:
        f = [100 * _f1(o.y[o.fold == k], np.asarray(p)[(o.fold == k).to_numpy()]) for k in range(5)]
        rows.append({"subset": "oof_corrupted", "system": name, "tau": tau if name == "cascade" else np.nan, "n_images": len(o), "f1_mean_5folds": np.mean(f),
                     "f1_std": np.std(f, ddof=1), "f1_min": min(f), "f1_max": max(f), "escalated_pct": 100 * (o.conf_r < tau).mean() if name == "cascade" else np.nan})
    pd.DataFrame(rows).round(4).to_csv(RES / "stage8_test_5fold.csv", index=False, lineterminator="\n")
    print(pd.DataFrame(rows).round(3).to_string())


@torch.inference_mode()
def cascade(repeats: int = 3) -> None:
    """Time ResNet-only, ViT-only and the real cascade end to end (one worker, B=32, FP16)."""
    enforce_single_thread()
    torch.set_num_threads(1)
    _, test, syn = load_frames()
    tau, nets, rows, mon = choose_tau(_wide()), {}, [], GpuMonitor()
    for m in MODELS:
        nets[m] = build_finetune_model(m, pretrained=False)
        nets[m].load_state_dict(torch.load(CKPT_DIR / f"stage8_{m}_fold0.pt", weights_only=True)["state_dict"])
        nets[m].to(DEV).eval()

    def fwd(m, x):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            return nets[m](x).float()

    mixed = syn.sample(1024, random_state=SEED)
    sets = {"clean_test": test.sample(1024, random_state=SEED), "corrupted": mixed}
    loaders = {k: _make_loader(d["rel_path"].tolist(), d["class_idx"].tolist(), train=False) for k, d in sets.items()}
    for _ in range(30):
        fwd("vit_b_16", torch.zeros((32, 3, 224, 224), device=DEV))
    for r in range(repeats + 1):  # repeat 0 is discarded warm-up
        order = [(s, k) for s in sets for k in ("resnet50", "vit_b_16", "cascade")]
        np.random.default_rng(SEED + r).shuffle(order)
        for s, kind in order:
            n_esc, hold, preds = 0, [], []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for x, _ in loaders[s]:
                x = x.to(DEV, non_blocking=True)
                out = fwd("vit_b_16" if kind == "vit_b_16" else "resnet50", x)
                preds.append(out.argmax(1).cpu())
                if kind == "cascade":
                    mask = out.softmax(1).amax(1) < tau
                    if mask.any():
                        hold.append(x[mask])
                    ready = sum(len(h) for h in hold)
                    while ready >= 32:
                        buf = torch.cat(hold)
                        preds.append(fwd("vit_b_16", buf[:32]).argmax(1).cpu())
                        hold, ready, n_esc = [buf[32:]], ready - 32, n_esc + 32
            if hold and len(buf := torch.cat(hold)):
                preds.append(fwd("vit_b_16", buf).argmax(1).cpu())
                n_esc += len(buf)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if r:
                rows.append({"config_key": f"S8C__{s}__{kind}", "repeat_id": r, "input_set": str(s), "system": str(kind), "tau": tau, "n_items": 1024,
                             "escalated_pct": round(100 * n_esc / 1024, 2), "wall_s": round(dt, 4), "ips": round(1024 / dt, 2),
                             "gpu_clock_end_mhz": mon.query_snapshot()["clock_mhz"], "status": "OK"})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "stage8_cascade_measured.csv", index=False, lineterminator="\n")
    print(df.groupby(["input_set", "system"])[["ips", "escalated_pct"]].agg(["median", "min", "max"]).to_string())


if __name__ == "__main__":
    {"train": train, "analyze": analyze, "cascade": cascade}[sys.argv[1]]()

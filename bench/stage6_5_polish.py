"""Session 6.5: Zero-Retraining Systems & Clinical Polish (`bench/stage6_5_polish.py`).

Three strictly zero-retraining / zero-resweeping upgrades:
  1. Auto-Tuner v2 (`v2_post_diagnosis`): standalone physical probe for `t_host_sync_ms` +
     `thermal_clock_ratio` + fixed `0.85` IPC safety factor, evaluated against locked `stage4_sweep.csv`.
  2. Unseen-Base-Anatomy Stratification of `synthetic_robustness` (`N=3,874`): tags each corrupted
     scan per checkpoint (`base_in_train_fold`, `base_in_val_fold`, `unmatched_d_gt_6`) using exact
     64-bit pHash nearest neighbor (`d <= 6`) and evaluates saved FP16 checkpoints.
  3. Confidence-Gated Clinical Triage Cascade (`ResNet-50 -> ViT-B/16`): sweeps `tau in
     {0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99}` using cached FP16 probabilities and Stage 4
     locked `B=32, N=1` median throughput (`840.11` and `324.03 img/s`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch

from bench.stage5_train_eval import (
    CKPT_DIR,
    _make_loader,
    build_finetune_model,
    evaluate_loader,
)
from src.autotuner import (
    BATCH_SIZES,
    MODELS,
    WORKER_COUNTS,
    measure_v2_physical_constants,
    predict_throughput_v2,
    select_optimal_workers,
)
from src.preprocess import enforce_single_thread
from src.splits import (
    CLASS_TO_IDX,
    CV_FOLDS_PATH,
    MANIFEST_PATH,
    TEST_STRAT_PATH,
    hex_phashes_to_uint64,
    popcount_u64,
)

RESULTS_DIR = WORKSPACE_ROOT / "results"
CALIB_JSON_PATH = RESULTS_DIR / "stage4_autotuner_calibration.json"
PRED_V1_CSV_PATH = RESULTS_DIR / "stage4_autotuner_predictions.csv"
SWEEP_CSV_PATH = RESULTS_DIR / "stage4_sweep.csv"
EVAL_V1_CSV_PATH = RESULTS_DIR / "stage4_autotuner_eval.csv"

OUT_V2_CSV = RESULTS_DIR / "stage6_5_autotuner_v2.csv"
OUT_V2_PAIRS_CSV = RESULTS_DIR / "stage6_5_autotuner_v2_pairs.csv"
OUT_UNSEEN_CSV = RESULTS_DIR / "stage6_5_robustness_unseen.csv"
OUT_CASCADE_CSV = RESULTS_DIR / "stage6_5_cascade.csv"
OUT_SUMMARY_JSON = RESULTS_DIR / "stage6_5_summary.json"

# Locked Stage 4 B=32, N=1 median steady-state FP16 throughput (img/s)
R_RESNET_LOCKED: float = 840.11
R_VIT_LOCKED: float = 324.03
TAU_GRID: list[float] = [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99]


def run_upgrade1_autotuner_v2() -> dict[str, Any]:
    """Measure standalone v2 physical constants and evaluate v1 vs. v2 on locked Stage 4 sweep."""
    print("[Stage 6.5 | Upgrade 1] Running standalone physical probe for Auto-Tuner v2...")
    v2_consts = measure_v2_physical_constants(sustained_warmup_s=10.0, n_sync_iters=128)
    print(f"  [Probe] {v2_consts}")

    cal_v1 = json.loads(CALIB_JSON_PATH.read_text(encoding="utf-8"))
    cpu_rates = {int(k): float(v) for k, v in cal_v1["cpu_rates_ips"].items()}
    h2d_rates = {int(k): float(v) for k, v in cal_v1["h2d_rates_ips"].items()}
    gpu_rates = {k: float(v) for k, v in cal_v1["gpu_rates_ips"].items()}

    pred_v1 = pd.read_csv(PRED_V1_CSV_PATH)
    sweep_df = pd.read_csv(SWEEP_CSV_PATH)
    ok_sw = sweep_df.loc[sweep_df["status"] == "OK"].copy()
    obs_agg = (
        ok_sw.groupby(["config_key", "model", "batch_size", "n_workers"], as_index=False)
        .agg(
            obs_ips_median=("steady_state_ips", "median"),
            startup_s_median=("startup_s", "median"),
        )
    )

    v2_rows: list[dict[str, Any]] = []
    for mdl in MODELS:
        for b in BATCH_SIZES:
            r_h2d = h2d_rates[b]
            r_gpu = gpu_rates[f"{mdl}__B{b}"]
            preds_n: dict[int, float] = {}
            bnecks_n: dict[int, str] = {}
            for n in WORKER_COUNTS:
                r_hat, bneck = predict_throughput_v2(
                    cpu_rates,
                    r_h2d,
                    r_gpu,
                    b,
                    n,
                    t_host_sync_ms=v2_consts["t_host_sync_ms"],
                    thermal_clock_ratio=v2_consts["thermal_clock_ratio"],
                    ipc_safety_factor=v2_consts["ipc_safety_factor"],
                )
                preds_n[n] = r_hat
                bnecks_n[n] = bneck

            n95 = select_optimal_workers(preds_n, threshold=0.95)
            n98 = select_optimal_workers(preds_n, threshold=0.98)
            for n in WORKER_COUNTS:
                ck = f"S4__{mdl}__B{b}__N{n}"
                v2_rows.append(
                    {
                        "model_version": "v2_post_diagnosis",
                        "config_key": ck,
                        "model": mdl,
                        "batch_size": b,
                        "n_workers": n,
                        "predicted_ips_v2": round(preds_n[n], 2),
                        "bottleneck_v2": bnecks_n[n],
                        "optimal_n_95_v2": n95,
                        "optimal_n_98_v2": n98,
                        "is_selected_95_v2": (n == n95),
                        "t_host_sync_ms": v2_consts["t_host_sync_ms"],
                        "thermal_clock_ratio": v2_consts["thermal_clock_ratio"],
                        "ipc_safety_factor": v2_consts["ipc_safety_factor"],
                    }
                )

    v2_df = pd.DataFrame.from_records(v2_rows)
    merged = (
        v2_df.merge(
            pred_v1[["config_key", "predicted_ips", "optimal_n_95", "optimal_n_98"]].rename(
                columns={
                    "predicted_ips": "predicted_ips_v1",
                    "optimal_n_95": "optimal_n_95_v1",
                    "optimal_n_98": "optimal_n_98_v1",
                }
            ),
            on="config_key",
            how="left",
        )
        .merge(obs_agg[["config_key", "obs_ips_median", "startup_s_median"]], on="config_key", how="left")
    )

    merged.loc[:, "abs_pct_err_v1"] = (
        100.0 * (merged["predicted_ips_v1"] - merged["obs_ips_median"]).abs() / merged["obs_ips_median"]
    ).round(2)
    merged.loc[:, "abs_pct_err_v2"] = (
        100.0 * (merged["predicted_ips_v2"] - merged["obs_ips_median"]).abs() / merged["obs_ips_median"]
    ).round(2)

    merged.to_csv(OUT_V2_CSV, index=False, lineterminator="\n")

    # Pair-level v1 vs v2 summary across all 9 (model, batch_size) pairs
    valid = merged.dropna(subset=["obs_ips_median"]).copy()
    pair_rows: list[dict[str, Any]] = []
    for (mdl, b), grp in valid.groupby(["model", "batch_size"]):
        best_row = grp.loc[grp["obs_ips_median"].idxmax()]
        emp_peak = float(best_row["obs_ips_median"])
        n_emp = int(best_row["n_workers"])

        n1 = int(grp["optimal_n_95_v1"].iloc[0])
        n2 = int(grp["optimal_n_95_v2"].iloc[0])
        obs_n1 = float(grp.loc[grp["n_workers"] == n1, "obs_ips_median"].iloc[0])
        obs_n2 = float(grp.loc[grp["n_workers"] == n2, "obs_ips_median"].iloc[0])
        reg_v1 = max(0.0, 100.0 * (emp_peak - obs_n1) / emp_peak)
        reg_v2 = max(0.0, 100.0 * (emp_peak - obs_n2) / emp_peak)

        pair_rows.append(
            {
                "model_version": "v2_post_diagnosis",
                "model": mdl,
                "batch_size": int(b),
                "empirical_best_n": n_emp,
                "emp_peak_ips": round(emp_peak, 2),
                "n_star_v1": n1,
                "n_star_v2": n2,
                "obs_ips_at_n_v1": round(obs_n1, 2),
                "obs_ips_at_n_v2": round(obs_n2, 2),
                "regret_v1_pct": round(reg_v1, 2),
                "regret_v2_pct": round(reg_v2, 2),
                "mape_v1_pct": round(float(grp["abs_pct_err_v1"].mean()), 2),
                "mape_v2_pct": round(float(grp["abs_pct_err_v2"].mean()), 2),
            }
        )

    pairs_df = pd.DataFrame.from_records(pair_rows)
    pairs_df.to_csv(OUT_V2_PAIRS_CSV, index=False, lineterminator="\n")

    overall_mape_v1 = round(float(valid["abs_pct_err_v1"].mean()), 2)
    overall_mape_v2 = round(float(valid["abs_pct_err_v2"].mean()), 2)
    per_b_v1 = {f"B{int(b)}": round(float(g["abs_pct_err_v1"].mean()), 2) for b, g in valid.groupby("batch_size")}
    per_b_v2 = {f"B{int(b)}": round(float(g["abs_pct_err_v2"].mean()), 2) for b, g in valid.groupby("batch_size")}
    per_m_v2 = {str(m): round(float(g["abs_pct_err_v2"].mean()), 2) for m, g in valid.groupby("model")}

    print(
        f"  [AutoTuner v1 -> v2] Overall MAPE: {overall_mape_v1:.2f}% -> {overall_mape_v2:.2f}% | "
        f"Mean Regret: {pairs_df['regret_v1_pct'].mean():.2f}% -> {pairs_df['regret_v2_pct'].mean():.2f}% | "
        f"Per-B v2: {per_b_v2}"
    )
    return {
        "v2_physical_constants": v2_consts,
        "overall_mape_v1_pct": overall_mape_v1,
        "overall_mape_v2_pct": overall_mape_v2,
        "per_batch_mape_v1_pct": per_b_v1,
        "per_batch_mape_v2_pct": per_b_v2,
        "per_model_mape_v2_pct": per_m_v2,
        "mean_regret_v1_pct": round(float(pairs_df["regret_v1_pct"].mean()), 2),
        "mean_regret_v2_pct": round(float(pairs_df["regret_v2_pct"].mean()), 2),
        "max_regret_v1_pct": round(float(pairs_df["regret_v1_pct"].max()), 2),
        "max_regret_v2_pct": round(float(pairs_df["regret_v2_pct"].max()), 2),
        "pair_table": pair_rows,
    }


def _match_nearest_train_fold(
    synth_u64: np.ndarray,
    train_u64: np.ndarray,
    train_folds: np.ndarray,
    threshold: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """For each synthetic scan, find exact nearest `train` pHash distance and its CV fold (`-1` if `d > threshold`)."""
    n = len(synth_u64)
    min_d = np.full(n, 64, dtype=np.int32)
    matched_fold = np.full(n, -1, dtype=np.int64)
    chunk = 256
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dist_mat = popcount_u64(synth_u64[start:end, None] ^ train_u64[None, :])
        arg_m = dist_mat.argmin(axis=1)
        d_m = dist_mat[np.arange(end - start), arg_m]
        min_d[start:end] = d_m
        matched_fold[start:end] = np.where(d_m <= threshold, train_folds[arg_m], -1)
    return min_d, matched_fold


def run_upgrade2_and_3_unseen_and_cascade() -> dict[str, Any]:
    """Run saved FP16 checkpoints once on `test` + `synthetic_robustness`, then compute
    Upgrade 2 (Unseen-Base-Anatomy Stratification) and Upgrade 3 (Confidence-Gated Cascade).
    """
    print("\n[Stage 6.5 | Upgrades 2 & 3] Evaluating saved FP16 checkpoints on locked test & synthetic_robustness...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cv_df = pd.read_csv(CV_FOLDS_PATH)
    test_df = pd.read_csv(TEST_STRAT_PATH)
    manifest_df = pd.read_csv(MANIFEST_PATH)
    synth_df = manifest_df.loc[manifest_df["split"] == "synthetic_robustness"].reset_index(drop=True).copy()
    synth_df.loc[:, "class_idx"] = synth_df["class_label"].map(CLASS_TO_IDX).astype(np.int64)

    # Exact 64-bit pHash nearest neighbor matching from synthetic_robustness -> train CV fold
    train_u64 = hex_phashes_to_uint64(cv_df["phash"])
    train_folds = cv_df["fold"].to_numpy(dtype=np.int64)
    synth_u64 = hex_phashes_to_uint64(synth_df["phash"])
    min_d_synth, nearest_fold = _match_nearest_train_fold(synth_u64, train_u64, train_folds, threshold=6)
    synth_df.loc[:, "min_d_to_train"] = min_d_synth
    synth_df.loc[:, "nearest_train_fold"] = nearest_fold

    test_ldr = _make_loader(test_df["rel_path"].tolist(), test_df["class_idx"].tolist(), train=False, n_workers=0)
    synth_ldr = _make_loader(synth_df["rel_path"].tolist(), synth_df["class_idx"].tolist(), train=False, n_workers=0)

    probs_test: dict[str, np.ndarray] = {}
    probs_synth: dict[str, np.ndarray] = {}
    val_fold_by_model: dict[str, int] = {}

    for mdl in ["resnet50", "vit_b_16"]:
        ckpt = torch.load(CKPT_DIR / f"{mdl}_best.pt", map_location="cpu", weights_only=False)
        val_fold_by_model[mdl] = int(ckpt["fold"])
        model = build_finetune_model(mdl, num_classes=4, pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        res_t = evaluate_loader(model, test_ldr, device, precision="fp16")
        res_s = evaluate_loader(model, synth_ldr, device, precision="fp16")
        probs_test[mdl] = res_t["probs"]
        probs_synth[mdl] = res_s["probs"]
        del model
        torch.cuda.empty_cache()

    print(f"  [Checkpoints] Best val folds (strictly unseen base anatomies): {val_fold_by_model}")

    # --- Upgrade 2: Unseen-Base-Anatomy Stratification ---
    y_synth = synth_df["class_idx"].to_numpy()
    degs_synth = synth_df["degradation"].to_numpy()
    unseen_rows: list[dict[str, Any]] = []

    for mdl in ["resnet50", "vit_b_16"]:
        vf = val_fold_by_model[mdl]
        probs = probs_synth[mdl]
        preds = probs.argmax(axis=1)
        confs = probs.max(axis=1)

        strata_arr = np.where(
            nearest_fold == -1,
            "unmatched_d_gt_6",
            np.where(nearest_fold == vf, "base_in_val_fold", "base_in_train_fold"),
        )
        for deg in ["blurred", "noisy", "motion"]:
            for stratum in ["base_in_train_fold", "base_in_val_fold", "unmatched_d_gt_6"]:
                mask = (degs_synth == deg) & (strata_arr == stratum)
                cnt = int(mask.sum())
                if cnt == 0:
                    unseen_rows.append(
                        {
                            "model": mdl,
                            "checkpoint_val_fold": vf,
                            "degradation": deg,
                            "stratum": stratum,
                            "n_samples": 0,
                            "macro_f1": float("nan"),
                            "accuracy": float("nan"),
                            "mean_confidence": float("nan"),
                        }
                    )
                else:
                    y_m = y_synth[mask]
                    p_m = preds[mask]
                    present_labels = sorted(set(y_m.tolist()))
                    f1_m = float(f1_score(y_m, p_m, average="macro", labels=present_labels, zero_division=0))
                    acc_m = float(accuracy_score(y_m, p_m))
                    unseen_rows.append(
                        {
                            "model": mdl,
                            "checkpoint_val_fold": vf,
                            "degradation": deg,
                            "stratum": stratum,
                            "n_samples": cnt,
                            "macro_f1": round(f1_m, 5),
                            "accuracy": round(acc_m, 5),
                            "mean_confidence": round(float(confs[mask].mean()), 5),
                        }
                    )

    unseen_df = pd.DataFrame.from_records(unseen_rows)
    unseen_df.to_csv(OUT_UNSEEN_CSV, index=False, lineterminator="\n")
    print("  [Upgrade 2] Unseen-base-anatomy stratification (base_in_val_fold):")
    val_only = unseen_df.loc[unseen_df["stratum"] == "base_in_val_fold"]
    for r in val_only.itertuples(index=False):
        print(f"    {r.model:8s} | {r.degradation:7s} | N={r.n_samples:3d} | F1={r.macro_f1:.4f} | Acc={r.accuracy:.4f} | Conf={r.mean_confidence:.4f}")

    # --- Upgrade 3: Confidence-Gated Clinical Triage Cascade (ResNet-50 -> ViT-B/16) ---
    y_test = test_df["class_idx"].to_numpy()
    disj_mask = test_df["is_phash_disjoint_d6"].astype(bool).to_numpy()
    unseen_res_mask = nearest_fold == val_fold_by_model["resnet50"]

    eval_sets: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        ("test_full", y_test, probs_test["resnet50"], probs_test["vit_b_16"]),
        ("test_disjoint_d6", y_test[disj_mask], probs_test["resnet50"][disj_mask], probs_test["vit_b_16"][disj_mask]),
        ("blurred", y_synth[degs_synth == "blurred"], probs_synth["resnet50"][degs_synth == "blurred"], probs_synth["vit_b_16"][degs_synth == "blurred"]),
        ("noisy", y_synth[degs_synth == "noisy"], probs_synth["resnet50"][degs_synth == "noisy"], probs_synth["vit_b_16"][degs_synth == "noisy"]),
        ("motion", y_synth[degs_synth == "motion"], probs_synth["resnet50"][degs_synth == "motion"], probs_synth["vit_b_16"][degs_synth == "motion"]),
        ("all_corrupted", y_synth, probs_synth["resnet50"], probs_synth["vit_b_16"]),
        ("unseen_val_corrupted", y_synth[unseen_res_mask], probs_synth["resnet50"][unseen_res_mask], probs_synth["vit_b_16"][unseen_res_mask]),
    ]

    cascade_rows: list[dict[str, Any]] = []
    # Also compute ResNet-50 error overconfidence stats on noisy & motion for Section 4 Rethink
    overconf_diag: dict[str, Any] = {}
    for deg_name in ["blurred", "noisy", "motion", "all_corrupted"]:
        for sn, yt, pr_r, pr_v in eval_sets:
            if sn != deg_name:
                continue
            r_pred = pr_r.argmax(axis=1)
            r_conf = pr_r.max(axis=1)
            wrong = r_pred != yt
            overconf_diag[deg_name] = {
                "n_total": int(len(yt)),
                "n_resnet_wrong": int(wrong.sum()),
                "mean_conf_when_wrong": round(float(r_conf[wrong].mean()), 4) if wrong.any() else 0.0,
                "frac_wrong_with_conf_ge_090": round(float((r_conf[wrong] >= 0.90).mean()), 4) if wrong.any() else 0.0,
                "frac_wrong_with_conf_ge_095": round(float((r_conf[wrong] >= 0.95).mean()), 4) if wrong.any() else 0.0,
            }

    for set_name, yt, pr_r, pr_v in eval_sets:
        r_pred = pr_r.argmax(axis=1)
        r_conf = pr_r.max(axis=1)
        v_pred = pr_v.argmax(axis=1)

        res_f1 = float(f1_score(yt, r_pred, average="macro"))
        vit_f1 = float(f1_score(yt, v_pred, average="macro"))

        for tau in TAU_GRID:
            esc_mask = r_conf < tau
            p_esc = float(esc_mask.mean())
            casc_pred = np.where(esc_mask, v_pred, r_pred)
            c_f1 = float(f1_score(yt, casc_pred, average="macro"))
            c_acc = float(accuracy_score(yt, casc_pred))
            r_eff = 1.0 / ((1.0 / R_RESNET_LOCKED) + (p_esc / R_VIT_LOCKED))
            cascade_rows.append(
                {
                    "eval_set": set_name,
                    "n_samples": int(len(yt)),
                    "tau": tau,
                    "p_esc": round(p_esc, 5),
                    "p_esc_pct": round(p_esc * 100.0, 2),
                    "cascade_macro_f1": round(c_f1, 5),
                    "cascade_accuracy": round(c_acc, 5),
                    "resnet_only_f1": round(res_f1, 5),
                    "vit_only_f1": round(vit_f1, 5),
                    "f1_gain_vs_resnet_pp": round((c_f1 - res_f1) * 100.0, 2),
                    "r_eff_ips": round(r_eff, 2),
                    "speedup_vs_vit_only_x": round(r_eff / R_VIT_LOCKED, 3),
                }
            )

    casc_df = pd.DataFrame.from_records(cascade_rows)
    casc_df.to_csv(OUT_CASCADE_CSV, index=False, lineterminator="\n")
    print("\n  [Upgrade 3] Confidence-Gated Cascade on `all_corrupted` (N=3,874):")
    for r in casc_df.loc[casc_df["eval_set"] == "all_corrupted"].itertuples(index=False):
        print(
            f"    tau={r.tau:.2f} | p_esc={r.p_esc_pct:5.2f}% | F1={r.cascade_macro_f1:.4f} "
            f"(+{r.f1_gain_vs_resnet_pp:5.2f}pp vs ResNet) | R_eff={r.r_eff_ips:6.1f} img/s ({r.speedup_vs_vit_only_x:.2f}x vs ViT)"
        )

    return {
        "checkpoint_val_folds": val_fold_by_model,
        "unseen_summary_rows": unseen_rows,
        "resnet_overconfidence_diagnostics": overconf_diag,
        "cascade_all_corrupted": casc_df.loc[casc_df["eval_set"] == "all_corrupted"].to_dict(orient="records"),
        "cascade_test_full": casc_df.loc[casc_df["eval_set"] == "test_full"].to_dict(orient="records"),
    }


def main() -> None:
    enforce_single_thread()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    u1 = run_upgrade1_autotuner_v2()
    u23 = run_upgrade2_and_3_unseen_and_cascade()
    total_s = round(time.perf_counter() - t0, 2)
    summary = {
        "total_stage6_5_wall_s": total_s,
        "upgrade1_autotuner_v2": u1,
        "upgrade2_and_3": u23,
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Stage 6.5] All 3 zero-retraining upgrades complete in {total_s:.2f}s -> {OUT_SUMMARY_JSON}")


if __name__ == "__main__":
    main()

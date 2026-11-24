"""Autonomous 4-round Session 2 optimization loop with strict Accept/Reject gates."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.optimization.blending import (
    DirichletSimplexBlender,
    apply_prior_shift_logit_adjustment,
    apply_prior_shift_p_worth,
    compute_inter_family_correlation_stats,
    compute_prediction_correlation_matrix,
    evaluate_layer2_ensemble,
    evaluate_nested_meta_cv,
)
from src.optimization.metrics import compute_oracle_ceiling, exact_competition_metric
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature,
    compute_cutoff_tradeoff_curve,
    compute_temperature_sensitivity_curve,
    compute_train_test_prior_shift_audit,
    write_submission_csv,
)
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile, resource_monitor
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

if TYPE_CHECKING:
    from src.models.base import ModelResult

_LOGGER = logging.getLogger(__name__)


def check_accept_reject_gate(
    best_metrics: dict[str, float],
    cand_metrics: dict[str, float],
    min_l1_gain: float = 1e-4,
    max_p10_drop: float = 0.0005,
    max_l2_drop: float = 0.0020,
) -> tuple[bool, str]:
    """Strict Accept/Reject Gate checking L1 mean_298 gain, p10_298 floor, and L2 stability."""
    d_l1 = float(cand_metrics["l1_mean_298"] - best_metrics["l1_mean_298"])
    d_p10 = float(cand_metrics["l1_p10_298"] - best_metrics["l1_p10_298"])
    d_l2 = float(cand_metrics["l2_mean_298"] - best_metrics["l2_mean_298"])

    reasons: list[str] = []
    if d_l1 <= float(min_l1_gain):
        reasons.append(f"L1 mean_298 delta {d_l1:+.5f} <= +{min_l1_gain:.5f}")
    if d_p10 < -float(max_p10_drop):
        reasons.append(f"L1 p10_298 delta {d_p10:+.5f} < -{max_p10_drop:.5f}")
    if d_l2 < -float(max_l2_drop):
        reasons.append(f"L2 mean_298 delta {d_l2:+.5f} < -{max_l2_drop:.5f}")

    if reasons:
        return False, "REJECTED (" + "; ".join(reasons) + ")"
    return (
        True,
        f"ACCEPTED (dL1={d_l1:+.5f}, dP10={d_p10:+.5f}, dL2={d_l2:+.5f})",
    )


def select_diverse_top_families(
    results: Sequence[ModelResult],
    corr_mu: pd.DataFrame,
    max_families: int = 4,
) -> list[str]:
    """Pick up to `max_families` strongest low-correlation models across distinct families."""
    if not results:
        return []

    best_by_family: dict[str, ModelResult] = {}
    for res in results:
        fam = str(res.family)
        cur = best_by_family.get(fam)
        if cur is None or float(res.metrics_l1.get("mean_298", 0.0)) > float(
            cur.metrics_l1.get("mean_298", 0.0)
        ):
            best_by_family[fam] = res

    candidates = sorted(
        best_by_family.values(),
        key=lambda r: float(r.metrics_l1.get("mean_298", 0.0)),
        reverse=True,
    )
    if len(candidates) <= max_families:
        return [r.name for r in candidates]

    selected = [candidates[0].name]
    remaining = candidates[1:]
    while len(selected) < max_families and remaining:
        best_cand = None
        best_utility = -1e9
        for cand in remaining:
            score = float(cand.metrics_l1.get("mean_298", 0.0))
            corrs = [
                abs(float(corr_mu.loc[cand.name, s_name]))
                for s_name in selected
                if cand.name in corr_mu.index and s_name in corr_mu.columns
            ]
            mean_corr = float(np.mean(corrs)) if corrs else 1.0
            utility = score - 0.05 * mean_corr
            if utility > best_utility:
                best_utility = utility
                best_cand = cand
        if best_cand is None:
            break
        selected.append(best_cand.name)
        remaining.remove(best_cand)
    return selected


def _evaluate_pool(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    force_zero_ge: np.ndarray,
    results: Sequence[ModelResult],
    reg_lambda: float,
    n_meta_folds: int,
    n_trials: int,
    seed: int,
    target_eval_n: int,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Run Nested Meta-CV + Layer 2 Author-GroupKFold evaluation for a candidate pool."""
    meta = evaluate_nested_meta_cv(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=results,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
    )
    l2_stats = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
    )
    gate_summary = {
        "l1_mean_298": float(meta["nested_primary"]["mean_298"]),
        "l1_std_298": float(meta["nested_primary"]["std_298"]),
        "l1_p10_298": float(meta["nested_primary"]["p10_298"]),
        "l1_Q": float(meta["nested_primary"]["mean_Q"]),
        "l1_R": float(meta["nested_primary"]["mean_R"]),
        "l1_kept_pct": float(meta["nested_primary"]["mean_kept_pct"]),
        "l1_auc": float(meta["nested_primary"]["binary_auc"]),
        "l1_rho": float(meta["nested_primary"]["spearman_rho"]),
        "l1_logloss_cal": float(meta["nested_primary"]["logloss_cal"]),
        "l2_mean_298": float(l2_stats["mean_298"]),
        "l2_p10_298": float(l2_stats["p10_298"]),
        "l2_auc": float(l2_stats["binary_auc"]),
        "l2_rho": float(l2_stats["spearman_rho"]),
    }
    return meta, l2_stats, gate_summary


def build_oof_error_analysis(
    train_ge_df: pd.DataFrame,
    doi_ge_df: pd.DataFrame | None,
    y_ge: np.ndarray,
    priorities_ge: np.ndarray,
    p_worth_ge: np.ndarray,
    mu_gain_ge: np.ndarray,
    top_k: int = 25,
) -> pd.DataFrame:
    """Build slice performance metrics (venue/sub_venue/auth_missing) and top OOF FP/FN rows."""
    df = train_ge_df.reset_index(drop=True).copy()
    if doi_ge_df is not None and "sub_venue" in doi_ge_df.columns:
        df["sub_venue"] = doi_ge_df["sub_venue"].reset_index(drop=True).astype(str)
    elif "sub_venue" not in df.columns:
        df["sub_venue"] = df["venue"].astype(str) + "_main"

    df["y_true"] = np.asarray(y_ge, dtype=np.int64)
    df["pred_priority"] = np.asarray(priorities_ge, dtype=np.float64)
    df["pred_p_worth"] = np.asarray(p_worth_ge, dtype=np.float64)
    df["pred_mu_gain"] = np.asarray(mu_gain_ge, dtype=np.float64)
    df["is_kept"] = (df["pred_priority"] > 0.0).astype(int)
    df["true_worth"] = (df["y_true"] > 1).astype(int)
    df["true_gain"] = (df["y_true"].astype(np.float64) - 1.0) / 4.0

    rows: list[dict[str, Any]] = []

    def _add_slices(col: str, record_type: str) -> None:
        if col not in df.columns:
            return
        for key, grp in df.groupby(col, sort=True):
            y_w = grp["true_worth"].to_numpy()
            auc = (
                float(roc_auc_score(y_w, grp["pred_p_worth"].to_numpy()))
                if len(np.unique(y_w)) > 1
                else float("nan")
            )
            rho = (
                float(spearmanr(grp["y_true"].to_numpy(), grp["pred_mu_gain"].to_numpy()).statistic)
                if len(grp) >= 3 and np.std(grp["y_true"].to_numpy()) > 0
                else float("nan")
            )
            sc, qv, rv, _ = exact_competition_metric(
                grp["id"].to_numpy(),
                grp["y_true"].to_numpy(),
                grp["pred_priority"].to_numpy(),
                return_details=True,
            )
            rows.append(
                {
                    "record_type": record_type,
                    "slice_name": str(key),
                    "n_rows": int(len(grp)),
                    "worth_rate": float(np.mean(y_w)),
                    "kept_rate": float(np.mean(grp["is_kept"].to_numpy())),
                    "mean_priority": float(np.mean(grp["pred_priority"].to_numpy())),
                    "mean_p_worth": float(np.mean(grp["pred_p_worth"].to_numpy())),
                    "mean_mu_gain": float(np.mean(grp["pred_mu_gain"].to_numpy())),
                    "slice_auc": auc,
                    "slice_rho": rho,
                    "slice_score": float(sc),
                    "slice_Q": float(qv),
                    "slice_R": float(rv),
                    "slice_mae_gain": float(
                        np.mean(np.abs(grp["pred_mu_gain"].to_numpy() - grp["true_gain"].to_numpy()))
                    ),
                    "id": np.nan,
                    "title": "",
                    "venue": str(key) if col == "venue" else "",
                    "sub_venue": str(key) if col == "sub_venue" else "",
                    "is_author_missing": int(key) if col == "is_author_missing" else np.nan,
                    "y_true": np.nan,
                    "pred_priority": np.nan,
                    "pred_p_worth": np.nan,
                    "pred_mu_gain": np.nan,
                    "error_type": "",
                }
            )

    _add_slices("venue", "slice_venue")
    _add_slices("sub_venue", "slice_sub_venue")
    _add_slices("is_author_missing", "slice_auth_missing")

    # Top False Positives: y_true == 1 with highest predicted priority / mu_gain
    fp_df = df[df["y_true"] == 1].sort_values(
        by=["pred_priority", "pred_mu_gain", "pred_p_worth"],
        ascending=[False, False, False],
    ).head(top_k)
    for _, r in fp_df.iterrows():
        rows.append(
            {
                "record_type": "top_fp",
                "slice_name": f"{r['venue']}|{r['sub_venue']}",
                "n_rows": 1,
                "worth_rate": 0.0,
                "kept_rate": float(r["is_kept"]),
                "mean_priority": float(r["pred_priority"]),
                "mean_p_worth": float(r["pred_p_worth"]),
                "mean_mu_gain": float(r["pred_mu_gain"]),
                "slice_auc": np.nan,
                "slice_rho": np.nan,
                "slice_score": np.nan,
                "slice_Q": np.nan,
                "slice_R": np.nan,
                "slice_mae_gain": float(abs(r["pred_mu_gain"] - r["true_gain"])),
                "id": int(r["id"]),
                "title": str(r.get("clean_title", r.get("title", "")))[:180],
                "venue": str(r["venue"]),
                "sub_venue": str(r["sub_venue"]),
                "is_author_missing": int(r.get("is_author_missing", 0)),
                "y_true": int(r["y_true"]),
                "pred_priority": float(r["pred_priority"]),
                "pred_p_worth": float(r["pred_p_worth"]),
                "pred_mu_gain": float(r["pred_mu_gain"]),
                "error_type": "FP_y1_high_score",
            }
        )

    # Top False Negatives: y_true >= 4 with priority == 0 or lowest mu_gain
    fn_df = df[df["y_true"] >= 4].sort_values(
        by=["is_kept", "pred_mu_gain", "pred_p_worth", "y_true"],
        ascending=[True, True, True, False],
    ).head(top_k)
    for _, r in fn_df.iterrows():
        rows.append(
            {
                "record_type": "top_fn",
                "slice_name": f"{r['venue']}|{r['sub_venue']}",
                "n_rows": 1,
                "worth_rate": 1.0,
                "kept_rate": float(r["is_kept"]),
                "mean_priority": float(r["pred_priority"]),
                "mean_p_worth": float(r["pred_p_worth"]),
                "mean_mu_gain": float(r["pred_mu_gain"]),
                "slice_auc": np.nan,
                "slice_rho": np.nan,
                "slice_score": np.nan,
                "slice_Q": np.nan,
                "slice_R": np.nan,
                "slice_mae_gain": float(abs(r["pred_mu_gain"] - r["true_gain"])),
                "id": int(r["id"]),
                "title": str(r.get("clean_title", r.get("title", "")))[:180],
                "venue": str(r["venue"]),
                "sub_venue": str(r["sub_venue"]),
                "is_author_missing": int(r.get("is_author_missing", 0)),
                "y_true": int(r["y_true"]),
                "pred_priority": float(r["pred_priority"]),
                "pred_p_worth": float(r["pred_p_worth"]),
                "pred_mu_gain": float(r["pred_mu_gain"]),
                "error_type": "FN_y45_missed",
            }
        )

    return pd.DataFrame(rows)


def _compute_tree_gain_importance(
    cache_l1: dict[str, Any],
    y_all: np.ndarray,
    seed: int = 42,
    n_jobs: int = 4,
) -> pd.Series:
    """Compute mean Layer-1 fold LightGBM gain importance across nested features."""
    import lightgbm as lgb
    from src.features.nested_oof_cache import get_fold_dense_matrices

    folds = cache_l1["folds"]
    feat_names = list(cache_l1["feature_names"])
    gain_accum = np.zeros(len(feat_names), dtype=np.float64)

    # Use first 5 folds (one full repeat across 1,781 rows) for fast, unbiased gain ranking
    n_eval_folds = min(5, len(folds))
    for k in range(n_eval_folds):
        fold = folds[k]
        tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
        tr_w = np.asarray(fold["train_weights"], dtype=np.float32)
        x_tr, _, _, _ = get_fold_dense_matrices(cache_l1, k)
        y_bin = (y_all[tr_idx] > 1).astype(np.int64)
        clf = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=19,
            max_depth=4,
            min_child_samples=30,
            colsample_bytree=0.6,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=6.0,
            random_state=seed + k,
            n_jobs=n_jobs,
            verbose=-1,
        )
        clf.fit(x_tr, y_bin, sample_weight=tr_w)
        gain_accum += clf.booster_.feature_importance(importance_type="gain")

    gain_accum /= float(max(1, n_eval_folds))
    return pd.Series(gain_accum, index=feat_names).sort_values(ascending=False)


def _replace_models_in_pool(
    current_pool: list[ModelResult],
    updates: Sequence[ModelResult],
) -> list[ModelResult]:
    upd_map = {r.name: r for r in updates}
    out = [upd_map.get(r.name, r) for r in current_pool]
    existing = {r.name for r in current_pool}
    for r in updates:
        if r.name not in existing:
            out.append(r)
    return out


def _save_final_artifacts(
    cfg: ProjectConfig,
    s2: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    active_results: list[ModelResult],
    final_meta: dict[str, Any],
    final_l2: dict[str, Any],
    final_gate: dict[str, float],
    opt_log: dict[str, Any],
) -> dict[str, Any]:
    """Generate final submissions, curves, correlation matrices, error analysis, and JSON summaries."""
    artifacts_s2_dir = Path(s2["artifacts_s2_dir"])
    artifacts_s2_dir.mkdir(parents=True, exist_ok=True)
    primary_sub_path = Path(s2["primary_sub_path"])
    hedge_sub_path = Path(s2["hedge_sub_path"])

    id_threshold = int(getattr(cfg, "id_threshold", 713))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    seed = int(getattr(cfg, "seed", 42))

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    w_probs = final_meta["weights_probs_vec"]
    w_p = final_meta["weights_p_vec"]
    w_mu = final_meta["weights_mu_vec"]
    temperature = float(final_meta["temperature"])
    use_overrides = bool(final_meta["use_overrides"])

    blender = DirichletSimplexBlender(reg_lambda=float(s2.get("blending_reg_lambda", 0.05)))
    test_probs_raw = blender.blend_probs([r.test_probs_l1 for r in active_results], weights=w_probs)
    test_p_ovr, test_mu_ovr = blender.blend_channels(
        [r.test_p_worth_l1 for r in active_results],
        [r.test_mu_gain_l1 for r in active_results],
        weights_p=w_p,
        weights_mu=w_mu,
    )

    post_primary = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post_primary.temperature_ = temperature
    test_prio_primary = post_primary.transform(
        test_probs_raw,
        p_worth_override=test_p_ovr if use_overrides else None,
        mu_gain_override=test_mu_ovr if use_overrides else None,
        force_zero_mask=fzm_test,
    )

    post_hedge = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
    post_hedge.temperature_ = temperature
    test_prio_hedge = post_hedge.transform(
        test_probs_raw,
        force_zero_mask=fzm_test,
    )

    expected_sub_ids = None
    if cfg.sample_sub_path.exists():
        sub_sample = pd.read_csv(cfg.sample_sub_path)
        if "id" in sub_sample.columns and len(sub_sample) == 596:
            expected_sub_ids = sub_sample["id"].to_numpy()

    if len(test_ids) == 596:
        write_submission_csv(test_ids, test_prio_primary, primary_sub_path, expected_ids=expected_sub_ids)
        write_submission_csv(test_ids, test_prio_hedge, hedge_sub_path, expected_ids=expected_sub_ids)
    else:
        _LOGGER.warning("Skipping 596-row submission CSV write because test_ids len=%d != 596.", len(test_ids))

    # Calibration sensitivity curve & cutoff tradeoff curve
    full_probs_raw = final_meta["predictions"]["full_oof_probs_raw"]
    full_probs_cal = final_meta["predictions"]["full_oof_probs_cal"]
    full_p_ovr = final_meta["predictions"]["full_oof_p_ovr"]
    full_mu_ovr = final_meta["predictions"]["full_oof_mu_ovr"]

    cal_curve = compute_temperature_sensitivity_curve(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=full_probs_raw,
        force_zero_mask=fzm_ge,
        temps=(0.3, 0.5, 0.75, 0.90, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        n_trials=min(300, n_trials),
        seed=seed,
        p_worth_override=None,
        mu_gain_override=None,
        target_eval_n=target_eval_n,
        decoupled=False,
    )
    cal_curve.to_csv(artifacts_s2_dir / "calibration_curve.csv", index=False)

    cutoff_curve = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=full_probs_cal,
        force_zero_mask=fzm_ge,
        p_worth_override=full_p_ovr if use_overrides else None,
        mu_gain_override=full_mu_ovr if use_overrides else None,
        target_eval_n=target_eval_n,
    )
    cutoff_curve.to_csv(artifacts_s2_dir / "cutoff_tradeoff.csv", index=False)

    # Prediction correlation matrices
    corrs = compute_prediction_correlation_matrix(active_results)
    corrs["mu_pearson"].to_csv(artifacts_s2_dir / "correlation_matrix_mu.csv")
    corrs["p_pearson"].to_csv(artifacts_s2_dir / "correlation_matrix_p.csv")
    corrs["mu_spearman"].to_csv(artifacts_s2_dir / "correlation_matrix_mu_spearman.csv")
    corrs["p_spearman"].to_csv(artifacts_s2_dir / "correlation_matrix_p_spearman.csv")

    # OOF Error Analysis
    nested_probs_cal = final_meta["predictions"]["nested_oof_probs_cal"]
    nested_p_ovr = final_meta["predictions"]["nested_oof_p_ovr"]
    nested_mu_ovr = final_meta["predictions"]["nested_oof_mu_ovr"]
    post_oof = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post_oof.temperature_ = 1.0
    oof_prios_ge = post_oof.transform(
        nested_probs_cal,
        p_worth_override=nested_p_ovr if use_overrides else None,
        mu_gain_override=nested_mu_ovr if use_overrides else None,
        force_zero_mask=fzm_ge,
    )
    p_oof_use = nested_p_ovr if use_overrides else (1.0 - nested_probs_cal[:, 0])
    mu_oof_use = nested_mu_ovr if use_overrides else (
        nested_probs_cal @ np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    )
    doi_ge_df = doi_train_df.loc[ge_mask] if doi_train_df is not None else None
    err_df = build_oof_error_analysis(
        train_ge_df=train_df.loc[ge_mask],
        doi_ge_df=doi_ge_df,
        y_ge=y_ge,
        priorities_ge=oof_prios_ge,
        p_worth_ge=p_oof_use,
        mu_gain_ge=mu_oof_use,
    )
    err_df.to_csv(artifacts_s2_dir / "oof_error_analysis.csv", index=False)

    oracle_stats = (
        compute_oracle_ceiling(ids=ids_ge, y_true=y_ge, n_trials=n_trials, seed=seed)
        if len(ids_ge) >= 596
        else {}
    )

    model_rows = [
        {
            "name": r.name,
            "family": r.family,
            "formulation": r.formulation,
            "weight_probs": float(w_probs[i]),
            "weight_p": float(w_p[i]),
            "weight_mu": float(w_mu[i]),
            "l1_mean_298": float(r.metrics_l1.get("mean_298", 0.0)),
            "l1_std_298": float(r.metrics_l1.get("std_298", 0.0)),
            "l1_p10_298": float(r.metrics_l1.get("p10_298", 0.0)),
            "l1_mean_Q": float(r.metrics_l1.get("mean_Q", 0.0)),
            "l1_mean_R": float(r.metrics_l1.get("mean_R", 0.0)),
            "l1_kept_pct": float(r.metrics_l1.get("mean_kept_pct", 0.0)),
            "l1_auc": float(r.metrics_l1.get("binary_auc", 0.0)),
            "l1_rho": float(r.metrics_l1.get("spearman_rho", 0.0)),
            "l1_logloss_cal": float(r.metrics_l1.get("logloss_cal", 0.0)),
            "l2_mean_298": float(r.metrics_l2.get("mean_298", 0.0)),
            "l2_auc": float(r.metrics_l2.get("binary_auc", 0.0)),
            "l2_rho": float(r.metrics_l2.get("spearman_rho", 0.0)),
            "wall_seconds": float(r.wall_seconds),
            "peak_rss_mb": float(r.peak_rss_mb),
        }
        for i, r in enumerate(active_results)
    ]

    summary = {
        "winning_channel_mode": final_meta["winning_channel_mode"],
        "use_overrides": use_overrides,
        "temperature": temperature,
        "meta_temperatures": final_meta["meta_temperatures"],
        "weights_probs": final_meta["weights_probs"],
        "weights_p": final_meta["weights_p"],
        "weights_mu": final_meta["weights_mu"],
        "meta_weights_probs_mean": final_meta["meta_weights_probs_mean"],
        "meta_weights_probs_std": final_meta["meta_weights_probs_std"],
        "nested_primary": final_meta["nested_primary"],
        "nested_hedge": final_meta["nested_hedge"],
        "nested_prob_derived": final_meta["nested_prob_derived"],
        "nested_override_decoupled": final_meta["nested_override_decoupled"],
        "full_primary": final_meta["full_primary"],
        "full_hedge": final_meta["full_hedge"],
        "layer2_ensemble": final_l2,
        "final_gate": final_gate,
        "oracle": oracle_stats,
        "models": model_rows,
        "submission_stats": {
            "primary_path": str(primary_sub_path),
            "hedge_path": str(hedge_sub_path),
            "primary_kept_count": int(np.sum(test_prio_primary > 0.0)),
            "primary_kept_pct": 100.0 * float(np.mean(test_prio_primary > 0.0)),
            "hedge_kept_count": int(np.sum(test_prio_hedge > 0.0)),
            "hedge_kept_pct": 100.0 * float(np.mean(test_prio_hedge > 0.0)),
            "non_paper_headers_zero": int(np.sum(test_prio_primary[fzm_test] == 0.0)),
            "non_paper_headers_total": int(np.sum(fzm_test)),
        },
        "rounds_summary": opt_log.get("rounds", []),
    }

    (artifacts_s2_dir / "optimization_log.json").write_text(
        json.dumps(opt_log, indent=2, default=str), encoding="utf-8"
    )
    (artifacts_s2_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def run_autonomous_optimization_loop(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    base_results: Sequence[ModelResult],
    *,
    s2_settings: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    run_rounds: Sequence[str] = ("A", "B", "C", "D"),
    n_trials_search: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run the 4-round autonomous optimization loop with strict Accept/Reject Gates."""
    from src.models.base import (
        ModelResult,
        evaluate_model_predictions,
        load_session2_settings,
        save_model_result,
    )

    s2 = s2_settings or load_session2_settings(cfg)
    reg_lambda = float(s2.get("blending_reg_lambda", 0.05))
    n_meta_folds = int((s2.get("raw", {}).get("blending", {}) or {}).get("n_meta_folds", 5))
    n_trials_final = int(getattr(cfg, "n_sim_trials", 1000))
    n_trials_round = int(n_trials_search if n_trials_search is not None else n_trials_final)
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    seed = int(getattr(cfg, "seed", 42))
    id_threshold = int(getattr(cfg, "id_threshold", 713))

    if train_df is None or test_df is None:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    if doi_train_df is None:
        doi_path = cfg.artifacts_dir / "doi_forensics_train.parquet"
        if doi_path.exists():
            doi_train_df = pd.read_parquet(doi_path)

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    active_results = list(base_results)
    active_w_lt713 = float(s2.get("w_lt713", 0.5))
    active_dup_weight = float(s2.get("dup_weight", 1.0))
    active_feature_mask: np.ndarray | None = None

    with resource_monitor("opt_baseline_ensemble", _LOGGER):
        base_meta, base_l2, base_gate = _evaluate_pool(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=active_results,
            reg_lambda=reg_lambda,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
        )

    best_meta = base_meta
    best_l2 = base_l2
    best_gate = dict(base_gate)
    _LOGGER.info(
        "[Base-7Fam] L1 nested_primary=%.5f (std=%.5f, p10=%.5f) | L2=%.5f | mode=%s | T=%.3f",
        best_gate["l1_mean_298"],
        best_gate["l1_std_298"],
        best_gate["l1_p10_298"],
        best_gate["l2_mean_298"],
        best_meta["winning_channel_mode"],
        best_meta["temperature"],
    )

    opt_log: dict[str, Any] = {
        "baseline": {
            "name": "Base-7Fam",
            "w_lt713": active_w_lt713,
            "dup_weight": active_dup_weight,
            "gate_metrics": base_gate,
            "winning_channel_mode": base_meta["winning_channel_mode"],
            "temperature": base_meta["temperature"],
            "weights_probs": base_meta["weights_probs"],
        },
        "rounds": [],
    }

    if dry_run:
        for r_name in run_rounds:
            opt_log["rounds"].append(
                {"round": r_name, "status": "SKIPPED_DRY_RUN", "reason": "dry_run=True"}
            )
        return _save_final_artifacts(
            cfg=cfg,
            s2=s2,
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            active_results=active_results,
            final_meta=best_meta,
            final_l2=best_l2,
            final_gate=best_gate,
            opt_log=opt_log,
        )

    # Lazy imports of Session 2 feature cache and model trainers
    from src.features.nested_oof_cache import build_or_load_nested_oof_cache
    from src.models import (
        bagging_models,
        catboost_models,
        lgbm_models,
        neural_kernel_models,
        sparse_linear,
        xgb_models,
    )
    from src.optimization.cv_splitter import FoldSplit

    def _get_cache(w: float, d: float, layer: str) -> dict[str, Any]:
        return build_or_load_nested_oof_cache(
            cfg=cfg,
            profile=profile,
            w_lt713=w,
            dup_weight=d,
            layer=layer,
            force_rebuild=False,
        )

    def _folds_to_splits(cache_obj: dict[str, Any]) -> list[FoldSplit]:
        return [
            FoldSplit(
                repeat_idx=int(f["repeat_idx"]),
                fold_idx=int(f["fold_idx"]),
                train_idx=np.asarray(f["train_idx"], dtype=np.int64),
                val_idx=np.asarray(f["val_idx"], dtype=np.int64),
                train_weights=np.asarray(f["train_weights"], dtype=np.float32),
            )
            for f in cache_obj["folds"]
        ]

    def _retrain_named_model(
        model_name: str,
        cache_l1: dict[str, Any],
        cache_l2: dict[str, Any],
        *,
        feature_mask: np.ndarray | None = None,
        seed_override: int | None = None,
        param_overrides: dict[str, Any] | None = None,
    ) -> ModelResult:
        s_val = seed if seed_override is None else int(seed_override)
        cfg_run = replace(cfg, seed=s_val) if s_val != cfg.seed else cfg
        s2_run = dict(s2)
        if param_overrides:
            m_cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in s2.get("models", {}).items()}
            for fam_key, upd in param_overrides.items():
                if isinstance(upd, dict):
                    base_d = dict(m_cfg.get(fam_key, {}) or {})
                    base_d.update(upd)
                    m_cfg[fam_key] = base_d
            s2_run["models"] = m_cfg

        if model_name == "sparse_ordinal_logreg":
            return sparse_linear.train_sparse_ordinal_logreg(
                cfg_run, profile, train_df, test_df, doi_train_df,
                _folds_to_splits(cache_l1), _folds_to_splits(cache_l2), s2_run, out_dir=None,
            )
        if model_name == "sparse_calibrated_svc":
            return sparse_linear.train_sparse_calibrated_svc(
                cfg_run, profile, train_df, test_df, doi_train_df,
                _folds_to_splits(cache_l1), _folds_to_splits(cache_l2), s2_run, out_dir=None,
            )
        if model_name == "sparse_ridge_nbsvm":
            return sparse_linear.train_sparse_ridge_nbsvm(
                cfg_run, profile, train_df, test_df, doi_train_df,
                _folds_to_splits(cache_l1), _folds_to_splits(cache_l2), s2_run, out_dir=None,
            )
        if model_name == "catboost_multiclass":
            return catboost_models.train_catboost_multiclass(
                cfg_run, profile, train_df, test_df, doi_train_df,
                cache_l1, cache_l2, s2_run, feature_mask=feature_mask, out_dir=None,
            )
        if model_name == "catboost_ordinal":
            return catboost_models.train_catboost_ordinal(
                cfg_run, profile, train_df, test_df, doi_train_df,
                cache_l1, cache_l2, s2_run, feature_mask=feature_mask, out_dir=None,
            )
        if model_name == "lgbm_ordinal":
            return lgbm_models.train_lgbm_ordinal(
                cfg_run, profile, train_df, cache_l1, cache_l2, s2_run,
                feature_mask=feature_mask, out_dir=None,
            )
        if model_name == "lgbm_hurdle":
            return lgbm_models.train_lgbm_hurdle(
                cfg_run, profile, train_df, cache_l1, cache_l2, s2_run,
                feature_mask=feature_mask, out_dir=None,
            )
        if model_name == "xgb_multiclass":
            return xgb_models.train_xgb_multiclass(
                cfg_run, profile, train_df, cache_l1, cache_l2, s2_run,
                feature_mask=feature_mask, out_dir=None,
            )
        if model_name == "xgb_ordinal":
            return xgb_models.train_xgb_ordinal(
                cfg_run, profile, train_df, cache_l1, cache_l2, s2_run,
                feature_mask=feature_mask, out_dir=None,
            )
        if model_name == "coral_mlp":
            nk_ovr = (param_overrides or {}).get("neural_kernel", {})
            dropouts_ovr = None
            if "mlp_dropout1" in nk_ovr or "mlp_dropout2" in nk_ovr:
                base_nk = s2.get("models", {}).get("neural_kernel", {})
                dropouts_ovr = (
                    float(nk_ovr.get("mlp_dropout1", base_nk.get("mlp_dropout1", 0.4))),
                    float(nk_ovr.get("mlp_dropout2", base_nk.get("mlp_dropout2", 0.3))),
                )
            return neural_kernel_models.run_coral_mlp(
                cfg_run, profile, cache_l1, cache_l2,
                train_df=train_df, dropouts=dropouts_ovr,
                feature_mask=feature_mask, seed=s_val, out_dir=None, save=False,
            )
        if model_name == "rbf_svm_ordinal":
            nk_ovr = (param_overrides or {}).get("neural_kernel", {})
            return neural_kernel_models.run_rbf_svm_ordinal(
                cfg_run, profile, cache_l1, cache_l2,
                train_df=train_df, C=nk_ovr.get("svm_C"),
                feature_mask=feature_mask, seed=s_val, out_dir=None, save=False,
            )
        if model_name == "extratrees_ordinal":
            bag_ovr = (param_overrides or {}).get("bagging", {})
            return bagging_models.run_extratrees_ordinal(
                cfg_run, profile, cache_l1, cache_l2,
                train_df=train_df,
                min_samples_leaf=bag_ovr.get("min_samples_leaf"),
                feature_mask=feature_mask, seed=s_val, out_dir=None, save=False,
            )
        if model_name == "rf_multiclass":
            bag_ovr = (param_overrides or {}).get("bagging", {})
            return bagging_models.run_rf_multiclass(
                cfg_run, profile, cache_l1, cache_l2,
                train_df=train_df,
                min_samples_leaf=bag_ovr.get("min_samples_leaf"),
                feature_mask=feature_mask, seed=s_val, out_dir=None, save=False,
            )
        raise KeyError(f"Unsupported retrain model name: {model_name}")

    # Load baseline Layer-1 & Layer-2 caches
    cache_l1_active = _get_cache(active_w_lt713, active_dup_weight, "layer1")
    cache_l2_active = _get_cache(active_w_lt713, active_dup_weight, "layer2")

    # ------------------------------------------------------------------
    # Round A: w_lt713 & Duplicate Soft-Weighting
    # ------------------------------------------------------------------
    if "A" in run_rounds:
        t0 = time.perf_counter()
        triad_names = ["sparse_ordinal_logreg", "lgbm_ordinal", "catboost_multiclass"]
        triad_trials: list[dict[str, Any]] = []
        best_w = active_w_lt713
        best_triad_score = -1.0

        active_map = {r.name: r for r in active_results}
        for w_cand in (0.5, 0.75, 1.0):
            if abs(w_cand - active_w_lt713) < 1e-9 and abs(active_dup_weight - 1.0) < 1e-9:
                triad_res = [active_map[nm] for nm in triad_names if nm in active_map]
            else:
                c1 = _get_cache(w_cand, 1.0, "layer1")
                c2 = _get_cache(w_cand, 1.0, "layer2")
                triad_res = [
                    _retrain_named_model(nm, c1, c2)
                    for nm in triad_names
                    if nm in active_map
                ]
            if len(triad_res) < 2:
                continue
            _, _, t_gate = _evaluate_pool(
                ids_ge, y_ge, fzm_ge, triad_res, reg_lambda, n_meta_folds, n_trials_round, seed, target_eval_n
            )
            triad_trials.append({"w_lt713": w_cand, "dup_weight": 1.0, **t_gate})
            if t_gate["l1_mean_298"] > best_triad_score:
                best_triad_score = t_gate["l1_mean_298"]
                best_w = w_cand

        # Also test (best_w, dup_weight=0.5)
        best_pair = (best_w, 1.0)
        c1_dup = _get_cache(best_w, 0.5, "layer1")
        c2_dup = _get_cache(best_w, 0.5, "layer2")
        triad_dup = [
            _retrain_named_model(nm, c1_dup, c2_dup)
            for nm in triad_names
            if nm in active_map
        ]
        if len(triad_dup) >= 2:
            _, _, d_gate = _evaluate_pool(
                ids_ge, y_ge, fzm_ge, triad_dup, reg_lambda, n_meta_folds, n_trials_round, seed, target_eval_n
            )
            triad_trials.append({"w_lt713": best_w, "dup_weight": 0.5, **d_gate})
            if d_gate["l1_mean_298"] > best_triad_score + 1e-4:
                best_pair = (best_w, 0.5)

        if best_pair == (active_w_lt713, active_dup_weight):
            opt_log["rounds"].append(
                {
                    "round": "A",
                    "name": "w_lt713_and_dup_weight",
                    "status": "REJECTED",
                    "reason": "Default (0.5, 1.0) already optimal on representative triad",
                    "triad_trials": triad_trials,
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                }
            )
        else:
            cand_w, cand_d = best_pair
            c1_new = _get_cache(cand_w, cand_d, "layer1")
            c2_new = _get_cache(cand_w, cand_d, "layer2")
            retrain_targets = [
                r.name
                for r in active_results
                if r.name in {
                    "sparse_ordinal_logreg", "sparse_calibrated_svc", "sparse_ridge_nbsvm",
                    "catboost_multiclass",
                    "lgbm_ordinal", "lgbm_hurdle",
                    "xgb_multiclass", "xgb_ordinal",
                    "coral_mlp", "rbf_svm_ordinal",
                    "extratrees_ordinal", "rf_multiclass",
                }
            ]
            new_models = [_retrain_named_model(nm, c1_new, c2_new) for nm in retrain_targets]
            cand_pool = _replace_models_in_pool(active_results, new_models)
            cand_meta, cand_l2, cand_gate = _evaluate_pool(
                ids_ge, y_ge, fzm_ge, cand_pool, reg_lambda, n_meta_folds, n_trials_final, seed, target_eval_n
            )
            accepted, reason = check_accept_reject_gate(best_gate, cand_gate)
            if accepted:
                active_results = cand_pool
                active_w_lt713, active_dup_weight = cand_w, cand_d
                cache_l1_active, cache_l2_active = c1_new, c2_new
                best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
            opt_log["rounds"].append(
                {
                    "round": "A",
                    "name": "w_lt713_and_dup_weight",
                    "status": "ACCEPTED" if accepted else "REJECTED",
                    "reason": reason,
                    "candidate_pair": {"w_lt713": cand_w, "dup_weight": cand_d},
                    "triad_trials": triad_trials,
                    "candidate_gate": cand_gate,
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                }
            )

    # ------------------------------------------------------------------
    # Round B: Feature Pruning & Gain Importance Subset
    # ------------------------------------------------------------------
    if "B" in run_rounds:
        t0 = time.perf_counter()
        feat_names = list(cache_l1_active["feature_names"])
        n_feats = len(feat_names)
        imp = _compute_tree_gain_importance(
            cache_l1_active, y_all, seed=seed, n_jobs=min(profile.n_jobs, 8)
        )
        nonzero_feats = set(imp[imp > 0.0].index.tolist())
        top190_feats = set(imp.head(min(190, n_feats)).index.tolist())
        top160_feats = set(imp.head(min(160, n_feats)).index.tolist())

        subsets: dict[str, np.ndarray] = {}
        for label_s, keep_set in (
            ("nonzero_gain", nonzero_feats),
            ("top190_gain", top190_feats),
            ("top160_gain", top160_feats),
        ):
            mask = np.array([fn in keep_set for fn in feat_names], dtype=bool)
            if 20 <= int(np.sum(mask)) < n_feats:
                subsets[label_s] = mask

        best_b_label = None
        best_b_gate = best_gate
        best_b_meta = best_meta
        best_b_l2 = best_l2
        best_b_pool = active_results
        best_b_mask = None
        subset_logs: list[dict[str, Any]] = []

        pruned_targets = [
            r.name
            for r in active_results
            if r.name in {
                "lgbm_ordinal", "lgbm_hurdle",
                "xgb_multiclass", "xgb_ordinal",
                "coral_mlp",
            }
        ]
        for s_label, f_mask in subsets.items():
            upd = [
                _retrain_named_model(nm, cache_l1_active, cache_l2_active, feature_mask=f_mask)
                for nm in pruned_targets
            ]
            cand_pool = _replace_models_in_pool(active_results, upd)
            cand_meta, cand_l2, cand_gate = _evaluate_pool(
                ids_ge, y_ge, fzm_ge, cand_pool, reg_lambda, n_meta_folds, n_trials_round, seed, target_eval_n
            )
            acc, rsn = check_accept_reject_gate(best_gate, cand_gate)
            subset_logs.append(
                {
                    "subset": s_label,
                    "n_features": int(np.sum(f_mask)),
                    "accepted_vs_best": acc,
                    "reason": rsn,
                    **cand_gate,
                }
            )
            if acc and cand_gate["l1_mean_298"] > best_b_gate["l1_mean_298"]:
                best_b_label = s_label
                best_b_gate = cand_gate
                best_b_meta = cand_meta
                best_b_l2 = cand_l2
                best_b_pool = cand_pool
                best_b_mask = f_mask

        accepted_b = best_b_label is not None
        if accepted_b:
            if any(r.name == "catboost_multiclass" for r in active_results):
                cb_upd = _retrain_named_model(
                    "catboost_multiclass", cache_l1_active, cache_l2_active, feature_mask=best_b_mask
                )
                best_b_pool = _replace_models_in_pool(best_b_pool, [cb_upd])
            # Re-verify with full n_trials_final
            best_b_meta, best_b_l2, best_b_gate = _evaluate_pool(
                ids_ge, y_ge, fzm_ge, best_b_pool, reg_lambda, n_meta_folds, n_trials_final, seed, target_eval_n
            )
            accepted_b, reason_b = check_accept_reject_gate(best_gate, best_b_gate)
            if accepted_b:
                active_results = best_b_pool
                active_feature_mask = best_b_mask
                best_meta, best_l2, best_gate = best_b_meta, best_b_l2, best_b_gate
        else:
            reason_b = "REJECTED (no pruned subset beat baseline under gate)"

        opt_log["rounds"].append(
            {
                "round": "B",
                "name": "feature_pruning_gain",
                "status": "ACCEPTED" if accepted_b else "REJECTED",
                "reason": reason_b,
                "chosen_subset": best_b_label,
                "top10_gain_features": imp.head(10).to_dict(),
                "n_zero_gain_features": int(np.sum(imp <= 0.0)),
                "subset_trials": subset_logs,
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    # ------------------------------------------------------------------
    # Round C: Multi-Seed Bagging & Hyper-Regularization
    # ------------------------------------------------------------------
    if "C" in run_rounds:
        t0 = time.perf_counter()
        corrs = compute_prediction_correlation_matrix(active_results)
        top_diverse = select_diverse_top_families(
            active_results, corrs["mu_pearson"], max_families=4
        )
        # Map catboost_ordinal -> catboost_multiclass if selected so 3-seed bagging stays fast (~7 min vs 55 min)
        mapped_diverse = [
            "catboost_multiclass" if nm == "catboost_ordinal" else nm
            for nm in top_diverse
        ]
        retrainable_diverse = list(dict.fromkeys([
            nm
            for nm in mapped_diverse
            if nm
            in {
                "sparse_ordinal_logreg",
                "sparse_calibrated_svc",
                "sparse_ridge_nbsvm",
                "catboost_multiclass",
                "lgbm_ordinal",
                "lgbm_hurdle",
                "xgb_multiclass",
                "xgb_ordinal",
                "coral_mlp",
                "extratrees_ordinal",
                "rf_multiclass",
            }
        ]))
        hyper_reg_overrides = {
            "sparse_linear": {"logreg_C": 0.4},
            "catboost": {"l2_leaf_reg": 14.0},
            "lgbm": {"min_child_samples": 35, "reg_lambda": 8.0},
            "xgb": {"min_child_weight": 18, "reg_lambda": 10.0},
            "neural_kernel": {"mlp_dropout1": 0.45, "mlp_dropout2": 0.35},
            "bagging": {"min_samples_leaf": 7},
        }
        bag_seeds = [seed, seed + 101, seed + 202]
        bagged_models: list[ModelResult] = []
        for nm in retrainable_diverse:
            f_mask = (
                active_feature_mask
                if nm
                in {
                    "lgbm_ordinal", "lgbm_hurdle",
                    "xgb_multiclass", "xgb_ordinal",
                    "catboost_multiclass", "catboost_ordinal",
                    "coral_mlp",
                }
                else None
            )
            seed_runs = [
                _retrain_named_model(
                    nm,
                    cache_l1_active,
                    cache_l2_active,
                    feature_mask=f_mask,
                    seed_override=s_i,
                    param_overrides=hyper_reg_overrides,
                )
                for s_i in bag_seeds
            ]
            avg_oof_p1 = np.mean([r.oof_probs_l1 for r in seed_runs], axis=0)
            avg_oof_pw1 = np.mean([r.oof_p_worth_l1 for r in seed_runs], axis=0)
            avg_oof_mu1 = np.mean([r.oof_mu_gain_l1 for r in seed_runs], axis=0)
            avg_test_p1 = np.mean([r.test_probs_l1 for r in seed_runs], axis=0)
            avg_test_pw1 = np.mean([r.test_p_worth_l1 for r in seed_runs], axis=0)
            avg_test_mu1 = np.mean([r.test_mu_gain_l1 for r in seed_runs], axis=0)
            avg_oof_p2 = np.mean([r.oof_probs_l2 for r in seed_runs], axis=0)
            avg_oof_pw2 = np.mean([r.oof_p_worth_l2 for r in seed_runs], axis=0)
            avg_oof_mu2 = np.mean([r.oof_mu_gain_l2 for r in seed_runs], axis=0)

            use_ovr = bool(
                nm in {"lgbm_hurdle", "sparse_ridge_nbsvm"}
            )
            m_l1 = evaluate_model_predictions(
                ids_ge, y_ge, fzm_ge, avg_oof_p1, avg_oof_pw1, avg_oof_mu1,
                n_trials=n_trials_round, seed=seed, use_overrides=use_ovr, target_eval_n=target_eval_n,
            )
            m_l2 = evaluate_model_predictions(
                ids_ge, y_ge, fzm_ge, avg_oof_p2, avg_oof_pw2, avg_oof_mu2,
                n_trials=n_trials_round, seed=seed, use_overrides=use_ovr, target_eval_n=target_eval_n,
            )
            ref = seed_runs[0]
            bagged_models.append(
                ModelResult(
                    name=ref.name,
                    family=ref.family,
                    formulation=f"{ref.formulation}_bag3_hyperreg",
                    oof_probs_l1=avg_oof_p1,
                    oof_p_worth_l1=avg_oof_pw1,
                    oof_mu_gain_l1=avg_oof_mu1,
                    test_probs_l1=avg_test_p1,
                    test_p_worth_l1=avg_test_pw1,
                    test_mu_gain_l1=avg_test_mu1,
                    oof_probs_l2=avg_oof_p2,
                    oof_p_worth_l2=avg_oof_pw2,
                    oof_mu_gain_l2=avg_oof_mu2,
                    metrics_l1=m_l1,
                    metrics_l2=m_l2,
                    wall_seconds=float(sum(r.wall_seconds for r in seed_runs)),
                    peak_rss_mb=float(max(r.peak_rss_mb for r in seed_runs)),
                    params={"bag_seeds": bag_seeds, "hyper_reg": hyper_reg_overrides},
                )
            )

        if bagged_models:
            cand_pool = _replace_models_in_pool(active_results, bagged_models)
            cand_meta, cand_l2, cand_gate = _evaluate_pool(
                ids_ge, y_ge, fzm_ge, cand_pool, reg_lambda, n_meta_folds, n_trials_final, seed, target_eval_n
            )
            accepted_c, reason_c = check_accept_reject_gate(best_gate, cand_gate)
            if accepted_c:
                active_results = cand_pool
                best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
        else:
            cand_gate = {}
            accepted_c, reason_c = False, "REJECTED (no retrainable diverse models found)"

        opt_log["rounds"].append(
            {
                "round": "C",
                "name": "multiseed_bagging_hyperreg",
                "status": "ACCEPTED" if accepted_c else "REJECTED",
                "reason": reason_c,
                "selected_diverse_models": top_diverse,
                "retrained_models": retrainable_diverse,
                "candidate_gate": cand_gate,
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    # ------------------------------------------------------------------
    # Round D: Cautious Transductive Soft Pseudo-Labeling
    # ------------------------------------------------------------------
    if "D" in run_rounds:
        t0 = time.perf_counter()
        pseudo_info = _run_round_d_pseudo_labeling(
            cfg=cfg,
            profile=profile,
            s2=s2,
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            cache_l1=cache_l1_active,
            cache_l2=cache_l2_active,
            active_results=active_results,
            best_meta=best_meta,
            best_gate=best_gate,
            feature_mask=active_feature_mask,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            reg_lambda=reg_lambda,
            n_meta_folds=n_meta_folds,
            n_trials_final=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
        )
        if pseudo_info["accepted"]:
            active_results = pseudo_info["cand_pool"]
            best_meta = pseudo_info["cand_meta"]
            best_l2 = pseudo_info["cand_l2"]
            best_gate = pseudo_info["cand_gate"]

        opt_log["rounds"].append(
            {
                "round": "D",
                "name": "transductive_soft_pseudo_labeling",
                "status": "ACCEPTED" if pseudo_info["accepted"] else "REJECTED",
                "reason": pseudo_info["reason"],
                "inner_validation": pseudo_info["inner_validation"],
                "test_pseudo_counts": pseudo_info.get("test_pseudo_counts", {}),
                "candidate_gate": pseudo_info.get("cand_gate", {}),
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    # Persist winning/refined models under artifacts/session2/models_refined (never clobbering raw base if rejected, or save active pool)
    refined_dir = Path(s2["artifacts_s2_dir"]) / "models_final"
    for r in active_results:
        save_model_result(r, refined_dir)

    return _save_final_artifacts(
        cfg=cfg,
        s2=s2,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        active_results=active_results,
        final_meta=best_meta,
        final_l2=best_l2,
        final_gate=best_gate,
        opt_log=opt_log,
    )


def _run_round_d_pseudo_labeling(
    *,
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    s2: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    active_results: list[ModelResult],
    best_meta: dict[str, Any],
    best_gate: dict[str, float],
    feature_mask: np.ndarray | None,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    reg_lambda: float,
    n_meta_folds: int,
    n_trials_final: int,
    seed: int,
    target_eval_n: int,
) -> dict[str, Any]:
    """Validate soft pseudo-labeling on inner unlabeled train splits before touching test."""
    from catboost import Pool
    from scipy import sparse as sp_sparse
    from sklearn.model_selection import StratifiedShuffleSplit
    from src.features.nested_oof_cache import get_fold_dense_matrices
    from src.models import catboost_models
    from src.models.base import (
        evaluate_model_predictions,
        inner_train_val_split,
        save_all_oof_test_eval_helper,
    )
    from src.models.baseline_linear import SparseOrdinalLinearBaseline
    from src.models.sparse_linear import build_session2_sparse_matrices
    from src.optimization.cv_splitter import FoldSplit

    w_pseudo = 0.25
    p1_thresh = 0.92
    p5_thresh = 0.70

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    splits_l1 = [
        FoldSplit(
            repeat_idx=int(f["repeat_idx"]),
            fold_idx=int(f["fold_idx"]),
            train_idx=np.asarray(f["train_idx"], dtype=np.int64),
            val_idx=np.asarray(f["val_idx"], dtype=np.int64),
            train_weights=np.asarray(f["train_weights"], dtype=np.float32),
        )
        for f in cache_l1["folds"]
    ]
    splits_l2 = [
        FoldSplit(
            repeat_idx=int(f["repeat_idx"]),
            fold_idx=int(f["fold_idx"]),
            train_idx=np.asarray(f["train_idx"], dtype=np.int64),
            val_idx=np.asarray(f["val_idx"], dtype=np.int64),
            train_weights=np.asarray(f["train_weights"], dtype=np.float32),
        )
        for f in cache_l2["folds"]
    ]

    x_sp_tr, x_sp_te, _ = build_session2_sparse_matrices(train_df, test_df, doi_train_df, None, cfg=cfg)

    # 1) Honest inner unlabeled validation simulation on repeat 0 (first 5 folds cover all 1,781 ge713 rows)
    n_inner_folds = min(5, len(splits_l1))
    sup_val_probs_list: list[np.ndarray] = []
    pseudo_val_probs_list: list[np.ndarray] = []
    val_idx_list: list[np.ndarray] = []
    inner_pseudo_counts: list[int] = []

    logreg_c = float(s2.get("models", {}).get("sparse_linear", {}).get("logreg_C", 0.5))

    for k in range(n_inner_folds):
        sp = splits_l1[k]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + k)
        rel_lab, rel_unlab = next(sss.split(sp.train_idx, y_all[sp.train_idx]))
        lab_idx = sp.train_idx[rel_lab]
        lab_w = sp.train_weights[rel_lab]
        unlab_idx = sp.train_idx[rel_unlab]

        m_sup = SparseOrdinalLinearBaseline(C=logreg_c, max_iter=1000, seed=seed + k)
        m_sup.fit(x_sp_tr[lab_idx], y_all[lab_idx], sample_weight=lab_w)
        p_val_sup = m_sup.predict_proba(x_sp_tr[sp.val_idx])
        p_unlab = m_sup.predict_proba(x_sp_tr[unlab_idx])

        sel_1 = p_unlab[:, 0] > p1_thresh
        sel_5 = p_unlab[:, 4] > p5_thresh
        sel_mask = sel_1 | sel_5
        inner_pseudo_counts.append(int(np.sum(sel_mask)))

        if np.any(sel_mask):
            pseudo_idx = unlab_idx[sel_mask]
            pseudo_y = np.where(sel_1[sel_mask], 1, 5).astype(np.int64)
            pseudo_w = np.full(len(pseudo_idx), w_pseudo, dtype=np.float32)

            comb_x = x_sp_tr[np.concatenate([lab_idx, pseudo_idx])]
            comb_y = np.concatenate([y_all[lab_idx], pseudo_y])
            comb_w = np.concatenate([lab_w, pseudo_w])

            m_ps = SparseOrdinalLinearBaseline(C=logreg_c, max_iter=1000, seed=seed + k)
            m_ps.fit(comb_x, comb_y, sample_weight=comb_w)
            p_val_ps = m_ps.predict_proba(x_sp_tr[sp.val_idx])
        else:
            p_val_ps = p_val_sup.copy()

        val_idx_list.append(sp.val_idx)
        sup_val_probs_list.append(p_val_sup)
        pseudo_val_probs_list.append(p_val_ps)

    # Aggregate repeat 0 inner validation across all 1,781 rows
    sup_oof = np.zeros((len(train_df), 5), dtype=np.float64)
    ps_oof = np.zeros((len(train_df), 5), dtype=np.float64)
    cnt = np.zeros(len(train_df), dtype=np.int64)
    for va_idx, p_s, p_p in zip(val_idx_list, sup_val_probs_list, pseudo_val_probs_list):
        sup_oof[va_idx] += p_s
        ps_oof[va_idx] += p_p
        cnt[va_idx] += 1
    ge_mask = (ids_all >= int(getattr(cfg, "id_threshold", 713))) & (cnt > 0)
    sup_ge = sup_oof[ge_mask] / cnt[ge_mask, None]
    ps_ge = ps_oof[ge_mask] / cnt[ge_mask, None]

    m_sup_inner = evaluate_model_predictions(
        ids_ge, y_ge, fzm_ge, sup_ge, n_trials=min(400, n_trials_final), seed=seed, target_eval_n=target_eval_n
    )
    m_ps_inner = evaluate_model_predictions(
        ids_ge, y_ge, fzm_ge, ps_ge, n_trials=min(400, n_trials_final), seed=seed, target_eval_n=target_eval_n
    )
    inner_val_summary = {
        "mean_inner_pseudo_selected": float(np.mean(inner_pseudo_counts)),
        "sup_mean_298": float(m_sup_inner["mean_298"]),
        "pseudo_mean_298": float(m_ps_inner["mean_298"]),
        "sup_logloss_cal": float(m_sup_inner["logloss_cal"]),
        "pseudo_logloss_cal": float(m_ps_inner["logloss_cal"]),
    }

    if (
        m_ps_inner["mean_298"] <= m_sup_inner["mean_298"] + 1e-4
        or m_ps_inner["logloss_cal"] > m_sup_inner["logloss_cal"] + 0.002
    ):
        return {
            "accepted": False,
            "reason": (
                f"REJECTED at inner unlabeled validation "
                f"(mean_298 {m_sup_inner['mean_298']:.5f}->{m_ps_inner['mean_298']:.5f}, "
                f"logloss {m_sup_inner['logloss_cal']:.5f}->{m_ps_inner['logloss_cal']:.5f})"
            ),
            "inner_validation": inner_val_summary,
        }

    # 2) Inner validation passed -> select high-confidence test pseudo-labels from current ensemble
    blender = DirichletSimplexBlender()
    ens_test_probs = _apply_temperature(
        blender.blend_probs([r.test_probs_l1 for r in active_results], weights=best_meta["weights_probs_vec"]),
        float(best_meta["temperature"]),
    )
    test_fzm = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )
    sel_t1 = (~test_fzm) & (ens_test_probs[:, 0] > p1_thresh)
    sel_t5 = (~test_fzm) & (ens_test_probs[:, 4] > p5_thresh)
    sel_t = sel_t1 | sel_t5
    n_t1 = int(np.sum(sel_t1))
    n_t5 = int(np.sum(sel_t5))
    test_pseudo_counts = {"n_class1": n_t1, "n_class5": n_t5, "total": int(np.sum(sel_t))}

    if int(np.sum(sel_t)) == 0:
        return {
            "accepted": False,
            "reason": "REJECTED (0 high-confidence test rows met P(y=1)>0.92 or P(y=5)>0.70)",
            "inner_validation": inner_val_summary,
            "test_pseudo_counts": test_pseudo_counts,
        }

    from scipy import sparse as sp_sparse

    pseudo_test_idx = np.flatnonzero(sel_t)
    pseudo_test_y = np.where(sel_t1[pseudo_test_idx], 1, 5).astype(np.int64)
    pseudo_test_w = np.full(len(pseudo_test_idx), w_pseudo, dtype=np.float32)

    # Retrain sparse_ordinal_logreg with train + high-conf test pseudo-labels
    def _run_pseudo_sparse(splits_list: list[Any], is_l1: bool) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        va_idx_l, va_pr_l, te_pr_l = [], [], []
        for sp in splits_list:
            x_comb = sp_sparse.vstack([x_sp_tr[sp.train_idx], x_sp_te[pseudo_test_idx]], format="csr")
            y_comb = np.concatenate([y_all[sp.train_idx], pseudo_test_y])
            w_comb = np.concatenate([sp.train_weights, pseudo_test_w])
            clf = SparseOrdinalLinearBaseline(C=logreg_c, max_iter=1000, seed=seed)
            clf.fit(x_comb, y_comb, sample_weight=w_comb)
            va_idx_l.append(sp.val_idx)
            va_pr_l.append(clf.predict_proba(x_sp_tr[sp.val_idx]))
            if is_l1:
                te_pr_l.append(clf.predict_proba(x_sp_te))
        return va_idx_l, va_pr_l, te_pr_l

    l1_vi, l1_vp, l1_tp = _run_pseudo_sparse(splits_l1, is_l1=True)
    l2_vi, l2_vp, _ = _run_pseudo_sparse(splits_l2, is_l1=False)
    pseudo_sparse_res = save_all_oof_test_eval_helper(
        name="sparse_ordinal_logreg",
        family="sparse_linear",
        formulation="4_threshold_ordinal_pseudo",
        train_df=train_df,
        id_threshold=int(getattr(cfg, "id_threshold", 713)),
        l1_val_idx=l1_vi,
        l1_val_probs=l1_vp,
        l1_test_probs=l1_tp,
        l2_val_idx=l2_vi,
        l2_val_probs=l2_vp,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
    )

    # Retrain catboost_multiclass with train + high-conf test pseudo-labels
    doi_test_path = cfg.artifacts_dir / "doi_forensics_test.parquet"
    doi_test_df = pd.read_parquet(doi_test_path) if doi_test_path.exists() else None
    cb_cfg = dict(s2.get("models", {}).get("catboost", {}) or {})
    task_type = str(profile.catboost_task_type)
    tc_train, tc_test = catboost_models._prepare_tc_frames(cfg, train_df, test_df, doi_train_df, doi_test_df)

    def _run_pseudo_cb(cache_obj: dict[str, Any], is_l1: bool) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        va_idx_l, va_pr_l, te_pr_l = [], [], []
        for k, fold in enumerate(cache_obj["folds"]):
            tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
            va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
            tr_w = np.asarray(fold["train_weights"], dtype=np.float32)

            x_tr, x_va, x_te, d_cols = get_fold_dense_matrices(cache_obj, k, feature_mask=feature_mask)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, tr_w, y_all, ids_all,
                id_threshold=int(getattr(cfg, "id_threshold", 713)),
                val_frac=float(s2.get("inner_val_frac", 0.15)),
                seed=seed + k,
            )
            df_tr_in = catboost_models._assemble_cb_df(tc_train.iloc[tr_idx[sub_tr_pos]], x_tr[sub_tr_pos], d_cols)
            df_ps_in = catboost_models._assemble_cb_df(tc_test.iloc[pseudo_test_idx], x_te[pseudo_test_idx], d_cols)
            df_fit = pd.concat([df_tr_in, df_ps_in], axis=0, ignore_index=True)
            y_fit = np.concatenate([y_all[tr_idx[sub_tr_pos]], pseudo_test_y]) - 1
            w_fit = np.concatenate([sub_tr_w, pseudo_test_w])

            df_eval = catboost_models._assemble_cb_df(tc_train.iloc[tr_idx[sub_va_pos]], x_tr[sub_va_pos], d_cols)
            y_eval_in = y_all[tr_idx[sub_va_pos]] - 1
            df_va = catboost_models._assemble_cb_df(tc_train.iloc[va_idx], x_va, d_cols)

            pool_fit = Pool(
                df_fit, label=y_fit, weight=w_fit,
                cat_features=catboost_models._CAT_COLS, text_features=catboost_models._TEXT_COLS,
            )
            pool_eval = Pool(
                df_eval, label=y_eval_in,
                cat_features=catboost_models._CAT_COLS, text_features=catboost_models._TEXT_COLS,
            )
            pool_va = Pool(
                df_va, cat_features=catboost_models._CAT_COLS, text_features=catboost_models._TEXT_COLS,
            )

            cb_params = {
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "depth": int(cb_cfg.get("depth", 5)),
                "l2_leaf_reg": float(cb_cfg.get("l2_leaf_reg", 10.0)),
                "learning_rate": float(cb_cfg.get("learning_rate", 0.04)),
                "iterations": int(cb_cfg.get("iterations", 900)),
                "early_stopping_rounds": int(cb_cfg.get("early_stopping_rounds", 80)),
                "random_seed": seed + k,
                "allow_writing_files": False,
            }
            if task_type == "CPU":
                cb_params["thread_count"] = int(profile.n_jobs)
            cb = catboost_models._fit_cb_classifier(pool_fit, pool_eval, cb_params, task_type=task_type)
            p_va = np.clip(cb.predict_proba(pool_va), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            va_idx_l.append(va_idx)
            va_pr_l.append(p_va)
            if is_l1:
                df_te = catboost_models._assemble_cb_df(tc_test, x_te, d_cols)
                pool_te = Pool(
                    df_te, cat_features=catboost_models._CAT_COLS, text_features=catboost_models._TEXT_COLS,
                )
                p_te = np.clip(cb.predict_proba(pool_te), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                te_pr_l.append(p_te)
        return va_idx_l, va_pr_l, te_pr_l

    cb_l1_vi, cb_l1_vp, cb_l1_tp = _run_pseudo_cb(cache_l1, is_l1=True)
    cb_l2_vi, cb_l2_vp, _ = _run_pseudo_cb(cache_l2, is_l1=False)
    pseudo_cb_res = save_all_oof_test_eval_helper(
        name="catboost_multiclass",
        family="catboost",
        formulation="multiclass_text_cat_pseudo",
        train_df=train_df,
        id_threshold=int(getattr(cfg, "id_threshold", 713)),
        l1_val_idx=cb_l1_vi,
        l1_val_probs=cb_l1_vp,
        l1_test_probs=cb_l1_tp,
        l2_val_idx=cb_l2_vi,
        l2_val_probs=cb_l2_vp,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
    )

    cand_pool = _replace_models_in_pool(active_results, [pseudo_sparse_res, pseudo_cb_res])
    cand_meta, cand_l2, cand_gate = _evaluate_pool(
        ids_ge, y_ge, fzm_ge, cand_pool, reg_lambda, n_meta_folds, n_trials_final, seed, target_eval_n
    )
    accepted, reason = check_accept_reject_gate(best_gate, cand_gate)
    return {
        "accepted": accepted,
        "reason": reason,
        "inner_validation": inner_val_summary,
        "test_pseudo_counts": test_pseudo_counts,
        "cand_pool": cand_pool,
        "cand_meta": cand_meta,
        "cand_l2": cand_l2,
        "cand_gate": cand_gate,
    }


def load_all_saved_model_results(models_dir: str | Path) -> list[ModelResult]:
    """Load all persisted ModelResult pairs (<name>.npz + <name>.json) in sorted order."""
    from src.models.base import load_model_result

    m_dir = Path(models_dir)
    if not m_dir.exists():
        raise FileNotFoundError(f"Models directory does not exist: {m_dir}")
    names = sorted(
        p.stem for p in m_dir.glob("*.json") if (m_dir / f"{p.stem}.npz").exists()
    )
    if not names:
        raise FileNotFoundError(f"No saved ModelResult pairs found in {m_dir}")
    return [load_model_result(nm, m_dir) for nm in names]


def rebuild_final_artifacts_from_saved(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    s2_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically rebuild Session 2 ensemble artifacts and submissions from saved models."""
    from src.models.base import load_session2_settings

    _ = profile  # Reserved for consistent signature across callers
    s2 = s2_settings or load_session2_settings(cfg)
    artifacts_s2_dir = Path(s2["artifacts_s2_dir"])
    models_final_dir = artifacts_s2_dir / "models_final"
    load_dir = models_final_dir if models_final_dir.exists() else Path(s2["models_dir"])
    active_results = load_all_saved_model_results(load_dir)

    id_threshold = int(getattr(cfg, "id_threshold", 713))
    train_clean_p = cfg.artifacts_dir / "train_clean.parquet"
    test_clean_p = cfg.artifacts_dir / "test_clean.parquet"
    if train_clean_p.exists() and test_clean_p.exists():
        train_df = pd.read_parquet(train_clean_p)
        test_df = pd.read_parquet(test_clean_p)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_train_p = cfg.artifacts_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_train_p) if doi_train_p.exists() else None

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    reg_lambda = float(s2.get("blending_reg_lambda", 0.05))
    n_meta_folds = int((s2.get("raw", {}).get("blending", {}) or {}).get("n_meta_folds", 5))
    n_trials_final = int(getattr(cfg, "n_sim_trials", 1000))
    seed = int(getattr(cfg, "seed", 42))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))

    final_meta, final_l2, final_gate = _evaluate_pool(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=active_results,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
    )

    opt_log_path = artifacts_s2_dir / "optimization_log.json"
    if opt_log_path.exists():
        opt_log = json.loads(opt_log_path.read_text(encoding="utf-8"))
    else:
        opt_log = {
            "baseline": {
                "name": "Saved-Pool",
                "w_lt713": float(s2.get("w_lt713", 0.5)),
                "dup_weight": float(s2.get("dup_weight", 1.0)),
                "gate_metrics": final_gate,
                "winning_channel_mode": final_meta["winning_channel_mode"],
                "temperature": final_meta["temperature"],
                "weights_probs": final_meta["weights_probs"],
            },
            "rounds": [],
        }

    return _save_final_artifacts(
        cfg=cfg,
        s2=s2,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        active_results=active_results,
        final_meta=final_meta,
        final_l2=final_l2,
        final_gate=final_gate,
        opt_log=opt_log,
    )


# ==============================================================================
# Session 4: 8-Family Multi-View Ensembling & 5-Round Optimization Pipeline
# ==============================================================================


def load_session4_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 4 YAML settings extending load_session2_settings with Session 4 paths."""
    from src.models.base import load_session2_settings

    target_cfg_path = config_path if config_path is not None else "configs/session4.yaml"
    base = load_session2_settings(cfg, config_path=target_cfg_path)
    root = Path(base["project_root"])
    raw = dict(base.get("raw", {}) or {})
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    artifacts_s3_dir = _res("artifacts_s3_dir", "artifacts/session3")
    artifacts_s4_dir = _res("artifacts_s4_dir", "artifacts/session4")
    models_s4_dir = _res("models_s4_dir", "artifacts/session4/models")
    models_s4_final_dir = _res("models_s4_final_dir", "artifacts/session4/models_final")
    embeddings_dir = _res("embeddings_dir", "artifacts/session3/embeddings")
    s2_primary_archive_path = _res(
        "s2_primary_archive_path", "submissions/archive/session2_primary_063234.csv"
    )
    s2_hedge_archive_path = _res(
        "s2_hedge_archive_path", "submissions/archive/session2_hedge_063457.csv"
    )

    blending_cfg = dict(raw.get("blending", {}) or {})
    opt_s4_cfg = dict(raw.get("optimization_s4", {}) or {})

    return {
        **base,
        "artifacts_s3_dir": artifacts_s3_dir,
        "artifacts_s4_dir": artifacts_s4_dir,
        "models_dir": models_s4_dir,
        "models_s4_dir": models_s4_dir,
        "models_s4_final_dir": models_s4_final_dir,
        "embeddings_dir": embeddings_dir,
        "s2_primary_archive_path": s2_primary_archive_path,
        "s2_hedge_archive_path": s2_hedge_archive_path,
        "blending": blending_cfg,
        "optimization_s4": opt_s4_cfg,
    }


def _evaluate_pool_s4(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    force_zero_ge: np.ndarray,
    venues_ge: np.ndarray,
    results: Sequence[ModelResult],
    *,
    reg_lambda: float,
    n_meta_folds: int,
    n_trials: int,
    seed: int,
    target_eval_n: int,
    mu_loss: str = "huber_rank",
    require_both_mean_and_p10: bool = True,
    try_logit_stacking: bool = True,
    logit_stacker_Cs: Sequence[float] = (0.005, 0.02, 0.05, 0.15),
    logit_stacker_ridge_alphas: Sequence[float] = (10.0, 50.0, 200.0),
    venue_prior_lambda: float | None = None,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Run Session 4 Nested Meta-CV + Layer-2 Author-GroupKFold + Inter-family Correlation."""
    sorted_results = sorted(results, key=lambda r: str(r.name))
    meta = evaluate_nested_meta_cv(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        require_both_mean_and_p10=require_both_mean_and_p10,
        mu_loss=mu_loss,
        try_logit_stacking=try_logit_stacking,
        logit_stacker_Cs=logit_stacker_Cs,
        logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
        venue_labels=venues_ge,
        venue_prior_lambda=venue_prior_lambda,
    )
    l2_stats = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=meta["post_primary"],
        meta_strategy=meta["meta_strategy"],
        logit_stacker=meta.get("logit_stacker"),
        venue_aligner=meta.get("venue_aligner"),
        venue_labels=venues_ge,
    )
    hedge_strategy = str(meta.get("hedge_strategy", meta["meta_strategy"]))
    hedge_use_ovr = bool(
        meta.get("hedge_use_overrides", meta.get("hedge_channel_mode", "prob_derived") == "override_decoupled")
    )
    hedge_post = meta["post_hedge"]
    hedge_stacker = None if hedge_strategy == "l1_simplex" else meta.get("logit_stacker")
    hedge_venue_aligner = (
        meta.get("simplex_venue_aligner")
        if (hedge_strategy == "l1_simplex" and meta["meta_strategy"] != "l1_simplex")
        else meta.get("venue_aligner")
    )
    l2_hedge_stats = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=float(hedge_post.temperature_),
        use_overrides=hedge_use_ovr,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=hedge_post,
        meta_strategy=hedge_strategy,
        logit_stacker=hedge_stacker,
        venue_aligner=hedge_venue_aligner,
        venue_labels=venues_ge,
    )
    meta["layer2_hedge"] = l2_hedge_stats
    corrs = compute_prediction_correlation_matrix(sorted_results)
    mean_corr_all, mean_corr_inter = compute_inter_family_correlation_stats(
        sorted_results, corrs["mu_pearson"]
    )
    gate_summary = {
        "l1_mean_298": float(meta["nested_primary"]["mean_298"]),
        "l1_std_298": float(meta["nested_primary"]["std_298"]),
        "l1_p10_298": float(meta["nested_primary"]["p10_298"]),
        "l1_Q": float(meta["nested_primary"]["mean_Q"]),
        "l1_R": float(meta["nested_primary"]["mean_R"]),
        "l1_kept_pct": float(meta["nested_primary"]["mean_kept_pct"]),
        "l1_auc": float(meta["nested_primary"]["binary_auc"]),
        "l1_rho": float(meta["nested_primary"]["spearman_rho"]),
        "l1_logloss_cal": float(meta["nested_primary"]["logloss_cal"]),
        "l1_binary_logloss": float(meta["nested_primary"]["binary_logloss"]),
        "l2_mean_298": float(l2_stats["mean_298"]),
        "l2_p10_298": float(l2_stats["p10_298"]),
        "l2_auc": float(l2_stats["binary_auc"]),
        "l2_rho": float(l2_stats["spearman_rho"]),
        "l2_logloss_cal": float(l2_stats["logloss_cal"]),
        "l2_binary_logloss": float(l2_stats["binary_logloss"]),
        "mean_corr_overall": float(mean_corr_all),
        "mean_corr_inter_family": float(mean_corr_inter),
    }
    return meta, l2_stats, gate_summary


def _compute_s4_test_predictions(
    active_results: Sequence[ModelResult],
    final_meta: dict[str, Any],
    test_df: pd.DataFrame,
    reg_lambda: float,
    target_eval_n: int,
) -> dict[str, Any]:
    """Deterministically compute calibrated test probs, channels, and primary/hedge priorities."""
    blender = DirichletSimplexBlender(reg_lambda=reg_lambda)
    test_probs_list = [np.asarray(r.test_probs_l1, dtype=np.float64) for r in active_results]
    test_p_list = [np.asarray(r.test_p_worth_l1, dtype=np.float64) for r in active_results]
    test_mu_list = [np.asarray(r.test_mu_gain_l1, dtype=np.float64) for r in active_results]

    simplex_probs = blender.blend_probs(test_probs_list, weights=final_meta["weights_probs_vec"])
    simplex_p, simplex_mu = blender.blend_channels(
        test_p_list,
        test_mu_list,
        weights_p=final_meta["weights_p_vec"],
        weights_mu=final_meta["weights_mu_vec"],
    )

    meta_strategy = str(final_meta.get("meta_strategy", "l1_simplex"))
    stacker = final_meta.get("logit_stacker")
    if stacker is not None and meta_strategy != "l1_simplex":
        stk_p5, stk_pw, stk_mu = stacker.predict(test_probs_list, test_p_list, test_mu_list)
        if meta_strategy == "l2_logit_stacker":
            test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = stk_p5, stk_pw, stk_mu
        else:
            raw_mix = 0.5 * simplex_probs + 0.5 * stk_p5
            test_probs_raw = raw_mix / np.sum(raw_mix, axis=1, keepdims=True)
            test_p_ovr_raw = 0.5 * simplex_p + 0.5 * stk_pw
            test_mu_ovr_raw = 0.5 * simplex_mu + 0.5 * stk_mu
    else:
        test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = simplex_probs, simplex_p, simplex_mu

    temperature = float(final_meta["temperature"])
    test_probs_cal = _apply_temperature(test_probs_raw, temperature)
    post_full_ovr = final_meta["post_full_ovr"]
    test_p_ovr_cal = post_full_ovr.calibrate_p_worth(test_p_ovr_raw)
    test_mu_ovr_cal = post_full_ovr.calibrate_mu_gain(test_mu_ovr_raw)

    venue_aligner = final_meta.get("venue_aligner")
    if venue_aligner is not None and "venue" in test_df.columns:
        test_venues = test_df["venue"].fillna("unknown").astype(str).to_numpy()
        test_probs_cal = venue_aligner.transform_probs(test_probs_cal, test_venues)
        test_p_ovr_cal = venue_aligner.transform_p_worth(test_p_ovr_cal, test_venues)

    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )

    post_ovr_eval = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post_ovr_eval.temperature_ = 1.0
    post_ovr_eval.temperature_probs_ = 1.0
    test_prio_ovr = post_ovr_eval.transform(
        test_probs_cal,
        p_worth_override=test_p_ovr_cal,
        mu_gain_override=test_mu_ovr_cal,
        force_zero_mask=fzm_test,
    )

    post_prob_eval = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
    post_prob_eval.temperature_ = 1.0
    post_prob_eval.temperature_probs_ = 1.0
    test_prio_prob = post_prob_eval.transform(
        test_probs_cal,
        force_zero_mask=fzm_test,
    )

    winning_mode = str(final_meta["winning_channel_mode"])
    hedge_mode = str(final_meta.get("hedge_channel_mode", "prob_derived"))
    hedge_strategy = str(final_meta.get("hedge_strategy", meta_strategy))

    if winning_mode == "override_decoupled":
        test_prio_primary = test_prio_ovr
        test_p_audit = test_p_ovr_cal
    else:
        test_prio_primary = test_prio_prob
        test_p_audit = np.clip(1.0 - test_probs_cal[:, 0], 0.0, 1.0)

    if hedge_strategy == "l1_simplex" and meta_strategy != "l1_simplex":
        post_hedge = final_meta["post_hedge"]
        hedge_probs_cal = _apply_temperature(simplex_probs, float(post_hedge.temperature_))
        hedge_p_cal = post_hedge.calibrate_p_worth(simplex_p)
        hedge_mu_cal = post_hedge.calibrate_mu_gain(simplex_mu)
        sx_aligner = final_meta.get("simplex_venue_aligner")
        if sx_aligner is not None and "venue" in test_df.columns:
            test_venues = test_df["venue"].fillna("unknown").astype(str).to_numpy()
            hedge_probs_cal = sx_aligner.transform_probs(hedge_probs_cal, test_venues)
            hedge_p_cal = sx_aligner.transform_p_worth(hedge_p_cal, test_venues)
        hedge_use_ovr = hedge_mode == "override_decoupled"
        post_hedge_eval = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=hedge_use_ovr
        )
        post_hedge_eval.temperature_ = 1.0
        post_hedge_eval.temperature_probs_ = 1.0
        test_prio_hedge = post_hedge_eval.transform(
            hedge_probs_cal,
            p_worth_override=hedge_p_cal if hedge_use_ovr else None,
            mu_gain_override=hedge_mu_cal if hedge_use_ovr else None,
            force_zero_mask=fzm_test,
        )
    elif hedge_mode == "override_decoupled":
        test_prio_hedge = test_prio_ovr
    else:
        test_prio_hedge = test_prio_prob

    return {
        "test_probs_raw": test_probs_raw,
        "test_probs_cal": test_probs_cal,
        "test_p_ovr_raw": test_p_ovr_raw,
        "test_mu_ovr_raw": test_mu_ovr_raw,
        "test_p_ovr_cal": test_p_ovr_cal,
        "test_mu_ovr_cal": test_mu_ovr_cal,
        "test_prio_primary": test_prio_primary,
        "test_prio_hedge": test_prio_hedge,
        "test_p_audit": test_p_audit,
        "fzm_test": fzm_test,
    }


def _save_final_artifacts_s4(
    cfg: ProjectConfig,
    s4: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    active_results: Sequence[ModelResult],
    final_meta: dict[str, Any],
    final_l2: dict[str, Any],
    final_gate: dict[str, float],
    opt_log: dict[str, Any],
) -> dict[str, Any]:
    """Persist all Session 4 artifacts, audit CSVs, models_final, and final submissions."""
    from src.models.base import save_model_result

    sorted_results = sorted(active_results, key=lambda r: str(r.name))
    artifacts_s4_dir = Path(s4["artifacts_s4_dir"])
    artifacts_s4_dir.mkdir(parents=True, exist_ok=True)
    models_s4_final_dir = Path(s4["models_s4_final_dir"])
    models_s4_final_dir.mkdir(parents=True, exist_ok=True)
    for old_f in list(models_s4_final_dir.glob("*.json")) + list(models_s4_final_dir.glob("*.npz")):
        old_f.unlink(missing_ok=True)
    for r in sorted_results:
        save_model_result(r, models_s4_final_dir)

    primary_sub_path = Path(s4["primary_sub_path"])
    hedge_sub_path = Path(s4["hedge_sub_path"])

    id_threshold = int(getattr(cfg, "id_threshold", 713))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    seed = int(getattr(cfg, "seed", 42))
    reg_lambda = float(s4.get("blending_reg_lambda", 0.05))

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)

    test_pred = _compute_s4_test_predictions(
        active_results=sorted_results,
        final_meta=final_meta,
        test_df=test_df,
        reg_lambda=reg_lambda,
        target_eval_n=target_eval_n,
    )
    test_prio_primary = test_pred["test_prio_primary"]
    test_prio_hedge = test_pred["test_prio_hedge"]
    fzm_test = test_pred["fzm_test"]

    expected_sub_ids = None
    if cfg.sample_sub_path.exists():
        sub_sample = pd.read_csv(cfg.sample_sub_path)
        if "id" in sub_sample.columns and len(sub_sample) == 596:
            expected_sub_ids = sub_sample["id"].to_numpy()

    if len(test_ids) == 596:
        write_submission_csv(test_ids, test_prio_primary, primary_sub_path, expected_ids=expected_sub_ids)
        write_submission_csv(test_ids, test_prio_hedge, hedge_sub_path, expected_ids=expected_sub_ids)
    else:
        _LOGGER.warning("Skipping 596-row submission CSV write because test_ids len=%d != 596.", len(test_ids))

    # Calibration & cutoff curves
    full_probs_raw = final_meta["predictions"]["full_oof_probs_raw"]
    full_probs_cal = final_meta["predictions"]["full_oof_probs_cal"]
    full_p_ovr = final_meta["predictions"]["full_oof_p_ovr"]
    full_mu_ovr = final_meta["predictions"]["full_oof_mu_ovr"]
    use_overrides = bool(final_meta["use_overrides"])

    cal_curve = compute_temperature_sensitivity_curve(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=full_probs_raw,
        force_zero_mask=fzm_ge,
        temps=(0.3, 0.5, 0.75, 0.90, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        n_trials=min(300, n_trials),
        seed=seed,
        p_worth_override=None,
        mu_gain_override=None,
        target_eval_n=target_eval_n,
        decoupled=False,
    )
    cal_curve.to_csv(artifacts_s4_dir / "calibration_curve.csv", index=False)

    cutoff_curve = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=full_probs_cal,
        force_zero_mask=fzm_ge,
        p_worth_override=full_p_ovr if use_overrides else None,
        mu_gain_override=full_mu_ovr if use_overrides else None,
        target_eval_n=target_eval_n,
    )
    cutoff_curve.to_csv(artifacts_s4_dir / "cutoff_tradeoff.csv", index=False)

    # Correlation matrices + inter-family stats
    corrs = compute_prediction_correlation_matrix(sorted_results)
    corrs["mu_pearson"].to_csv(artifacts_s4_dir / "correlation_matrix_mu.csv")
    corrs["p_pearson"].to_csv(artifacts_s4_dir / "correlation_matrix_p.csv")
    corrs["mu_spearman"].to_csv(artifacts_s4_dir / "correlation_matrix_mu_spearman.csv")
    corrs["p_spearman"].to_csv(artifacts_s4_dir / "correlation_matrix_p_spearman.csv")
    mean_corr_all, mean_corr_inter = compute_inter_family_correlation_stats(
        sorted_results, corrs["mu_pearson"]
    )

    # Nested OOF priorities (both primary & hedge) + error analysis + prior shift audit
    nested_probs_cal = final_meta["predictions"]["nested_oof_probs_cal"]
    nested_p_ovr = final_meta["predictions"]["nested_oof_p_ovr"]
    nested_mu_ovr = final_meta["predictions"]["nested_oof_mu_ovr"]

    post_oof_ovr = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post_oof_ovr.temperature_ = 1.0
    oof_prios_ovr = post_oof_ovr.transform(
        nested_probs_cal,
        p_worth_override=nested_p_ovr,
        mu_gain_override=nested_mu_ovr,
        force_zero_mask=fzm_ge,
    )
    post_oof_prob = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
    post_oof_prob.temperature_ = 1.0
    oof_prios_prob = post_oof_prob.transform(nested_probs_cal, force_zero_mask=fzm_ge)

    winning_mode = str(final_meta["winning_channel_mode"])
    hedge_mode = str(final_meta.get("hedge_channel_mode", "prob_derived"))
    oof_prios_primary = oof_prios_ovr if winning_mode == "override_decoupled" else oof_prios_prob
    oof_prios_hedge = oof_prios_ovr if hedge_mode == "override_decoupled" else oof_prios_prob

    p_oof_use = nested_p_ovr if use_overrides else np.clip(1.0 - nested_probs_cal[:, 0], 0.0, 1.0)
    mu_oof_use = nested_mu_ovr if use_overrides else (
        nested_probs_cal @ np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    )

    doi_ge_df = doi_train_df.loc[ge_mask] if doi_train_df is not None else None
    err_df = build_oof_error_analysis(
        train_ge_df=train_df.loc[ge_mask],
        doi_ge_df=doi_ge_df,
        y_ge=y_ge,
        priorities_ge=oof_prios_primary,
        p_worth_ge=p_oof_use,
        mu_gain_ge=mu_oof_use,
    )
    err_df.to_csv(artifacts_s4_dir / "oof_error_analysis.csv", index=False)

    prior_shift_df = compute_train_test_prior_shift_audit(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=p_oof_use,
        test_p_worth=test_pred["test_p_audit"],
        oof_prios=oof_prios_primary,
        test_prios=test_prio_primary,
    )
    prior_shift_df.to_csv(artifacts_s4_dir / "prior_shift_audit.csv", index=False)

    # Persist compressed OOF + Test predictions bundle
    np.savez_compressed(
        artifacts_s4_dir / "oof_and_test_predictions.npz",
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        nested_oof_probs_raw=final_meta["predictions"]["nested_oof_probs_raw"],
        nested_oof_probs_cal=nested_probs_cal,
        nested_oof_p_ovr=nested_p_ovr,
        nested_oof_mu_ovr=nested_mu_ovr,
        nested_oof_prios_primary=oof_prios_primary,
        nested_oof_prios_hedge=oof_prios_hedge,
        full_oof_probs_raw=full_probs_raw,
        full_oof_probs_cal=full_probs_cal,
        full_oof_p_ovr=full_p_ovr,
        full_oof_mu_ovr=full_mu_ovr,
        test_ids=test_ids,
        force_zero_test=fzm_test,
        test_probs_raw=test_pred["test_probs_raw"],
        test_probs_cal=test_pred["test_probs_cal"],
        test_p_ovr_cal=test_pred["test_p_ovr_cal"],
        test_mu_ovr_cal=test_pred["test_mu_ovr_cal"],
        test_prios_primary=test_prio_primary,
        test_prios_hedge=test_prio_hedge,
    )

    oracle_stats = (
        compute_oracle_ceiling(ids=ids_ge, y_true=y_ge, n_trials=n_trials, seed=seed)
        if len(ids_ge) >= 596
        else {}
    )

    w_probs = final_meta["weights_probs_vec"]
    w_p = final_meta["weights_p_vec"]
    w_mu = final_meta["weights_mu_vec"]

    model_rows = [
        {
            "name": r.name,
            "family": r.family,
            "formulation": r.formulation,
            "weight_probs": float(w_probs[i]),
            "weight_p": float(w_p[i]),
            "weight_mu": float(w_mu[i]),
            "l1_mean_298": float(r.metrics_l1.get("mean_298", 0.0)),
            "l1_std_298": float(r.metrics_l1.get("std_298", 0.0)),
            "l1_p10_298": float(r.metrics_l1.get("p10_298", 0.0)),
            "l1_mean_Q": float(r.metrics_l1.get("mean_Q", 0.0)),
            "l1_mean_R": float(r.metrics_l1.get("mean_R", 0.0)),
            "l1_kept_pct": float(r.metrics_l1.get("mean_kept_pct", 0.0)),
            "l1_auc": float(r.metrics_l1.get("binary_auc", 0.0)),
            "l1_rho": float(r.metrics_l1.get("spearman_rho", 0.0)),
            "l1_logloss_cal": float(r.metrics_l1.get("logloss_cal", 0.0)),
            "l2_mean_298": float(r.metrics_l2.get("mean_298", 0.0)),
            "l2_auc": float(r.metrics_l2.get("binary_auc", 0.0)),
            "l2_rho": float(r.metrics_l2.get("spearman_rho", 0.0)),
            "wall_seconds": float(r.wall_seconds),
            "peak_rss_mb": float(r.peak_rss_mb),
        }
        for i, r in enumerate(sorted_results)
    ]
    lb_df = pd.DataFrame(model_rows).sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    lb_df.to_csv(artifacts_s4_dir / "leaderboard_8families.csv", index=False)

    summary = {
        "session": "session4",
        "meta_strategy": final_meta["meta_strategy"],
        "hedge_strategy": final_meta.get("hedge_strategy", final_meta["meta_strategy"]),
        "meta_strategy_comparison": final_meta.get("meta_strategy_comparison", {}),
        "mu_loss": final_meta.get("mu_loss", "huber_rank"),
        "venue_prior_lambda": final_meta.get("venue_prior_lambda"),
        "winning_channel_mode": winning_mode,
        "hedge_channel_mode": hedge_mode,
        "use_overrides": use_overrides,
        "hedge_use_overrides": bool(final_meta.get("hedge_use_overrides", hedge_mode == "override_decoupled")),
        "temperature": float(final_meta["temperature"]),
        "meta_temperatures": final_meta["meta_temperatures"],
        "platt_p": final_meta["platt_p"],
        "affine_mu": final_meta["affine_mu"],
        "correlation_stats": {
            "mean_overall_offdiag_mu": float(mean_corr_all),
            "mean_inter_family_offdiag_mu": float(mean_corr_inter),
        },
        "weights_probs": final_meta["weights_probs"],
        "weights_p": final_meta["weights_p"],
        "weights_mu": final_meta["weights_mu"],
        "meta_weights_probs_mean": final_meta["meta_weights_probs_mean"],
        "meta_weights_probs_std": final_meta["meta_weights_probs_std"],
        "nested_primary": final_meta["nested_primary"],
        "nested_hedge": final_meta["nested_hedge"],
        "nested_prob_derived": final_meta["nested_prob_derived"],
        "nested_override_decoupled": final_meta["nested_override_decoupled"],
        "full_primary": final_meta["full_primary"],
        "full_hedge": final_meta["full_hedge"],
        "layer2_ensemble": final_l2,
        "layer2_hedge": final_meta.get("layer2_hedge", {}),
        "final_gate": final_gate,
        "oracle": oracle_stats,
        "models": model_rows,
        "submission_stats": {
            "primary_path": str(primary_sub_path),
            "hedge_path": str(hedge_sub_path),
            "primary_kept_count": int(np.sum(test_prio_primary > 0.0)),
            "primary_kept_pct": 100.0 * float(np.mean(test_prio_primary > 0.0)),
            "hedge_kept_count": int(np.sum(test_prio_hedge > 0.0)),
            "hedge_kept_pct": 100.0 * float(np.mean(test_prio_hedge > 0.0)),
            "non_paper_headers_zero": int(np.sum(test_prio_primary[fzm_test] == 0.0)),
            "non_paper_headers_total": int(np.sum(fzm_test)),
        },
        "rounds_summary": opt_log.get("rounds", []),
    }

    (artifacts_s4_dir / "optimization_log.json").write_text(
        json.dumps(opt_log, indent=2, default=str), encoding="utf-8"
    )
    (artifacts_s4_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def _prune_collinear_cols_fold(x_tr: np.ndarray, threshold: float = 0.96) -> np.ndarray:
    """Deterministically drop redundant columns with |corr| > threshold strictly on X_tr."""
    n_cols = x_tr.shape[1]
    if n_cols <= 1:
        return np.ones(n_cols, dtype=bool)
    std = np.std(x_tr, axis=0)
    keep = std > 1e-9
    if int(np.sum(keep)) <= 1:
        return keep
    x_sub = x_tr[:, keep].astype(np.float64)
    corr = np.corrcoef(x_sub, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    sub_idx = np.flatnonzero(keep)
    dropped = np.zeros(len(sub_idx), dtype=bool)
    for i in range(len(sub_idx)):
        if dropped[i]:
            continue
        hi = np.flatnonzero(np.abs(corr[i, i + 1 :]) > threshold)
        if len(hi) > 0:
            dropped[i + 1 + hi] = True
    out = np.zeros(n_cols, dtype=bool)
    out[sub_idx[~dropped]] = True
    return out


def _fit_fold_local_gbdt_subset(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s4: dict[str, Any],
    subset_mode: str,
    seed: int,
    n_trials_eval: int,
) -> list[ModelResult]:
    """Train lgbm_v2_ordinal + xgb_v2_multiclass with fold-local feature selection / pruning."""
    import lightgbm as lgb
    import xgboost as xgb
    from src.features.nested_oof_cache import get_fold_dense_matrices, load_session3_feature_views
    from src.models.base import inner_train_val_split, save_all_oof_test_eval_helper

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))

    lgb_cfg = dict(s4.get("models", {}).get("lgbm_v2", {}) or {})
    xgb_cfg = dict(s4.get("models", {}).get("xgb_v2", {}) or {})

    compact_names: list[str] | None = None
    if subset_mode == "view_compact_dense":
        views = load_session3_feature_views(cfg)
        compact_names = list(views.get("view_compact_dense", []))

    def _select_cols_fold(x_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, fold_k: int) -> np.ndarray:
        n_cols = x_tr.shape[1]
        if subset_mode == "view_compact_dense":
            return np.arange(n_cols, dtype=np.int64)
        top_k = 180 if subset_mode == "top_180" else 260
        keep_mask = _prune_collinear_cols_fold(x_tr, threshold=0.96)
        cand_idx = np.flatnonzero(keep_mask)
        if len(cand_idx) <= top_k:
            return cand_idx
        clf = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=19,
            max_depth=4,
            min_child_samples=30,
            colsample_bytree=0.6,
            subsample=0.8,
            subsample_freq=1,
            reg_lambda=6.0,
            random_state=seed + fold_k,
            n_jobs=min(int(profile.n_jobs), 8),
            verbose=-1,
        )
        clf.fit(x_tr[:, cand_idx], (y_tr > 1).astype(np.int64), sample_weight=w_tr)
        imp = clf.booster_.feature_importance(importance_type="gain")
        order = np.argsort(-imp, kind="mergesort")[:top_k]
        return np.sort(cand_idx[order])

    def _run_layer(cache_obj: dict[str, Any], is_l1: bool) -> dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]]:
        lgb_vi, lgb_vp, lgb_tp = [], [], []
        xgb_vi, xgb_vp, xgb_tp = [], [], []
        for k, fold in enumerate(cache_obj["folds"]):
            tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
            va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
            tr_w = np.asarray(fold["train_weights"], dtype=np.float32)

            x_tr, x_va, x_te, _ = get_fold_dense_matrices(cache_obj, k, feature_mask=compact_names)
            sel_cols = _select_cols_fold(x_tr, y_all[tr_idx], tr_w, k)
            x_tr_s, x_va_s, x_te_s = x_tr[:, sel_cols], x_va[:, sel_cols], x_te[:, sel_cols]

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, tr_w, y_all, ids_all,
                id_threshold=id_threshold, val_frac=inner_val_frac, seed=seed + k,
            )
            x_sub_tr, x_sub_va = x_tr_s[sub_tr_pos], x_tr_s[sub_va_pos]
            y_sub_tr, y_sub_va = y_all[tr_idx[sub_tr_pos]], y_all[tr_idx[sub_va_pos]]

            # 1) lgbm_v2_ordinal (4-threshold binary)
            p_gt_va = np.zeros((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.zeros((len(x_te_s), 4), dtype=np.float64)
            for t_idx, thr in enumerate((1, 2, 3, 4)):
                clf = lgb.LGBMClassifier(
                    num_leaves=int(lgb_cfg.get("num_leaves", 19)),
                    max_depth=int(lgb_cfg.get("max_depth", 4)),
                    min_child_samples=int(lgb_cfg.get("min_child_samples", 30)),
                    colsample_bytree=float(lgb_cfg.get("colsample_bytree", 0.50)),
                    subsample=float(lgb_cfg.get("subsample", 0.80)),
                    subsample_freq=int(lgb_cfg.get("subsample_freq", 1)),
                    extra_trees=bool(lgb_cfg.get("extra_trees", True)),
                    reg_alpha=float(lgb_cfg.get("reg_alpha", 1.5)),
                    reg_lambda=float(lgb_cfg.get("reg_lambda", 8.0)),
                    learning_rate=float(lgb_cfg.get("learning_rate", 0.03)),
                    n_estimators=int(lgb_cfg.get("n_estimators", 800)),
                    random_state=seed + k * 10 + t_idx,
                    n_jobs=min(int(profile.n_jobs), 8),
                    verbose=-1,
                )
                clf.fit(
                    x_sub_tr, (y_sub_tr > thr).astype(np.int64),
                    sample_weight=sub_tr_w,
                    eval_set=[(x_sub_va, (y_sub_va > thr).astype(np.int64))],
                    callbacks=[lgb.early_stopping(int(lgb_cfg.get("early_stopping_rounds", 65)), verbose=False)],
                )
                p_gt_va[:, t_idx] = clf.predict_proba(x_va_s)[:, 1]
                if is_l1:
                    p_gt_te[:, t_idx] = clf.predict_proba(x_te_s)[:, 1]
            from src.models.base import ordinal_gt_to_probs
            lgb_vi.append(va_idx)
            lgb_vp.append(ordinal_gt_to_probs(p_gt_va))
            if is_l1:
                lgb_tp.append(ordinal_gt_to_probs(p_gt_te))

            # 2) xgb_v2_multiclass
            xgb_params: dict[str, Any] = {
                "objective": "multi:softprob",
                "num_class": 5,
                "eval_metric": "mlogloss",
                "max_depth": int(xgb_cfg.get("max_depth", 4)),
                "min_child_weight": int(xgb_cfg.get("min_child_weight", 16)),
                "colsample_bytree": float(xgb_cfg.get("colsample_bytree", 0.45)),
                "subsample": float(xgb_cfg.get("subsample", 0.75)),
                "reg_alpha": float(xgb_cfg.get("reg_alpha", 1.0)),
                "reg_lambda": float(xgb_cfg.get("reg_lambda", 10.0)),
                "learning_rate": float(xgb_cfg.get("learning_rate", 0.03)),
                "n_estimators": int(xgb_cfg.get("n_estimators", 800)),
                "early_stopping_rounds": int(xgb_cfg.get("early_stopping_rounds", 65)),
                "tree_method": str(xgb_cfg.get("tree_method", "hist")),
                "random_state": seed + k,
                "n_jobs": min(int(profile.n_jobs), 8),
            }
            if getattr(profile, "use_gpu", False):
                xgb_params["device"] = "cuda"
            xclf = xgb.XGBClassifier(**xgb_params)
            xclf.fit(
                x_sub_tr, y_sub_tr - 1,
                sample_weight=sub_tr_w,
                eval_set=[(x_sub_va, y_sub_va - 1)],
                verbose=False,
            )
            xgb_vi.append(va_idx)
            xgb_vp.append(np.clip(xclf.predict_proba(x_va_s), 1e-6, 1.0))
            if is_l1:
                xgb_tp.append(np.clip(xclf.predict_proba(x_te_s), 1e-6, 1.0))

        return {
            "lgbm_v2_ordinal": (lgb_vi, lgb_vp, lgb_tp),
            "xgb_v2_multiclass": (xgb_vi, xgb_vp, xgb_tp),
        }

    l1_out = _run_layer(cache_l1, is_l1=True)
    l2_out = _run_layer(cache_l2, is_l1=False)
    res_list: list[ModelResult] = []
    for nm, fam, form in (
        ("lgbm_v2_ordinal", "lgbm_v2", f"4_threshold_ordinal_{subset_mode}"),
        ("xgb_v2_multiclass", "xgb_v2", f"multiclass_{subset_mode}"),
    ):
        vi1, vp1, tp1 = l1_out[nm]
        vi2, vp2, _ = l2_out[nm]
        res_list.append(
            save_all_oof_test_eval_helper(
                name=nm,
                family=fam,
                formulation=form,
                train_df=train_df,
                id_threshold=id_threshold,
                l1_val_idx=vi1,
                l1_val_probs=vp1,
                l1_test_probs=tp1,
                l2_val_idx=vi2,
                l2_val_probs=vp2,
                n_trials=n_trials_eval,
                seed=seed,
                target_eval_n=target_eval_n,
                out_dir=None,
            )
        )
    return res_list


def _run_s4_round5_pseudo_labeling(
    *,
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    s4: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    active_results: list[ModelResult],
    best_meta: dict[str, Any],
    best_gate: dict[str, float],
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    reg_lambda: float,
    n_meta_folds: int,
    n_trials_final: int,
    seed: int,
    target_eval_n: int,
    mu_loss: str,
    require_both_mean_and_p10: bool,
    try_logit_stacking: bool,
    logit_stacker_Cs: Sequence[float],
    logit_stacker_ridge_alphas: Sequence[float],
    venue_prior_lambda: float | None,
    min_l1_gain: float,
    max_p10_drop: float,
    max_l2_drop: float,
) -> dict[str, Any]:
    """Conservative Transductive Soft Pseudo-Labeling (w_pseudo in {0.15, 0.25})."""
    from scipy import sparse as sp_sparse
    from sklearn.model_selection import StratifiedShuffleSplit
    from src.models.base import evaluate_model_predictions, save_all_oof_test_eval_helper
    from src.models.baseline_linear import SparseOrdinalLinearBaseline
    from src.models.sparse_linear import build_session3_sparse_matrices
    from src.optimization.cv_splitter import FoldSplit

    opt_cfg = dict(s4.get("optimization_s4", {}) or {})
    w_grid = [float(x) for x in opt_cfg.get("round5_pseudo_weights", [0.15, 0.25])]
    p1_thresh = float(opt_cfg.get("round5_p_y1_thresh", 0.93))
    p5_thresh = float(opt_cfg.get("round5_p_y5_thresh", 0.72))

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    splits_l1 = [
        FoldSplit(
            repeat_idx=int(f["repeat_idx"]),
            fold_idx=int(f["fold_idx"]),
            train_idx=np.asarray(f["train_idx"], dtype=np.int64),
            val_idx=np.asarray(f["val_idx"], dtype=np.int64),
            train_weights=np.asarray(f["train_weights"], dtype=np.float32),
        )
        for f in cache_l1["folds"]
    ]
    splits_l2 = [
        FoldSplit(
            repeat_idx=int(f["repeat_idx"]),
            fold_idx=int(f["fold_idx"]),
            train_idx=np.asarray(f["train_idx"], dtype=np.int64),
            val_idx=np.asarray(f["val_idx"], dtype=np.int64),
            train_weights=np.asarray(f["train_weights"], dtype=np.float32),
        )
        for f in cache_l2["folds"]
    ]

    enr_path = Path(s4["raw"].get("external_enrichment_path", "data/external/scholarly_enrichment.parquet"))
    if not enr_path.is_absolute():
        enr_path = cfg.project_root / enr_path
    enr_df = pd.read_parquet(enr_path) if enr_path.exists() else None
    doi_test_path = cfg.artifacts_dir / "doi_forensics_test.parquet"
    doi_test_df = pd.read_parquet(doi_test_path) if doi_test_path.exists() else None

    x_sp_tr, x_sp_te, _ = build_session3_sparse_matrices(
        train_df, test_df, doi_train_df, doi_test_df, enr_df, cfg=cfg
    )
    logreg_c = 0.5

    n_inner_folds = min(5, len(splits_l1))
    inner_trials: list[dict[str, Any]] = []
    passing_weights: list[tuple[float, float]] = []

    for w_pseudo in w_grid:
        sup_oof = np.zeros((len(train_df), 5), dtype=np.float64)
        ps_oof = np.zeros((len(train_df), 5), dtype=np.float64)
        cnt = np.zeros(len(train_df), dtype=np.int64)
        inner_counts: list[int] = []

        for k in range(n_inner_folds):
            sp = splits_l1[k]
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + k)
            rel_lab, rel_unlab = next(sss.split(sp.train_idx, y_all[sp.train_idx]))
            lab_idx = sp.train_idx[rel_lab]
            lab_w = sp.train_weights[rel_lab]
            unlab_idx = sp.train_idx[rel_unlab]

            m_sup = SparseOrdinalLinearBaseline(C=logreg_c, max_iter=1000, seed=seed + k)
            m_sup.fit(x_sp_tr[lab_idx], y_all[lab_idx], sample_weight=lab_w)
            p_val_sup = m_sup.predict_proba(x_sp_tr[sp.val_idx])
            p_unlab = m_sup.predict_proba(x_sp_tr[unlab_idx])

            sel_1 = p_unlab[:, 0] > p1_thresh
            sel_5 = p_unlab[:, 4] > p5_thresh
            sel_mask = sel_1 | sel_5
            inner_counts.append(int(np.sum(sel_mask)))

            if np.any(sel_mask):
                pseudo_idx = unlab_idx[sel_mask]
                pseudo_y = np.where(sel_1[sel_mask], 1, 5).astype(np.int64)
                pseudo_w = np.full(len(pseudo_idx), w_pseudo, dtype=np.float32)
                comb_x = x_sp_tr[np.concatenate([lab_idx, pseudo_idx])]
                comb_y = np.concatenate([y_all[lab_idx], pseudo_y])
                comb_w = np.concatenate([lab_w, pseudo_w])
                m_ps = SparseOrdinalLinearBaseline(C=logreg_c, max_iter=1000, seed=seed + k)
                m_ps.fit(comb_x, comb_y, sample_weight=comb_w)
                p_val_ps = m_ps.predict_proba(x_sp_tr[sp.val_idx])
            else:
                p_val_ps = p_val_sup.copy()

            sup_oof[sp.val_idx] += p_val_sup
            ps_oof[sp.val_idx] += p_val_ps
            cnt[sp.val_idx] += 1

        ge_mask = (ids_all >= int(getattr(cfg, "id_threshold", 713))) & (cnt > 0)
        sup_ge = sup_oof[ge_mask] / cnt[ge_mask, None]
        ps_ge = ps_oof[ge_mask] / cnt[ge_mask, None]
        m_sup = evaluate_model_predictions(
            ids_ge, y_ge, fzm_ge, sup_ge, n_trials=min(400, n_trials_final), seed=seed, target_eval_n=target_eval_n
        )
        m_ps = evaluate_model_predictions(
            ids_ge, y_ge, fzm_ge, ps_ge, n_trials=min(400, n_trials_final), seed=seed, target_eval_n=target_eval_n
        )
        passed_inner = (
            m_ps["mean_298"] > m_sup["mean_298"] + 1e-4
            and m_ps["logloss_cal"] <= m_sup["logloss_cal"] + 0.002
        )
        inner_trials.append(
            {
                "w_pseudo": w_pseudo,
                "mean_inner_selected": float(np.mean(inner_counts)),
                "sup_mean_298": float(m_sup["mean_298"]),
                "pseudo_mean_298": float(m_ps["mean_298"]),
                "sup_logloss_cal": float(m_sup["logloss_cal"]),
                "pseudo_logloss_cal": float(m_ps["logloss_cal"]),
                "passed_inner": bool(passed_inner),
            }
        )
        if passed_inner:
            passing_weights.append((w_pseudo, float(m_ps["mean_298"])))

    if not passing_weights:
        return {
            "accepted": False,
            "reason": "REJECTED at inner unlabeled holdout validation (no w_pseudo improved mean_298 without LL regression)",
            "inner_validation": inner_trials,
        }

    best_w_pseudo = max(passing_weights, key=lambda t: t[1])[0]
    test_pred = _compute_s4_test_predictions(
        active_results=active_results,
        final_meta=best_meta,
        test_df=test_df,
        reg_lambda=reg_lambda,
        target_eval_n=target_eval_n,
    )
    ens_test_probs = test_pred["test_probs_cal"]
    fzm_test = test_pred["fzm_test"]
    sel_t1 = (~fzm_test) & (ens_test_probs[:, 0] > p1_thresh)
    sel_t5 = (~fzm_test) & (ens_test_probs[:, 4] > p5_thresh)
    sel_t = sel_t1 | sel_t5
    test_pseudo_counts = {
        "w_pseudo": best_w_pseudo,
        "n_class1": int(np.sum(sel_t1)),
        "n_class5": int(np.sum(sel_t5)),
        "total": int(np.sum(sel_t)),
    }
    if int(np.sum(sel_t)) == 0:
        return {
            "accepted": False,
            "reason": f"REJECTED (0 high-confidence test rows met P(y=1)>{p1_thresh} or P(y=5)>{p5_thresh})",
            "inner_validation": inner_trials,
            "test_pseudo_counts": test_pseudo_counts,
        }

    pseudo_test_idx = np.flatnonzero(sel_t)
    pseudo_test_y = np.where(sel_t1[pseudo_test_idx], 1, 5).astype(np.int64)
    pseudo_test_w = np.full(len(pseudo_test_idx), best_w_pseudo, dtype=np.float32)

    def _run_pseudo_sparse(splits_list: list[Any], is_l1: bool) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        va_idx_l, va_pr_l, te_pr_l = [], [], []
        for sp in splits_list:
            x_comb = sp_sparse.vstack([x_sp_tr[sp.train_idx], x_sp_te[pseudo_test_idx]], format="csr")
            y_comb = np.concatenate([y_all[sp.train_idx], pseudo_test_y])
            w_comb = np.concatenate([sp.train_weights, pseudo_test_w])
            clf = SparseOrdinalLinearBaseline(C=logreg_c, max_iter=1000, seed=seed)
            clf.fit(x_comb, y_comb, sample_weight=w_comb)
            va_idx_l.append(sp.val_idx)
            va_pr_l.append(clf.predict_proba(x_sp_tr[sp.val_idx]))
            if is_l1:
                te_pr_l.append(clf.predict_proba(x_sp_te))
        return va_idx_l, va_pr_l, te_pr_l

    target_sparse_name = (
        "sparse_v2_ordinal_logreg"
        if any(r.name == "sparse_v2_ordinal_logreg" for r in active_results)
        else "sparse_ordinal_logreg"
    )
    l1_vi, l1_vp, l1_tp = _run_pseudo_sparse(splits_l1, is_l1=True)
    l2_vi, l2_vp, _ = _run_pseudo_sparse(splits_l2, is_l1=False)
    pseudo_sparse_res = save_all_oof_test_eval_helper(
        name=target_sparse_name,
        family="sparse_linear_v2",
        formulation=f"4_threshold_ordinal_pseudo_w{best_w_pseudo}",
        train_df=train_df,
        id_threshold=int(getattr(cfg, "id_threshold", 713)),
        l1_val_idx=l1_vi,
        l1_val_probs=l1_vp,
        l1_test_probs=l1_tp,
        l2_val_idx=l2_vi,
        l2_val_probs=l2_vp,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
    )

    cand_pool = sorted(_replace_models_in_pool(active_results, [pseudo_sparse_res]), key=lambda r: r.name)
    cand_meta, cand_l2, cand_gate = _evaluate_pool_s4(
        ids_ge, y_ge, fzm_ge, venues_ge, cand_pool,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
        mu_loss=mu_loss,
        require_both_mean_and_p10=require_both_mean_and_p10,
        try_logit_stacking=try_logit_stacking,
        logit_stacker_Cs=logit_stacker_Cs,
        logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
        venue_prior_lambda=venue_prior_lambda,
    )
    accepted, reason = check_accept_reject_gate(
        best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
    )
    return {
        "accepted": accepted,
        "reason": reason,
        "inner_validation": inner_trials,
        "test_pseudo_counts": test_pseudo_counts,
        "cand_pool": cand_pool,
        "cand_meta": cand_meta,
        "cand_l2": cand_l2,
        "cand_gate": cand_gate,
    }


def run_session4_autonomous_optimization(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    base_results: Sequence[ModelResult] | None = None,
    *,
    s4_settings: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    run_rounds: Sequence[int | str] = (0, 1, 2, 3, 4, 5),
    n_trials_search: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Session 4 5-round autonomous optimization loop with strict Accept/Reject gates."""
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache

    s4 = s4_settings or load_session4_settings(cfg)
    blending_cfg = dict(s4.get("blending", {}) or {})
    opt_cfg = dict(s4.get("optimization_s4", {}) or {})

    reg_lambda = float(s4.get("blending_reg_lambda", blending_cfg.get("reg_lambda", 0.05)))
    n_meta_folds = int(blending_cfg.get("n_meta_folds", 5))
    mu_loss = str(blending_cfg.get("mu_loss", "huber_rank"))
    require_both_mean_and_p10 = bool(blending_cfg.get("require_both_mean_and_p10", True))
    try_logit_stacking = bool(blending_cfg.get("try_logit_stacking", True))
    logit_stacker_Cs = tuple(float(c) for c in blending_cfg.get("logit_stacker_Cs", [0.005, 0.02, 0.05, 0.15]))
    logit_stacker_ridge_alphas = tuple(
        float(a) for a in blending_cfg.get("logit_stacker_ridge_alphas", [10.0, 50.0, 200.0])
    )

    min_l1_gain = float(opt_cfg.get("gate_min_delta_mean_298", 1e-4))
    max_p10_drop = float(opt_cfg.get("gate_max_p10_drop", 0.0))
    max_l2_drop = float(opt_cfg.get("gate_max_l2_drop", 0.0005))

    n_trials_final = int(getattr(cfg, "n_sim_trials", 1000))
    n_trials_round = int(n_trials_search if n_trials_search is not None else min(400, n_trials_final))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    seed = int(getattr(cfg, "seed", 42))
    id_threshold = int(getattr(cfg, "id_threshold", 713))

    if train_df is None or test_df is None:
        tr_clean_p = cfg.artifacts_dir / "train_clean.parquet"
        te_clean_p = cfg.artifacts_dir / "test_clean.parquet"
        if tr_clean_p.exists() and te_clean_p.exists():
            train_df = pd.read_parquet(tr_clean_p)
            test_df = pd.read_parquet(te_clean_p)
        else:
            raw_tr, raw_te, _ = load_raw_datasets(cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    if doi_train_df is None:
        doi_path = cfg.artifacts_dir / "doi_forensics_train.parquet"
        if doi_path.exists():
            doi_train_df = pd.read_parquet(doi_path)

    active_results = (
        sorted(base_results, key=lambda r: str(r.name))
        if base_results is not None
        else load_all_saved_model_results(s4["models_s4_dir"])
    )

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    venues_ge = (
        train_df["venue"].fillna("unknown").astype(str).to_numpy()[ge_mask]
        if "venue" in train_df.columns
        else np.full(len(ids_ge), "unknown", dtype=object)
    )

    active_w_lt713 = float(s4.get("w_lt713", 0.75))
    active_dup_weight = float(s4.get("dup_weight", 0.5))
    active_venue_prior_lambda: float | None = None
    rounds_set = {str(r) for r in run_rounds}

    # ------------------------------------------------------------------
    # Round 0: Base 8-Family Multi-View Ensemble + Meta-Learner Selection
    # ------------------------------------------------------------------
    with resource_monitor("s4_round0_base_ensemble", _LOGGER):
        base_meta, base_l2, base_gate = _evaluate_pool_s4(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            venues_ge=venues_ge,
            results=active_results,
            reg_lambda=reg_lambda,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            try_logit_stacking=try_logit_stacking,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            venue_prior_lambda=None,
        )

    best_meta = base_meta
    best_l2 = base_l2
    best_gate = dict(base_gate)

    opt_log: dict[str, Any] = {
        "session": "session4",
        "baseline": {
            "name": "Round0-8Fam",
            "n_models": len(active_results),
            "w_lt713": active_w_lt713,
            "dup_weight": active_dup_weight,
            "meta_strategy": best_meta["meta_strategy"],
            "meta_strategy_comparison": best_meta.get("meta_strategy_comparison", {}),
            "winning_channel_mode": best_meta["winning_channel_mode"],
            "temperature": float(best_meta["temperature"]),
            "gate_metrics": base_gate,
            "weights_probs": best_meta["weights_probs"],
        },
        "rounds": [],
    }
    if "0" in rounds_set:
        opt_log["rounds"].append(
            {
                "round": "0",
                "name": "base_8family_meta_selection",
                "status": "ACCEPTED",
                "reason": (
                    f"Base pool ({len(active_results)} models) | meta_strategy={best_meta['meta_strategy']} | "
                    f"channel={best_meta['winning_channel_mode']} | inter_fam_corr={best_gate['mean_corr_inter_family']:.4f}"
                ),
                "meta_strategy_comparison": best_meta.get("meta_strategy_comparison", {}),
                "candidate_gate": base_gate,
            }
        )

    if dry_run:
        for r_key in ("1", "2", "3", "4", "5"):
            if r_key in rounds_set:
                opt_log["rounds"].append(
                    {"round": r_key, "status": "SKIPPED_DRY_RUN", "reason": "dry_run=True"}
                )
        return _save_final_artifacts_s4(
            cfg=cfg,
            s4=s4,
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            active_results=active_results,
            final_meta=best_meta,
            final_l2=best_l2,
            final_gate=best_gate,
            opt_log=opt_log,
        )

    cache_l1_active = build_or_load_session3_nested_oof_cache(
        cfg=cfg, profile=profile, w_lt713=active_w_lt713, dup_weight=active_dup_weight, layer="layer1"
    )
    cache_l2_active = build_or_load_session3_nested_oof_cache(
        cfg=cfg, profile=profile, w_lt713=active_w_lt713, dup_weight=active_dup_weight, layer="layer2"
    )

    # ------------------------------------------------------------------
    # Round 1: (w_lt713, dup_weight) Sweep via Fast Multi-View Triad
    # ------------------------------------------------------------------
    if "1" in rounds_set:
        t0 = time.perf_counter()
        w_dup_grid = [
            (float(pair[0]), float(pair[1]))
            for pair in opt_cfg.get(
                "round1_w_dup_grid",
                [[0.35, 0.5], [0.50, 0.5], [0.75, 0.5], [1.00, 0.5], [0.75, 1.0]],
            )
        ]
        triad_trials: list[dict[str, Any]] = []
        best_pair = (active_w_lt713, active_dup_weight)
        best_triad_score = -1.0
        default_triad_score = -1.0

        for w_cand, d_cand in w_dup_grid:
            c1 = build_or_load_session3_nested_oof_cache(
                cfg=cfg, profile=profile, w_lt713=w_cand, dup_weight=d_cand, layer="layer1"
            )
            c2 = build_or_load_session3_nested_oof_cache(
                cfg=cfg, profile=profile, w_lt713=w_cand, dup_weight=d_cand, layer="layer2"
            )
            triad_gbdt = _fit_fold_local_gbdt_subset(
                cfg, profile, train_df, c1, c2, s4,
                subset_mode="view_compact_dense", seed=seed, n_trials_eval=n_trials_round,
            )
            _, _, t_gate = _evaluate_pool_s4(
                ids_ge, y_ge, fzm_ge, venues_ge, triad_gbdt,
                reg_lambda=reg_lambda, n_meta_folds=n_meta_folds, n_trials=n_trials_round,
                seed=seed, target_eval_n=target_eval_n, mu_loss=mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10, try_logit_stacking=False,
            )
            triad_trials.append({"w_lt713": w_cand, "dup_weight": d_cand, **t_gate})
            if abs(w_cand - active_w_lt713) < 1e-9 and abs(d_cand - active_dup_weight) < 1e-9:
                default_triad_score = float(t_gate["l1_mean_298"])
            if float(t_gate["l1_mean_298"]) > best_triad_score:
                best_triad_score = float(t_gate["l1_mean_298"])
                best_pair = (w_cand, d_cand)

        if best_pair == (active_w_lt713, active_dup_weight) or best_triad_score <= default_triad_score + min_l1_gain:
            opt_log["rounds"].append(
                {
                    "round": "1",
                    "name": "w_lt713_and_dup_weight_sweep",
                    "status": "REJECTED",
                    "reason": f"Default ({active_w_lt713}, {active_dup_weight}) remains optimal on representative triad",
                    "triad_trials": triad_trials,
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                }
            )
        else:
            cand_w, cand_d = best_pair
            c1_new = build_or_load_session3_nested_oof_cache(
                cfg=cfg, profile=profile, w_lt713=cand_w, dup_weight=cand_d, layer="layer1"
            )
            c2_new = build_or_load_session3_nested_oof_cache(
                cfg=cfg, profile=profile, w_lt713=cand_w, dup_weight=cand_d, layer="layer2"
            )
            rebuilt = _fit_fold_local_gbdt_subset(
                cfg, profile, train_df, c1_new, c2_new, s4,
                subset_mode="view_compact_dense", seed=seed, n_trials_eval=n_trials_final,
            )
            cand_pool = sorted(_replace_models_in_pool(active_results, rebuilt), key=lambda r: r.name)
            cand_meta, cand_l2, cand_gate = _evaluate_pool_s4(
                ids_ge, y_ge, fzm_ge, venues_ge, cand_pool,
                reg_lambda=reg_lambda, n_meta_folds=n_meta_folds, n_trials=n_trials_final,
                seed=seed, target_eval_n=target_eval_n, mu_loss=mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                try_logit_stacking=try_logit_stacking,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            )
            accepted_r1, reason_r1 = check_accept_reject_gate(
                best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            if accepted_r1:
                active_results = cand_pool
                active_w_lt713, active_dup_weight = cand_w, cand_d
                cache_l1_active, cache_l2_active = c1_new, c2_new
                best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
            opt_log["rounds"].append(
                {
                    "round": "1",
                    "name": "w_lt713_and_dup_weight_sweep",
                    "status": "ACCEPTED" if accepted_r1 else "REJECTED",
                    "reason": reason_r1,
                    "candidate_pair": {"w_lt713": cand_w, "dup_weight": cand_d},
                    "triad_trials": triad_trials,
                    "candidate_gate": cand_gate,
                    "wall_seconds": round(time.perf_counter() - t0, 2),
                }
            )

    # ------------------------------------------------------------------
    # Round 2: Fold-Local GBDT Feature Selection & Collinearity Pruning
    # ------------------------------------------------------------------
    if "2" in rounds_set:
        t0 = time.perf_counter()
        subset_modes = list(opt_cfg.get("round2_feature_subsets", ["top_180", "top_260", "view_compact_dense"]))
        subset_trials: list[dict[str, Any]] = []
        best_r2_mode = None
        best_r2_gate = best_gate
        best_r2_meta = best_meta
        best_r2_l2 = best_l2
        best_r2_pool = active_results

        for s_mode in subset_modes:
            upd = _fit_fold_local_gbdt_subset(
                cfg, profile, train_df, cache_l1_active, cache_l2_active, s4,
                subset_mode=str(s_mode), seed=seed, n_trials_eval=n_trials_round,
            )
            cand_pool = sorted(_replace_models_in_pool(active_results, upd), key=lambda r: r.name)
            cand_meta, cand_l2, cand_gate = _evaluate_pool_s4(
                ids_ge, y_ge, fzm_ge, venues_ge, cand_pool,
                reg_lambda=reg_lambda, n_meta_folds=n_meta_folds, n_trials=n_trials_round,
                seed=seed, target_eval_n=target_eval_n, mu_loss=mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                try_logit_stacking=try_logit_stacking,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            )
            acc, rsn = check_accept_reject_gate(
                best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            subset_trials.append({"subset_mode": s_mode, "accepted_vs_best": acc, "reason": rsn, **cand_gate})
            if acc and cand_gate["l1_mean_298"] > best_r2_gate["l1_mean_298"]:
                best_r2_mode = s_mode
                best_r2_gate = cand_gate
                best_r2_meta = cand_meta
                best_r2_l2 = cand_l2
                best_r2_pool = cand_pool

        accepted_r2 = False
        reason_r2 = "REJECTED (no fold-local subset improved over current pool under gate)"
        if best_r2_mode is not None:
            best_r2_meta, best_r2_l2, best_r2_gate = _evaluate_pool_s4(
                ids_ge, y_ge, fzm_ge, venues_ge, best_r2_pool,
                reg_lambda=reg_lambda, n_meta_folds=n_meta_folds, n_trials=n_trials_final,
                seed=seed, target_eval_n=target_eval_n, mu_loss=mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                try_logit_stacking=try_logit_stacking,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            )
            accepted_r2, reason_r2 = check_accept_reject_gate(
                best_gate, best_r2_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            if accepted_r2:
                active_results = best_r2_pool
                best_meta, best_l2, best_gate = best_r2_meta, best_r2_l2, best_r2_gate

        opt_log["rounds"].append(
            {
                "round": "2",
                "name": "fold_local_gbdt_feature_selection",
                "status": "ACCEPTED" if accepted_r2 else "REJECTED",
                "reason": reason_r2,
                "chosen_subset": best_r2_mode,
                "subset_trials": subset_trials,
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    # ------------------------------------------------------------------
    # Round 3: Multi-Seed Bagging for Top-4 Low-Correlation Families
    # ------------------------------------------------------------------
    if "3" in rounds_set:
        t0 = time.perf_counter()
        corrs = compute_prediction_correlation_matrix(active_results)
        top_diverse = select_diverse_top_families(
            active_results, corrs["mu_pearson"], max_families=int(opt_cfg.get("round3_top_k_families", 4))
        )
        bag_seeds = [int(s) for s in opt_cfg.get("round3_seeds", [42, 1042, 2042, 3042, 4042])]
        bagged_models: list[ModelResult] = []
        retrained_names: list[str] = []

        # Retrain fast stochastic models in Top-4 (LGBM, XGB, Bagging, Embedding MLP) with multiple seeds
        for nm in top_diverse:
            seed_runs = _retrain_s4_seed_runs(
                model_name=nm,
                cfg=cfg,
                profile=profile,
                train_df=train_df,
                cache_l1=cache_l1_active,
                cache_l2=cache_l2_active,
                s4=s4,
                seeds=bag_seeds,
                n_trials_eval=n_trials_round,
            )
            if not seed_runs:
                continue
            retrained_names.append(nm)
            bagged_models.append(_average_seed_runs(seed_runs, train_df, cfg, bag_seeds, n_trials_final, target_eval_n, seed))

        if bagged_models:
            cand_pool = sorted(_replace_models_in_pool(active_results, bagged_models), key=lambda r: r.name)
            cand_meta, cand_l2, cand_gate = _evaluate_pool_s4(
                ids_ge, y_ge, fzm_ge, venues_ge, cand_pool,
                reg_lambda=reg_lambda, n_meta_folds=n_meta_folds, n_trials=n_trials_final,
                seed=seed, target_eval_n=target_eval_n, mu_loss=mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                try_logit_stacking=try_logit_stacking,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            )
            accepted_r3, reason_r3 = check_accept_reject_gate(
                best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            if accepted_r3:
                active_results = cand_pool
                best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
        else:
            cand_gate = {}
            accepted_r3 = False
            reason_r3 = "REJECTED (no stochastic retrainable models in Top-4 diverse families)"

        opt_log["rounds"].append(
            {
                "round": "3",
                "name": "multiseed_bagging_top4_families",
                "status": "ACCEPTED" if accepted_r3 else "REJECTED",
                "reason": reason_r3,
                "selected_diverse_models": top_diverse,
                "retrained_models": retrained_names,
                "bag_seeds": bag_seeds,
                "candidate_gate": cand_gate,
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    # ------------------------------------------------------------------
    # Round 4: Venue-Calibrated Prior Alignment
    # ------------------------------------------------------------------
    if "4" in rounds_set:
        t0 = time.perf_counter()
        lam_grid = [float(x) for x in opt_cfg.get("round4_venue_lambda_grid", [2.0, 8.0, 25.0])]
        venue_trials: list[dict[str, Any]] = []
        best_lam: float | None = None
        best_r4_meta = best_meta
        best_r4_l2 = best_l2
        best_r4_gate = best_gate

        for lam_v in lam_grid:
            cand_meta, cand_l2, cand_gate = _evaluate_pool_s4(
                ids_ge, y_ge, fzm_ge, venues_ge, active_results,
                reg_lambda=reg_lambda, n_meta_folds=n_meta_folds, n_trials=n_trials_final,
                seed=seed, target_eval_n=target_eval_n, mu_loss=mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                try_logit_stacking=try_logit_stacking,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
                venue_prior_lambda=lam_v,
            )
            nll_ok = cand_gate["l1_logloss_cal"] <= best_gate["l1_logloss_cal"] + 1e-6
            bll_ok = cand_gate["l1_binary_logloss"] <= best_gate["l1_binary_logloss"] + 1e-6
            gate_ok, rsn = check_accept_reject_gate(
                best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            overall_ok = gate_ok and nll_ok and bll_ok
            if gate_ok and not (nll_ok and bll_ok):
                rsn = f"REJECTED (LL regression: cal_ll {cand_gate['l1_logloss_cal']:.5f} vs {best_gate['l1_logloss_cal']:.5f}, bin_ll {cand_gate['l1_binary_logloss']:.5f} vs {best_gate['l1_binary_logloss']:.5f})"
            venue_trials.append({"lambda_v": lam_v, "accepted": overall_ok, "reason": rsn, **cand_gate})
            if overall_ok and cand_gate["l1_mean_298"] > best_r4_gate["l1_mean_298"]:
                best_lam = lam_v
                best_r4_meta = cand_meta
                best_r4_l2 = cand_l2
                best_r4_gate = cand_gate

        accepted_r4 = best_lam is not None
        if accepted_r4:
            active_venue_prior_lambda = best_lam
            best_meta, best_l2, best_gate = best_r4_meta, best_r4_l2, best_r4_gate
            reason_r4 = f"ACCEPTED venue_prior_lambda={best_lam} (dL1={best_gate['l1_mean_298'] - base_gate['l1_mean_298']:+.5f})"
        else:
            reason_r4 = "REJECTED (no lambda_v beat baseline on NLL, Binary LL, and Accept/Reject Gate)"

        opt_log["rounds"].append(
            {
                "round": "4",
                "name": "venue_calibrated_prior_alignment",
                "status": "ACCEPTED" if accepted_r4 else "REJECTED",
                "reason": reason_r4,
                "chosen_venue_prior_lambda": active_venue_prior_lambda,
                "venue_trials": venue_trials,
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    # ------------------------------------------------------------------
    # Round 5: Conservative Transductive Soft Pseudo-Labeling
    # ------------------------------------------------------------------
    if "5" in rounds_set:
        t0 = time.perf_counter()
        pseudo_info = _run_s4_round5_pseudo_labeling(
            cfg=cfg,
            profile=profile,
            s4=s4,
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            cache_l1=cache_l1_active,
            cache_l2=cache_l2_active,
            active_results=active_results,
            best_meta=best_meta,
            best_gate=best_gate,
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            reg_lambda=reg_lambda,
            n_meta_folds=n_meta_folds,
            n_trials_final=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            try_logit_stacking=try_logit_stacking,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            venue_prior_lambda=active_venue_prior_lambda,
            min_l1_gain=min_l1_gain,
            max_p10_drop=max_p10_drop,
            max_l2_drop=max_l2_drop,
        )
        if pseudo_info["accepted"]:
            active_results = pseudo_info["cand_pool"]
            best_meta = pseudo_info["cand_meta"]
            best_l2 = pseudo_info["cand_l2"]
            best_gate = pseudo_info["cand_gate"]

        opt_log["rounds"].append(
            {
                "round": "5",
                "name": "conservative_transductive_pseudo_labeling",
                "status": "ACCEPTED" if pseudo_info["accepted"] else "REJECTED",
                "reason": pseudo_info["reason"],
                "inner_validation": pseudo_info["inner_validation"],
                "test_pseudo_counts": pseudo_info.get("test_pseudo_counts", {}),
                "candidate_gate": pseudo_info.get("cand_gate", {}),
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
        )

    opt_log["final_config"] = {
        "w_lt713": active_w_lt713,
        "dup_weight": active_dup_weight,
        "venue_prior_lambda": active_venue_prior_lambda,
        "meta_strategy": best_meta["meta_strategy"],
        "winning_channel_mode": best_meta["winning_channel_mode"],
        "mu_loss": mu_loss,
        "require_both_mean_and_p10": require_both_mean_and_p10,
        "try_logit_stacking": try_logit_stacking,
    }

    return _save_final_artifacts_s4(
        cfg=cfg,
        s4=s4,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        active_results=active_results,
        final_meta=best_meta,
        final_l2=best_l2,
        final_gate=best_gate,
        opt_log=opt_log,
    )


def _average_seed_runs(
    seed_runs: Sequence[ModelResult],
    train_df: pd.DataFrame,
    cfg: ProjectConfig,
    bag_seeds: Sequence[int],
    n_trials_final: int,
    target_eval_n: int,
    eval_seed: int,
) -> ModelResult:
    """Average L1/L2 OOF & Test predictions across deterministic multi-seed runs."""
    from src.models.base import ModelResult, evaluate_model_predictions

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= int(getattr(cfg, "id_threshold", 713))
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    avg_oof_p1 = np.mean([r.oof_probs_l1 for r in seed_runs], axis=0)
    avg_oof_pw1 = np.mean([r.oof_p_worth_l1 for r in seed_runs], axis=0)
    avg_oof_mu1 = np.mean([r.oof_mu_gain_l1 for r in seed_runs], axis=0)
    avg_test_p1 = np.mean([r.test_probs_l1 for r in seed_runs], axis=0)
    avg_test_pw1 = np.mean([r.test_p_worth_l1 for r in seed_runs], axis=0)
    avg_test_mu1 = np.mean([r.test_mu_gain_l1 for r in seed_runs], axis=0)
    avg_oof_p2 = np.mean([r.oof_probs_l2 for r in seed_runs], axis=0)
    avg_oof_pw2 = np.mean([r.oof_p_worth_l2 for r in seed_runs], axis=0)
    avg_oof_mu2 = np.mean([r.oof_mu_gain_l2 for r in seed_runs], axis=0)

    ref = seed_runs[0]
    use_ovr = bool("hurdle" in ref.name or "ridge" in ref.name or "rank" in ref.name)
    m_l1 = evaluate_model_predictions(
        ids_ge, y_ge, fzm_ge, avg_oof_p1, avg_oof_pw1, avg_oof_mu1,
        n_trials=n_trials_final, seed=eval_seed, use_overrides=use_ovr, target_eval_n=target_eval_n,
    )
    m_l2 = evaluate_model_predictions(
        ids_ge, y_ge, fzm_ge, avg_oof_p2, avg_oof_pw2, avg_oof_mu2,
        n_trials=n_trials_final, seed=eval_seed, use_overrides=use_ovr, target_eval_n=target_eval_n,
    )
    return ModelResult(
        name=ref.name,
        family=ref.family,
        formulation=f"{ref.formulation}_bag{len(bag_seeds)}",
        oof_probs_l1=avg_oof_p1,
        oof_p_worth_l1=avg_oof_pw1,
        oof_mu_gain_l1=avg_oof_mu1,
        test_probs_l1=avg_test_p1,
        test_p_worth_l1=avg_test_pw1,
        test_mu_gain_l1=avg_test_mu1,
        oof_probs_l2=avg_oof_p2,
        oof_p_worth_l2=avg_oof_pw2,
        oof_mu_gain_l2=avg_oof_mu2,
        metrics_l1=m_l1,
        metrics_l2=m_l2,
        wall_seconds=float(sum(r.wall_seconds for r in seed_runs)),
        peak_rss_mb=float(max(r.peak_rss_mb for r in seed_runs)),
        params={**dict(ref.params), "bag_seeds": list(bag_seeds)},
    )


def _retrain_s4_seed_runs(
    model_name: str,
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s4: dict[str, Any],
    seeds: Sequence[int],
    n_trials_eval: int,
) -> list[ModelResult]:
    """Retrain a stochastic Session 4 model across multiple seeds for Round 3 bagging."""
    from dataclasses import replace as dc_replace
    from src.features.nested_oof_cache import load_session3_feature_views
    from src.models import bagging_models, lgbm_models, xgb_models

    supported = {
        "lgbm_v2_hurdle",
        "lgbm_v2_ordinal",
        "xgb_v2_ordinal",
        "xgb_v2_multiclass",
        "xgb_v2_rank_ndcg",
        "extratrees_v2_ordinal",
        "rf_v2_multiclass",
    }
    if model_name not in supported:
        return []

    views = load_session3_feature_views(cfg)
    compact_cols = list(views.get("view_compact_dense", []))
    all_cols = list(views.get("view_all_dense", []))

    runs: list[ModelResult] = []
    if model_name in {"extratrees_v2_ordinal", "rf_v2_multiclass"}:
        for s_val in seeds:
            cfg_s = dc_replace(cfg, seed=int(s_val), n_sim_trials=int(n_trials_eval))
            pair = bagging_models.run_session4_bagging_v2_models(
                cfg_s,
                profile,
                cache_l1=cache_l1,
                cache_l2=cache_l2,
                train_df=train_df,
                out_dir=None,
                save=False,
                seed=int(s_val),
            )
            chosen = next(r for r in pair if r.name == model_name)
            runs.append(chosen)
        return runs

    for s_val in seeds:
        cfg_s = dc_replace(cfg, seed=int(s_val), n_sim_trials=int(n_trials_eval))
        if model_name == "lgbm_v2_hurdle":
            runs.append(
                lgbm_models.train_lgbm_v2_hurdle(
                    cfg_s, profile, train_df, cache_l1, cache_l2, s4,
                    feature_mask=compact_cols, seed=int(s_val), out_dir=None,
                )
            )
        elif model_name == "lgbm_v2_ordinal":
            runs.append(
                lgbm_models.train_lgbm_v2_ordinal(
                    cfg_s, profile, train_df, cache_l1, cache_l2, s4,
                    feature_mask=all_cols, seed=int(s_val), out_dir=None,
                )
            )
        elif model_name == "xgb_v2_ordinal":
            runs.append(
                xgb_models.train_xgb_v2_ordinal(
                    cfg_s, profile, train_df, cache_l1, cache_l2, s4,
                    feature_mask=compact_cols, seed=int(s_val), out_dir=None,
                )
            )
        elif model_name == "xgb_v2_multiclass":
            runs.append(
                xgb_models.train_xgb_v2_multiclass(
                    cfg_s, profile, train_df, cache_l1, cache_l2, s4,
                    feature_mask=all_cols, seed=int(s_val), out_dir=None,
                )
            )
        elif model_name == "xgb_v2_rank_ndcg":
            runs.append(
                xgb_models.train_xgb_v2_rank_ndcg(
                    cfg_s, profile, train_df, cache_l1, cache_l2, s4,
                    feature_mask=compact_cols, seed=int(s_val), out_dir=None,
                )
            )
    return runs


def rebuild_session4_artifacts_from_saved(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    s4_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically rebuild Session 4 ensemble artifacts and submissions from saved models."""
    _ = profile
    s4 = s4_settings or load_session4_settings(cfg)
    artifacts_s4_dir = Path(s4["artifacts_s4_dir"])
    models_s4_final_dir = Path(s4["models_s4_final_dir"])
    load_dir = models_s4_final_dir if models_s4_final_dir.exists() else Path(s4["models_s4_dir"])
    active_results = load_all_saved_model_results(load_dir)

    id_threshold = int(getattr(cfg, "id_threshold", 713))
    train_clean_p = cfg.artifacts_dir / "train_clean.parquet"
    test_clean_p = cfg.artifacts_dir / "test_clean.parquet"
    if train_clean_p.exists() and test_clean_p.exists():
        train_df = pd.read_parquet(train_clean_p)
        test_df = pd.read_parquet(test_clean_p)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_train_p = cfg.artifacts_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_train_p) if doi_train_p.exists() else None

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    venues_ge = (
        train_df["venue"].fillna("unknown").astype(str).to_numpy()[ge_mask]
        if "venue" in train_df.columns
        else np.full(len(ids_ge), "unknown", dtype=object)
    )

    blending_cfg = dict(s4.get("blending", {}) or {})
    reg_lambda = float(s4.get("blending_reg_lambda", blending_cfg.get("reg_lambda", 0.05)))
    n_meta_folds = int(blending_cfg.get("n_meta_folds", 5))
    mu_loss = str(blending_cfg.get("mu_loss", "huber_rank"))
    require_both_mean_and_p10 = bool(blending_cfg.get("require_both_mean_and_p10", True))
    try_logit_stacking = bool(blending_cfg.get("try_logit_stacking", True))
    logit_stacker_Cs = tuple(float(c) for c in blending_cfg.get("logit_stacker_Cs", [0.005, 0.02, 0.05, 0.15]))
    logit_stacker_ridge_alphas = tuple(
        float(a) for a in blending_cfg.get("logit_stacker_ridge_alphas", [10.0, 50.0, 200.0])
    )
    n_trials_final = int(getattr(cfg, "n_sim_trials", 1000))
    seed = int(getattr(cfg, "seed", 42))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))

    opt_log_path = artifacts_s4_dir / "optimization_log.json"
    venue_prior_lambda: float | None = None
    if opt_log_path.exists():
        opt_log = json.loads(opt_log_path.read_text(encoding="utf-8"))
        venue_prior_lambda = (opt_log.get("final_config", {}) or {}).get("venue_prior_lambda")
    else:
        opt_log = None

    final_meta, final_l2, final_gate = _evaluate_pool_s4(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        venues_ge=venues_ge,
        results=active_results,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
        mu_loss=mu_loss,
        require_both_mean_and_p10=require_both_mean_and_p10,
        try_logit_stacking=try_logit_stacking,
        logit_stacker_Cs=logit_stacker_Cs,
        logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
        venue_prior_lambda=float(venue_prior_lambda) if venue_prior_lambda is not None else None,
    )

    if opt_log is None:
        opt_log = {
            "session": "session4",
            "baseline": {
                "name": "Saved-Pool-S4",
                "w_lt713": float(s4.get("w_lt713", 0.75)),
                "dup_weight": float(s4.get("dup_weight", 0.5)),
                "meta_strategy": final_meta["meta_strategy"],
                "winning_channel_mode": final_meta["winning_channel_mode"],
                "temperature": float(final_meta["temperature"]),
                "gate_metrics": final_gate,
                "weights_probs": final_meta["weights_probs"],
            },
            "rounds": [],
            "final_config": {
                "w_lt713": float(s4.get("w_lt713", 0.75)),
                "dup_weight": float(s4.get("dup_weight", 0.5)),
                "venue_prior_lambda": venue_prior_lambda,
                "meta_strategy": final_meta["meta_strategy"],
                "winning_channel_mode": final_meta["winning_channel_mode"],
            },
        }

    return _save_final_artifacts_s4(
        cfg=cfg,
        s4=s4,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        active_results=active_results,
        final_meta=final_meta,
        final_l2=final_l2,
        final_gate=final_gate,
        opt_log=opt_log,
    )


_S6_TRAINABLE_STAGE2_MODELS: tuple[str, ...] = (
    "lgbm_v3_ordinal_stack",
    "lgbm_v3_hurdle_298rank",
    "lgbm_v3_residual_boost",
    "xgb_v3_ordinal_stack",
    "xgb_v3_multiclass_stack",
    "catboost_v3_ordinal_stack",
    "catboost_v3_multiclass_stack",
    "harmonic_dcg_net_v3",
)


def _check_anti_drift_gate_s6(
    test_df: pd.DataFrame,
    test_prios: np.ndarray,
    anti_drift_cfg: dict[str, Any],
    *,
    strict_band: bool = True,
) -> tuple[bool, str, dict[str, Any]]:
    """Enforce Anti-Drift Gate & E2E forensic sanity constraints on 596-row Test priorities."""
    prios = np.asarray(test_prios, dtype=np.float64)
    if len(prios) != 596 or len(test_df) != 596:
        return False, f"Invalid row count {len(prios)} != 596", {}
    if not np.all(np.isfinite(prios)) or np.any(prios < 0.0):
        return False, "Non-finite or negative priorities", {}

    kept_mask = prios > 0.0
    test_kept_pct = 100.0 * float(np.mean(kept_mask))
    min_pct = float(anti_drift_cfg.get("target_kept_min_pct", 52.0)) if strict_band else 45.0
    max_pct = float(anti_drift_cfg.get("target_kept_max_pct", 62.0)) if strict_band else 65.0
    max_lpnmr = float(anti_drift_cfg.get("max_venue_lpnmr_pct", 99.0))

    ids = test_df["id"].to_numpy(dtype=np.int64)
    venues = test_df["venue"].fillna("unknown").astype(str).to_numpy()
    fzm = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )
    auth_miss = (
        test_df["is_author_missing"].to_numpy(dtype=np.int64)
        if "is_author_missing" in test_df.columns
        else np.zeros(len(test_df), dtype=np.int64)
    )

    reasons: list[str] = []
    if int(np.sum(fzm)) != 16 or not np.all(prios[fzm] == 0.0):
        reasons.append("non_paper_header_nonzero")

    idx_1372 = np.flatnonzero(ids == 1372)
    idx_1626 = np.flatnonzero(ids == 1626)
    if len(idx_1372) == 0 or float(prios[idx_1372[0]]) <= 0.0:
        reasons.append("ID_1372_not_positive")
    if len(idx_1626) == 0 or float(prios[idx_1626[0]]) <= 0.0:
        reasons.append("ID_1626_not_positive")

    if not (min_pct <= test_kept_pct <= max_pct):
        reasons.append(f"test_kept_pct={test_kept_pct:.2f}% outside [{min_pct:.1f}%, {max_pct:.1f}%]")

    venue_bounds = {
        "cav": (40.0, 70.0),
        "kr": (70.0, 95.0),
        "lics": (35.0, 65.0),
        "lpnmr": (60.0, max_lpnmr),
    }
    venue_kept: dict[str, float] = {}
    for v_name, (lo, hi) in venue_bounds.items():
        v_mask = venues == v_name
        v_pct = 100.0 * float(np.mean(kept_mask[v_mask])) if np.any(v_mask) else 0.0
        venue_kept[v_name] = v_pct
        if v_name == "lpnmr":
            if not (lo <= v_pct < hi):
                reasons.append(f"lpnmr_kept={v_pct:.2f}% not in [{lo:.1f}%, {hi:.1f}%)")
        else:
            if not (lo <= v_pct <= hi):
                reasons.append(f"{v_name}_kept={v_pct:.2f}% outside [{lo:.1f}%, {hi:.1f}%]")

    am1_mask = auth_miss == 1
    am0_mask = auth_miss == 0
    kept_am1 = float(np.mean(kept_mask[am1_mask])) if np.any(am1_mask) else 0.0
    kept_am0 = float(np.mean(kept_mask[am0_mask])) if np.any(am0_mask) else 1.0
    mean_am1 = float(np.mean(prios[am1_mask])) if np.any(am1_mask) else 0.0
    if not (kept_am1 < kept_am0):
        reasons.append(f"auth_missing_kept {kept_am1:.4f} >= {kept_am0:.4f}")
    if not (mean_am1 < 2.80):
        reasons.append(f"auth_missing_mean {mean_am1:.4f} >= 2.80")

    kr_lp_tail = np.sort(
        prios[np.isin(venues, ["kr", "lpnmr"]) & (prios > 0.0) & (prios < 1.5)]
    )
    if len(kr_lp_tail) >= 10:
        diffs = np.diff(kr_lp_tail)
        if np.std(diffs) < 1e-3 and 0.05 < float(np.mean(diffs)) < 0.12:
            reasons.append("constant_step_rescue_artifact")

    stats = {
        "test_kept_pct": float(test_kept_pct),
        "test_kept_count": int(np.sum(kept_mask)),
        "venue_kept_pct": venue_kept,
        "auth_missing_1_kept_rate": float(kept_am1),
        "auth_missing_0_kept_rate": float(kept_am0),
        "auth_missing_1_mean_prio": float(mean_am1),
        "passed": len(reasons) == 0,
    }
    if reasons:
        return False, "ANTI_DRIFT_FAILED (" + "; ".join(reasons) + ")", stats
    return True, f"ANTI_DRIFT_PASSED (kept={test_kept_pct:.2f}%, lpnmr={venue_kept['lpnmr']:.1f}%)", stats


def _load_s6_model_pool(
    cfg: ProjectConfig,
    s6: dict[str, Any],
    *,
    prefer_final_dir: Path | None = None,
) -> tuple[dict[str, ModelResult], dict[str, list[str]]]:
    """Load Stage-1 S5 encoders, WP1/WP2 v3 models, and optional S4 tabular anchors."""
    from src.models.base import load_model_result

    raw = dict(s6.get("raw", {}) or {})
    s5_dir = Path(s6["models_s5_dir"])
    s6_dir = Path(s6["models_s6_dir"])
    s4_final_val = raw.get("models_s4_final_dir", "artifacts/session4/models_final")
    s4_final_dir = Path(s4_final_val) if Path(s4_final_val).is_absolute() else (cfg.project_root / str(s4_final_val))

    s5_names = list(
        s6.get("stage2_features", {}).get(
            "stage1_encoders",
            [
                "ft_bge_large_full",
                "ft_deberta_v3_base_title_meta",
                "ft_specter2_full",
                "ft_deberta_v3_large_full",
            ],
        )
    )
    wp1_names = [
        "lgbm_v3_ordinal_stack",
        "lgbm_v3_hurdle_298rank",
        "lgbm_v3_residual_boost",
        "xgb_v3_ordinal_stack",
        "xgb_v3_multiclass_stack",
        "xgb_v3_298rank_ndcg",
        "catboost_v3_ordinal_stack",
        "catboost_v3_multiclass_stack",
    ]
    wp2_names = [
        "harmonic_dcg_net_v3",
        "emb_v3_dual_view_logreg_ridge",
        "sparse_v3_ordinal_logreg",
        "sparse_v3_ridge_nbsvm",
        "graph_lp_v3_5layer",
    ]
    opt_cfg = dict(raw.get("optimization_s6", {}) or {})
    s4_anchor_names = [str(x) for x in opt_cfg.get("include_s4_anchors", ["lgbm_v2_ordinal", "dense_v2_ord_compact"])]

    pool_map: dict[str, ModelResult] = {}
    for name in s5_names:
        if prefer_final_dir is not None and (prefer_final_dir / f"{name}.json").exists():
            pool_map[name] = load_model_result(name, prefer_final_dir)
        else:
            pool_map[name] = load_model_result(name, s5_dir)
    for name in wp1_names + wp2_names:
        if prefer_final_dir is not None and (prefer_final_dir / f"{name}.json").exists():
            pool_map[name] = load_model_result(name, prefer_final_dir)
        else:
            pool_map[name] = load_model_result(name, s6_dir)
    for name in s4_anchor_names:
        if prefer_final_dir is not None and (prefer_final_dir / f"{name}.json").exists():
            pool_map[name] = load_model_result(name, prefer_final_dir)
        else:
            pool_map[name] = load_model_result(name, s4_final_dir)

    groups = {
        "s5_encoders": s5_names,
        "wp1_gbdt_v3": wp1_names,
        "wp2_diverse_v3": wp2_names,
        "s4_anchors": s4_anchor_names,
    }
    return pool_map, groups


def _build_s6_pool_modes(
    pool_map: dict[str, ModelResult],
    groups: dict[str, list[str]],
) -> dict[str, list[ModelResult]]:
    """Construct the 4 Round-1 candidate pools."""
    s5 = groups["s5_encoders"]
    wp1 = groups["wp1_gbdt_v3"]
    wp2 = groups["wp2_diverse_v3"]
    s4 = groups["s4_anchors"]

    all_s5_s6 = [pool_map[n] for n in s5 + wp1 + wp2 if n in pool_map]
    all_s5_s6_plus_s4 = [pool_map[n] for n in s5 + wp1 + wp2 + s4 if n in pool_map]

    # Exclude Block-A Stage-2 stackers to eliminate Stage-1 encoder double-counting
    anti_double_names = s5 + [
        "lgbm_v3_residual_boost",
        "emb_v3_dual_view_logreg_ridge",
        "sparse_v3_ordinal_logreg",
        "sparse_v3_ridge_nbsvm",
        "graph_lp_v3_5layer",
    ] + s4
    anti_double = [pool_map[n] for n in anti_double_names if n in pool_map]

    # Best representative per distinct model family, excluding weak ranker xgb_v3_298rank_ndcg
    best_by_family: dict[str, ModelResult] = {}
    for res in all_s5_s6_plus_s4:
        if res.name == "xgb_v3_298rank_ndcg":
            continue
        fam = str(res.family)
        cur = best_by_family.get(fam)
        if cur is None or float(res.metrics_l1.get("mean_298", 0.0)) > float(cur.metrics_l1.get("mean_298", 0.0)):
            best_by_family[fam] = res
    diverse_top = sorted(best_by_family.values(), key=lambda r: str(r.name))

    # Cross-family superpool: 4 S1 encoders + best non-redundant S6 v3 families + all 5 S4 anchors (excl. xgb_v3_298rank_ndcg)
    superpool_names = list(
        dict.fromkeys(
            s5
            + [
                "lgbm_v3_residual_boost",
                "catboost_v3_multiclass_stack",
                "harmonic_dcg_net_v3",
                "emb_v3_dual_view_logreg_ridge",
                "sparse_v3_ordinal_logreg",
                "sparse_v3_ridge_nbsvm",
                "graph_lp_v3_5layer",
            ]
            + s4
        )
    )
    superpool = [pool_map[n] for n in superpool_names if n in pool_map]

    return {
        "all_s5_s6": sorted(all_s5_s6, key=lambda r: str(r.name)),
        "all_s5_s6_plus_s4_anchors": sorted(all_s5_s6_plus_s4, key=lambda r: str(r.name)),
        "anti_double_count_residual_plus_s1": sorted(anti_double, key=lambda r: str(r.name)),
        "diverse_top_per_family": diverse_top,
        "s6_cross_family_superpool": sorted(superpool, key=lambda r: str(r.name)),
    }


def _compute_s6_raw_and_cal_test_channels(
    active_results: Sequence[ModelResult],
    final_meta: dict[str, Any],
    reg_lambda: float,
) -> dict[str, np.ndarray]:
    """Compute calibrated Test 5-class probabilities and decoupled p_worth / mu_gain channels."""
    blender = DirichletSimplexBlender(reg_lambda=reg_lambda)
    test_probs_list = [np.asarray(r.test_probs_l1, dtype=np.float64) for r in active_results]
    test_p_list = [np.asarray(r.test_p_worth_l1, dtype=np.float64) for r in active_results]
    test_mu_list = [np.asarray(r.test_mu_gain_l1, dtype=np.float64) for r in active_results]

    simplex_probs = blender.blend_probs(test_probs_list, weights=final_meta["weights_probs_vec"])
    simplex_p, simplex_mu = blender.blend_channels(
        test_p_list,
        test_mu_list,
        weights_p=final_meta["weights_p_vec"],
        weights_mu=final_meta["weights_mu_vec"],
    )

    meta_strategy = str(final_meta.get("meta_strategy", "l1_simplex"))
    stacker = final_meta.get("logit_stacker")
    rank_blender = final_meta.get("rank_blender")
    if meta_strategy == "rank_calibrated_blend" and rank_blender is not None:
        test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = rank_blender.predict(
            test_probs_list, test_p_list, test_mu_list
        )
    elif stacker is not None and meta_strategy != "l1_simplex":
        stk_p5, stk_pw, stk_mu = stacker.predict(test_probs_list, test_p_list, test_mu_list)
        if meta_strategy == "l2_logit_stacker":
            test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = stk_p5, stk_pw, stk_mu
        else:
            raw_mix = 0.5 * simplex_probs + 0.5 * stk_p5
            test_probs_raw = raw_mix / np.sum(raw_mix, axis=1, keepdims=True)
            test_p_ovr_raw = 0.5 * simplex_p + 0.5 * stk_pw
            test_mu_ovr_raw = 0.5 * simplex_mu + 0.5 * stk_mu
    else:
        test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = simplex_probs, simplex_p, simplex_mu

    temperature = float(final_meta["temperature"])
    test_probs_cal = _apply_temperature(test_probs_raw, temperature)
    post_full_ovr = final_meta["post_full_ovr"]
    test_p_ovr_cal = post_full_ovr.calibrate_p_worth(test_p_ovr_raw)
    test_mu_ovr_cal = post_full_ovr.calibrate_mu_gain(test_mu_ovr_raw)

    return {
        "test_probs_raw": test_probs_raw,
        "test_probs_cal": test_probs_cal,
        "test_p_ovr_raw": test_p_ovr_raw,
        "test_mu_ovr_raw": test_mu_ovr_raw,
        "test_p_ovr_cal": test_p_ovr_cal,
        "test_mu_ovr_cal": test_mu_ovr_cal,
    }


def _transform_s6_test_priorities(
    test_channels: dict[str, np.ndarray],
    fzm_test: np.ndarray,
    *,
    decoupled: bool,
    q_weight_kappa: float,
    gamma_scale: float,
    target_eval_n: int,
) -> np.ndarray:
    """Apply already-calibrated Test priority transform for a given (decoupled, kappa, gamma_scale)."""
    post = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=bool(decoupled),
        q_weight_kappa=float(q_weight_kappa),
        gamma_scale=float(gamma_scale),
    )
    post.temperature_ = 1.0
    post.temperature_probs_ = 1.0
    return post.transform(
        test_channels["test_probs_cal"],
        p_worth_override=test_channels["test_p_ovr_cal"] if decoupled else None,
        mu_gain_override=test_channels["test_mu_ovr_cal"] if decoupled else None,
        force_zero_mask=fzm_test,
    )


def _select_s6_hedge_config(
    test_channels: dict[str, np.ndarray],
    test_df: pd.DataFrame,
    fzm_test: np.ndarray,
    anti_drift_cfg: dict[str, Any],
    *,
    primary_kept_pct: float,
    primary_kappa: float,
    primary_gamma: float,
    primary_decoupled: bool,
    hedge_kappa_delta: float,
    target_eval_n: int,
) -> tuple[bool, float, float, np.ndarray, dict[str, Any]]:
    """Select Hedge (decoupled, kappa, gamma) yielding ~1-2% lower kept% and passing Anti-Drift."""
    target_k = float(primary_kappa) + float(hedge_kappa_delta)
    candidates: list[tuple[bool, float, float]] = [
        (False, target_k, float(primary_gamma)),
        (False, float(primary_kappa) + 0.05, float(primary_gamma)),
        (False, float(primary_kappa) + 0.02, float(primary_gamma)),
        (False, float(primary_kappa), float(primary_gamma)),
        (bool(primary_decoupled), target_k, float(primary_gamma)),
        (bool(primary_decoupled), float(primary_kappa) + 0.04, float(primary_gamma)),
    ]
    for h_dec, h_k, h_g in candidates:
        prios = _transform_s6_test_priorities(
            test_channels,
            fzm_test,
            decoupled=h_dec,
            q_weight_kappa=h_k,
            gamma_scale=h_g,
            target_eval_n=target_eval_n,
        )
        ok, _, st = _check_anti_drift_gate_s6(test_df, prios, anti_drift_cfg, strict_band=True)
        if ok and float(st["test_kept_pct"]) < primary_kept_pct - 0.15:
            return h_dec, h_k, h_g, prios, st

    # Fallback: scan tighter kappas in decoupled=False
    for h_k in np.round(np.linspace(max(0.95, primary_kappa), primary_kappa + 0.25, 16), 3):
        prios = _transform_s6_test_priorities(
            test_channels,
            fzm_test,
            decoupled=False,
            q_weight_kappa=float(h_k),
            gamma_scale=1.0,
            target_eval_n=target_eval_n,
        )
        ok, _, st = _check_anti_drift_gate_s6(test_df, prios, anti_drift_cfg, strict_band=True)
        if ok and float(st["test_kept_pct"]) < primary_kept_pct:
            return False, float(h_k), 1.0, prios, st

    # Last resort: pure mu-prefix at primary_kappa
    prios = _transform_s6_test_priorities(
        test_channels,
        fzm_test,
        decoupled=False,
        q_weight_kappa=float(primary_kappa),
        gamma_scale=float(primary_gamma),
        target_eval_n=target_eval_n,
    )
    _, _, st = _check_anti_drift_gate_s6(test_df, prios, anti_drift_cfg, strict_band=False)
    return False, float(primary_kappa), float(primary_gamma), prios, st


def _evaluate_pool_s6(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    force_zero_ge: np.ndarray,
    results: Sequence[ModelResult],
    *,
    reg_lambda: float,
    n_meta_folds: int,
    n_trials: int,
    seed: int,
    target_eval_n: int,
    mu_loss: str,
    require_both_mean_and_p10: bool,
    logit_stacker_Cs: Sequence[float],
    logit_stacker_ridge_alphas: Sequence[float],
    allowed_strategies: Sequence[str],
    force_decoupled: bool | None = None,
    q_weight_kappa: float = 1.0,
    gamma_scale: float = 1.0,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Run strictly nested Session 6 Meta-CV + Layer-2 Author-GroupKFold evaluation."""
    sorted_results = sorted(results, key=lambda r: str(r.name))
    meta = evaluate_nested_meta_cv(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        require_both_mean_and_p10=require_both_mean_and_p10,
        mu_loss=mu_loss,
        try_logit_stacking=True,
        logit_stacker_Cs=logit_stacker_Cs,
        logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
        strict_nested_calibration=True,
        optimize_risk_aversion=False,
        allowed_strategies=allowed_strategies,
        try_rank_calibration=True,
        force_decoupled=force_decoupled,
        q_weight_kappa=q_weight_kappa,
        gamma_scale=gamma_scale,
    )
    assert meta["calibration_source"] == "nested_oof_raw", (
        f"Expected calibration_source == 'nested_oof_raw', got {meta['calibration_source']}"
    )

    l2_stats = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=meta["post_primary"],
        meta_strategy=meta["meta_strategy"],
        logit_stacker=meta.get("logit_stacker"),
        rank_blender=meta.get("rank_blender"),
    )

    corrs = compute_prediction_correlation_matrix(sorted_results)
    mean_corr_all, mean_corr_inter = compute_inter_family_correlation_stats(
        sorted_results, corrs["mu_pearson"]
    )
    gate_summary = {
        "l1_mean_298": float(meta["nested_primary"]["mean_298"]),
        "l1_std_298": float(meta["nested_primary"]["std_298"]),
        "l1_p10_298": float(meta["nested_primary"]["p10_298"]),
        "l1_Q": float(meta["nested_primary"]["mean_Q"]),
        "l1_R": float(meta["nested_primary"]["mean_R"]),
        "l1_kept_pct": float(meta["nested_primary"]["mean_kept_pct"]),
        "l1_auc": float(meta["nested_primary"]["binary_auc"]),
        "l1_rho": float(meta["nested_primary"]["spearman_rho"]),
        "l1_logloss_cal": float(meta["nested_primary"]["logloss_cal"]),
        "l1_binary_logloss": float(meta["nested_primary"]["binary_logloss"]),
        "l2_mean_298": float(l2_stats["mean_298"]),
        "l2_p10_298": float(l2_stats["p10_298"]),
        "l2_auc": float(l2_stats["binary_auc"]),
        "l2_rho": float(l2_stats["spearman_rho"]),
        "l2_logloss_cal": float(l2_stats["logloss_cal"]),
        "l2_binary_logloss": float(l2_stats["binary_logloss"]),
        "mean_corr_overall": float(mean_corr_all),
        "mean_corr_inter_family": float(mean_corr_inter),
    }
    return meta, l2_stats, gate_summary


def _compute_s6_model_importance(
    active_results: Sequence[ModelResult],
    meta: dict[str, Any],
) -> dict[str, float]:
    """Compute normalized per-model ensemble importance from simplex weights and logit_stacker."""
    n_models = len(active_results)
    w_simplex = (
        np.asarray(meta["weights_probs_vec"], dtype=np.float64)
        + np.asarray(meta["weights_p_vec"], dtype=np.float64)
        + np.asarray(meta["weights_mu_vec"], dtype=np.float64)
    ) / 3.0

    stacker = meta.get("logit_stacker")
    meta_strat = str(meta.get("meta_strategy", "l1_simplex"))
    if stacker is not None and meta_strat in {"l2_logit_stacker", "meta_hybrid_50_50"}:
        w_stk = np.zeros(n_models, dtype=np.float64)
        coef_p5 = np.asarray(stacker.clf_probs_.coef_, dtype=np.float64)
        coef_pw = np.asarray(stacker.clf_worth_.coef_, dtype=np.float64).ravel()
        coef_mu = np.asarray(stacker.reg_mu_.coef_, dtype=np.float64).ravel()
        for m_idx in range(n_models):
            sl = slice(7 * m_idx, 7 * (m_idx + 1))
            w_stk[m_idx] = (
                float(np.linalg.norm(coef_p5[:, sl]))
                + float(np.linalg.norm(coef_pw[sl]))
                + float(np.linalg.norm(coef_mu[sl]))
            )
        if float(np.sum(w_stk)) > 1e-12:
            w_stk /= float(np.sum(w_stk))
        comb = w_stk if meta_strat == "l2_logit_stacker" else (0.5 * w_simplex + 0.5 * w_stk)
    else:
        comb = w_simplex

    return {str(r.name): float(comb[i]) for i, r in enumerate(active_results)}


def _average_s6_seed_runs(
    seed_runs: Sequence[ModelResult],
    train_df: pd.DataFrame,
    cfg: ProjectConfig,
    bag_seeds: Sequence[int],
    n_trials_final: int,
    target_eval_n: int,
    eval_seed: int,
) -> ModelResult:
    """Average L1/L2 OOF & Test predictions across multi-seed Stage-2 runs."""
    from src.models.base import ModelResult, evaluate_model_predictions

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= int(getattr(cfg, "id_threshold", 713))
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    avg_oof_p1 = np.mean([r.oof_probs_l1 for r in seed_runs], axis=0)
    avg_oof_pw1 = np.mean([r.oof_p_worth_l1 for r in seed_runs], axis=0)
    avg_oof_mu1 = np.mean([r.oof_mu_gain_l1 for r in seed_runs], axis=0)
    avg_test_p1 = np.mean([r.test_probs_l1 for r in seed_runs], axis=0)
    avg_test_pw1 = np.mean([r.test_p_worth_l1 for r in seed_runs], axis=0)
    avg_test_mu1 = np.mean([r.test_mu_gain_l1 for r in seed_runs], axis=0)
    avg_oof_p2 = np.mean([r.oof_probs_l2 for r in seed_runs], axis=0)
    avg_oof_pw2 = np.mean([r.oof_p_worth_l2 for r in seed_runs], axis=0)
    avg_oof_mu2 = np.mean([r.oof_mu_gain_l2 for r in seed_runs], axis=0)

    ref = seed_runs[0]
    use_ovr = bool(
        "hurdle" in ref.name
        or "ridge" in ref.name
        or "rank" in ref.name
        or "residual" in ref.name
        or "harmonic" in ref.name
    )
    m_l1 = evaluate_model_predictions(
        ids_ge,
        y_ge,
        fzm_ge,
        avg_oof_p1,
        avg_oof_pw1,
        avg_oof_mu1,
        n_trials=n_trials_final,
        seed=eval_seed,
        use_overrides=use_ovr,
        target_eval_n=target_eval_n,
    )
    m_l2 = evaluate_model_predictions(
        ids_ge,
        y_ge,
        fzm_ge,
        avg_oof_p2,
        avg_oof_pw2,
        avg_oof_mu2,
        n_trials=n_trials_final,
        seed=eval_seed,
        use_overrides=use_ovr,
        target_eval_n=target_eval_n,
    )
    return ModelResult(
        name=ref.name,
        family=ref.family,
        formulation=f"{ref.formulation}_bag{len(bag_seeds)}",
        oof_probs_l1=avg_oof_p1,
        oof_p_worth_l1=avg_oof_pw1,
        oof_mu_gain_l1=avg_oof_mu1,
        test_probs_l1=avg_test_p1,
        test_p_worth_l1=avg_test_pw1,
        test_mu_gain_l1=avg_test_mu1,
        oof_probs_l2=avg_oof_p2,
        oof_p_worth_l2=avg_oof_pw2,
        oof_mu_gain_l2=avg_oof_mu2,
        metrics_l1=m_l1,
        metrics_l2=m_l2,
        wall_seconds=float(sum(r.wall_seconds for r in seed_runs)),
        peak_rss_mb=float(max(r.peak_rss_mb for r in seed_runs)),
        params={**dict(ref.params), "bag_seeds": list(bag_seeds)},
    )


def _retrain_s6_seed_runs(
    model_name: str,
    existing_model: ModelResult,
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    seeds: Sequence[int],
    n_trials_eval: int,
) -> list[ModelResult]:
    """Retrain a trainable Stage-2 Session 6 model across multiple seeds for Round 4 bagging."""
    from dataclasses import replace as dc_replace
    from src.models import catboost_models, lgbm_models, xgb_models

    if model_name not in _S6_TRAINABLE_STAGE2_MODELS:
        return []

    s6_run = {**s6, "n_sim_trials": int(n_trials_eval)}
    runs: list[ModelResult] = []
    default_seed = int(s6.get("seed", 42))

    for s_val in seeds:
        s_int = int(s_val)
        # Reuse existing cached seed=42 model if it wasn't already bagged
        if s_int == default_seed and "bag_seeds" not in dict(existing_model.params or {}):
            runs.append(existing_model)
            continue

        cfg_s = dc_replace(cfg, seed=s_int, n_sim_trials=int(n_trials_eval))
        s6_s = {**s6_run, "seed": s_int}
        if model_name == "lgbm_v3_ordinal_stack":
            runs.append(
                lgbm_models.train_lgbm_v3_ordinal_stack(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "lgbm_v3_hurdle_298rank":
            runs.append(
                lgbm_models.train_lgbm_v3_hurdle_298rank(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "lgbm_v3_residual_boost":
            runs.append(
                lgbm_models.train_lgbm_v3_residual_boost(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "xgb_v3_ordinal_stack":
            runs.append(
                xgb_models.train_xgb_v3_ordinal_stack(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "xgb_v3_multiclass_stack":
            runs.append(
                xgb_models.train_xgb_v3_multiclass_stack(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "catboost_v3_ordinal_stack":
            runs.append(
                catboost_models.train_catboost_v3_ordinal_stack(
                    cfg_s, profile, train_df, test_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "catboost_v3_multiclass_stack":
            runs.append(
                catboost_models.train_catboost_v3_multiclass_stack(
                    cfg_s, profile, train_df, test_df, stage2_l1, stage2_l2, s6_s, seed=s_int, out_dir=None
                )
            )
    return runs


def _save_final_artifacts_s6(
    cfg: ProjectConfig,
    s6: dict[str, Any],
    artifacts_s6_dir: Path,
    models_s6_final_dir: Path,
    primary_sub_path: Path,
    hedge_sub_path: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    all_pool_map: dict[str, ModelResult],
    active_results: Sequence[ModelResult],
    final_meta: dict[str, Any],
    final_l2: dict[str, Any],
    final_gate: dict[str, float],
    opt_log: dict[str, Any],
    reg_lambda: float,
    anti_drift_cfg: dict[str, Any],
    hedge_kappa_delta: float,
) -> dict[str, Any]:
    """Persist all Session 6 WP3 artifacts, audit CSVs, models_final, and final submissions."""
    from src.models.base import save_model_result
    from src.optimization.metrics import simulate_kaggle_298_splits

    artifacts_s6_dir.mkdir(parents=True, exist_ok=True)
    models_s6_final_dir.mkdir(parents=True, exist_ok=True)

    sorted_active = sorted(active_results, key=lambda r: str(r.name))
    # Only overwrite models_final if saving a fresh run or updating it
    for old_f in list(models_s6_final_dir.glob("*.json")) + list(models_s6_final_dir.glob("*.npz")):
        old_f.unlink(missing_ok=True)
    for r in sorted_active:
        save_model_result(r, models_s6_final_dir)

    id_threshold = int(s6.get("id_threshold", getattr(cfg, "id_threshold", 713)))
    target_eval_n = int(s6.get("target_eval_n", getattr(cfg, "target_eval_n", 298)))
    n_trials = int(s6.get("n_sim_trials", getattr(cfg, "n_sim_trials", 1000)))
    seed = int(s6.get("seed", getattr(cfg, "seed", 42)))

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    test_channels = _compute_s6_raw_and_cal_test_channels(
        active_results=sorted_active,
        final_meta=final_meta,
        reg_lambda=reg_lambda,
    )
    winning_mode = str(final_meta["winning_channel_mode"])
    primary_decoupled = winning_mode == "override_decoupled"
    primary_kappa = float(final_meta.get("q_weight_kappa", 1.0))
    primary_gamma = float(final_meta.get("gamma_scale", 1.0))

    test_prio_primary = _transform_s6_test_priorities(
        test_channels,
        fzm_test,
        decoupled=primary_decoupled,
        q_weight_kappa=primary_kappa,
        gamma_scale=primary_gamma,
        target_eval_n=target_eval_n,
    )
    ok_prim, msg_prim, anti_drift_prim = _check_anti_drift_gate_s6(
        test_df, test_prio_primary, anti_drift_cfg, strict_band=True
    )
    if not ok_prim:
        raise RuntimeError(f"Primary submission failed Anti-Drift Gate: {msg_prim}")

    hedge_decoupled, hedge_kappa, hedge_gamma, test_prio_hedge, anti_drift_hedge = _select_s6_hedge_config(
        test_channels=test_channels,
        test_df=test_df,
        fzm_test=fzm_test,
        anti_drift_cfg=anti_drift_cfg,
        primary_kept_pct=float(anti_drift_prim["test_kept_pct"]),
        primary_kappa=primary_kappa,
        primary_gamma=primary_gamma,
        primary_decoupled=primary_decoupled,
        hedge_kappa_delta=hedge_kappa_delta,
        target_eval_n=target_eval_n,
    )
    ok_hdg, msg_hdg, _ = _check_anti_drift_gate_s6(
        test_df, test_prio_hedge, anti_drift_cfg, strict_band=True
    )
    if not ok_hdg:
        raise RuntimeError(f"Hedge submission failed Anti-Drift Gate: {msg_hdg}")

    expected_sub_ids = None
    if cfg.sample_sub_path.exists():
        sub_sample = pd.read_csv(cfg.sample_sub_path)
        if "id" in sub_sample.columns and len(sub_sample) == 596:
            expected_sub_ids = sub_sample["id"].to_numpy()

    if len(test_ids) == 596:
        write_submission_csv(test_ids, test_prio_primary, primary_sub_path, expected_ids=expected_sub_ids)
        write_submission_csv(test_ids, test_prio_hedge, hedge_sub_path, expected_ids=expected_sub_ids)

    # Evaluate Hedge on L1 Nested OOF & L2 Author-GroupKFold matching exact Hedge config
    nested_probs_cal = final_meta["predictions"]["nested_oof_probs_cal"]
    nested_p_ovr = final_meta["predictions"]["nested_oof_p_ovr"]
    nested_mu_ovr = final_meta["predictions"]["nested_oof_mu_ovr"]

    post_hedge_eval = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=hedge_decoupled,
        q_weight_kappa=hedge_kappa,
        gamma_scale=hedge_gamma,
    )
    post_hedge_eval.temperature_ = 1.0
    post_hedge_eval.temperature_probs_ = 1.0
    nested_hedge_sim = simulate_kaggle_298_splits(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=nested_probs_cal,
        postprocessor=post_hedge_eval,
        force_zero_mask=fzm_ge,
        n_trials=n_trials,
        seed=seed,
        p_worth_override=nested_p_ovr if hedge_decoupled else None,
        mu_gain_override=nested_mu_ovr if hedge_decoupled else None,
    )
    post_hedge_l2 = _clone_postprocessor_with_cal(
        final_meta["post_full_ovr"],
        target_eval_n=target_eval_n,
        decoupled=hedge_decoupled,
        q_weight_kappa=hedge_kappa,
        gamma_scale=hedge_gamma,
    )
    l2_hedge_stats = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=sorted_active,
        weights_probs=final_meta["weights_probs_vec"],
        weights_p=final_meta["weights_p_vec"],
        weights_mu=final_meta["weights_mu_vec"],
        temperature=float(final_meta["temperature"]),
        use_overrides=hedge_decoupled,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=post_hedge_l2,
        meta_strategy=final_meta["meta_strategy"],
        logit_stacker=final_meta.get("logit_stacker"),
        rank_blender=final_meta.get("rank_blender"),
    )

    # Calibration sensitivity curve & cutoff tradeoff curve
    full_probs_raw = final_meta["predictions"]["full_oof_probs_raw"]
    full_probs_cal = final_meta["predictions"]["full_oof_probs_cal"]
    full_p_ovr = final_meta["predictions"]["full_oof_p_ovr"]
    full_mu_ovr = final_meta["predictions"]["full_oof_mu_ovr"]
    use_overrides = bool(final_meta["use_overrides"])

    cal_curve = compute_temperature_sensitivity_curve(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=full_probs_raw,
        force_zero_mask=fzm_ge,
        temps=(0.3, 0.5, 0.75, 0.90, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        n_trials=min(300, n_trials),
        seed=seed,
        p_worth_override=None,
        mu_gain_override=None,
        target_eval_n=target_eval_n,
        decoupled=False,
    )
    cal_curve.to_csv(artifacts_s6_dir / "calibration_curve.csv", index=False)

    cutoff_curve = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=full_probs_cal,
        force_zero_mask=fzm_ge,
        p_worth_override=full_p_ovr if use_overrides else None,
        mu_gain_override=full_mu_ovr if use_overrides else None,
        target_eval_n=target_eval_n,
    )
    cutoff_curve.to_csv(artifacts_s6_dir / "cutoff_tradeoff.csv", index=False)

    # Full-pool correlation matrices (19 models) + active-pool inter-family stats
    full_pool_sorted = sorted(
        [
            next((ar for ar in sorted_active if ar.name == r.name), r)
            for r in all_pool_map.values()
        ],
        key=lambda r: str(r.name),
    )
    corrs_all = compute_prediction_correlation_matrix(full_pool_sorted)
    corrs_all["mu_pearson"].to_csv(artifacts_s6_dir / "correlation_matrix_mu.csv")
    corrs_all["p_pearson"].to_csv(artifacts_s6_dir / "correlation_matrix_p.csv")
    corrs_all["mu_spearman"].to_csv(artifacts_s6_dir / "correlation_matrix_mu_spearman.csv")
    corrs_all["p_spearman"].to_csv(artifacts_s6_dir / "correlation_matrix_p_spearman.csv")
    mean_corr_all_full, mean_corr_inter_full = compute_inter_family_correlation_stats(
        full_pool_sorted, corrs_all["mu_pearson"]
    )
    corrs_act = compute_prediction_correlation_matrix(sorted_active)
    mean_corr_all_act, mean_corr_inter_act = compute_inter_family_correlation_stats(
        sorted_active, corrs_act["mu_pearson"]
    )

    # Nested OOF priorities + error analysis + prior shift audit
    post_oof_primary = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=primary_decoupled,
        q_weight_kappa=primary_kappa,
        gamma_scale=primary_gamma,
    )
    post_oof_primary.temperature_ = 1.0
    post_oof_primary.temperature_probs_ = 1.0
    oof_prios_primary = post_oof_primary.transform(
        nested_probs_cal,
        p_worth_override=nested_p_ovr if primary_decoupled else None,
        mu_gain_override=nested_mu_ovr if primary_decoupled else None,
        force_zero_mask=fzm_ge,
    )
    oof_prios_hedge = post_hedge_eval.transform(
        nested_probs_cal,
        p_worth_override=nested_p_ovr if hedge_decoupled else None,
        mu_gain_override=nested_mu_ovr if hedge_decoupled else None,
        force_zero_mask=fzm_ge,
    )

    p_oof_use = nested_p_ovr if use_overrides else np.clip(1.0 - nested_probs_cal[:, 0], 0.0, 1.0)
    mu_oof_use = nested_mu_ovr if use_overrides else (
        nested_probs_cal @ np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    )
    test_p_audit = (
        test_channels["test_p_ovr_cal"]
        if use_overrides
        else np.clip(1.0 - test_channels["test_probs_cal"][:, 0], 0.0, 1.0)
    )

    doi_ge_df = doi_train_df.loc[ge_mask] if doi_train_df is not None else None
    err_df = build_oof_error_analysis(
        train_ge_df=train_df.loc[ge_mask],
        doi_ge_df=doi_ge_df,
        y_ge=y_ge,
        priorities_ge=oof_prios_primary,
        p_worth_ge=p_oof_use,
        mu_gain_ge=mu_oof_use,
    )
    err_df.to_csv(artifacts_s6_dir / "oof_error_analysis.csv", index=False)

    prior_shift_df = compute_train_test_prior_shift_audit(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=p_oof_use,
        test_p_worth=test_p_audit,
        oof_prios=oof_prios_primary,
        test_prios=test_prio_primary,
    )
    prior_shift_df.to_csv(artifacts_s6_dir / "prior_shift_audit.csv", index=False)

    np.savez_compressed(
        artifacts_s6_dir / "oof_and_test_predictions.npz",
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        nested_oof_probs_raw=final_meta["predictions"]["nested_oof_probs_raw"],
        nested_oof_probs_cal=nested_probs_cal,
        nested_oof_p_ovr=nested_p_ovr,
        nested_oof_mu_ovr=nested_mu_ovr,
        nested_oof_prios_primary=oof_prios_primary,
        nested_oof_prios_hedge=oof_prios_hedge,
        full_oof_probs_raw=full_probs_raw,
        full_oof_probs_cal=full_probs_cal,
        full_oof_p_ovr=full_p_ovr,
        full_oof_mu_ovr=full_mu_ovr,
        test_ids=test_ids,
        force_zero_test=fzm_test,
        test_probs_raw=test_channels["test_probs_raw"],
        test_probs_cal=test_channels["test_probs_cal"],
        test_p_ovr_cal=test_channels["test_p_ovr_cal"],
        test_mu_ovr_cal=test_channels["test_mu_ovr_cal"],
        test_prios_primary=test_prio_primary,
        test_prios_hedge=test_prio_hedge,
    )

    oracle_stats = (
        compute_oracle_ceiling(ids=ids_ge, y_true=y_ge, n_trials=n_trials, seed=seed)
        if len(ids_ge) >= 596
        else {}
    )

    imp_map = _compute_s6_model_importance(sorted_active, final_meta)
    active_idx_map = {r.name: i for i, r in enumerate(sorted_active)}
    w_probs = final_meta["weights_probs_vec"]
    w_p = final_meta["weights_p_vec"]
    w_mu = final_meta["weights_mu_vec"]

    lb_rows: list[dict[str, Any]] = []
    for r in full_pool_sorted:
        idx_a = active_idx_map.get(r.name)
        lb_rows.append(
            {
                "name": r.name,
                "family": r.family,
                "formulation": r.formulation,
                "in_winning_pool": idx_a is not None,
                "effective_weight": float(imp_map.get(r.name, 0.0)),
                "weight_probs": float(w_probs[idx_a]) if idx_a is not None else 0.0,
                "weight_p": float(w_p[idx_a]) if idx_a is not None else 0.0,
                "weight_mu": float(w_mu[idx_a]) if idx_a is not None else 0.0,
                "l1_mean_298": float(r.metrics_l1.get("mean_298", 0.0)),
                "l1_std_298": float(r.metrics_l1.get("std_298", 0.0)),
                "l1_p10_298": float(r.metrics_l1.get("p10_298", 0.0)),
                "l1_mean_Q": float(r.metrics_l1.get("mean_Q", 0.0)),
                "l1_mean_R": float(r.metrics_l1.get("mean_R", 0.0)),
                "l1_kept_pct": float(r.metrics_l1.get("mean_kept_pct", 0.0)),
                "l1_auc": float(r.metrics_l1.get("binary_auc", 0.0)),
                "l1_rho": float(r.metrics_l1.get("spearman_rho", 0.0)),
                "l1_logloss_cal": float(r.metrics_l1.get("logloss_cal", 0.0)),
                "l2_mean_298": float(r.metrics_l2.get("mean_298", 0.0)),
                "l2_auc": float(r.metrics_l2.get("binary_auc", 0.0)),
                "l2_rho": float(r.metrics_l2.get("spearman_rho", 0.0)),
                "wall_seconds": float(r.wall_seconds),
                "peak_rss_mb": float(r.peak_rss_mb),
            }
        )
    lb_df = pd.DataFrame(lb_rows).sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    lb_df.to_csv(artifacts_s6_dir / "leaderboard_session6.csv", index=False)

    summary = {
        "session": "session6",
        "calibration_source": str(final_meta["calibration_source"]),
        "strict_nested_calibration": bool(final_meta["strict_nested_calibration"]),
        "meta_strategy": final_meta["meta_strategy"],
        "hedge_strategy": final_meta["meta_strategy"],
        "mu_loss": final_meta["mu_loss"],
        "reg_lambda": float(reg_lambda),
        "winning_channel_mode": winning_mode,
        "hedge_channel_mode": "override_decoupled" if hedge_decoupled else "prob_derived",
        "use_overrides": use_overrides,
        "hedge_use_overrides": bool(hedge_decoupled),
        "q_weight_kappa": primary_kappa,
        "gamma_scale": primary_gamma,
        "hedge_q_weight_kappa": float(hedge_kappa),
        "hedge_gamma_scale": float(hedge_gamma),
        "temperature": float(final_meta["temperature"]),
        "meta_temperatures": final_meta["meta_temperatures"],
        "platt_p": final_meta["platt_p"],
        "affine_mu": final_meta["affine_mu"],
        "stage1_baseline": opt_log.get("stage1_baseline", {}),
        "winning_pool_mode": opt_log.get("final_config", {}).get("pool_mode", ""),
        "winning_pool_models": [r.name for r in sorted_active],
        "model_importance": imp_map,
        "weights_probs": final_meta["weights_probs"],
        "weights_p": final_meta["weights_p"],
        "weights_mu": final_meta["weights_mu"],
        "meta_weights_probs_mean": final_meta["meta_weights_probs_mean"],
        "meta_weights_probs_std": final_meta["meta_weights_probs_std"],
        "correlation_stats": {
            "full_pool_n_models": len(full_pool_sorted),
            "full_pool_mean_overall_offdiag_mu": float(mean_corr_all_full),
            "full_pool_mean_inter_family_offdiag_mu": float(mean_corr_inter_full),
            "active_pool_n_models": len(sorted_active),
            "active_pool_mean_overall_offdiag_mu": float(mean_corr_all_act),
            "active_pool_mean_inter_family_offdiag_mu": float(mean_corr_inter_act),
        },
        "nested_primary": final_meta["nested_primary"],
        "nested_hedge": {**nested_hedge_sim, "binary_auc": final_meta["nested_primary"]["binary_auc"]},
        "nested_prob_derived": final_meta["nested_prob_derived"],
        "nested_override_decoupled": final_meta["nested_override_decoupled"],
        "layer2_ensemble": final_l2,
        "layer2_hedge": l2_hedge_stats,
        "final_gate": final_gate,
        "anti_drift_primary": anti_drift_prim,
        "anti_drift_hedge": anti_drift_hedge,
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
        "oracle": oracle_stats,
        "models": lb_rows,
        "submission_stats": {
            "primary_path": str(primary_sub_path),
            "hedge_path": str(hedge_sub_path),
            "primary_kept_count": int(np.sum(test_prio_primary > 0.0)),
            "primary_kept_pct": 100.0 * float(np.mean(test_prio_primary > 0.0)),
            "hedge_kept_count": int(np.sum(test_prio_hedge > 0.0)),
            "hedge_kept_pct": 100.0 * float(np.mean(test_prio_hedge > 0.0)),
            "non_paper_headers_zero": int(np.sum(test_prio_primary[fzm_test] == 0.0)),
            "non_paper_headers_total": int(np.sum(fzm_test)),
        },
        "rounds_summary": opt_log.get("rounds", []),
    }

    (artifacts_s6_dir / "optimization_log.json").write_text(
        json.dumps(opt_log, indent=2, default=str), encoding="utf-8"
    )
    (artifacts_s6_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def _clone_postprocessor_with_cal(
    src: OptimalPriorityPostProcessor,
    *,
    target_eval_n: int,
    decoupled: bool,
    q_weight_kappa: float,
    gamma_scale: float,
) -> OptimalPriorityPostProcessor:
    post = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=decoupled,
        q_weight_kappa=float(q_weight_kappa),
        gamma_scale=float(gamma_scale),
    )
    post.temperature_ = float(src.temperature_)
    post.temperature_probs_ = float(getattr(src, "temperature_probs_", src.temperature_))
    post.platt_a_p_ = float(getattr(src, "platt_a_p_", 1.0))
    post.platt_b_p_ = float(getattr(src, "platt_b_p_", 0.0))
    post.affine_a_mu_ = float(getattr(src, "affine_a_mu_", 1.0))
    post.affine_b_mu_ = float(getattr(src, "affine_b_mu_", 0.0))
    post.has_p_calibration_ = bool(getattr(src, "has_p_calibration_", False))
    post.has_mu_calibration_ = bool(getattr(src, "has_mu_calibration_", False))
    return post


def run_session6_optimization_loop(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    config_path: str | Path = "configs/session6.yaml",
    eval_only: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the Session 6 4-round autonomous optimization loop with Anti-Drift & strict nested CV."""
    from src.features.stage2_stack_features import build_or_load_stage2_cache, load_session6_settings

    s6 = load_session6_settings(cfg, config_path=config_path)
    raw = dict(s6.get("raw", {}) or {})
    blending_cfg = dict(raw.get("blending", {}) or {})
    opt_cfg = dict(raw.get("optimization_s6", {}) or {})

    strict_nested = bool(
        opt_cfg.get("strict_nested_calibration", blending_cfg.get("strict_nested_calibration", True))
    )
    if not strict_nested:
        raise ValueError("Session 6 requires strict_nested_calibration=True.")

    seed = int(s6.get("seed", getattr(cfg, "seed", 42)))
    id_threshold = int(s6.get("id_threshold", getattr(cfg, "id_threshold", 713)))
    target_eval_n = int(opt_cfg.get("target_eval_n", s6.get("target_eval_n", 298)))
    n_trials_final = int(opt_cfg.get("n_sim_trials", s6.get("n_sim_trials", 1000)))
    n_trials_search = min(200, n_trials_final)
    n_meta_folds = int(opt_cfg.get("n_meta_folds", blending_cfg.get("n_meta_folds", 5)))
    require_both_mean_and_p10 = bool(blending_cfg.get("require_both_mean_and_p10", True))
    logit_stacker_Cs = tuple(
        float(c) for c in blending_cfg.get("logit_stacker_Cs", [0.0005, 0.001, 0.003, 0.01])
    )
    logit_stacker_ridge_alphas = tuple(
        float(a) for a in blending_cfg.get("logit_stacker_ridge_alphas", [100.0, 300.0, 1000.0])
    )

    accept_cfg = dict(opt_cfg.get("accept_gate", {}) or {})
    min_l1_gain = float(accept_cfg.get("min_l1_gain", 0.0001))
    max_p10_drop = float(accept_cfg.get("max_p10_drop", 0.0002))
    max_l2_drop = float(accept_cfg.get("max_l2_drop", 0.0010))
    anti_drift_cfg = dict(opt_cfg.get("anti_drift", {}) or {})
    hedge_kappa_delta = float(opt_cfg.get("hedge_kappa_delta", 0.08))

    artifacts_s6_dir = Path(out_dir) if out_dir is not None else Path(s6["artifacts_s6_dir"])
    models_s6_final_dir = (
        (artifacts_s6_dir / "models_final")
        if out_dir is not None
        else Path(s6["models_s6_final_dir"])
    )
    if out_dir is not None:
        primary_sub_path = artifacts_s6_dir / "submission.csv"
        hedge_sub_path = artifacts_s6_dir / "submission_hedge.csv"
    else:
        p_prim = str(raw.get("primary_sub_path", "submissions/submission.csv"))
        p_hdg = str(raw.get("hedge_sub_path", "submissions/submission_hedge.csv"))
        primary_sub_path = Path(p_prim) if Path(p_prim).is_absolute() else (cfg.project_root / p_prim)
        hedge_sub_path = Path(p_hdg) if Path(p_hdg).is_absolute() else (cfg.project_root / p_hdg)

    s1_dir = Path(s6["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )

    if eval_only:
        opt_log_path = artifacts_s6_dir / "optimization_log.json"
        if not opt_log_path.exists():
            opt_log_path = Path(s6["artifacts_s6_dir"]) / "optimization_log.json"
        if not opt_log_path.exists():
            raise FileNotFoundError(f"eval_only=True requires optimization_log.json at {opt_log_path}")
        opt_log = json.loads(opt_log_path.read_text(encoding="utf-8"))
        fc = dict(opt_log.get("final_config", {}) or {})

        prefer_dir = models_s6_final_dir if models_s6_final_dir.exists() else Path(s6["models_s6_final_dir"])
        if not prefer_dir.exists():
            prefer_dir = None
        all_pool_map, groups = _load_s6_model_pool(cfg, s6, prefer_final_dir=prefer_dir)
        pool_names = list(fc.get("winning_pool_models", []))
        if pool_names:
            active_results = sorted([all_pool_map[n] for n in pool_names if n in all_pool_map], key=lambda r: r.name)
        else:
            pools = _build_s6_pool_modes(all_pool_map, groups)
            active_results = pools[str(fc.get("pool_mode", "anti_double_count_residual_plus_s1"))]

        active_strategy = str(fc.get("meta_strategy", "l2_logit_stacker"))
        active_reg = float(fc.get("reg_lambda", blending_cfg.get("reg_lambda", 0.012)))
        active_mu_loss = str(fc.get("mu_loss", blending_cfg.get("mu_loss", "huber_rank")))
        active_kappa = float(fc.get("q_weight_kappa", 1.0))
        active_gamma = float(fc.get("gamma_scale", 1.0))
        active_force_dec = fc.get("force_decoupled")
        if active_force_dec is not None:
            active_force_dec = bool(active_force_dec)

        final_meta, final_l2, final_gate = _evaluate_pool_s6(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=active_results,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            force_decoupled=active_force_dec,
            q_weight_kappa=active_kappa,
            gamma_scale=active_gamma,
        )
        return _save_final_artifacts_s6(
            cfg=cfg,
            s6=s6,
            artifacts_s6_dir=artifacts_s6_dir,
            models_s6_final_dir=models_s6_final_dir,
            primary_sub_path=primary_sub_path,
            hedge_sub_path=hedge_sub_path,
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            all_pool_map=all_pool_map,
            active_results=active_results,
            final_meta=final_meta,
            final_l2=final_l2,
            final_gate=final_gate,
            opt_log=opt_log,
            reg_lambda=active_reg,
            anti_drift_cfg=anti_drift_cfg,
            hedge_kappa_delta=hedge_kappa_delta,
        )

    all_pool_map, groups = _load_s6_model_pool(cfg, s6)
    pool_modes = _build_s6_pool_modes(all_pool_map, groups)

    # Record Stage-1 Baseline (4-Encoder S5 Blend + S5 Gate5 Reference)
    s5_encoders = [all_pool_map[n] for n in groups["s5_encoders"] if n in all_pool_map]
    s5_meta, s5_l2, s5_gate = _evaluate_pool_s6(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=s5_encoders,
        reg_lambda=float(blending_cfg.get("reg_lambda", 0.012)),
        n_meta_folds=n_meta_folds,
        n_trials=n_trials_final,
        seed=seed,
        target_eval_n=target_eval_n,
        mu_loss=str(blending_cfg.get("mu_loss", "huber_rank")),
        require_both_mean_and_p10=require_both_mean_and_p10,
        logit_stacker_Cs=logit_stacker_Cs,
        logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
        allowed_strategies=["l1_simplex", "l2_logit_stacker", "meta_hybrid_50_50"],
    )
    gate5_path = Path(s6["artifacts_s5_dir"]) / "gate5_summary.json"
    s5_ref_summary: dict[str, Any] = {}
    if gate5_path.exists():
        g5 = json.loads(gate5_path.read_text(encoding="utf-8"))
        scb = dict(g5.get("stage1_cross_family_blend") or {})
        for ref_key in ("s5_plus_s4_plugin", "s5_plus_s4_risk_averse"):
            entry = dict(scb.get(ref_key) or {})
            if entry:
                np_e = dict(entry.get("nested_primary") or {})
                l2_e = dict(entry.get("layer2_primary") or {})
                s5_ref_summary[ref_key] = {
                    "n_models": int(entry.get("n_models", 0)),
                    "meta_strategy": str(entry.get("meta_strategy", "")),
                    "winning_channel_mode": str(entry.get("winning_channel_mode", "")),
                    "q_weight_kappa": float(entry.get("q_weight_kappa", 1.0)),
                    "gamma_scale": float(entry.get("gamma_scale", 1.0)),
                    "l1_mean_298": float(np_e.get("mean_298", 0.0)),
                    "l1_p10_298": float(np_e.get("p10_298", 0.0)),
                    "l1_auc": float(np_e.get("binary_auc", 0.0)),
                    "l1_logloss_cal": float(np_e.get("logloss_cal", 0.0)),
                    "l2_mean_298": float(l2_e.get("mean_298", 0.0)),
                    "oof_kept_pct_298": float(entry.get("oof_kept_pct_298", 0.0)),
                    "test_kept_pct": float(entry.get("test_kept_pct", 0.0)),
                }

    # Initial Session 6 Baseline: all_s5_s6 + l1_simplex
    active_pool_mode = "all_s5_s6"
    active_results = list(pool_modes[active_pool_mode])
    active_strategy = "l1_simplex"
    active_reg = float(blending_cfg.get("reg_lambda", 0.012))
    active_mu_loss = str(blending_cfg.get("mu_loss", "huber_rank"))
    active_kappa = 1.0
    active_gamma = 1.0
    active_force_dec: bool | None = None

    with resource_monitor("s6_initial_baseline", _LOGGER):
        best_meta, best_l2, best_gate = _evaluate_pool_s6(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=active_results,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
        )
    init_tc = _compute_s6_raw_and_cal_test_channels(active_results, best_meta, active_reg)
    init_prios = _transform_s6_test_priorities(
        init_tc,
        fzm_test,
        decoupled=(best_meta["winning_channel_mode"] == "override_decoupled"),
        q_weight_kappa=active_kappa,
        gamma_scale=active_gamma,
        target_eval_n=target_eval_n,
    )
    _, _, best_anti_drift = _check_anti_drift_gate_s6(test_df, init_prios, anti_drift_cfg, strict_band=True)

    opt_log: dict[str, Any] = {
        "session": "session6",
        "strict_nested_calibration": True,
        "calibration_source": "nested_oof_raw",
        "stage1_baseline": {
            "s5_4encoders_live": {
                "meta_strategy": s5_meta["meta_strategy"],
                "winning_channel_mode": s5_meta["winning_channel_mode"],
                "gate_metrics": s5_gate,
            },
            "s5_blend_reference": s5_ref_summary,
        },
        "initial_baseline": {
            "pool_mode": active_pool_mode,
            "meta_strategy": active_strategy,
            "reg_lambda": active_reg,
            "mu_loss": active_mu_loss,
            "gate_metrics": best_gate,
            "anti_drift": best_anti_drift,
        },
        "rounds": [],
    }

    # ------------------------------------------------------------------
    # Round 1: Anti-Double-Counting Pool & Meta Strategy
    # ------------------------------------------------------------------
    t0_r1 = time.perf_counter()
    r1_pool_modes = [str(x) for x in opt_cfg.get("round1_pool_modes", list(pool_modes.keys()))]
    r1_strategies = [str(x) for x in opt_cfg.get("round1_strategies", ["l1_simplex", "l2_logit_stacker", "meta_hybrid", "rank_calibrated_blend"])]
    r1_trials: list[dict[str, Any]] = []
    best_r1_cand: tuple[str, str, float, float] | None = None

    for p_mode in r1_pool_modes:
        if p_mode not in pool_modes:
            continue
        p_results = pool_modes[p_mode]
        for s_name in r1_strategies:
            c_meta, c_l2, c_gate = _evaluate_pool_s6(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                results=p_results,
                reg_lambda=active_reg,
                n_meta_folds=n_meta_folds,
                n_trials=n_trials_search,
                seed=seed,
                target_eval_n=target_eval_n,
                mu_loss=active_mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
                allowed_strategies=[s_name],
            )
            c_tc = _compute_s6_raw_and_cal_test_channels(p_results, c_meta, active_reg)
            c_prios = _transform_s6_test_priorities(
                c_tc,
                fzm_test,
                decoupled=(c_meta["winning_channel_mode"] == "override_decoupled"),
                q_weight_kappa=1.0,
                gamma_scale=1.0,
                target_eval_n=target_eval_n,
            )
            ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
            gate_ok, gate_msg = check_accept_reject_gate(
                best_gate, c_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            r1_trials.append(
                {
                    "pool_mode": p_mode,
                    "strategy": c_meta["meta_strategy"],
                    "winning_channel_mode": c_meta["winning_channel_mode"],
                    "anti_drift_ok": ad_ok,
                    "anti_drift_msg": ad_msg,
                    "test_kept_pct": ad_st.get("test_kept_pct"),
                    "lpnmr_kept_pct": (ad_st.get("venue_kept_pct") or {}).get("lpnmr"),
                    "gate_ok": gate_ok,
                    "gate_msg": gate_msg,
                    **c_gate,
                }
            )
            if ad_ok and gate_ok:
                score_key = (float(c_gate["l1_mean_298"]), float(c_gate["l1_p10_298"]))
                if best_r1_cand is None or score_key > (best_r1_cand[2], best_r1_cand[3]):
                    best_r1_cand = (p_mode, str(c_meta["meta_strategy"]), score_key[0], score_key[1])

    accepted_r1 = False
    reason_r1 = "REJECTED (no pool x strategy passed Accept/Reject + Anti-Drift Gate)"
    if best_r1_cand is not None:
        win_p_mode, win_strat, _, _ = best_r1_cand
        cand_res = pool_modes[win_p_mode]
        cand_meta, cand_l2, cand_gate = _evaluate_pool_s6(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=cand_res,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[win_strat],
        )
        c_tc = _compute_s6_raw_and_cal_test_channels(cand_res, cand_meta, active_reg)
        c_prios = _transform_s6_test_priorities(
            c_tc,
            fzm_test,
            decoupled=(cand_meta["winning_channel_mode"] == "override_decoupled"),
            q_weight_kappa=1.0,
            gamma_scale=1.0,
            target_eval_n=target_eval_n,
        )
        ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
        gate_ok, gate_msg = check_accept_reject_gate(
            best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r1 = bool(ad_ok and gate_ok)
        reason_r1 = f"{gate_msg} | {ad_msg}"
        if accepted_r1:
            active_pool_mode = win_p_mode
            active_results = list(cand_res)
            active_strategy = str(cand_meta["meta_strategy"])
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
            best_anti_drift = ad_st

    opt_log["rounds"].append(
        {
            "round": 1,
            "name": "anti_double_counting_pool_and_meta_strategy",
            "status": "ACCEPTED" if accepted_r1 else "REJECTED",
            "reason": reason_r1,
            "chosen_pool_mode": active_pool_mode,
            "chosen_strategy": active_strategy,
            "chosen_gate": best_gate,
            "chosen_anti_drift": best_anti_drift,
            "trials": r1_trials,
            "wall_seconds": round(time.perf_counter() - t0_r1, 2),
        }
    )

    # ------------------------------------------------------------------
    # Round 2: reg_lambda & mu_loss Sweep
    # ------------------------------------------------------------------
    t0_r2 = time.perf_counter()
    r2_lambdas = [float(x) for x in opt_cfg.get("round2_reg_lambdas", [0.005, 0.012, 0.025, 0.05])]
    r2_mu_losses = [str(x) for x in opt_cfg.get("round2_mu_losses", ["mse", "huber_rank", "direct_dcg_surrogate"])]
    r2_trials: list[dict[str, Any]] = []
    best_r2_cand: tuple[float, str, float, float] | None = None

    for r_lam in r2_lambdas:
        for m_loss in r2_mu_losses:
            c_meta, c_l2, c_gate = _evaluate_pool_s6(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                results=active_results,
                reg_lambda=r_lam,
                n_meta_folds=n_meta_folds,
                n_trials=n_trials_search,
                seed=seed,
                target_eval_n=target_eval_n,
                mu_loss=m_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
                allowed_strategies=[active_strategy],
            )
            c_tc = _compute_s6_raw_and_cal_test_channels(active_results, c_meta, r_lam)
            c_prios = _transform_s6_test_priorities(
                c_tc,
                fzm_test,
                decoupled=(c_meta["winning_channel_mode"] == "override_decoupled"),
                q_weight_kappa=active_kappa,
                gamma_scale=active_gamma,
                target_eval_n=target_eval_n,
            )
            ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
            gate_ok, gate_msg = check_accept_reject_gate(
                best_gate, c_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            r2_trials.append(
                {
                    "reg_lambda": r_lam,
                    "mu_loss": m_loss,
                    "anti_drift_ok": ad_ok,
                    "test_kept_pct": ad_st.get("test_kept_pct"),
                    "gate_ok": gate_ok,
                    "gate_msg": gate_msg,
                    **c_gate,
                }
            )
            if ad_ok and gate_ok:
                score_key = (float(c_gate["l1_mean_298"]), float(c_gate["l1_p10_298"]))
                if best_r2_cand is None or score_key > (best_r2_cand[2], best_r2_cand[3]):
                    best_r2_cand = (r_lam, m_loss, score_key[0], score_key[1])

    accepted_r2 = False
    reason_r2 = f"REJECTED (default reg_lambda={active_reg}, mu_loss={active_mu_loss} remains optimal)"
    if best_r2_cand is not None:
        win_lam, win_ml, _, _ = best_r2_cand
        cand_meta, cand_l2, cand_gate = _evaluate_pool_s6(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=active_results,
            reg_lambda=win_lam,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=win_ml,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
        )
        c_tc = _compute_s6_raw_and_cal_test_channels(active_results, cand_meta, win_lam)
        c_prios = _transform_s6_test_priorities(
            c_tc,
            fzm_test,
            decoupled=(cand_meta["winning_channel_mode"] == "override_decoupled"),
            q_weight_kappa=active_kappa,
            gamma_scale=active_gamma,
            target_eval_n=target_eval_n,
        )
        ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
        gate_ok, gate_msg = check_accept_reject_gate(
            best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r2 = bool(ad_ok and gate_ok)
        reason_r2 = f"{gate_msg} | {ad_msg}"
        if accepted_r2:
            active_reg, active_mu_loss = win_lam, win_ml
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
            best_anti_drift = ad_st

    opt_log["rounds"].append(
        {
            "round": 2,
            "name": "reg_lambda_and_mu_loss_sweep",
            "status": "ACCEPTED" if accepted_r2 else "REJECTED",
            "reason": reason_r2,
            "chosen_reg_lambda": active_reg,
            "chosen_mu_loss": active_mu_loss,
            "chosen_gate": best_gate,
            "trials": r2_trials,
            "wall_seconds": round(time.perf_counter() - t0_r2, 2),
        }
    )

    # ------------------------------------------------------------------
    # Round 3: Risk-Averse Cutoff + Anti-Drift Calibration
    # ------------------------------------------------------------------
    t0_r3 = time.perf_counter()
    r3_kappas = [float(x) for x in opt_cfg.get("round3_kappa_grid", [0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30])]
    r3_gammas = [float(x) for x in opt_cfg.get("round3_gamma_grid", [0.85, 0.92, 1.00, 1.08])]
    r3_dec_modes = [bool(x) for x in opt_cfg.get("round3_decoupled_modes", [True, False])]

    r3_test_ch = _compute_s6_raw_and_cal_test_channels(active_results, best_meta, active_reg)
    nested_p5 = best_meta["predictions"]["nested_oof_probs_cal"]
    nested_pw = best_meta["predictions"]["nested_oof_p_ovr"]
    nested_mu = best_meta["predictions"]["nested_oof_mu_ovr"]

    from src.optimization.metrics import simulate_kaggle_298_splits

    r3_trials: list[dict[str, Any]] = []
    best_r3_cand: tuple[bool, float, float, float, float] | None = None

    for dec_mode in r3_dec_modes:
        for k_val in r3_kappas:
            for g_val in r3_gammas:
                c_prios = _transform_s6_test_priorities(
                    r3_test_ch,
                    fzm_test,
                    decoupled=dec_mode,
                    q_weight_kappa=k_val,
                    gamma_scale=g_val,
                    target_eval_n=target_eval_n,
                )
                ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
                if not ad_ok:
                    r3_trials.append(
                        {
                            "decoupled": dec_mode,
                            "q_weight_kappa": k_val,
                            "gamma_scale": g_val,
                            "anti_drift_ok": False,
                            "anti_drift_msg": ad_msg,
                            "test_kept_pct": ad_st.get("test_kept_pct"),
                        }
                    )
                    continue

                p_oof = OptimalPriorityPostProcessor(
                    target_eval_n=target_eval_n,
                    decoupled=dec_mode,
                    q_weight_kappa=k_val,
                    gamma_scale=g_val,
                )
                p_oof.temperature_ = 1.0
                p_oof.temperature_probs_ = 1.0
                sim_l1 = simulate_kaggle_298_splits(
                    ids=ids_ge,
                    y_true=y_ge,
                    oof_probs=nested_p5,
                    postprocessor=p_oof,
                    force_zero_mask=fzm_ge,
                    n_trials=n_trials_search,
                    seed=seed,
                    p_worth_override=nested_pw if dec_mode else None,
                    mu_gain_override=nested_mu if dec_mode else None,
                )
                d_l1 = float(sim_l1["mean_298"] - best_gate["l1_mean_298"])
                d_p10 = float(sim_l1["p10_298"] - best_gate["l1_p10_298"])
                r3_trials.append(
                    {
                        "decoupled": dec_mode,
                        "q_weight_kappa": k_val,
                        "gamma_scale": g_val,
                        "anti_drift_ok": True,
                        "test_kept_pct": ad_st.get("test_kept_pct"),
                        "lpnmr_kept_pct": (ad_st.get("venue_kept_pct") or {}).get("lpnmr"),
                        "l1_mean_298": float(sim_l1["mean_298"]),
                        "l1_p10_298": float(sim_l1["p10_298"]),
                        "oof_kept_pct": float(sim_l1["mean_kept_pct"]),
                    }
                )
                if d_l1 > min_l1_gain and d_p10 >= -max_p10_drop:
                    sk = (float(sim_l1["mean_298"]), float(sim_l1["p10_298"]))
                    if best_r3_cand is None or sk > (best_r3_cand[3], best_r3_cand[4]):
                        best_r3_cand = (dec_mode, k_val, g_val, sk[0], sk[1])

    accepted_r3 = False
    reason_r3 = (
        f"REJECTED (baseline kappa={active_kappa}, gamma={active_gamma}, "
        f"decoupled={best_meta['winning_channel_mode'] == 'override_decoupled'} remains optimal under Gate + Anti-Drift)"
    )
    if best_r3_cand is not None:
        win_dec, win_k, win_g, _, _ = best_r3_cand
        cand_meta, cand_l2, cand_gate = _evaluate_pool_s6(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=active_results,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            force_decoupled=win_dec,
            q_weight_kappa=win_k,
            gamma_scale=win_g,
        )
        c_prios = _transform_s6_test_priorities(
            _compute_s6_raw_and_cal_test_channels(active_results, cand_meta, active_reg),
            fzm_test,
            decoupled=win_dec,
            q_weight_kappa=win_k,
            gamma_scale=win_g,
            target_eval_n=target_eval_n,
        )
        ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
        gate_ok, gate_msg = check_accept_reject_gate(
            best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r3 = bool(ad_ok and gate_ok)
        reason_r3 = f"{gate_msg} | {ad_msg}"
        if accepted_r3:
            active_force_dec = win_dec
            active_kappa = win_k
            active_gamma = win_g
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate
            best_anti_drift = ad_st

    opt_log["rounds"].append(
        {
            "round": 3,
            "name": "risk_averse_cutoff_and_anti_drift",
            "status": "ACCEPTED" if accepted_r3 else "REJECTED",
            "reason": reason_r3,
            "chosen_decoupled": best_meta["winning_channel_mode"] == "override_decoupled",
            "chosen_kappa": active_kappa,
            "chosen_gamma_scale": active_gamma,
            "chosen_gate": best_gate,
            "chosen_anti_drift": best_anti_drift,
            "n_anti_drift_survivors": sum(1 for t in r3_trials if t.get("anti_drift_ok")),
            "trials": r3_trials,
            "wall_seconds": round(time.perf_counter() - t0_r3, 2),
        }
    )

    # ------------------------------------------------------------------
    # Round 4: Multi-Seed Bagging for Top-3 Trainable Stage-2 Models
    # ------------------------------------------------------------------
    t0_r4 = time.perf_counter()
    bag_seeds = [int(s) for s in opt_cfg.get("round4_bag_seeds", [42, 1042, 2042])]
    top_k_bag = int(opt_cfg.get("round4_top_k_models", 3))
    imp_map = _compute_s6_model_importance(active_results, best_meta)
    trainable_ranked = sorted(
        [r for r in active_results if r.name in _S6_TRAINABLE_STAGE2_MODELS],
        key=lambda r: (imp_map.get(r.name, 0.0), float(r.metrics_l1.get("mean_298", 0.0))),
        reverse=True,
    )
    selected_for_bag = trainable_ranked[:top_k_bag]

    bagged_updates: list[ModelResult] = []
    if selected_for_bag:
        stage2_l1 = build_or_load_stage2_cache(
            cfg=cfg, profile=profile, layer="layer1", config_path=config_path, force_rebuild=False
        )
        stage2_l2 = build_or_load_stage2_cache(
            cfg=cfg, profile=profile, layer="layer2", config_path=config_path, force_rebuild=False
        )
        for mod in selected_for_bag:
            s_runs = _retrain_s6_seed_runs(
                model_name=mod.name,
                existing_model=mod,
                cfg=cfg,
                profile=profile,
                train_df=train_df,
                test_df=test_df,
                stage2_l1=stage2_l1,
                stage2_l2=stage2_l2,
                s6=s6,
                seeds=bag_seeds,
                n_trials_eval=n_trials_final,
            )
            if len(s_runs) >= 2:
                bagged_updates.append(
                    _average_s6_seed_runs(
                        s_runs, train_df, cfg, bag_seeds, n_trials_final, target_eval_n, seed
                    )
                )

    accepted_r4 = False
    reason_r4 = "REJECTED (no trainable Stage-2 models eligible for bagging)"
    cand_gate_r4: dict[str, float] = {}
    cand_ad_r4: dict[str, Any] = {}
    if bagged_updates:
        cand_pool = sorted(_replace_models_in_pool(active_results, bagged_updates), key=lambda r: r.name)
        cand_meta, cand_l2, cand_gate_r4 = _evaluate_pool_s6(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=cand_pool,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            force_decoupled=active_force_dec,
            q_weight_kappa=active_kappa,
            gamma_scale=active_gamma,
        )
        c_prios = _transform_s6_test_priorities(
            _compute_s6_raw_and_cal_test_channels(cand_pool, cand_meta, active_reg),
            fzm_test,
            decoupled=(cand_meta["winning_channel_mode"] == "override_decoupled"),
            q_weight_kappa=active_kappa,
            gamma_scale=active_gamma,
            target_eval_n=target_eval_n,
        )
        ad_ok, ad_msg, cand_ad_r4 = _check_anti_drift_gate_s6(test_df, c_prios, anti_drift_cfg, strict_band=True)
        gate_ok, gate_msg = check_accept_reject_gate(
            best_gate, cand_gate_r4, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r4 = bool(ad_ok and gate_ok)
        reason_r4 = f"{gate_msg} | {ad_msg}"
        if accepted_r4:
            active_results = cand_pool
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate_r4
            best_anti_drift = cand_ad_r4

    opt_log["rounds"].append(
        {
            "round": 4,
            "name": "multiseed_bagging_top_stage2",
            "status": "ACCEPTED" if accepted_r4 else "REJECTED",
            "reason": reason_r4,
            "bagged_models": [m.name for m in bagged_updates],
            "bag_seeds": bag_seeds,
            "candidate_gate": cand_gate_r4,
            "candidate_anti_drift": cand_ad_r4,
            "wall_seconds": round(time.perf_counter() - t0_r4, 2),
        }
    )

    opt_log["final_config"] = {
        "pool_mode": active_pool_mode,
        "winning_pool_models": [r.name for r in sorted(active_results, key=lambda r: r.name)],
        "meta_strategy": active_strategy,
        "reg_lambda": active_reg,
        "mu_loss": active_mu_loss,
        "force_decoupled": active_force_dec,
        "winning_channel_mode": best_meta["winning_channel_mode"],
        "q_weight_kappa": active_kappa,
        "gamma_scale": active_gamma,
        "strict_nested_calibration": True,
        "calibration_source": "nested_oof_raw",
    }

    return _save_final_artifacts_s6(
        cfg=cfg,
        s6=s6,
        artifacts_s6_dir=artifacts_s6_dir,
        models_s6_final_dir=models_s6_final_dir,
        primary_sub_path=primary_sub_path,
        hedge_sub_path=hedge_sub_path,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        all_pool_map=all_pool_map,
        active_results=active_results,
        final_meta=best_meta,
        final_l2=best_l2,
        final_gate=best_gate,
        opt_log=opt_log,
        reg_lambda=active_reg,
        anti_drift_cfg=anti_drift_cfg,
        hedge_kappa_delta=hedge_kappa_delta,
    )


# ==============================================================================
# Session 8 WP3: Strictly Nested Meta-Ensembling & Prior-Shift Guard
# ==============================================================================

_S8_TRAINABLE_STAGE2_MODELS: tuple[str, ...] = (
    "lgbm_v4_residual_bc",
    "lgbm_v4_ordinal_full2494",
    "lgbm_v4_hurdle_full2494",
    "xgb_v4_multiclass_full2494",
    "xgb_v4_ordinal_full2494",
    "catboost_v4_multiclass_full2494",
    "catboost_v4_ordinal_full2494",
)

_S8_SUBVENUE_ORDER: tuple[str, ...] = ("lics_main", "cav_main", "kr_main", "lpnmr_main")


def _compute_canonical_subvenue_aucs(
    y_ge: np.ndarray,
    p_worth_scores: np.ndarray,
    sub_venues_ge: np.ndarray | None,
    venues_ge: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute canonical Binary AUC (y > 1) overall and per subvenue (lics_main, cav_main, kr_main, lpnmr_main)."""
    y_bin = (np.asarray(y_ge, dtype=np.int64) > 1).astype(np.int64)
    p_arr = np.clip(np.asarray(p_worth_scores, dtype=np.float64), 0.0, 1.0)
    out: dict[str, float] = {
        "overall": float(roc_auc_score(y_bin, p_arr)) if len(np.unique(y_bin)) > 1 else 0.5
    }
    sv_arr = (
        np.asarray(sub_venues_ge, dtype=str)
        if sub_venues_ge is not None
        else (np.asarray([f"{str(v).strip().lower()}_main" for v in venues_ge], dtype=str) if venues_ge is not None else None)
    )
    for sv in _S8_SUBVENUE_ORDER:
        if sv_arr is not None:
            mask = sv_arr == sv
            if int(np.sum(mask)) > 1 and len(np.unique(y_bin[mask])) > 1:
                out[sv] = float(roc_auc_score(y_bin[mask], p_arr[mask]))
                continue
        out[sv] = 0.5
    return out


def _decompose_test_prior_shift(
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_p_worth: Any,
    test_p_worth: Any,
    oof_prios: Any,
    test_prios: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Decompose Test Pred Shift into (venue, year) composition shift vs residual spurious drift."""
    base_df = compute_train_test_prior_shift_audit(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_p_worth,
        test_p_worth=test_p_worth,
        oof_prios=oof_prios,
        test_prios=test_prios,
    )
    label_col = "Label" if "Label" in train_ge_df.columns else "y_true"
    y_oof = train_ge_df[label_col].to_numpy(dtype=np.float64)
    oof_worth = (y_oof > 1.0).astype(np.float64)
    oof_v = train_ge_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    test_v = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    oof_yr = (
        pd.to_numeric(train_ge_df["year"], errors="coerce").fillna(-1).astype(int).to_numpy()
        if "year" in train_ge_df.columns
        else np.full(len(train_ge_df), -1, dtype=int)
    )
    test_yr = (
        pd.to_numeric(test_df["year"], errors="coerce").fillna(-1).astype(int).to_numpy()
        if "year" in test_df.columns
        else np.full(len(test_df), -1, dtype=int)
    )

    overall_rate = float(np.mean(oof_worth)) if len(oof_worth) > 0 else 0.0
    venue_rates: dict[str, float] = {}
    vy_rates: dict[tuple[str, int], float] = {}
    for v_tok in np.unique(oof_v):
        mv = oof_v == v_tok
        venue_rates[str(v_tok)] = float(np.mean(oof_worth[mv])) if np.any(mv) else overall_rate
    for idx_r in range(len(oof_v)):
        key = (str(oof_v[idx_r]), int(oof_yr[idx_r]))
        if key not in vy_rates:
            mvy = (oof_v == key[0]) & (oof_yr == key[1])
            vy_rates[key] = float(np.mean(oof_worth[mvy]))

    row_expected_test = np.array(
        [
            vy_rates.get((str(test_v[i]), int(test_yr[i])), venue_rates.get(str(test_v[i]), overall_rate))
            for i in range(len(test_df))
        ],
        dtype=np.float64,
    )

    exp_vy_list: list[float] = []
    comp_shift_list: list[float] = []
    tot_shift_list: list[float] = []
    spurious_list: list[float] = []
    per_venue_summary: dict[str, dict[str, float]] = {}

    for _, row in base_df.iterrows():
        v_key = str(row["venue"])
        if v_key == "ALL":
            exp_pct = 100.0 * float(np.mean(row_expected_test)) if len(row_expected_test) > 0 else 0.0
        else:
            m_t = test_v == v_key
            exp_pct = 100.0 * float(np.mean(row_expected_test[m_t])) if np.any(m_t) else float(row["oof_true_worth_pct"])
        comp_pp = exp_pct - float(row["oof_true_worth_pct"])
        tot_pp = float(row["pred_worth_shift_pp"])
        spurious_pp = tot_pp - comp_pp
        exp_vy_list.append(exp_pct)
        comp_shift_list.append(comp_pp)
        tot_shift_list.append(tot_pp)
        spurious_list.append(spurious_pp)
        per_venue_summary[v_key] = {
            "n_oof": int(row["n_oof"]),
            "n_test": int(row["n_test"]),
            "oof_true_worth_pct": float(row["oof_true_worth_pct"]),
            "expected_test_worth_vy": float(exp_pct),
            "true_composition_shift_pp": float(comp_pp),
            "oof_pred_worth_pct": float(row["oof_pred_worth_pct"]),
            "test_pred_worth_pct": float(row["test_pred_worth_pct"]),
            "total_pred_shift_pp": float(tot_pp),
            "spurious_drift_pp": float(spurious_pp),
            "oof_kept_pct": float(row["oof_kept_pct"]),
            "test_kept_pct": float(row["test_kept_pct"]),
            "kept_shift_pp": float(row["kept_shift_pp"]),
        }

    audit_df = base_df.copy()
    audit_df["expected_test_worth_vy"] = exp_vy_list
    audit_df["true_composition_shift_pp"] = comp_shift_list
    audit_df["total_pred_shift_pp"] = tot_shift_list
    audit_df["spurious_drift_pp"] = spurious_list

    summary = {
        "overall": per_venue_summary.get("ALL", {}),
        "by_venue": per_venue_summary,
    }
    return audit_df, summary


def _check_anti_drift_gate_s8(
    test_df: pd.DataFrame,
    test_prios: np.ndarray,
    anti_drift_cfg: dict[str, Any],
    *,
    mode: str = "primary",
    primary_kept_pct: float | None = None,
    strict_band: bool = True,
    strict_hedge_delta: bool = True,
) -> tuple[bool, str, dict[str, Any]]:
    """Enforce Session 8 Primary or Hedge Anti-Drift & forensic bounds from configs/session8.yaml."""
    prios = np.asarray(test_prios, dtype=np.float64)
    if len(prios) != 596 or len(test_df) != 596:
        return False, f"Invalid row count {len(prios)} != 596", {}
    if not np.all(np.isfinite(prios)) or np.any(prios < 0.0):
        return False, "Non-finite or negative priorities", {}

    kept_mask = prios > 0.0
    test_kept_pct = 100.0 * float(np.mean(kept_mask))
    overall_mean_prio = float(np.mean(prios))

    min_pct = float(anti_drift_cfg["kept_min_pct"]) if strict_band else 45.0
    max_pct = float(anti_drift_cfg["kept_max_pct"]) if strict_band else 65.0
    max_lpnmr = float(anti_drift_cfg["max_lpnmr_pct"])
    max_mean_prio = float(anti_drift_cfg["max_mean_prio"])

    ids = test_df["id"].to_numpy(dtype=np.int64)
    venues = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    fzm = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )
    auth_miss = (
        test_df["is_author_missing"].to_numpy(dtype=np.int64)
        if "is_author_missing" in test_df.columns
        else np.zeros(len(test_df), dtype=np.int64)
    )

    reasons: list[str] = []
    if int(np.sum(fzm)) != 16 or not np.all(prios[fzm] == 0.0):
        reasons.append("non_paper_header_nonzero")

    idx_1372 = np.flatnonzero(ids == 1372)
    idx_1626 = np.flatnonzero(ids == 1626)
    if len(idx_1372) == 0 or float(prios[idx_1372[0]]) <= 0.0:
        reasons.append("ID_1372_not_positive")
    if len(idx_1626) == 0 or float(prios[idx_1626[0]]) <= 0.0:
        reasons.append("ID_1626_not_positive")

    if not (min_pct <= test_kept_pct <= max_pct):
        reasons.append(f"test_kept_pct={test_kept_pct:.2f}% outside [{min_pct:.1f}%, {max_pct:.1f}%]")

    venue_kept: dict[str, float] = {}
    for v_name in ("cav", "kr", "lics", "lpnmr"):
        v_mask = venues == v_name
        venue_kept[v_name] = 100.0 * float(np.mean(kept_mask[v_mask])) if np.any(v_mask) else 0.0

    if not (60.0 <= venue_kept["lpnmr"] < max_lpnmr):
        reasons.append(f"lpnmr_kept={venue_kept['lpnmr']:.2f}% not in [60.0%, {max_lpnmr:.1f}%)")

    if mode == "primary" and "lics_min_pct" in anti_drift_cfg and "lics_max_pct" in anti_drift_cfg:
        lics_lo = float(anti_drift_cfg["lics_min_pct"])
        lics_hi = float(anti_drift_cfg["lics_max_pct"])
        if not (lics_lo <= venue_kept["lics"] <= lics_hi):
            reasons.append(f"lics_kept={venue_kept['lics']:.2f}% outside [{lics_lo:.1f}%, {lics_hi:.1f}%]")

    if not (40.0 <= venue_kept["cav"] <= 70.0):
        reasons.append(f"cav_kept={venue_kept['cav']:.2f}% outside [40.0%, 70.0%]")
    if not (70.0 <= venue_kept["kr"] <= 95.0):
        reasons.append(f"kr_kept={venue_kept['kr']:.2f}% outside [70.0%, 95.0%]")

    am1_mask = auth_miss == 1
    am0_mask = auth_miss == 0
    kept_am1 = float(np.mean(kept_mask[am1_mask])) if np.any(am1_mask) else 0.0
    kept_am0 = float(np.mean(kept_mask[am0_mask])) if np.any(am0_mask) else 1.0
    mean_am1 = float(np.mean(prios[am1_mask])) if np.any(am1_mask) else 0.0
    if not (kept_am1 < kept_am0):
        reasons.append(f"auth_missing_kept {kept_am1:.4f} >= {kept_am0:.4f}")
    if not (mean_am1 < max_mean_prio):
        reasons.append(f"auth_missing_mean {mean_am1:.4f} >= {max_mean_prio:.2f}")
    if not (overall_mean_prio < max_mean_prio):
        reasons.append(f"overall_mean_prio {overall_mean_prio:.4f} >= {max_mean_prio:.2f}")

    delta_below_primary_pp: float | None = None
    if mode == "hedge" and primary_kept_pct is not None:
        delta_below_primary_pp = float(primary_kept_pct) - test_kept_pct
        if strict_hedge_delta:
            d_lo = float(anti_drift_cfg.get("delta_below_primary_min_pp", 1.5))
            d_hi = float(anti_drift_cfg.get("delta_below_primary_max_pp", 2.5))
            if not (d_lo - 1e-9 <= delta_below_primary_pp <= d_hi + 1e-9):
                reasons.append(
                    f"delta_below_primary={delta_below_primary_pp:.2f}pp outside [{d_lo:.2f}, {d_hi:.2f}]"
                )

    kr_lp_tail = np.sort(
        prios[np.isin(venues, ["kr", "lpnmr"]) & (prios > 0.0) & (prios < 1.5)]
    )
    if len(kr_lp_tail) >= 10:
        diffs = np.diff(kr_lp_tail)
        if np.std(diffs) < 1e-3 and 0.05 < float(np.mean(diffs)) < 0.12:
            reasons.append("constant_step_rescue_artifact")

    stats: dict[str, Any] = {
        "mode": mode,
        "test_kept_pct": float(test_kept_pct),
        "test_kept_count": int(np.sum(kept_mask)),
        "overall_mean_prio": float(overall_mean_prio),
        "venue_kept_pct": venue_kept,
        "auth_missing_1_kept_rate": float(kept_am1),
        "auth_missing_0_kept_rate": float(kept_am0),
        "auth_missing_1_mean_prio": float(mean_am1),
        "non_paper_headers_zero": int(np.sum(prios[fzm] == 0.0)),
        "non_paper_headers_total": int(np.sum(fzm)),
        "id_1372_prio": float(prios[idx_1372[0]]) if len(idx_1372) > 0 else 0.0,
        "id_1626_prio": float(prios[idx_1626[0]]) if len(idx_1626) > 0 else 0.0,
        "delta_below_primary_pp": delta_below_primary_pp,
        "passed": len(reasons) == 0,
    }
    if reasons:
        return False, "ANTI_DRIFT_FAILED (" + "; ".join(reasons) + ")", stats
    return (
        True,
        f"ANTI_DRIFT_PASSED (kept={test_kept_pct:.2f}%, lics={venue_kept['lics']:.1f}%, lpnmr={venue_kept['lpnmr']:.1f}%)",
        stats,
    )


def _resolve_s8_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _load_s8_model_pool(
    cfg: ProjectConfig,
    s8: dict[str, Any],
    *,
    prefer_final_dir: Path | None = None,
) -> tuple[dict[str, ModelResult], dict[str, list[str]]]:
    """Load 12 Session 8 models, 5 Session 7 encoders, and configured S4/S6/S5 anchors."""
    from src.models.base import load_model_result

    raw = dict(s8.get("raw", {}) or {})
    s8_dir = Path(s8["models_s8_dir"])
    s7_dir = Path(s8["models_s7_dir"])
    s6_dir = _resolve_s8_path(cfg, raw, "models_s6_dir", "artifacts/session6/models")
    s5_dir = _resolve_s8_path(cfg, raw, "models_s5_dir", "artifacts/session5/models")
    s4_dir = _resolve_s8_path(cfg, raw, "models_s4_dir", "artifacts/session4/models")
    s4_final_dir = _resolve_s8_path(cfg, raw, "models_s4_final_dir", "artifacts/session4/models_final")

    def _load_first(name: str, dirs: Sequence[Path]) -> ModelResult:
        search_dirs = ([prefer_final_dir] if prefer_final_dir is not None else []) + list(dirs)
        for d in search_dirs:
            if d is not None and (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
                return load_model_result(name, d)
        raise FileNotFoundError(f"Model '{name}' not found in {search_dirs}")

    s8_names = sorted(
        p.stem for p in s8_dir.glob("*.json") if (s8_dir / f"{p.stem}.npz").exists()
    )
    s2v4 = dict(s8.get("stage2_v4", {}) or {})
    s7_primary = [str(x) for x in s2v4.get("primary_encoders", [])]
    s7_summary = [str(x) for x in s2v4.get("summary_only_encoders", [])]
    s7_names = list(dict.fromkeys(s7_primary + s7_summary))

    opt_cfg = dict(s8.get("optimization_s8", {}) or {})
    anchor_names = [str(x) for x in opt_cfg.get("include_s4_s6_anchors", [])]

    pool_map: dict[str, ModelResult] = {}
    for name in s8_names:
        pool_map[name] = _load_first(name, [s8_dir])
    for name in s7_names:
        pool_map[name] = _load_first(name, [s7_dir])
    for name in anchor_names:
        pool_map[name] = _load_first(name, [s6_dir, s4_dir, s4_final_dir])

    s5_extra: list[str] = []
    if (s5_dir / "ft_bge_large_full.json").exists() and (s5_dir / "ft_bge_large_full.npz").exists():
        pool_map["ft_bge_large_full"] = _load_first("ft_bge_large_full", [s5_dir])
        s5_extra.append("ft_bge_large_full")

    groups = {
        "s8_all": s8_names,
        "s7_primary": s7_primary,
        "s7_summary": s7_summary,
        "s7_all": s7_names,
        "s4_s6_anchors": anchor_names,
        "s5_extra": s5_extra,
    }
    return pool_map, groups


def _build_s8_pool_modes(
    pool_map: dict[str, ModelResult],
    groups: dict[str, list[str]],
) -> dict[str, list[ModelResult]]:
    """Construct curated Round-1 candidate pools for Session 8 optimization."""
    s8_all = groups["s8_all"]
    s7_primary = groups["s7_primary"]
    s7_all = groups["s7_all"]
    anchors = groups["s4_s6_anchors"]
    s5_extra = groups.get("s5_extra", [])

    p_s7_s8_only = [pool_map[n] for n in s8_all + s7_all if n in pool_map]
    p_s7_4strong = [pool_map[n] for n in list(dict.fromkeys(s7_primary + s8_all + anchors)) if n in pool_map]

    anti_dc_names = list(
        dict.fromkeys(
            s7_all
            + [
                "lgbm_v4_residual_bc",
                "venue_specialist_routed_v4",
                "harmonic_dcg_net_v4",
                "sparse_v4_ordinal_logreg",
                "sparse_v4_ridge_nbsvm",
                "graph_lp_v4_6layer",
                "lgbm_v4_ordinal_full2494",
                "xgb_v4_multiclass_full2494",
                "catboost_v4_ordinal_full2494",
                "catboost_v4_multiclass_full2494",
            ]
            + anchors
        )
    )
    p_anti_dc = [pool_map[n] for n in anti_dc_names if n in pool_map]
    p_all_23 = [pool_map[n] for n in list(dict.fromkeys(s8_all + s7_all + anchors)) if n in pool_map]

    # Top-pruned cross-family pool: prune redundant models with Spearman > 0.96 unless complementary
    ranked_all = sorted(
        p_all_23,
        key=lambda r: (
            0.5 * float(r.metrics_l1.get("mean_298", 0.0)) + 0.5 * float(r.metrics_l2.get("mean_298", 0.0)),
            float(r.metrics_l1.get("mean_298", 0.0)),
        ),
        reverse=True,
    )
    sp_corr = compute_prediction_correlation_matrix(ranked_all)["mu_spearman"]
    pruned: list[ModelResult] = []
    for cand in ranked_all:
        is_redundant = False
        for kept in pruned:
            rho_val = abs(float(sp_corr.loc[cand.name, kept.name]))
            if rho_val > 0.96:
                same_fam = str(cand.family) == str(kept.family)
                cand_l2 = float(cand.metrics_l2.get("mean_298", 0.0))
                kept_l2 = float(kept.metrics_l2.get("mean_298", 0.0))
                # Keep if genuinely complementary (distinct family AND stronger L2), else prune
                if same_fam or cand_l2 <= kept_l2:
                    is_redundant = True
                    break
        if not is_redundant:
            pruned.append(cand)

    modes: dict[str, list[ModelResult]] = {
        "all_s7_s8_only": sorted(p_s7_s8_only, key=lambda r: str(r.name)),
        "s7_4strong_plus_s8_all_plus_anchors": sorted(p_s7_4strong, key=lambda r: str(r.name)),
        "anti_dc_s7_encoders_plus_s8_specialists_residual_gbdt": sorted(p_anti_dc, key=lambda r: str(r.name)),
        "top_pruned_cross_family": sorted(pruned, key=lambda r: str(r.name)),
        "all_s7_s8_plus_anchors": sorted(p_all_23, key=lambda r: str(r.name)),
    }
    if s5_extra:
        p_24 = [pool_map[n] for n in list(dict.fromkeys(s8_all + s7_all + anchors + s5_extra)) if n in pool_map]
        modes["all_s7_s8_plus_anchors_plus_s5bge"] = sorted(p_24, key=lambda r: str(r.name))
    return modes


def _compute_s8_raw_and_cal_test_channels(
    active_results: Sequence[ModelResult],
    final_meta: dict[str, Any],
    reg_lambda: float,
    test_venues: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute calibrated Test 5-class probabilities and decoupled p_worth / mu_gain channels."""
    blender = DirichletSimplexBlender(reg_lambda=reg_lambda)
    test_probs_list = [np.asarray(r.test_probs_l1, dtype=np.float64) for r in active_results]
    test_p_list = [np.asarray(r.test_p_worth_l1, dtype=np.float64) for r in active_results]
    test_mu_list = [np.asarray(r.test_mu_gain_l1, dtype=np.float64) for r in active_results]

    simplex_probs = blender.blend_probs(test_probs_list, weights=final_meta["weights_probs_vec"])
    simplex_p, simplex_mu = blender.blend_channels(
        test_p_list,
        test_mu_list,
        weights_p=final_meta["weights_p_vec"],
        weights_mu=final_meta["weights_mu_vec"],
    )

    meta_strategy = str(final_meta.get("meta_strategy", "l1_simplex"))
    stacker = final_meta.get("logit_stacker")
    rank_blender = final_meta.get("rank_blender")
    venue_blender = final_meta.get("venue_blender")
    if meta_strategy == "venue_aware_meta_blend" and venue_blender is not None and test_venues is not None:
        test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = venue_blender.predict(
            test_probs_list, test_p_list, test_mu_list, test_venues
        )
    elif meta_strategy == "rank_calibrated_blend" and rank_blender is not None:
        test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = rank_blender.predict(
            test_probs_list, test_p_list, test_mu_list
        )
    elif stacker is not None and meta_strategy != "l1_simplex":
        stk_p5, stk_pw, stk_mu = stacker.predict(test_probs_list, test_p_list, test_mu_list)
        if meta_strategy == "l2_logit_stacker":
            test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = stk_p5, stk_pw, stk_mu
        else:
            raw_mix = 0.5 * simplex_probs + 0.5 * stk_p5
            test_probs_raw = raw_mix / np.sum(raw_mix, axis=1, keepdims=True)
            test_p_ovr_raw = 0.5 * simplex_p + 0.5 * stk_pw
            test_mu_ovr_raw = 0.5 * simplex_mu + 0.5 * stk_mu
    else:
        test_probs_raw, test_p_ovr_raw, test_mu_ovr_raw = simplex_probs, simplex_p, simplex_mu

    temperature = float(final_meta["temperature"])
    test_probs_cal = _apply_temperature(test_probs_raw, temperature)
    post_full_ovr = final_meta["post_full_ovr"]
    test_p_ovr_cal = post_full_ovr.calibrate_p_worth(test_p_ovr_raw)
    test_mu_ovr_cal = post_full_ovr.calibrate_mu_gain(test_mu_ovr_raw)

    return {
        "test_probs_raw": test_probs_raw,
        "test_probs_cal": test_probs_cal,
        "test_p_ovr_raw": test_p_ovr_raw,
        "test_mu_ovr_raw": test_mu_ovr_raw,
        "test_p_ovr_cal": test_p_ovr_cal,
        "test_mu_ovr_cal": test_mu_ovr_cal,
    }


def _transform_s8_priorities(
    probs_cal: np.ndarray,
    p_ovr_cal: np.ndarray | None,
    mu_ovr_cal: np.ndarray | None,
    fzm_mask: np.ndarray,
    *,
    decoupled: bool,
    q_weight_kappa: float,
    gamma_scale: float,
    prior_shift_delta: float,
    target_eval_n: int,
) -> np.ndarray:
    """Apply prior-shift logit adjustment and priority post-processing consistently."""
    probs_adj = apply_prior_shift_logit_adjustment(probs_cal, float(prior_shift_delta))
    p_adj = (
        apply_prior_shift_p_worth(p_ovr_cal, float(prior_shift_delta))
        if (decoupled and p_ovr_cal is not None)
        else None
    )
    post = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=bool(decoupled),
        q_weight_kappa=float(q_weight_kappa),
        gamma_scale=float(gamma_scale),
    )
    post.temperature_ = 1.0
    post.temperature_probs_ = 1.0
    return post.transform(
        probs_adj,
        p_worth_override=p_adj if decoupled else None,
        mu_gain_override=mu_ovr_cal if decoupled else None,
        force_zero_mask=fzm_mask,
    )


def _evaluate_oof_with_policy_s8(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    p_ovr_cal: np.ndarray | None,
    mu_ovr_cal: np.ndarray | None,
    *,
    decoupled: bool,
    q_weight_kappa: float,
    gamma_scale: float,
    prior_shift_delta: float,
    target_eval_n: int,
    n_trials: int,
    seed: int,
) -> dict[str, float]:
    """Evaluate 298-split simulation and classification stats on nested OOF with exact cutoff policy."""
    from src.optimization.blending import _classification_and_rank_stats
    from src.optimization.metrics import simulate_kaggle_298_splits

    probs_adj = apply_prior_shift_logit_adjustment(probs_cal, float(prior_shift_delta))
    p_adj = (
        apply_prior_shift_p_worth(p_ovr_cal, float(prior_shift_delta))
        if (decoupled and p_ovr_cal is not None)
        else None
    )
    post = OptimalPriorityPostProcessor(
        target_eval_n=target_eval_n,
        decoupled=bool(decoupled),
        q_weight_kappa=float(q_weight_kappa),
        gamma_scale=float(gamma_scale),
    )
    post.temperature_ = 1.0
    post.temperature_probs_ = 1.0
    sim = simulate_kaggle_298_splits(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=probs_adj,
        postprocessor=post,
        force_zero_mask=fzm_ge,
        n_trials=n_trials,
        seed=seed,
        p_worth_override=p_adj if decoupled else None,
        mu_gain_override=mu_ovr_cal if decoupled else None,
    )
    diag = _classification_and_rank_stats(
        y_ge,
        probs_raw,
        probs_adj,
        p_worth=p_adj if decoupled else None,
        mu_gain=mu_ovr_cal if decoupled else None,
    )
    return {**sim, **diag}


def _evaluate_pool_s8(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    force_zero_ge: np.ndarray,
    venues_ge: np.ndarray,
    results: Sequence[ModelResult],
    *,
    reg_lambda: float,
    n_meta_folds: int,
    n_trials: int,
    seed: int,
    target_eval_n: int,
    mu_loss: str,
    require_both_mean_and_p10: bool,
    logit_stacker_Cs: Sequence[float],
    logit_stacker_ridge_alphas: Sequence[float],
    allowed_strategies: Sequence[str],
    venue_blend_shrinkage_grid: Sequence[float],
    venue_groups: dict[str, Sequence[str]] | None,
    force_decoupled: bool | None = None,
    q_weight_kappa: float = 1.0,
    gamma_scale: float = 1.0,
    prior_shift_delta: float = 0.0,
) -> tuple[dict[str, Any], dict[str, float], dict[str, float]]:
    """Run strictly nested Session 8 Meta-CV + Layer-2 Author-GroupKFold evaluation."""
    sorted_results = sorted(results, key=lambda r: str(r.name))
    meta = evaluate_nested_meta_cv(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        reg_lambda=reg_lambda,
        n_meta_folds=n_meta_folds,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        require_both_mean_and_p10=require_both_mean_and_p10,
        mu_loss=mu_loss,
        try_logit_stacking=True,
        logit_stacker_Cs=logit_stacker_Cs,
        logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
        venue_labels=venues_ge,
        strict_nested_calibration=True,
        optimize_risk_aversion=False,
        allowed_strategies=allowed_strategies,
        try_rank_calibration=True,
        force_decoupled=force_decoupled,
        q_weight_kappa=q_weight_kappa,
        gamma_scale=gamma_scale,
        venue_blend_shrinkage_grid=venue_blend_shrinkage_grid,
        venue_groups=venue_groups,
    )
    assert meta["calibration_source"] == "nested_oof_raw", (
        f"Expected calibration_source == 'nested_oof_raw', got {meta['calibration_source']}"
    )

    if abs(float(prior_shift_delta)) > 0.0:
        is_dec = meta["winning_channel_mode"] == "override_decoupled"
        nested_stats = _evaluate_oof_with_policy_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=force_zero_ge,
            probs_raw=meta["predictions"]["nested_oof_probs_raw"],
            probs_cal=meta["predictions"]["nested_oof_probs_cal"],
            p_ovr_cal=meta["predictions"]["nested_oof_p_ovr"],
            mu_ovr_cal=meta["predictions"]["nested_oof_mu_ovr"],
            decoupled=is_dec,
            q_weight_kappa=q_weight_kappa,
            gamma_scale=gamma_scale,
            prior_shift_delta=prior_shift_delta,
            target_eval_n=target_eval_n,
            n_trials=n_trials,
            seed=seed,
        )
    else:
        nested_stats = meta["nested_primary"]

    l2_stats = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        results=sorted_results,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        postprocessor=meta["post_primary"],
        meta_strategy=meta["meta_strategy"],
        logit_stacker=meta.get("logit_stacker"),
        rank_blender=meta.get("rank_blender"),
        venue_blender=meta.get("venue_blender"),
        venue_labels=venues_ge,
        prior_shift_delta=float(prior_shift_delta),
    )

    corrs = compute_prediction_correlation_matrix(sorted_results)
    mean_corr_all, mean_corr_inter = compute_inter_family_correlation_stats(
        sorted_results, corrs["mu_pearson"]
    )
    gate_summary = {
        "l1_mean_298": float(nested_stats["mean_298"]),
        "l1_std_298": float(nested_stats["std_298"]),
        "l1_p10_298": float(nested_stats["p10_298"]),
        "l1_Q": float(nested_stats["mean_Q"]),
        "l1_R": float(nested_stats["mean_R"]),
        "l1_kept_pct": float(nested_stats["mean_kept_pct"]),
        "l1_auc": float(nested_stats["binary_auc"]),
        "l1_rho": float(nested_stats["spearman_rho"]),
        "l1_logloss_cal": float(nested_stats["logloss_cal"]),
        "l1_binary_logloss": float(nested_stats["binary_logloss"]),
        "l2_mean_298": float(l2_stats["mean_298"]),
        "l2_p10_298": float(l2_stats["p10_298"]),
        "l2_auc": float(l2_stats["binary_auc"]),
        "l2_rho": float(l2_stats["spearman_rho"]),
        "l2_logloss_cal": float(l2_stats["logloss_cal"]),
        "l2_binary_logloss": float(l2_stats["binary_logloss"]),
        "mean_corr_overall": float(mean_corr_all),
        "mean_corr_inter_family": float(mean_corr_inter),
    }
    return meta, l2_stats, gate_summary


def _select_s8_primary_and_hedge_cutoffs(
    *,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    test_df: pd.DataFrame,
    fzm_test: np.ndarray,
    test_venues: np.ndarray,
    active_results: Sequence[ModelResult],
    meta: dict[str, Any],
    reg_lambda: float,
    kappa_grid: Sequence[float],
    gamma_grid: Sequence[float],
    delta_grid: Sequence[float],
    primary_anti_drift_cfg: dict[str, Any],
    hedge_anti_drift_cfg: dict[str, Any],
    target_eval_n: int,
    n_trials_search: int,
    n_trials_final: int,
    seed: int,
) -> dict[str, Any]:
    """Search (kappa, gamma, prior_shift_delta) for Primary & (kappa, delta) for Hedge."""
    sorted_active = sorted(active_results, key=lambda r: str(r.name))
    test_ch = _compute_s8_raw_and_cal_test_channels(
        sorted_active, meta, reg_lambda, test_venues=test_venues
    )
    nested_raw = meta["predictions"]["nested_oof_probs_raw"]
    nested_cal = meta["predictions"]["nested_oof_probs_cal"]
    nested_pw = meta["predictions"]["nested_oof_p_ovr"]
    nested_mu = meta["predictions"]["nested_oof_mu_ovr"]
    primary_dec = meta["winning_channel_mode"] == "override_decoupled"

    # 1) Primary Search: (kappa, gamma, prior_shift_delta)
    prim_survivors: list[dict[str, Any]] = []
    prim_all_logs: list[dict[str, Any]] = []

    for d_val in delta_grid:
        for k_val in kappa_grid:
            for g_val in gamma_grid:
                t_prios = _transform_s8_priorities(
                    test_ch["test_probs_cal"],
                    test_ch["test_p_ovr_cal"],
                    test_ch["test_mu_ovr_cal"],
                    fzm_test,
                    decoupled=primary_dec,
                    q_weight_kappa=float(k_val),
                    gamma_scale=float(g_val),
                    prior_shift_delta=float(d_val),
                    target_eval_n=target_eval_n,
                )
                ad_ok, ad_msg, ad_st = _check_anti_drift_gate_s8(
                    test_df, t_prios, primary_anti_drift_cfg, mode="primary", strict_band=True
                )
                if not ad_ok:
                    prim_all_logs.append(
                        {
                            "kappa": float(k_val),
                            "gamma": float(g_val),
                            "delta": float(d_val),
                            "anti_drift_ok": False,
                            "anti_drift_msg": ad_msg,
                            "test_kept_pct": ad_st.get("test_kept_pct"),
                        }
                    )
                    continue

                oof_ev = _evaluate_oof_with_policy_s8(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    fzm_ge=fzm_ge,
                    probs_raw=nested_raw,
                    probs_cal=nested_cal,
                    p_ovr_cal=nested_pw,
                    mu_ovr_cal=nested_mu,
                    decoupled=primary_dec,
                    q_weight_kappa=float(k_val),
                    gamma_scale=float(g_val),
                    prior_shift_delta=float(d_val),
                    target_eval_n=target_eval_n,
                    n_trials=n_trials_search,
                    seed=seed,
                )
                row = {
                    "kappa": float(k_val),
                    "gamma": float(g_val),
                    "delta": float(d_val),
                    "anti_drift_ok": True,
                    "anti_drift_msg": ad_msg,
                    "anti_drift": ad_st,
                    "test_kept_pct": float(ad_st["test_kept_pct"]),
                    "lics_kept_pct": float(ad_st["venue_kept_pct"]["lics"]),
                    "lpnmr_kept_pct": float(ad_st["venue_kept_pct"]["lpnmr"]),
                    "l1_mean_298": float(oof_ev["mean_298"]),
                    "l1_p10_298": float(oof_ev["p10_298"]),
                    "oof_kept_pct": float(oof_ev["mean_kept_pct"]),
                    "logloss_cal": float(oof_ev["logloss_cal"]),
                }
                prim_survivors.append(row)
                prim_all_logs.append({k: v for k, v in row.items() if k != "anti_drift"})

    if not prim_survivors:
        raise RuntimeError(
            "No (kappa, gamma, prior_shift_delta) candidate passed Session 8 Primary Anti-Drift Gate!"
        )

    # Re-evaluate top-5 Primary survivors with full n_trials_final & L2 Author-GroupKFold
    top_prim_pre = sorted(
        prim_survivors,
        key=lambda r: (r["l1_mean_298"], r["l1_p10_298"], -abs(r["delta"])),
        reverse=True,
    )[:5]

    best_prim: dict[str, Any] | None = None
    best_prim_obj = -1e9
    for cand in top_prim_pre:
        k_val, g_val, d_val = cand["kappa"], cand["gamma"], cand["delta"]
        oof_full = _evaluate_oof_with_policy_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            probs_raw=nested_raw,
            probs_cal=nested_cal,
            p_ovr_cal=nested_pw,
            mu_ovr_cal=nested_mu,
            decoupled=primary_dec,
            q_weight_kappa=k_val,
            gamma_scale=g_val,
            prior_shift_delta=d_val,
            target_eval_n=target_eval_n,
            n_trials=n_trials_final,
            seed=seed,
        )
        post_l2 = _clone_postprocessor_with_cal(
            meta["post_full_ovr"] if primary_dec else meta["post_full_hedge"],
            target_eval_n=target_eval_n,
            decoupled=primary_dec,
            q_weight_kappa=k_val,
            gamma_scale=g_val,
        )
        l2_full = evaluate_layer2_ensemble(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=sorted_active,
            weights_probs=meta["weights_probs_vec"],
            weights_p=meta["weights_p_vec"],
            weights_mu=meta["weights_mu_vec"],
            temperature=float(meta["temperature"]),
            use_overrides=primary_dec,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            postprocessor=post_l2,
            meta_strategy=meta["meta_strategy"],
            logit_stacker=meta.get("logit_stacker"),
            rank_blender=meta.get("rank_blender"),
            venue_blender=meta.get("venue_blender"),
            venue_labels=venues_ge,
            prior_shift_delta=d_val,
        )
        obj = 0.5 * float(oof_full["mean_298"]) + 0.25 * float(oof_full["p10_298"]) + 0.25 * float(l2_full["mean_298"])
        if obj > best_prim_obj:
            best_prim_obj = obj
            best_prim = {
                "kappa": k_val,
                "gamma": g_val,
                "delta": d_val,
                "decoupled": primary_dec,
                "nested_stats": oof_full,
                "l2_stats": l2_full,
                "anti_drift": cand["anti_drift"],
                "test_prios": _transform_s8_priorities(
                    test_ch["test_probs_cal"],
                    test_ch["test_p_ovr_cal"],
                    test_ch["test_mu_ovr_cal"],
                    fzm_test,
                    decoupled=primary_dec,
                    q_weight_kappa=k_val,
                    gamma_scale=g_val,
                    prior_shift_delta=d_val,
                    target_eval_n=target_eval_n,
                ),
            }
    assert best_prim is not None
    primary_kept_pct = float(best_prim["anti_drift"]["test_kept_pct"])

    # 2) Hedge Search: decoupled=False (prob_derived), (kappa, prior_shift_delta)
    hedge_exact: list[dict[str, Any]] = []
    hedge_fallback: list[dict[str, Any]] = []
    d_min_pp = float(hedge_anti_drift_cfg.get("delta_below_primary_min_pp", 1.5))

    for d_val in delta_grid:
        for k_val in kappa_grid:
            t_prios = _transform_s8_priorities(
                test_ch["test_probs_cal"],
                None,
                None,
                fzm_test,
                decoupled=False,
                q_weight_kappa=float(k_val),
                gamma_scale=1.0,
                prior_shift_delta=float(d_val),
                target_eval_n=target_eval_n,
            )
            ok_exact, _, ad_exact = _check_anti_drift_gate_s8(
                test_df,
                t_prios,
                hedge_anti_drift_cfg,
                mode="hedge",
                primary_kept_pct=primary_kept_pct,
                strict_band=True,
                strict_hedge_delta=True,
            )
            ok_band, _, ad_band = _check_anti_drift_gate_s8(
                test_df,
                t_prios,
                hedge_anti_drift_cfg,
                mode="hedge",
                primary_kept_pct=primary_kept_pct,
                strict_band=True,
                strict_hedge_delta=False,
            )
            if ok_exact:
                hedge_exact.append({"kappa": float(k_val), "delta": float(d_val), "anti_drift": ad_exact})
            elif ok_band and float(ad_band.get("delta_below_primary_pp") or 0.0) >= d_min_pp - 1e-9:
                hedge_fallback.append({"kappa": float(k_val), "delta": float(d_val), "anti_drift": ad_band})

    hedge_pool = hedge_exact if hedge_exact else hedge_fallback
    if not hedge_pool:
        # Broadest fallback: any decoupled=False passing kept band & forensic checks below primary
        for d_val in delta_grid:
            for k_val in kappa_grid:
                t_prios = _transform_s8_priorities(
                    test_ch["test_probs_cal"], None, None, fzm_test,
                    decoupled=False, q_weight_kappa=float(k_val), gamma_scale=1.0,
                    prior_shift_delta=float(d_val), target_eval_n=target_eval_n,
                )
                ok_b, _, ad_b = _check_anti_drift_gate_s8(
                    test_df, t_prios, hedge_anti_drift_cfg, mode="hedge",
                    primary_kept_pct=primary_kept_pct, strict_band=True, strict_hedge_delta=False,
                )
                if ok_b and float(ad_b["test_kept_pct"]) < primary_kept_pct:
                    hedge_pool.append({"kappa": float(k_val), "delta": float(d_val), "anti_drift": ad_b})

    if not hedge_pool:
        raise RuntimeError("No (kappa, prior_shift_delta) candidate passed Session 8 Hedge Anti-Drift Gate!")

    hedge_scored: list[dict[str, Any]] = []
    for hc in hedge_pool:
        k_val, d_val = hc["kappa"], hc["delta"]
        oof_h = _evaluate_oof_with_policy_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            probs_raw=nested_raw,
            probs_cal=nested_cal,
            p_ovr_cal=None,
            mu_ovr_cal=None,
            decoupled=False,
            q_weight_kappa=k_val,
            gamma_scale=1.0,
            prior_shift_delta=d_val,
            target_eval_n=target_eval_n,
            n_trials=n_trials_search,
            seed=seed,
        )
        post_h_l2 = _clone_postprocessor_with_cal(
            meta["post_full_hedge"],
            target_eval_n=target_eval_n,
            decoupled=False,
            q_weight_kappa=k_val,
            gamma_scale=1.0,
        )
        l2_h = evaluate_layer2_ensemble(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=sorted_active,
            weights_probs=meta["weights_probs_vec"],
            weights_p=meta["weights_p_vec"],
            weights_mu=meta["weights_mu_vec"],
            temperature=float(meta["temperature"]),
            use_overrides=False,
            n_trials=n_trials_search,
            seed=seed,
            target_eval_n=target_eval_n,
            postprocessor=post_h_l2,
            meta_strategy=meta["meta_strategy"],
            logit_stacker=meta.get("logit_stacker"),
            rank_blender=meta.get("rank_blender"),
            venue_blender=meta.get("venue_blender"),
            venue_labels=venues_ge,
            prior_shift_delta=d_val,
        )
        h_obj = 0.5 * float(l2_h["mean_298"]) + 0.5 * float(oof_h["p10_298"])
        hedge_scored.append(
            {
                **hc,
                "l1_mean_298": float(oof_h["mean_298"]),
                "l1_p10_298": float(oof_h["p10_298"]),
                "l2_mean_298": float(l2_h["mean_298"]),
                "hedge_obj": h_obj,
            }
        )

    top_hedge_pre = sorted(
        hedge_scored,
        key=lambda r: (r["hedge_obj"], r["l1_mean_298"]),
        reverse=True,
    )[:5]

    best_hedge: dict[str, Any] | None = None
    best_hedge_obj = -1e9
    for hc in top_hedge_pre:
        k_val, d_val = hc["kappa"], hc["delta"]
        oof_hf = _evaluate_oof_with_policy_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            probs_raw=nested_raw,
            probs_cal=nested_cal,
            p_ovr_cal=None,
            mu_ovr_cal=None,
            decoupled=False,
            q_weight_kappa=k_val,
            gamma_scale=1.0,
            prior_shift_delta=d_val,
            target_eval_n=target_eval_n,
            n_trials=n_trials_final,
            seed=seed,
        )
        post_hf_l2 = _clone_postprocessor_with_cal(
            meta["post_full_hedge"],
            target_eval_n=target_eval_n,
            decoupled=False,
            q_weight_kappa=k_val,
            gamma_scale=1.0,
        )
        l2_hf = evaluate_layer2_ensemble(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            results=sorted_active,
            weights_probs=meta["weights_probs_vec"],
            weights_p=meta["weights_p_vec"],
            weights_mu=meta["weights_mu_vec"],
            temperature=float(meta["temperature"]),
            use_overrides=False,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            postprocessor=post_hf_l2,
            meta_strategy=meta["meta_strategy"],
            logit_stacker=meta.get("logit_stacker"),
            rank_blender=meta.get("rank_blender"),
            venue_blender=meta.get("venue_blender"),
            venue_labels=venues_ge,
            prior_shift_delta=d_val,
        )
        h_obj_f = 0.5 * float(l2_hf["mean_298"]) + 0.5 * float(oof_hf["p10_298"])
        if (h_obj_f, float(oof_hf["mean_298"])) > (
            best_hedge_obj,
            float(best_hedge["nested_stats"]["mean_298"]) if best_hedge is not None else -1e9,
        ):
            best_hedge_obj = h_obj_f
            best_hedge = {
                "kappa": k_val,
                "gamma": 1.0,
                "delta": d_val,
                "decoupled": False,
                "nested_stats": oof_hf,
                "l2_stats": l2_hf,
                "anti_drift": hc["anti_drift"],
                "test_prios": _transform_s8_priorities(
                    test_ch["test_probs_cal"],
                    None,
                    None,
                    fzm_test,
                    decoupled=False,
                    q_weight_kappa=k_val,
                    gamma_scale=1.0,
                    prior_shift_delta=d_val,
                    target_eval_n=target_eval_n,
                ),
            }
    assert best_hedge is not None

    return {
        "primary": best_prim,
        "hedge": best_hedge,
        "test_channels": test_ch,
        "primary_trials": prim_all_logs,
        "n_primary_survivors": len(prim_survivors),
        "n_hedge_exact": len(hedge_exact),
        "n_hedge_pool": len(hedge_pool),
    }


def _retrain_s8_seed_runs(
    model_name: str,
    existing_model: ModelResult,
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s8: dict[str, Any],
    seeds: Sequence[int],
    n_trials_eval: int,
) -> list[ModelResult]:
    """Retrain a trainable Stage-2 Session 8 v4 GBDT across multiple seeds for Round 4 bagging."""
    from dataclasses import replace as dc_replace
    from src.models import catboost_models, lgbm_models, xgb_models

    if model_name not in _S8_TRAINABLE_STAGE2_MODELS:
        return []

    s8_run = {**s8, "n_sim_trials": int(n_trials_eval)}
    runs: list[ModelResult] = []
    default_seed = int(s8.get("seed", 42))

    for s_val in seeds:
        s_int = int(s_val)
        if s_int == default_seed and "bag_seeds" not in dict(existing_model.params or {}):
            runs.append(existing_model)
            continue

        cfg_s = dc_replace(cfg, seed=s_int, n_sim_trials=int(n_trials_eval))
        s8_s = {**s8_run, "seed": s_int}
        if model_name == "lgbm_v4_residual_bc":
            runs.append(
                lgbm_models.train_lgbm_v4_residual_bc(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "lgbm_v4_ordinal_full2494":
            runs.append(
                lgbm_models.train_lgbm_v4_ordinal_full2494(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "lgbm_v4_hurdle_full2494":
            runs.append(
                lgbm_models.train_lgbm_v4_hurdle_full2494(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "xgb_v4_multiclass_full2494":
            runs.append(
                xgb_models.train_xgb_v4_multiclass_full2494(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "xgb_v4_ordinal_full2494":
            runs.append(
                xgb_models.train_xgb_v4_ordinal_full2494(
                    cfg_s, profile, train_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "catboost_v4_multiclass_full2494":
            runs.append(
                catboost_models.train_catboost_v4_multiclass_full2494(
                    cfg_s, profile, train_df, test_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
        elif model_name == "catboost_v4_ordinal_full2494":
            runs.append(
                catboost_models.train_catboost_v4_ordinal_full2494(
                    cfg_s, profile, train_df, test_df, stage2_l1, stage2_l2, s8_s, seed=s_int, out_dir=None
                )
            )
    return runs


def _save_final_artifacts_s8(
    *,
    cfg: ProjectConfig,
    s8: dict[str, Any],
    artifacts_s8_dir: Path,
    models_s8_final_dir: Path,
    primary_sub_path: Path,
    hedge_sub_path: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    all_pool_map: dict[str, ModelResult],
    active_results: Sequence[ModelResult],
    final_meta: dict[str, Any],
    primary_selection: dict[str, Any],
    hedge_selection: dict[str, Any],
    test_channels: dict[str, np.ndarray],
    opt_log: dict[str, Any],
    reg_lambda: float,
    primary_anti_drift_cfg: dict[str, Any],
    hedge_anti_drift_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Persist all Session 8 WP3 artifacts, canonical subvenue AUCs, audit CSVs, and submissions."""
    from src.models.base import save_model_result

    artifacts_s8_dir.mkdir(parents=True, exist_ok=True)
    models_s8_final_dir.mkdir(parents=True, exist_ok=True)

    sorted_active = sorted(active_results, key=lambda r: str(r.name))
    for old_f in list(models_s8_final_dir.glob("*.json")) + list(models_s8_final_dir.glob("*.npz")):
        old_f.unlink(missing_ok=True)
    for r in sorted_active:
        save_model_result(r, models_s8_final_dir)

    id_threshold = int(s8.get("id_threshold", getattr(cfg, "id_threshold", 713)))
    target_eval_n = int(s8.get("target_eval_n", getattr(cfg, "target_eval_n", 298)))
    n_trials = int(s8.get("n_sim_trials", getattr(cfg, "n_sim_trials", 1000)))
    seed = int(s8.get("seed", getattr(cfg, "seed", 42)))

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    venues_ge = train_df["venue"].fillna("unknown").astype(str).to_numpy()[ge_mask]
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )

    test_ids = test_df["id"].to_numpy(dtype=np.int64)
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_ids), dtype=bool)
    )

    test_prio_primary = primary_selection["test_prios"]
    test_prio_hedge = hedge_selection["test_prios"]

    ok_prim, msg_prim, anti_drift_prim = _check_anti_drift_gate_s8(
        test_df, test_prio_primary, primary_anti_drift_cfg, mode="primary", strict_band=True
    )
    if not ok_prim:
        raise RuntimeError(f"Primary submission failed Session 8 Anti-Drift Gate: {msg_prim}")

    ok_hdg, msg_hdg, anti_drift_hedge = _check_anti_drift_gate_s8(
        test_df,
        test_prio_hedge,
        hedge_anti_drift_cfg,
        mode="hedge",
        primary_kept_pct=float(anti_drift_prim["test_kept_pct"]),
        strict_band=True,
        strict_hedge_delta=False,
    )
    if not ok_hdg:
        raise RuntimeError(f"Hedge submission failed Session 8 Anti-Drift Gate: {msg_hdg}")

    expected_sub_ids = None
    if cfg.sample_sub_path.exists():
        sub_sample = pd.read_csv(cfg.sample_sub_path)
        if "id" in sub_sample.columns and len(sub_sample) == 596:
            expected_sub_ids = sub_sample["id"].to_numpy()

    if len(test_ids) == 596:
        write_submission_csv(test_ids, test_prio_primary, primary_sub_path, expected_ids=expected_sub_ids)
        write_submission_csv(test_ids, test_prio_hedge, hedge_sub_path, expected_ids=expected_sub_ids)

    # Nested OOF adjusted channels & priorities matching Primary and Hedge policies
    nested_probs_raw = final_meta["predictions"]["nested_oof_probs_raw"]
    nested_probs_cal = final_meta["predictions"]["nested_oof_probs_cal"]
    nested_p_ovr = final_meta["predictions"]["nested_oof_p_ovr"]
    nested_mu_ovr = final_meta["predictions"]["nested_oof_mu_ovr"]

    prim_dec = bool(primary_selection["decoupled"])
    prim_kappa = float(primary_selection["kappa"])
    prim_gamma = float(primary_selection["gamma"])
    prim_delta = float(primary_selection["delta"])

    hdg_dec = bool(hedge_selection["decoupled"])
    hdg_kappa = float(hedge_selection["kappa"])
    hdg_gamma = float(hedge_selection["gamma"])
    hdg_delta = float(hedge_selection["delta"])

    oof_prios_primary = _transform_s8_priorities(
        nested_probs_cal,
        nested_p_ovr,
        nested_mu_ovr,
        fzm_ge,
        decoupled=prim_dec,
        q_weight_kappa=prim_kappa,
        gamma_scale=prim_gamma,
        prior_shift_delta=prim_delta,
        target_eval_n=target_eval_n,
    )
    oof_prios_hedge = _transform_s8_priorities(
        nested_probs_cal,
        nested_p_ovr if hdg_dec else None,
        nested_mu_ovr if hdg_dec else None,
        fzm_ge,
        decoupled=hdg_dec,
        q_weight_kappa=hdg_kappa,
        gamma_scale=hdg_gamma,
        prior_shift_delta=hdg_delta,
        target_eval_n=target_eval_n,
    )

    nested_probs_cal_prim = apply_prior_shift_logit_adjustment(nested_probs_cal, prim_delta)
    p_oof_prim = (
        apply_prior_shift_p_worth(nested_p_ovr, prim_delta)
        if prim_dec
        else np.clip(1.0 - nested_probs_cal_prim[:, 0], 0.0, 1.0)
    )
    mu_oof_prim = nested_mu_ovr if prim_dec else (nested_probs_cal_prim @ np.array([0.0, 0.25, 0.50, 0.75, 1.0]))

    nested_probs_cal_hdg = apply_prior_shift_logit_adjustment(nested_probs_cal, hdg_delta)
    p_oof_hdg = (
        apply_prior_shift_p_worth(nested_p_ovr, hdg_delta)
        if hdg_dec
        else np.clip(1.0 - nested_probs_cal_hdg[:, 0], 0.0, 1.0)
    )

    test_probs_cal_prim = apply_prior_shift_logit_adjustment(test_channels["test_probs_cal"], prim_delta)
    test_p_audit_prim = (
        apply_prior_shift_p_worth(test_channels["test_p_ovr_cal"], prim_delta)
        if prim_dec
        else np.clip(1.0 - test_probs_cal_prim[:, 0], 0.0, 1.0)
    )

    # Prior-Shift Decomposition Audit (both unshifted baseline and final Primary shifted)
    p_oof_unshifted = nested_p_ovr if prim_dec else np.clip(1.0 - nested_probs_cal[:, 0], 0.0, 1.0)
    p_test_unshifted = (
        test_channels["test_p_ovr_cal"]
        if prim_dec
        else np.clip(1.0 - test_channels["test_probs_cal"][:, 0], 0.0, 1.0)
    )
    oof_prios_unshifted = _transform_s8_priorities(
        nested_probs_cal,
        nested_p_ovr,
        nested_mu_ovr,
        fzm_ge,
        decoupled=prim_dec,
        q_weight_kappa=1.0,
        gamma_scale=1.0,
        prior_shift_delta=0.0,
        target_eval_n=target_eval_n,
    )
    test_prios_unshifted = _transform_s8_priorities(
        test_channels["test_probs_cal"],
        test_channels["test_p_ovr_cal"],
        test_channels["test_mu_ovr_cal"],
        fzm_test,
        decoupled=prim_dec,
        q_weight_kappa=1.0,
        gamma_scale=1.0,
        prior_shift_delta=0.0,
        target_eval_n=target_eval_n,
    )
    _, unshifted_decomp = _decompose_test_prior_shift(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=p_oof_unshifted,
        test_p_worth=p_test_unshifted,
        oof_prios=oof_prios_unshifted,
        test_prios=test_prios_unshifted,
    )
    prior_shift_df, primary_decomp = _decompose_test_prior_shift(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=p_oof_prim,
        test_p_worth=test_p_audit_prim,
        oof_prios=oof_prios_primary,
        test_prios=test_prio_primary,
    )
    prior_shift_df.to_csv(artifacts_s8_dir / "prior_shift_audit.csv", index=False)

    # Calibration sensitivity curve & cutoff tradeoff curve
    full_probs_raw = final_meta["predictions"]["full_oof_probs_raw"]
    full_probs_cal = final_meta["predictions"]["full_oof_probs_cal"]
    full_p_ovr = final_meta["predictions"]["full_oof_p_ovr"]
    full_mu_ovr = final_meta["predictions"]["full_oof_mu_ovr"]
    use_overrides = bool(final_meta["use_overrides"])

    cal_curve = compute_temperature_sensitivity_curve(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=full_probs_raw,
        force_zero_mask=fzm_ge,
        temps=(0.3, 0.5, 0.75, 0.90, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
        n_trials=min(300, n_trials),
        seed=seed,
        p_worth_override=None,
        mu_gain_override=None,
        target_eval_n=target_eval_n,
        decoupled=False,
    )
    cal_curve.to_csv(artifacts_s8_dir / "calibration_curve.csv", index=False)

    cutoff_curve = compute_cutoff_tradeoff_curve(
        ids=ids_ge,
        y_true=y_ge,
        probs_cal=apply_prior_shift_logit_adjustment(full_probs_cal, prim_delta),
        force_zero_mask=fzm_ge,
        p_worth_override=apply_prior_shift_p_worth(full_p_ovr, prim_delta) if use_overrides else None,
        mu_gain_override=full_mu_ovr if use_overrides else None,
        target_eval_n=target_eval_n,
    )
    cutoff_curve.to_csv(artifacts_s8_dir / "cutoff_tradeoff.csv", index=False)

    # Correlation matrices across full pool
    full_pool_sorted = sorted(
        [
            next((ar for ar in sorted_active if ar.name == r.name), r)
            for r in all_pool_map.values()
        ],
        key=lambda r: str(r.name),
    )
    corrs_all = compute_prediction_correlation_matrix(full_pool_sorted)
    corrs_all["mu_pearson"].to_csv(artifacts_s8_dir / "correlation_matrix_mu.csv")
    corrs_all["p_pearson"].to_csv(artifacts_s8_dir / "correlation_matrix_p.csv")
    corrs_all["mu_spearman"].to_csv(artifacts_s8_dir / "correlation_matrix_mu_spearman.csv")
    corrs_all["p_spearman"].to_csv(artifacts_s8_dir / "correlation_matrix_p_spearman.csv")
    mean_corr_all_full, mean_corr_inter_full = compute_inter_family_correlation_stats(
        full_pool_sorted, corrs_all["mu_pearson"]
    )
    corrs_act = compute_prediction_correlation_matrix(sorted_active)
    mean_corr_all_act, mean_corr_inter_act = compute_inter_family_correlation_stats(
        sorted_active, corrs_act["mu_pearson"]
    )

    doi_ge_df = doi_train_df.loc[ge_mask] if doi_train_df is not None else None
    err_df = build_oof_error_analysis(
        train_ge_df=train_df.loc[ge_mask],
        doi_ge_df=doi_ge_df,
        y_ge=y_ge,
        priorities_ge=oof_prios_primary,
        p_worth_ge=p_oof_prim,
        mu_gain_ge=mu_oof_prim,
    )
    err_df.to_csv(artifacts_s8_dir / "oof_error_analysis.csv", index=False)

    np.savez_compressed(
        artifacts_s8_dir / "oof_and_test_predictions.npz",
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        nested_oof_probs_raw=nested_probs_raw,
        nested_oof_probs_cal=nested_probs_cal_prim,
        nested_oof_p_ovr=p_oof_prim,
        nested_oof_mu_ovr=mu_oof_prim,
        nested_oof_prios_primary=oof_prios_primary,
        nested_oof_prios_hedge=oof_prios_hedge,
        full_oof_probs_raw=full_probs_raw,
        full_oof_probs_cal=full_probs_cal,
        full_oof_p_ovr=full_p_ovr,
        full_oof_mu_ovr=full_mu_ovr,
        test_ids=test_ids,
        force_zero_test=fzm_test,
        test_probs_raw=test_channels["test_probs_raw"],
        test_probs_cal=test_probs_cal_prim,
        test_p_ovr_cal=test_p_audit_prim,
        test_mu_ovr_cal=test_channels["test_mu_ovr_cal"],
        test_prios_primary=test_prio_primary,
        test_prios_hedge=test_prio_hedge,
    )

    oracle_stats = (
        compute_oracle_ceiling(ids=ids_ge, y_true=y_ge, n_trials=n_trials, seed=seed)
        if len(ids_ge) >= 596
        else {}
    )

    imp_map = _compute_s6_model_importance(sorted_active, final_meta)
    active_idx_map = {r.name: i for i, r in enumerate(sorted_active)}
    w_probs = final_meta["weights_probs_vec"]
    w_p = final_meta["weights_p_vec"]
    w_mu = final_meta["weights_mu_vec"]

    lb_rows: list[dict[str, Any]] = []
    for r in full_pool_sorted:
        idx_a = active_idx_map.get(r.name)
        p_eval_m = (
            np.asarray(r.oof_p_worth_l1, dtype=np.float64)
            if r.oof_p_worth_l1 is not None
            else (1.0 - np.asarray(r.oof_probs_l1, dtype=np.float64)[:, 0])
        )
        sv_aucs = _compute_canonical_subvenue_aucs(y_ge, p_eval_m, sub_venues_ge, venues_ge)
        lb_rows.append(
            {
                "name": r.name,
                "family": r.family,
                "formulation": r.formulation,
                "in_winning_pool": idx_a is not None,
                "effective_weight": float(imp_map.get(r.name, 0.0)),
                "weight_probs": float(w_probs[idx_a]) if idx_a is not None else 0.0,
                "weight_p": float(w_p[idx_a]) if idx_a is not None else 0.0,
                "weight_mu": float(w_mu[idx_a]) if idx_a is not None else 0.0,
                "l1_mean_298": float(r.metrics_l1.get("mean_298", 0.0)),
                "l1_std_298": float(r.metrics_l1.get("std_298", 0.0)),
                "l1_p10_298": float(r.metrics_l1.get("p10_298", 0.0)),
                "l1_mean_Q": float(r.metrics_l1.get("mean_Q", 0.0)),
                "l1_mean_R": float(r.metrics_l1.get("mean_R", 0.0)),
                "l1_kept_pct": float(r.metrics_l1.get("mean_kept_pct", 0.0)),
                "l1_auc": float(sv_aucs["overall"]),
                "lics_main": float(sv_aucs["lics_main"]),
                "cav_main": float(sv_aucs["cav_main"]),
                "kr_main": float(sv_aucs["kr_main"]),
                "lpnmr_main": float(sv_aucs["lpnmr_main"]),
                "l1_rho": float(r.metrics_l1.get("spearman_rho", 0.0)),
                "l1_logloss_cal": float(r.metrics_l1.get("logloss_cal", 0.0)),
                "l2_mean_298": float(r.metrics_l2.get("mean_298", 0.0)),
                "l2_auc": float(r.metrics_l2.get("binary_auc", 0.0)),
                "l2_rho": float(r.metrics_l2.get("spearman_rho", 0.0)),
                "wall_seconds": float(r.wall_seconds),
                "peak_rss_mb": float(r.peak_rss_mb),
            }
        )

    prim_sv_aucs = _compute_canonical_subvenue_aucs(y_ge, p_oof_prim, sub_venues_ge, venues_ge)
    hdg_sv_aucs = _compute_canonical_subvenue_aucs(y_ge, p_oof_hdg, sub_venues_ge, venues_ge)

    prim_nested = {**primary_selection["nested_stats"], **{f"subvenue_{k}": v for k, v in prim_sv_aucs.items()}}
    hdg_nested = {**hedge_selection["nested_stats"], **{f"subvenue_{k}": v for k, v in hdg_sv_aucs.items()}}

    # Append final Primary and Hedge ensemble rows to leaderboard_session8.csv
    for ens_label, ens_n, ens_l2, ens_sv, ens_ad in (
        ("ENSEMBLE_S8_PRIMARY", prim_nested, primary_selection["l2_stats"], prim_sv_aucs, anti_drift_prim),
        ("ENSEMBLE_S8_HEDGE", hdg_nested, hedge_selection["l2_stats"], hdg_sv_aucs, anti_drift_hedge),
    ):
        lb_rows.append(
            {
                "name": ens_label,
                "family": "ensemble_s8",
                "formulation": f"{final_meta['meta_strategy']}|{'decoupled' if ens_label == 'ENSEMBLE_S8_PRIMARY' and prim_dec else 'prob_derived'}",
                "in_winning_pool": True,
                "effective_weight": 1.0,
                "weight_probs": 1.0,
                "weight_p": 1.0,
                "weight_mu": 1.0,
                "l1_mean_298": float(ens_n["mean_298"]),
                "l1_std_298": float(ens_n["std_298"]),
                "l1_p10_298": float(ens_n["p10_298"]),
                "l1_mean_Q": float(ens_n["mean_Q"]),
                "l1_mean_R": float(ens_n["mean_R"]),
                "l1_kept_pct": float(ens_n["mean_kept_pct"]),
                "l1_auc": float(ens_sv["overall"]),
                "lics_main": float(ens_sv["lics_main"]),
                "cav_main": float(ens_sv["cav_main"]),
                "kr_main": float(ens_sv["kr_main"]),
                "lpnmr_main": float(ens_sv["lpnmr_main"]),
                "l1_rho": float(ens_n["spearman_rho"]),
                "l1_logloss_cal": float(ens_n["logloss_cal"]),
                "l2_mean_298": float(ens_l2["mean_298"]),
                "l2_auc": float(ens_l2["binary_auc"]),
                "l2_rho": float(ens_l2["spearman_rho"]),
                "wall_seconds": 0.0,
                "peak_rss_mb": 0.0,
            }
        )

    lb_df = pd.DataFrame(lb_rows).sort_values("l1_mean_298", ascending=False).reset_index(drop=True)
    lb_df.to_csv(artifacts_s8_dir / "leaderboard_session8.csv", index=False)

    summary = {
        "session": "session8",
        "calibration_source": str(final_meta["calibration_source"]),
        "strict_nested_calibration": bool(final_meta["strict_nested_calibration"]),
        "meta_strategy": final_meta["meta_strategy"],
        "hedge_strategy": final_meta["meta_strategy"],
        "venue_blend_shrinkage": final_meta.get("venue_blend_shrinkage"),
        "venue_shrinkage_comparison": final_meta.get("venue_shrinkage_comparison", {}),
        "meta_strategy_comparison": final_meta.get("meta_strategy_comparison", {}),
        "mu_loss": final_meta["mu_loss"],
        "reg_lambda": float(reg_lambda),
        "winning_channel_mode": "override_decoupled" if prim_dec else "prob_derived",
        "hedge_channel_mode": "override_decoupled" if hdg_dec else "prob_derived",
        "use_overrides": prim_dec,
        "hedge_use_overrides": hdg_dec,
        "q_weight_kappa": prim_kappa,
        "gamma_scale": prim_gamma,
        "prior_shift_delta": prim_delta,
        "hedge_q_weight_kappa": hdg_kappa,
        "hedge_gamma_scale": hdg_gamma,
        "hedge_prior_shift_delta": hdg_delta,
        "temperature": float(final_meta["temperature"]),
        "meta_temperatures": final_meta["meta_temperatures"],
        "platt_p": final_meta["platt_p"],
        "affine_mu": final_meta["affine_mu"],
        "winning_pool_mode": opt_log.get("final_config", {}).get("pool_mode", ""),
        "winning_pool_models": [r.name for r in sorted_active],
        "model_importance": imp_map,
        "weights_probs": final_meta["weights_probs"],
        "weights_p": final_meta["weights_p"],
        "weights_mu": final_meta["weights_mu"],
        "meta_weights_probs_mean": final_meta["meta_weights_probs_mean"],
        "meta_weights_probs_std": final_meta["meta_weights_probs_std"],
        "correlation_stats": {
            "full_pool_n_models": len(full_pool_sorted),
            "full_pool_mean_overall_offdiag_mu": float(mean_corr_all_full),
            "full_pool_mean_inter_family_offdiag_mu": float(mean_corr_inter_full),
            "active_pool_n_models": len(sorted_active),
            "active_pool_mean_overall_offdiag_mu": float(mean_corr_all_act),
            "active_pool_mean_inter_family_offdiag_mu": float(mean_corr_inter_act),
        },
        "nested_primary": prim_nested,
        "nested_hedge": hdg_nested,
        "layer2_ensemble": primary_selection["l2_stats"],
        "layer2_hedge": hedge_selection["l2_stats"],
        "canonical_subvenue_aucs": {
            "primary": prim_sv_aucs,
            "hedge": hdg_sv_aucs,
        },
        "anti_drift_primary": anti_drift_prim,
        "anti_drift_hedge": anti_drift_hedge,
        "prior_shift_decomposition": {
            "unshifted_baseline": unshifted_decomp,
            "primary_shifted": primary_decomp,
        },
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
        "oracle": oracle_stats,
        "models": lb_rows,
        "submission_stats": {
            "primary_path": str(primary_sub_path),
            "hedge_path": str(hedge_sub_path),
            "primary_kept_count": int(np.sum(test_prio_primary > 0.0)),
            "primary_kept_pct": 100.0 * float(np.mean(test_prio_primary > 0.0)),
            "hedge_kept_count": int(np.sum(test_prio_hedge > 0.0)),
            "hedge_kept_pct": 100.0 * float(np.mean(test_prio_hedge > 0.0)),
            "delta_below_primary_pp": float(
                100.0 * np.mean(test_prio_primary > 0.0) - 100.0 * np.mean(test_prio_hedge > 0.0)
            ),
            "non_paper_headers_zero": int(np.sum(test_prio_primary[fzm_test] == 0.0)),
            "non_paper_headers_total": int(np.sum(fzm_test)),
        },
        "rounds_summary": opt_log.get("rounds", []),
    }

    (artifacts_s8_dir / "optimization_log.json").write_text(
        json.dumps(opt_log, indent=2, default=str), encoding="utf-8"
    )
    (artifacts_s8_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def run_session8_optimization_loop(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    config_path: str | Path = "configs/session8.yaml",
    eval_only: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Session 8 WP3 multi-round optimization loop (Rounds 0..4) with Prior-Shift Guard."""
    from src.features.stage2_full2494_bridge import (
        build_or_load_stage2_full2494_cache,
        load_session8_settings,
    )

    s8 = load_session8_settings(cfg, config_path=config_path)
    raw = dict(s8.get("raw", {}) or {})
    blending_cfg = dict(s8.get("blending", {}) or {})
    opt_cfg = dict(s8.get("optimization_s8", {}) or {})
    models_s8_cfg = dict(s8.get("models_s8", {}) or {})

    strict_nested = bool(
        opt_cfg.get("strict_nested_calibration", blending_cfg.get("strict_nested_calibration", True))
    )
    if not strict_nested:
        raise ValueError("Session 8 requires strict_nested_calibration=True.")

    seed = int(s8.get("seed", getattr(cfg, "seed", 42)))
    id_threshold = int(s8.get("id_threshold", getattr(cfg, "id_threshold", 713)))
    target_eval_n = int(opt_cfg.get("target_eval_n", s8.get("target_eval_n", 298)))
    n_trials_final = int(opt_cfg.get("n_sim_trials", s8.get("n_sim_trials", 1000)))
    n_trials_search = min(200, n_trials_final)
    n_meta_folds = int(opt_cfg.get("n_meta_folds", blending_cfg.get("n_meta_folds", 5)))
    require_both_mean_and_p10 = bool(blending_cfg.get("require_both_mean_and_p10", True))
    logit_stacker_Cs = tuple(
        float(c) for c in blending_cfg.get("logit_stacker_Cs", [0.0005, 0.001, 0.003, 0.01])
    )
    logit_stacker_ridge_alphas = tuple(
        float(a) for a in blending_cfg.get("logit_stacker_ridge_alphas", [100.0, 300.0, 1000.0])
    )
    venue_shrinkage_grid = tuple(
        float(s) for s in opt_cfg.get("venue_blend_shrinkage_grid", [0.15, 0.30, 0.50])
    )
    venue_groups = (models_s8_cfg.get("venue_specialists", {}) or {}).get("groups")

    accept_cfg = dict(opt_cfg.get("accept_gate", {}) or {})
    min_l1_gain = float(accept_cfg.get("min_l1_gain", 0.0001))
    max_p10_drop = float(accept_cfg.get("max_p10_drop", 0.0002))
    max_l2_drop = float(accept_cfg.get("max_l2_drop", 0.0010))

    primary_ad_cfg = dict(opt_cfg.get("primary_anti_drift", {}) or {})
    hedge_ad_cfg = dict(opt_cfg.get("hedge_anti_drift", {}) or {})
    kappa_grid = tuple(float(x) for x in opt_cfg.get("kappa_grid", [1.0]))
    gamma_grid = tuple(float(x) for x in opt_cfg.get("gamma_grid", [1.0]))
    delta_grid = tuple(float(x) for x in opt_cfg.get("prior_shift_delta_grid", [0.0]))

    artifacts_s8_dir = Path(out_dir) if out_dir is not None else Path(s8["artifacts_s8_dir"])
    models_s8_final_dir = (
        (artifacts_s8_dir / "models_final")
        if out_dir is not None
        else Path(s8["models_s8_final_dir"])
    )
    if out_dir is not None:
        primary_sub_path = artifacts_s8_dir / "submission.csv"
        hedge_sub_path = artifacts_s8_dir / "submission_hedge.csv"
    else:
        primary_sub_path = _resolve_s8_path(cfg, raw, "primary_sub_path", "submissions/submission.csv")
        hedge_sub_path = _resolve_s8_path(cfg, raw, "hedge_sub_path", "submissions/submission_hedge.csv")

    s1_dir = Path(s8["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)

    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_threshold
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )
    venues_ge = train_df["venue"].fillna("unknown").astype(str).to_numpy()[ge_mask]
    fzm_test = (
        (test_df["is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in test_df.columns
        else np.zeros(len(test_df), dtype=bool)
    )
    test_venues = test_df["venue"].fillna("unknown").astype(str).to_numpy()

    if eval_only:
        opt_log_path = artifacts_s8_dir / "optimization_log.json"
        if not opt_log_path.exists():
            opt_log_path = Path(s8["artifacts_s8_dir"]) / "optimization_log.json"
        if not opt_log_path.exists():
            raise FileNotFoundError(f"eval_only=True requires optimization_log.json at {opt_log_path}")
        opt_log = json.loads(opt_log_path.read_text(encoding="utf-8"))
        fc = dict(opt_log.get("final_config", {}) or {})

        prefer_dir = models_s8_final_dir if models_s8_final_dir.exists() else Path(s8["models_s8_final_dir"])
        if not prefer_dir.exists():
            prefer_dir = None
        all_pool_map, groups = _load_s8_model_pool(cfg, s8, prefer_final_dir=prefer_dir)
        pool_names = list(fc.get("winning_pool_models", []))
        if pool_names:
            active_results = sorted([all_pool_map[n] for n in pool_names if n in all_pool_map], key=lambda r: r.name)
        else:
            modes = _build_s8_pool_modes(all_pool_map, groups)
            active_results = modes[str(fc.get("pool_mode", "all_s7_s8_plus_anchors"))]

        active_strategy = str(fc.get("meta_strategy", "l2_logit_stacker"))
        active_reg = float(fc.get("reg_lambda", blending_cfg.get("reg_lambda", 0.012)))
        active_mu_loss = str(fc.get("mu_loss", blending_cfg.get("mu_loss", "huber_rank")))
        prim_kappa = float(fc.get("q_weight_kappa", 1.0))
        prim_gamma = float(fc.get("gamma_scale", 1.0))
        prim_delta = float(fc.get("prior_shift_delta", 0.0))
        hdg_kappa = float(fc.get("hedge_q_weight_kappa", prim_kappa))
        hdg_delta = float(fc.get("hedge_prior_shift_delta", prim_delta))

        force_dec = (
            str(fc.get("winning_channel_mode", "override_decoupled")) == "override_decoupled"
            if "winning_channel_mode" in fc
            else None
        )
        final_meta, final_l2, _ = _evaluate_pool_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            venues_ge=venues_ge,
            results=active_results,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            venue_blend_shrinkage_grid=venue_shrinkage_grid,
            venue_groups=venue_groups,
            force_decoupled=force_dec,
            q_weight_kappa=1.0,
            gamma_scale=1.0,
            prior_shift_delta=0.0,
        )
        sel = _select_s8_primary_and_hedge_cutoffs(
            ids_ge=ids_ge,
            y_ge=y_ge,
            fzm_ge=fzm_ge,
            venues_ge=venues_ge,
            test_df=test_df,
            fzm_test=fzm_test,
            test_venues=test_venues,
            active_results=active_results,
            meta=final_meta,
            reg_lambda=active_reg,
            kappa_grid=[prim_kappa],
            gamma_grid=[prim_gamma],
            delta_grid=[prim_delta],
            primary_anti_drift_cfg=primary_ad_cfg,
            hedge_anti_drift_cfg=hedge_ad_cfg,
            target_eval_n=target_eval_n,
            n_trials_search=n_trials_final,
            n_trials_final=n_trials_final,
            seed=seed,
        )
        # Re-evaluate hedge at exact saved (hdg_kappa, hdg_delta)
        test_ch = sel["test_channels"]
        hdg_oof = _evaluate_oof_with_policy_s8(
            ids_ge=ids_ge, y_ge=y_ge, fzm_ge=fzm_ge,
            probs_raw=final_meta["predictions"]["nested_oof_probs_raw"],
            probs_cal=final_meta["predictions"]["nested_oof_probs_cal"],
            p_ovr_cal=None, mu_ovr_cal=None, decoupled=False,
            q_weight_kappa=hdg_kappa, gamma_scale=1.0, prior_shift_delta=hdg_delta,
            target_eval_n=target_eval_n, n_trials=n_trials_final, seed=seed,
        )
        post_hf_l2 = _clone_postprocessor_with_cal(
            final_meta["post_full_hedge"], target_eval_n=target_eval_n, decoupled=False,
            q_weight_kappa=hdg_kappa, gamma_scale=1.0,
        )
        hdg_l2 = evaluate_layer2_ensemble(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge, results=sorted(active_results, key=lambda r: r.name),
            weights_probs=final_meta["weights_probs_vec"], weights_p=final_meta["weights_p_vec"],
            weights_mu=final_meta["weights_mu_vec"], temperature=float(final_meta["temperature"]),
            use_overrides=False, n_trials=n_trials_final, seed=seed, target_eval_n=target_eval_n,
            postprocessor=post_hf_l2, meta_strategy=final_meta["meta_strategy"],
            logit_stacker=final_meta.get("logit_stacker"), rank_blender=final_meta.get("rank_blender"),
            venue_blender=final_meta.get("venue_blender"), venue_labels=venues_ge, prior_shift_delta=hdg_delta,
        )
        hdg_prios = _transform_s8_priorities(
            test_ch["test_probs_cal"], None, None, fzm_test, decoupled=False,
            q_weight_kappa=hdg_kappa, gamma_scale=1.0, prior_shift_delta=hdg_delta, target_eval_n=target_eval_n,
        )
        hdg_sel = {
            "kappa": hdg_kappa, "gamma": 1.0, "delta": hdg_delta, "decoupled": False,
            "nested_stats": hdg_oof, "l2_stats": hdg_l2, "test_prios": hdg_prios,
        }
        return _save_final_artifacts_s8(
            cfg=cfg, s8=s8, artifacts_s8_dir=artifacts_s8_dir, models_s8_final_dir=models_s8_final_dir,
            primary_sub_path=primary_sub_path, hedge_sub_path=hedge_sub_path,
            train_df=train_df, test_df=test_df, doi_train_df=doi_train_df,
            all_pool_map=all_pool_map, active_results=active_results, final_meta=final_meta,
            primary_selection=sel["primary"], hedge_selection=hdg_sel, test_channels=test_ch,
            opt_log=opt_log, reg_lambda=active_reg,
            primary_anti_drift_cfg=primary_ad_cfg, hedge_anti_drift_cfg=hedge_ad_cfg,
        )

    all_pool_map, groups = _load_s8_model_pool(cfg, s8)
    pool_modes = _build_s8_pool_modes(all_pool_map, groups)

    # ------------------------------------------------------------------
    # Round 0: Baseline (all_s7_s8_only + l1_simplex)
    # ------------------------------------------------------------------
    t0_r0 = time.perf_counter()
    active_pool_mode = "all_s7_s8_only"
    active_results = list(pool_modes[active_pool_mode])
    active_strategy = "l1_simplex"
    active_reg = float(blending_cfg.get("reg_lambda", 0.012))
    active_mu_loss = str(blending_cfg.get("mu_loss", "huber_rank"))

    with resource_monitor("s8_round0_baseline", _LOGGER):
        best_meta, best_l2, best_gate = _evaluate_pool_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            venues_ge=venues_ge,
            results=active_results,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            venue_blend_shrinkage_grid=venue_shrinkage_grid,
            venue_groups=venue_groups,
        )

    opt_log: dict[str, Any] = {
        "session": "session8",
        "strict_nested_calibration": True,
        "calibration_source": "nested_oof_raw",
        "n_total_models_loaded": len(all_pool_map),
        "n_families_loaded": len({str(r.family) for r in all_pool_map.values()}),
        "rounds": [
            {
                "round": 0,
                "name": "round0_baseline_s7_s8_only_simplex",
                "status": "BASELINE",
                "pool_mode": active_pool_mode,
                "n_models": len(active_results),
                "strategy": active_strategy,
                "reg_lambda": active_reg,
                "mu_loss": active_mu_loss,
                "gate_metrics": best_gate,
                "wall_seconds": round(time.perf_counter() - t0_r0, 2),
            }
        ],
    }
    _LOGGER.info(
        "[S8 Round 0] pool=%s (%d) | strat=%s | L1=%.5f (P10=%.5f) | L2=%.5f",
        active_pool_mode,
        len(active_results),
        active_strategy,
        best_gate["l1_mean_298"],
        best_gate["l1_p10_298"],
        best_gate["l2_mean_298"],
    )

    # ------------------------------------------------------------------
    # Round 1: Anti-Double-Counting Pool & Meta Strategy
    # ------------------------------------------------------------------
    t0_r1 = time.perf_counter()
    r1_strategies = ["l1_simplex", "l2_logit_stacker", "meta_hybrid", "rank_calibrated_blend", "venue_aware_meta_blend"]
    r1_trials: list[dict[str, Any]] = []
    global_passers: list[tuple[str, str, dict[str, float]]] = []
    venue_passers: list[tuple[str, str, dict[str, float]]] = []

    for p_mode, p_results in pool_modes.items():
        for s_name in r1_strategies:
            c_meta, _, c_gate = _evaluate_pool_s8(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                venues_ge=venues_ge,
                results=p_results,
                reg_lambda=active_reg,
                n_meta_folds=n_meta_folds,
                n_trials=n_trials_search,
                seed=seed,
                target_eval_n=target_eval_n,
                mu_loss=active_mu_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
                allowed_strategies=[s_name],
                venue_blend_shrinkage_grid=venue_shrinkage_grid,
                venue_groups=venue_groups,
            )
            gate_ok, gate_msg = check_accept_reject_gate(
                best_gate, c_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            norm_strat = str(c_meta["meta_strategy"])
            trial_rec = {
                "pool_mode": p_mode,
                "n_models": len(p_results),
                "strategy": norm_strat,
                "winning_channel_mode": c_meta["winning_channel_mode"],
                "venue_blend_shrinkage": c_meta.get("venue_blend_shrinkage"),
                "gate_ok": gate_ok,
                "gate_msg": gate_msg,
                **c_gate,
            }
            r1_trials.append(trial_rec)
            if gate_ok:
                if norm_strat == "venue_aware_meta_blend":
                    venue_passers.append((p_mode, norm_strat, c_gate))
                else:
                    global_passers.append((p_mode, norm_strat, c_gate))

    def _r1_obj(g: dict[str, float]) -> float:
        return 0.5 * float(g["l1_mean_298"]) + 0.25 * float(g["l1_p10_298"]) + 0.25 * float(g["l2_mean_298"])

    best_global_r1 = max(global_passers, key=lambda x: _r1_obj(x[2])) if global_passers else None
    best_r1_choice = best_global_r1

    # Strict rule: ONLY select venue_aware_meta_blend if it beats best global on ALL THREE (L1 mean, L1 P10, L2)
    if venue_passers:
        ref_global_gate = best_global_r1[2] if best_global_r1 is not None else best_gate
        eligible_venue = [
            vp
            for vp in venue_passers
            if (
                float(vp[2]["l1_mean_298"]) > float(ref_global_gate["l1_mean_298"])
                and float(vp[2]["l1_p10_298"]) > float(ref_global_gate["l1_p10_298"])
                and float(vp[2]["l2_mean_298"]) > float(ref_global_gate["l2_mean_298"])
            )
        ]
        if eligible_venue:
            best_venue_r1 = max(eligible_venue, key=lambda x: _r1_obj(x[2]))
            best_r1_choice = best_venue_r1

    accepted_r1 = False
    reason_r1 = "REJECTED (no pool x strategy passed Accept/Reject Gate over Round 0)"
    if best_r1_choice is not None:
        win_p_mode, win_strat, _ = best_r1_choice
        cand_res = pool_modes[win_p_mode]
        cand_meta, cand_l2, cand_gate = _evaluate_pool_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            venues_ge=venues_ge,
            results=cand_res,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[win_strat],
            venue_blend_shrinkage_grid=venue_shrinkage_grid,
            venue_groups=venue_groups,
        )
        gate_ok, gate_msg = check_accept_reject_gate(
            best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r1 = bool(gate_ok)
        reason_r1 = gate_msg
        if accepted_r1:
            active_pool_mode = win_p_mode
            active_results = list(cand_res)
            active_strategy = str(cand_meta["meta_strategy"])
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate

    opt_log["rounds"].append(
        {
            "round": 1,
            "name": "anti_double_counting_pool_and_meta",
            "status": "ACCEPTED" if accepted_r1 else "REJECTED",
            "reason": reason_r1,
            "chosen_pool_mode": active_pool_mode,
            "chosen_strategy": active_strategy,
            "chosen_gate": best_gate,
            "trials": r1_trials,
            "wall_seconds": round(time.perf_counter() - t0_r1, 2),
        }
    )
    _LOGGER.info(
        "[S8 Round 1] %s | pool=%s | strat=%s | L1=%.5f (P10=%.5f) | L2=%.5f",
        "ACCEPTED" if accepted_r1 else "REJECTED",
        active_pool_mode,
        active_strategy,
        best_gate["l1_mean_298"],
        best_gate["l1_p10_298"],
        best_gate["l2_mean_298"],
    )

    # ------------------------------------------------------------------
    # Round 2: reg_lambda & mu_loss Sweep
    # ------------------------------------------------------------------
    t0_r2 = time.perf_counter()
    r2_lambdas = [float(x) for x in opt_cfg.get("round2_reg_lambdas", [0.008, 0.012, 0.020, 0.035])]
    r2_mu_losses = [str(x) for x in opt_cfg.get("round2_mu_losses", ["huber_rank", "direct_dcg_surrogate"])]
    r2_trials: list[dict[str, Any]] = []
    best_r2_cand: tuple[float, str, dict[str, float]] | None = None

    for r_lam in r2_lambdas:
        for m_loss in r2_mu_losses:
            c_meta, _, c_gate = _evaluate_pool_s8(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                venues_ge=venues_ge,
                results=active_results,
                reg_lambda=r_lam,
                n_meta_folds=n_meta_folds,
                n_trials=n_trials_search,
                seed=seed,
                target_eval_n=target_eval_n,
                mu_loss=m_loss,
                require_both_mean_and_p10=require_both_mean_and_p10,
                logit_stacker_Cs=logit_stacker_Cs,
                logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
                allowed_strategies=[active_strategy],
                venue_blend_shrinkage_grid=venue_shrinkage_grid,
                venue_groups=venue_groups,
            )
            gate_ok, gate_msg = check_accept_reject_gate(
                best_gate, c_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
            )
            r2_trials.append(
                {
                    "reg_lambda": r_lam,
                    "mu_loss": m_loss,
                    "gate_ok": gate_ok,
                    "gate_msg": gate_msg,
                    **c_gate,
                }
            )
            if gate_ok:
                if best_r2_cand is None or _r1_obj(c_gate) > _r1_obj(best_r2_cand[2]):
                    best_r2_cand = (r_lam, m_loss, c_gate)

    accepted_r2 = False
    reason_r2 = f"REJECTED (default reg_lambda={active_reg}, mu_loss={active_mu_loss} remains optimal)"
    if best_r2_cand is not None:
        win_lam, win_ml, _ = best_r2_cand
        cand_meta, cand_l2, cand_gate = _evaluate_pool_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            venues_ge=venues_ge,
            results=active_results,
            reg_lambda=win_lam,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=win_ml,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            venue_blend_shrinkage_grid=venue_shrinkage_grid,
            venue_groups=venue_groups,
        )
        gate_ok, gate_msg = check_accept_reject_gate(
            best_gate, cand_gate, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r2 = bool(gate_ok)
        reason_r2 = gate_msg
        if accepted_r2:
            active_reg, active_mu_loss = win_lam, win_ml
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate

    opt_log["rounds"].append(
        {
            "round": 2,
            "name": "reg_and_prior_shift_decomposition",
            "status": "ACCEPTED" if accepted_r2 else "REJECTED",
            "reason": reason_r2,
            "chosen_reg_lambda": active_reg,
            "chosen_mu_loss": active_mu_loss,
            "chosen_gate": best_gate,
            "trials": r2_trials,
            "wall_seconds": round(time.perf_counter() - t0_r2, 2),
        }
    )

    # ------------------------------------------------------------------
    # Round 3: Calibrated Prior-Drift Guard (Primary & Hedge)
    # ------------------------------------------------------------------
    t0_r3 = time.perf_counter()
    unshifted_tc = _compute_s8_raw_and_cal_test_channels(
        active_results, best_meta, active_reg, test_venues=test_venues
    )
    prim_dec_base = best_meta["winning_channel_mode"] == "override_decoupled"
    unshifted_oof_p = (
        best_meta["predictions"]["nested_oof_p_ovr"]
        if prim_dec_base
        else np.clip(1.0 - best_meta["predictions"]["nested_oof_probs_cal"][:, 0], 0.0, 1.0)
    )
    unshifted_test_p = (
        unshifted_tc["test_p_ovr_cal"]
        if prim_dec_base
        else np.clip(1.0 - unshifted_tc["test_probs_cal"][:, 0], 0.0, 1.0)
    )
    unshifted_oof_prios = _transform_s8_priorities(
        best_meta["predictions"]["nested_oof_probs_cal"],
        best_meta["predictions"]["nested_oof_p_ovr"],
        best_meta["predictions"]["nested_oof_mu_ovr"],
        fzm_ge,
        decoupled=prim_dec_base,
        q_weight_kappa=1.0,
        gamma_scale=1.0,
        prior_shift_delta=0.0,
        target_eval_n=target_eval_n,
    )
    unshifted_test_prios = _transform_s8_priorities(
        unshifted_tc["test_probs_cal"],
        unshifted_tc["test_p_ovr_cal"],
        unshifted_tc["test_mu_ovr_cal"],
        fzm_test,
        decoupled=prim_dec_base,
        q_weight_kappa=1.0,
        gamma_scale=1.0,
        prior_shift_delta=0.0,
        target_eval_n=target_eval_n,
    )
    _, r3_decomp = _decompose_test_prior_shift(
        train_ge_df=train_df.loc[ge_mask],
        test_df=test_df,
        oof_p_worth=unshifted_oof_p,
        test_p_worth=unshifted_test_p,
        oof_prios=unshifted_oof_prios,
        test_prios=unshifted_test_prios,
    )

    r3_sel = _select_s8_primary_and_hedge_cutoffs(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        venues_ge=venues_ge,
        test_df=test_df,
        fzm_test=fzm_test,
        test_venues=test_venues,
        active_results=active_results,
        meta=best_meta,
        reg_lambda=active_reg,
        kappa_grid=kappa_grid,
        gamma_grid=gamma_grid,
        delta_grid=delta_grid,
        primary_anti_drift_cfg=primary_ad_cfg,
        hedge_anti_drift_cfg=hedge_ad_cfg,
        target_eval_n=target_eval_n,
        n_trials_search=n_trials_search,
        n_trials_final=n_trials_final,
        seed=seed,
    )
    prim_sel = r3_sel["primary"]
    hdg_sel = r3_sel["hedge"]
    test_ch_active = r3_sel["test_channels"]

    active_kappa = float(prim_sel["kappa"])
    active_gamma = float(prim_sel["gamma"])
    active_delta = float(prim_sel["delta"])
    best_gate = {
        **best_gate,
        "l1_mean_298": float(prim_sel["nested_stats"]["mean_298"]),
        "l1_std_298": float(prim_sel["nested_stats"]["std_298"]),
        "l1_p10_298": float(prim_sel["nested_stats"]["p10_298"]),
        "l1_Q": float(prim_sel["nested_stats"]["mean_Q"]),
        "l1_R": float(prim_sel["nested_stats"]["mean_R"]),
        "l1_kept_pct": float(prim_sel["nested_stats"]["mean_kept_pct"]),
        "l1_auc": float(prim_sel["nested_stats"]["binary_auc"]),
        "l1_rho": float(prim_sel["nested_stats"]["spearman_rho"]),
        "l1_logloss_cal": float(prim_sel["nested_stats"]["logloss_cal"]),
        "l1_binary_logloss": float(prim_sel["nested_stats"]["binary_logloss"]),
        "l2_mean_298": float(prim_sel["l2_stats"]["mean_298"]),
        "l2_p10_298": float(prim_sel["l2_stats"]["p10_298"]),
        "l2_auc": float(prim_sel["l2_stats"]["binary_auc"]),
        "l2_rho": float(prim_sel["l2_stats"]["spearman_rho"]),
        "l2_logloss_cal": float(prim_sel["l2_stats"]["logloss_cal"]),
        "l2_binary_logloss": float(prim_sel["l2_stats"]["binary_logloss"]),
    }

    opt_log["rounds"].append(
        {
            "round": 3,
            "name": "calibrated_prior_drift_guard",
            "status": "ACCEPTED",
            "unshifted_prior_shift_decomposition": r3_decomp,
            "n_primary_survivors": r3_sel["n_primary_survivors"],
            "n_hedge_exact": r3_sel["n_hedge_exact"],
            "n_hedge_pool": r3_sel["n_hedge_pool"],
            "primary_policy": {
                "decoupled": prim_sel["decoupled"],
                "kappa": active_kappa,
                "gamma": active_gamma,
                "prior_shift_delta": active_delta,
                "l1_mean_298": float(prim_sel["nested_stats"]["mean_298"]),
                "l1_p10_298": float(prim_sel["nested_stats"]["p10_298"]),
                "l2_mean_298": float(prim_sel["l2_stats"]["mean_298"]),
                "anti_drift": prim_sel["anti_drift"],
            },
            "hedge_policy": {
                "decoupled": hdg_sel["decoupled"],
                "kappa": float(hdg_sel["kappa"]),
                "gamma": float(hdg_sel["gamma"]),
                "prior_shift_delta": float(hdg_sel["delta"]),
                "l1_mean_298": float(hdg_sel["nested_stats"]["mean_298"]),
                "l1_p10_298": float(hdg_sel["nested_stats"]["p10_298"]),
                "l2_mean_298": float(hdg_sel["l2_stats"]["mean_298"]),
                "anti_drift": hdg_sel["anti_drift"],
            },
            "wall_seconds": round(time.perf_counter() - t0_r3, 2),
        }
    )
    _LOGGER.info(
        "[S8 Round 3] Primary (k=%.2f, g=%.2f, d=%.2f): L1=%.5f (P10=%.5f), L2=%.5f, Kept=%.2f%% | Hedge (k=%.2f, d=%.2f): Kept=%.2f%%",
        active_kappa,
        active_gamma,
        active_delta,
        best_gate["l1_mean_298"],
        best_gate["l1_p10_298"],
        best_gate["l2_mean_298"],
        float(prim_sel["anti_drift"]["test_kept_pct"]),
        float(hdg_sel["kappa"]),
        float(hdg_sel["delta"]),
        float(hdg_sel["anti_drift"]["test_kept_pct"]),
    )

    # ------------------------------------------------------------------
    # Round 4: Multi-Seed Stability Check for Top Stage-2 v4 GBDTs
    # ------------------------------------------------------------------
    t0_r4 = time.perf_counter()
    bag_seeds = [int(s) for s in opt_cfg.get("round4_bag_seeds", [42, 1042, 2042])]
    top_k_bag = int(opt_cfg.get("round4_top_k_models", 3))
    imp_map = _compute_s6_model_importance(active_results, best_meta)
    trainable_ranked = sorted(
        [r for r in active_results if r.name in _S8_TRAINABLE_STAGE2_MODELS],
        key=lambda r: (imp_map.get(r.name, 0.0), float(r.metrics_l1.get("mean_298", 0.0))),
        reverse=True,
    )
    selected_for_bag = trainable_ranked[:top_k_bag]

    bagged_updates: list[ModelResult] = []
    if selected_for_bag:
        stage2_l1 = build_or_load_stage2_full2494_cache(
            cfg=cfg, profile=profile, layer="layer1", config_path=config_path, force_rebuild=False
        )
        stage2_l2 = build_or_load_stage2_full2494_cache(
            cfg=cfg, profile=profile, layer="layer2", config_path=config_path, force_rebuild=False
        )
        for mod in selected_for_bag:
            s_runs = _retrain_s8_seed_runs(
                model_name=mod.name,
                existing_model=mod,
                cfg=cfg,
                profile=profile,
                train_df=train_df,
                test_df=test_df,
                stage2_l1=stage2_l1,
                stage2_l2=stage2_l2,
                s8=s8,
                seeds=bag_seeds,
                n_trials_eval=n_trials_final,
            )
            if len(s_runs) >= 2:
                bagged_updates.append(
                    _average_s6_seed_runs(
                        s_runs, train_df, cfg, bag_seeds, n_trials_final, target_eval_n, seed
                    )
                )

    accepted_r4 = False
    reason_r4 = "REJECTED (no trainable Stage-2 v4 models eligible for bagging)"
    cand_gate_r4: dict[str, float] = {}
    cand_ad_r4: dict[str, Any] = {}
    if bagged_updates:
        cand_pool = sorted(_replace_models_in_pool(active_results, bagged_updates), key=lambda r: r.name)
        cand_meta, cand_l2, cand_gate_r4 = _evaluate_pool_s8(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            venues_ge=venues_ge,
            results=cand_pool,
            reg_lambda=active_reg,
            n_meta_folds=n_meta_folds,
            n_trials=n_trials_final,
            seed=seed,
            target_eval_n=target_eval_n,
            mu_loss=active_mu_loss,
            require_both_mean_and_p10=require_both_mean_and_p10,
            logit_stacker_Cs=logit_stacker_Cs,
            logit_stacker_ridge_alphas=logit_stacker_ridge_alphas,
            allowed_strategies=[active_strategy],
            venue_blend_shrinkage_grid=venue_shrinkage_grid,
            venue_groups=venue_groups,
            q_weight_kappa=active_kappa,
            gamma_scale=active_gamma,
            prior_shift_delta=active_delta,
        )
        cand_tc_r4 = _compute_s8_raw_and_cal_test_channels(
            cand_pool, cand_meta, active_reg, test_venues=test_venues
        )
        cand_dec_r4 = cand_meta["winning_channel_mode"] == "override_decoupled"
        cand_prios_r4 = _transform_s8_priorities(
            cand_tc_r4["test_probs_cal"],
            cand_tc_r4["test_p_ovr_cal"],
            cand_tc_r4["test_mu_ovr_cal"],
            fzm_test,
            decoupled=cand_dec_r4,
            q_weight_kappa=active_kappa,
            gamma_scale=active_gamma,
            prior_shift_delta=active_delta,
            target_eval_n=target_eval_n,
        )
        ad_ok_r4, ad_msg_r4, cand_ad_r4 = _check_anti_drift_gate_s8(
            test_df, cand_prios_r4, primary_ad_cfg, mode="primary", strict_band=True
        )
        gate_ok_r4, gate_msg_r4 = check_accept_reject_gate(
            best_gate, cand_gate_r4, min_l1_gain=min_l1_gain, max_p10_drop=max_p10_drop, max_l2_drop=max_l2_drop
        )
        accepted_r4 = bool(ad_ok_r4 and gate_ok_r4)
        reason_r4 = f"{gate_msg_r4} | {ad_msg_r4}"
        if accepted_r4:
            active_results = cand_pool
            best_meta, best_l2, best_gate = cand_meta, cand_l2, cand_gate_r4
            r3_re = _select_s8_primary_and_hedge_cutoffs(
                ids_ge=ids_ge,
                y_ge=y_ge,
                fzm_ge=fzm_ge,
                venues_ge=venues_ge,
                test_df=test_df,
                fzm_test=fzm_test,
                test_venues=test_venues,
                active_results=active_results,
                meta=best_meta,
                reg_lambda=active_reg,
                kappa_grid=kappa_grid,
                gamma_grid=gamma_grid,
                delta_grid=delta_grid,
                primary_anti_drift_cfg=primary_ad_cfg,
                hedge_anti_drift_cfg=hedge_ad_cfg,
                target_eval_n=target_eval_n,
                n_trials_search=n_trials_search,
                n_trials_final=n_trials_final,
                seed=seed,
            )
            prim_sel = r3_re["primary"]
            hdg_sel = r3_re["hedge"]
            test_ch_active = r3_re["test_channels"]
            active_kappa = float(prim_sel["kappa"])
            active_gamma = float(prim_sel["gamma"])
            active_delta = float(prim_sel["delta"])

    opt_log["rounds"].append(
        {
            "round": 4,
            "name": "multiseed_stability_check",
            "status": "ACCEPTED" if accepted_r4 else "REJECTED",
            "reason": reason_r4,
            "bagged_models": [m.name for m in bagged_updates],
            "bag_seeds": bag_seeds,
            "candidate_gate": cand_gate_r4,
            "candidate_anti_drift": cand_ad_r4,
            "wall_seconds": round(time.perf_counter() - t0_r4, 2),
        }
    )

    opt_log["final_config"] = {
        "pool_mode": active_pool_mode,
        "winning_pool_models": [r.name for r in sorted(active_results, key=lambda r: r.name)],
        "meta_strategy": active_strategy,
        "reg_lambda": active_reg,
        "mu_loss": active_mu_loss,
        "winning_channel_mode": "override_decoupled" if prim_sel["decoupled"] else "prob_derived",
        "q_weight_kappa": active_kappa,
        "gamma_scale": active_gamma,
        "prior_shift_delta": active_delta,
        "hedge_q_weight_kappa": float(hdg_sel["kappa"]),
        "hedge_gamma_scale": float(hdg_sel["gamma"]),
        "hedge_prior_shift_delta": float(hdg_sel["delta"]),
        "strict_nested_calibration": True,
        "calibration_source": "nested_oof_raw",
    }

    return _save_final_artifacts_s8(
        cfg=cfg,
        s8=s8,
        artifacts_s8_dir=artifacts_s8_dir,
        models_s8_final_dir=models_s8_final_dir,
        primary_sub_path=primary_sub_path,
        hedge_sub_path=hedge_sub_path,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        all_pool_map=all_pool_map,
        active_results=active_results,
        final_meta=best_meta,
        primary_selection=prim_sel,
        hedge_selection=hdg_sel,
        test_channels=test_ch_active,
        opt_log=opt_log,
        reg_lambda=active_reg,
        primary_anti_drift_cfg=primary_ad_cfg,
        hedge_anti_drift_cfg=hedge_ad_cfg,
    )


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Session 8 WP3 optimization loop.")
    parser.add_argument("--config", type=str, default="configs/session8.yaml", help="YAML config path.")
    parser.add_argument("--eval-only", action="store_true", help="Re-evaluate saved final configuration.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    profile = detect_hardware_profile()
    summary = run_session8_optimization_loop(
        cfg=cfg,
        profile=profile,
        config_path=args.config,
        eval_only=bool(args.eval_only),
    )
    np_m = summary["nested_primary"]
    nh_m = summary["nested_hedge"]
    l2_m = summary["layer2_ensemble"]
    ad_p = summary["anti_drift_primary"]
    ad_h = summary["anti_drift_hedge"]
    print(
        f"[Session 8 WP3] pool={summary['winning_pool_mode']} ({len(summary['winning_pool_models'])}) | "
        f"strat={summary['meta_strategy']} | "
        f"Primary L1={np_m['mean_298']:.5f} (P10={np_m['p10_298']:.5f}, AUC={np_m['binary_auc']:.5f}, "
        f"CalLL={np_m['logloss_cal']:.5f}) | L2={l2_m['mean_298']:.5f} | "
        f"Kept={ad_p['test_kept_pct']:.2f}% | "
        f"Hedge L1={nh_m['mean_298']:.5f} (P10={nh_m['p10_298']:.5f}), Kept={ad_h['test_kept_pct']:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

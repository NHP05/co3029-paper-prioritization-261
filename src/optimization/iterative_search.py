"""Autonomous 4-round Session 2 optimization loop with strict Accept/Reject gates."""

from __future__ import annotations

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
from src.utils.config import ProjectConfig
from src.utils.hardware_runtime import RuntimeProfile, resource_monitor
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

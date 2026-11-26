"""Session 10 WP1: Train & evaluate 5 Pure-Tabular v5 models (25 L1 folds, 5 L2 folds, 0 Block A)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from src.features.pure_tabular_v5 import (
    _assert_zero_block_a_and_clean_names,
    build_or_load_pure_tabular_v5_cache,
    get_pure_tabular_v5_fold_data,
    load_pure_tabular_v5_settings,
)
from src.features.stage2_stack_features import build_stratified_298_groups
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    inner_train_val_split,
    load_model_result,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
)
from src.models.catboost_models import _assemble_cb_v4_df, _fit_cb_v2_classifier
from src.models.lgbm_models import (
    _fit_lgb_binary,
    _predict_binary,
    _tilt_probs_to_target_p_and_mu,
)
from src.models.sparse_linear import _fit_predict_dense_ordinal_fold
from src.models.xgb_models import _fit_xgb_with_fallback
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_V5_TO_V2_PAIRING: tuple[tuple[str, str], ...] = (
    ("dense_v5_ord_compact_deepv3", "dense_v2_ord_compact"),
    ("catboost_v5_ordinal_deepv3", "catboost_v2_ordinal"),
    ("lgbm_v5_ordinal_deepv3", "lgbm_v2_ordinal"),
    ("lgbm_v5_hurdle_deepv3", "lgbm_v2_hurdle"),
    ("xgb_v5_ordinal_deepv3", "xgb_v2_ordinal"),
)


def _validate_v5_cache(cache: dict[str, Any], expected_folds: int, max_cols: int) -> None:
    feat_names = list(cache["feature_names"])
    if len(feat_names) > max_cols:
        raise AssertionError(f"Pure-Tabular v5 has {len(feat_names)} cols > max_total_cols={max_cols}")
    _assert_zero_block_a_and_clean_names(feat_names)
    if int(cache["n_folds"]) != expected_folds or len(cache["folds"]) != expected_folds:
        raise AssertionError(f"Expected {expected_folds} folds in {cache['layer']}, got {cache['n_folds']}")
    for k, fold in enumerate(cache["folds"]):
        for key in ("X_tr", "X_va", "X_te"):
            if not np.all(np.isfinite(fold[key])):
                raise AssertionError(f"Non-finite values in {cache['layer']} fold {k} {key}")


def _combine_hurdle_probs(pw_arr: np.ndarray, q_arr: np.ndarray) -> np.ndarray:
    q_mon = np.minimum.accumulate(np.clip(q_arr, 0.0, 1.0), axis=1)
    probs = np.empty((len(pw_arr), 5), dtype=np.float64)
    probs[:, 0] = 1.0 - pw_arr
    probs[:, 1] = pw_arr * (1.0 - q_mon[:, 0])
    probs[:, 2] = pw_arr * (q_mon[:, 0] - q_mon[:, 1])
    probs[:, 3] = pw_arr * (q_mon[:, 1] - q_mon[:, 2])
    probs[:, 4] = pw_arr * q_mon[:, 2]
    probs = np.clip(probs, 1e-6, None)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def train_dense_v5_ord_compact_deepv3(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s10: dict[str, Any],
    *,
    out_dir: Path | None = None,
    name: str = "dense_v5_ord_compact_deepv3",
) -> ModelResult:
    """Train dense_v5_ord_compact_deepv3 with inner-CV C tuning and MedianImputer+StandardScaler."""
    seed = int(s10["seed"])
    id_thresh = int(s10["id_threshold"])
    set_global_determinism(seed, use_gpu=profile.use_gpu)

    hp = dict(s10["pure_tabular_v5"]["models"][name])
    c_grid = [float(c) for c in hp["C_grid"]]
    inner_cv_folds = int(hp["inner_cv_folds"])
    max_iter = int(hp["max_iter"])

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    selected_cs_l1: list[float] = []
    n_features_ref = len(cache_l1["feature_names"])

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_pure_tabular_v5_fold_data(cache, k)
            tr_idx = fd["train_idx"]
            w_tr = np.asarray(fd["train_weights"], dtype=np.float64)
            x_tr, x_va, x_te = fd["X_tr"], fd["X_va"], fd["X_te"]
            y_tr = y_all[tr_idx]

            # Inner 3-fold StratifiedKFold strictly inside tr_idx to select C
            skf = StratifiedKFold(
                n_splits=min(inner_cv_folds, max(2, int(np.min(np.bincount(y_tr)[1:])))),
                shuffle=True,
                random_state=seed + seed_off + k,
            )
            inner_splits = [(np.asarray(itr, dtype=np.int64), np.asarray(iva, dtype=np.int64)) for itr, iva in skf.split(x_tr, y_tr)]

            best_c = c_grid[0]
            best_ll = float("inf")
            for cand_c in c_grid:
                oof_in = np.empty((len(y_tr), 5), dtype=np.float64)
                for in_tr, in_va in inner_splits:
                    [p_in] = _fit_predict_dense_ordinal_fold(
                        x_tr[in_tr],
                        y_tr[in_tr],
                        w_tr[in_tr],
                        [x_tr[in_va]],
                        C=cand_c,
                        max_iter=max_iter,
                        seed=seed + seed_off + k,
                    )
                    oof_in[in_va] = p_in
                ll = float(log_loss(y_tr, oof_in, sample_weight=w_tr, labels=[1, 2, 3, 4, 5]))
                if ll < best_ll:
                    best_ll = ll
                    best_c = cand_c

            if is_l1:
                selected_cs_l1.append(float(best_c))

            eval_list = [x_va, x_te] if is_l1 else [x_va]
            preds = _fit_predict_dense_ordinal_fold(
                x_tr,
                y_tr,
                w_tr,
                eval_list,
                C=best_c,
                max_iter=max_iter,
                seed=seed + seed_off + k,
            )
            out["va"].append(preds[0])
            if is_l1:
                out["te"].append(preds[1])
        return out

    with resource_monitor(f"s10_v5:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(cache_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(cache_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="pure_tabular_v5",
        formulation="dense_ordinal_4thresh_inner_c_tuned",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s10["n_sim_trials"]),
        seed=seed,
        target_eval_n=int(s10["target_eval_n"]),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "C_grid": c_grid,
            "inner_cv_folds": inner_cv_folds,
            "max_iter": max_iter,
            "selected_Cs_l1": selected_cs_l1,
            "n_dense_features": n_features_ref,
            "n_block_a_cols": 0,
            "imputer": "median",
            "scaler": "StandardScaler",
        },
        out_dir=out_dir,
    )


def train_catboost_v5_ordinal_deepv3(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s10: dict[str, Any],
    *,
    out_dir: Path | None = None,
    name: str = "catboost_v5_ordinal_deepv3",
) -> ModelResult:
    """Train catboost_v5_ordinal_deepv3 (4-threshold + 5 cat + 3 text + <=240 dense cols)."""
    seed = int(s10["seed"])
    id_thresh = int(s10["id_threshold"])
    inner_val_frac = float(s10["inner_val_frac"])
    set_global_determinism(seed, use_gpu=profile.use_gpu)

    hp = dict(s10["pure_tabular_v5"]["models"][name])
    depth = int(hp["depth"])
    l2_leaf_reg = float(hp["l2_leaf_reg"])
    learning_rate = float(hp["learning_rate"])
    iterations = int(hp["iterations"])
    early_stopping_rounds = int(hp["early_stopping_rounds"])

    cat_cols = list(cache_l1["cat_feature_names"])
    text_cols = list(cache_l1["text_feature_names"])
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)

    used_task_type = str(profile.catboost_task_type)
    thread_count = int(profile.n_jobs)
    n_dense_ref = len(cache_l1["feature_names"])

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal used_task_type
        cat_tr = np.asarray(cache["cat_tr"], dtype=str)
        cat_te = np.asarray(cache["cat_te"], dtype=str)
        text_tr = np.asarray(cache["text_tr"], dtype=str)
        text_te = np.asarray(cache["text_te"], dtype=str)

        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_pure_tabular_v5_fold_data(cache, k)
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=seed + seed_off + k,
            )
            sub_tr_global = tr_idx[sub_tr_pos]
            sub_va_global = tr_idx[sub_va_pos]

            df_sub_tr = _assemble_cb_v4_df(
                cat_tr[sub_tr_global], text_tr[sub_tr_global], cat_cols, text_cols, x_tr_d[sub_tr_pos], d_cols
            )
            df_sub_va = _assemble_cb_v4_df(
                cat_tr[sub_va_global], text_tr[sub_va_global], cat_cols, text_cols, x_tr_d[sub_va_pos], d_cols
            )
            df_outer_va = _assemble_cb_v4_df(
                cat_tr[va_idx], text_tr[va_idx], cat_cols, text_cols, x_va_d, d_cols
            )
            df_te = _assemble_cb_v4_df(cat_te, text_te, cat_cols, text_cols, x_te_d, d_cols) if is_l1 else None

            y_sub_tr = y_all[sub_tr_global]
            y_sub_va = y_all[sub_va_global]

            outer_va_pool = Pool(df_outer_va, cat_features=cat_cols, text_features=text_cols)
            te_pool = Pool(df_te, cat_features=cat_cols, text_features=text_cols) if df_te is not None else None

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if te_pool is not None else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                yb_tr = (y_sub_tr > th).astype(np.int64)
                yb_va = (y_sub_va > th).astype(np.int64)
                if np.unique(yb_tr).size < 2 or np.unique(yb_va).size < 2:
                    const = float(np.average(yb_tr.astype(np.float64), weights=sub_tr_w))
                    p_gt_va[:, col_i] = const
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = const
                    continue
                tr_pool_b = Pool(
                    df_sub_tr, label=yb_tr, weight=sub_tr_w, cat_features=cat_cols, text_features=text_cols
                )
                va_pool_b = Pool(
                    df_sub_va, label=yb_va, cat_features=cat_cols, text_features=text_cols
                )
                b_params = {
                    "loss_function": "Logloss",
                    "eval_metric": "Logloss",
                    "iterations": iterations,
                    "learning_rate": learning_rate,
                    "depth": depth,
                    "l2_leaf_reg": l2_leaf_reg,
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_seed": seed + seed_off + k * 10 + th,
                    "allow_writing_files": False,
                }
                clf_b, actual_tt = _fit_cb_v2_classifier(
                    tr_pool_b, va_pool_b, b_params, task_type=used_task_type, thread_count=thread_count
                )
                used_task_type = actual_tt
                p_gt_va[:, col_i] = clf_b.predict_proba(outer_va_pool)[:, 1]
                if te_pool is not None and p_gt_te is not None:
                    p_gt_te[:, col_i] = clf_b.predict_proba(te_pool)[:, 1]

            out["va"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"s10_v5:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(cache_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(cache_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="pure_tabular_v5",
        formulation="catboost_ordinal_4thresh_5cat_3text",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s10["n_sim_trials"]),
        seed=seed,
        target_eval_n=int(s10["target_eval_n"]),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "learning_rate": learning_rate,
            "iterations": iterations,
            "early_stopping_rounds": early_stopping_rounds,
            "task_type": used_task_type,
            "n_dense_features": n_dense_ref,
            "n_cat_features": len(cat_cols),
            "n_text_features": len(text_cols),
            "cat_features": cat_cols,
            "text_features": text_cols,
            "n_block_a_cols": 0,
        },
        out_dir=out_dir,
    )


def _extract_lgbm_v5_params(
    hp: dict[str, Any],
    profile: RuntimeProfile,
) -> tuple[dict[str, Any], int]:
    early_stopping_rounds = int(hp["early_stopping_rounds"])
    base_params: dict[str, Any] = {
        "extra_trees": bool(hp["extra_trees"]),
        "max_depth": int(hp["max_depth"]),
        "num_leaves": int(hp["num_leaves"]),
        "min_child_samples": int(hp["min_child_samples"]),
        "colsample_bytree": float(hp["colsample_bytree"]),
        "subsample": float(hp["subsample"]),
        "subsample_freq": int(hp["subsample_freq"]),
        "reg_alpha": float(hp["reg_alpha"]),
        "reg_lambda": float(hp["reg_lambda"]),
        "learning_rate": float(hp["learning_rate"]),
        "n_estimators": int(hp["n_estimators"]),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }
    return base_params, early_stopping_rounds


def train_lgbm_v5_ordinal_deepv3(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s10: dict[str, Any],
    *,
    out_dir: Path | None = None,
    name: str = "lgbm_v5_ordinal_deepv3",
) -> ModelResult:
    """Train lgbm_v5_ordinal_deepv3 (4-threshold LightGBM with extra_trees=True)."""
    seed = int(s10["seed"])
    id_thresh = int(s10["id_threshold"])
    inner_val_frac = float(s10["inner_val_frac"])
    set_global_determinism(seed, use_gpu=profile.use_gpu)

    hp = dict(s10["pure_tabular_v5"]["models"][name])
    base_params, early_stopping_rounds = _extract_lgbm_v5_params(hp, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    feature_names_ref = list(cache_l1["feature_names"])
    gain_importances: list[np.ndarray] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_pure_tabular_v5_fold_data(cache, k)
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d = fd["X_tr"], fd["X_va"], fd["X_te"]

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=seed + seed_off + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if is_l1 else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                clf_b = _fit_lgb_binary(
                    x_sub_tr,
                    (y_sub_tr > th).astype(np.int64),
                    sub_tr_w,
                    x_sub_va,
                    (y_sub_va > th).astype(np.int64),
                    base_params=base_params,
                    early_stopping_rounds=early_stopping_rounds,
                    seed=seed + seed_off + k * 10 + th,
                )
                if is_l1 and isinstance(clf_b, lgb.LGBMClassifier):
                    gain_importances.append(
                        np.asarray(clf_b.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
                    )
                p_gt_va[:, col_i] = _predict_binary(clf_b, x_va_d)
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = _predict_binary(clf_b, x_te_d)

            out["va"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"s10_v5:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(cache_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(cache_l2, is_l1=False, seed_off=1000)

    params_dict: dict[str, Any] = {
        **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
        "early_stopping_rounds": early_stopping_rounds,
        "n_dense_features": len(feature_names_ref),
        "n_block_a_cols": 0,
    }
    if gain_importances:
        mean_imp = np.mean(np.stack(gain_importances, axis=0), axis=0)
        if len(mean_imp) == len(feature_names_ref):
            params_dict["top20_gain_features"] = [
                feature_names_ref[int(i)] for i in np.argsort(-mean_imp)[:20]
            ]

    return save_all_oof_test_eval_helper(
        name=name,
        family="pure_tabular_v5",
        formulation="lgbm_ordinal_4thresh_extra_trees",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s10["n_sim_trials"]),
        seed=seed,
        target_eval_n=int(s10["target_eval_n"]),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params=params_dict,
        out_dir=out_dir,
    )


def train_lgbm_v5_hurdle_deepv3(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s10: dict[str, Any],
    *,
    out_dir: Path | None = None,
    name: str = "lgbm_v5_hurdle_deepv3",
) -> ModelResult:
    """Train lgbm_v5_hurdle_deepv3: Stage A + 0.65 Huber + 0.35 298-Ranker tilted cleanly into 5-class probs."""
    seed = int(s10["seed"])
    id_thresh = int(s10["id_threshold"])
    inner_val_frac = float(s10["inner_val_frac"])
    set_global_determinism(seed, use_gpu=profile.use_gpu)

    hp = dict(s10["pure_tabular_v5"]["models"][name])
    base_params, early_stopping_rounds = _extract_lgbm_v5_params(hp, profile)
    huber_w = float(hp["hurdle_huber_weight"])
    rank_w = float(hp["hurdle_rank_weight"])
    group_size = int(hp["batch_group_size"])
    n_perms = 3

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    venues_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    n_dense_ref = len(cache_l1["feature_names"])

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"va_p": [], "te_p": []}
        for k in range(int(cache["n_folds"])):
            fd = get_pure_tabular_v5_fold_data(cache, k)
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d = fd["X_tr"], fd["X_va"], fd["X_te"]

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=seed + seed_off + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            # Stage A: binary y > 1 -> p_worth
            clf_a = _fit_lgb_binary(
                x_sub_tr,
                (y_sub_tr > 1).astype(np.int64),
                sub_tr_w,
                x_sub_va,
                (y_sub_va > 1).astype(np.int64),
                base_params=base_params,
                early_stopping_rounds=early_stopping_rounds,
                seed=seed + seed_off + k * 10 + 1,
            )
            pw_va = np.clip(_predict_binary(clf_a, x_va_d), 1e-4, 1.0 - 1e-4)
            pw_te = np.clip(_predict_binary(clf_a, x_te_d), 1e-4, 1.0 - 1e-4) if is_l1 else None

            ge2_tr_mask = y_sub_tr >= 2
            ge2_va_mask = y_sub_va >= 2
            x_ge2_tr = x_sub_tr[ge2_tr_mask]
            y_ge2_tr = y_sub_tr[ge2_tr_mask]
            w_ge2_tr = sub_tr_w[ge2_tr_mask]
            g_ge2_tr = (y_ge2_tr - 1.0) / 4.0

            x_ge2_va = x_sub_va[ge2_va_mask]
            y_ge2_va = y_sub_va[ge2_va_mask]
            g_ge2_va = (y_ge2_va - 1.0) / 4.0

            # Stage B1: Huber regressor strictly on y >= 2
            reg_huber = lgb.LGBMRegressor(
                objective="huber", alpha=0.25, random_state=seed + seed_off + k + 100, **base_params
            )
            if len(x_ge2_va) >= 5:
                reg_huber.fit(
                    x_ge2_tr,
                    g_ge2_tr,
                    sample_weight=w_ge2_tr,
                    eval_set=[(x_ge2_va, g_ge2_va)],
                    eval_metric="huber",
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                reg_huber.fit(x_ge2_tr, g_ge2_tr, sample_weight=w_ge2_tr)

            g_hub_va = np.clip(reg_huber.predict(x_va_d), 0.25, 1.0)
            g_hub_te = np.clip(reg_huber.predict(x_te_d), 0.25, 1.0) if is_l1 else None

            # Stage B2: 298-Batch LambdaRank strictly on y >= 2
            tr_ge2_global = tr_idx[sub_tr_pos][ge2_tr_mask]
            va_ge2_global = tr_idx[sub_va_pos][ge2_va_mask]
            idx_tr_r, y_tr_r, w_tr_r, grp_tr_r = build_stratified_298_groups(
                venues_all[tr_ge2_global],
                y_ge2_tr,
                w_ge2_tr,
                group_size=group_size,
                n_perms=n_perms,
                seed=seed + seed_off + k + 200,
            )
            idx_va_r, y_va_r, _, grp_va_r = build_stratified_298_groups(
                venues_all[va_ge2_global],
                y_ge2_va,
                np.ones(len(y_ge2_va), dtype=np.float32),
                group_size=group_size,
                n_perms=1,
                seed=seed + seed_off + k + 300,
            )

            rank_rel_tr = (y_tr_r - 1).astype(np.int64)
            rank_rel_va = (y_va_r - 1).astype(np.int64)

            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                label_gain=[0, 1, 2, 3, 4],
                random_state=seed + seed_off + k + 200,
                **base_params,
            )
            if len(x_ge2_va) >= 10 and len(grp_va_r) >= 1:
                ranker.fit(
                    x_ge2_tr[idx_tr_r],
                    rank_rel_tr,
                    group=grp_tr_r,
                    sample_weight=w_tr_r,
                    eval_set=[(x_ge2_va[idx_va_r], rank_rel_va)],
                    eval_group=[grp_va_r],
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                ranker.fit(x_ge2_tr[idx_tr_r], rank_rel_tr, group=grp_tr_r, sample_weight=w_tr_r)

            if len(x_ge2_va) >= 15:
                cal_scores = np.asarray(ranker.predict(x_ge2_va), dtype=np.float64)
                cal_targets = g_ge2_va
            else:
                cal_scores = np.asarray(ranker.predict(x_ge2_tr), dtype=np.float64)
                cal_targets = g_ge2_tr

            if float(np.std(cal_scores)) > 1e-9:
                iso = IsotonicRegression(y_min=0.25, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_targets)
                g_rank_va = np.clip(iso.predict(ranker.predict(x_va_d)), 0.25, 1.0)
                g_rank_te = np.clip(iso.predict(ranker.predict(x_te_d)), 0.25, 1.0) if is_l1 else None
            else:
                lin = Ridge(alpha=1.0)
                lin.fit(cal_scores.reshape(-1, 1), cal_targets)
                g_rank_va = np.clip(lin.predict(np.asarray(ranker.predict(x_va_d)).reshape(-1, 1)), 0.25, 1.0)
                g_rank_te = (
                    np.clip(lin.predict(np.asarray(ranker.predict(x_te_d)).reshape(-1, 1)), 0.25, 1.0)
                    if is_l1
                    else None
                )

            g_cond_va = np.clip(huber_w * g_hub_va + rank_w * g_rank_va, 0.25, 1.0)
            mu_va = np.clip(pw_va * g_cond_va, 0.0, 1.0)

            q_gt_va = np.empty((len(va_idx), 3), dtype=np.float64)
            q_gt_te = np.empty((x_te_d.shape[0], 3), dtype=np.float64) if is_l1 else None
            for qi, th in enumerate((2, 3, 4)):
                clf_q = _fit_lgb_binary(
                    x_ge2_tr,
                    (y_ge2_tr > th).astype(np.int64),
                    w_ge2_tr,
                    x_ge2_va,
                    (y_ge2_va > th).astype(np.int64),
                    base_params=base_params,
                    early_stopping_rounds=early_stopping_rounds,
                    seed=seed + seed_off + k * 10 + th + 50,
                )
                q_gt_va[:, qi] = _predict_binary(clf_q, x_va_d)
                if q_gt_te is not None:
                    q_gt_te[:, qi] = _predict_binary(clf_q, x_te_d)

            # Smoothly tilt conditional class probs P(y>=2) to embed Stage A pw + Stage B (Huber+Ranker) mu
            base_probs_va = _combine_hurdle_probs(pw_va, q_gt_va)
            probs_va = _tilt_probs_to_target_p_and_mu(base_probs_va, pw_va, mu_va)
            out["va_p"].append(probs_va)

            if is_l1 and pw_te is not None and g_hub_te is not None and g_rank_te is not None and q_gt_te is not None:
                g_cond_te = np.clip(huber_w * g_hub_te + rank_w * g_rank_te, 0.25, 1.0)
                mu_te = np.clip(pw_te * g_cond_te, 0.0, 1.0)
                base_probs_te = _combine_hurdle_probs(pw_te, q_gt_te)
                probs_te = _tilt_probs_to_target_p_and_mu(base_probs_te, pw_te, mu_te)
                out["te_p"].append(probs_te)
        return out

    with resource_monitor(f"s10_v5:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(cache_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(cache_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="pure_tabular_v5",
        formulation="two_stage_hurdle_huber_298rank_prob_tilted",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=res_l1["va_p"],
        l1_test_probs=res_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=res_l2["va_p"],
        use_overrides=False,
        n_trials=int(s10["n_sim_trials"]),
        seed=seed,
        target_eval_n=int(s10["target_eval_n"]),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "hurdle_huber_weight": huber_w,
            "hurdle_rank_weight": rank_w,
            "batch_group_size": group_size,
            "ltr_n_perms": n_perms,
            "prob_tilted_from_hurdle": True,
            "n_dense_features": n_dense_ref,
            "n_block_a_cols": 0,
        },
        out_dir=out_dir,
    )


def train_xgb_v5_ordinal_deepv3(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s10: dict[str, Any],
    *,
    out_dir: Path | None = None,
    name: str = "xgb_v5_ordinal_deepv3",
) -> ModelResult:
    """Train xgb_v5_ordinal_deepv3 (4-threshold hist with GPU->CPU fallback)."""
    seed = int(s10["seed"])
    id_thresh = int(s10["id_threshold"])
    inner_val_frac = float(s10["inner_val_frac"])
    set_global_determinism(seed, use_gpu=profile.use_gpu)

    hp = dict(s10["pure_tabular_v5"]["models"][name])
    early_stopping_rounds = int(hp["early_stopping_rounds"])
    base_params: dict[str, Any] = {
        "tree_method": str(hp["tree_method"]),
        "device": str(profile.xgb_device),
        "max_depth": int(hp["max_depth"]),
        "min_child_weight": float(hp["min_child_weight"]),
        "colsample_bytree": float(hp["colsample_bytree"]),
        "subsample": float(hp["subsample"]),
        "reg_alpha": float(hp["reg_alpha"]),
        "reg_lambda": float(hp["reg_lambda"]),
        "learning_rate": float(hp["learning_rate"]),
        "n_estimators": int(hp["n_estimators"]),
        "n_jobs": int(profile.n_jobs),
    }

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    n_dense_ref = len(cache_l1["feature_names"])

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_pure_tabular_v5_fold_data(cache, k)
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d = fd["X_tr"], fd["X_va"], fd["X_te"]

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=seed + seed_off + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if is_l1 else None

            for col_i, th in enumerate((1, 2, 3, 4)):
                yb_tr = (y_sub_tr > th).astype(np.int64)
                yb_va = (y_sub_va > th).astype(np.int64)
                if np.unique(yb_tr).size < 2:
                    const = float(np.average(yb_tr.astype(np.float64), weights=sub_tr_w))
                    p_gt_va[:, col_i] = const
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = const
                    continue

                clf = _fit_xgb_with_fallback(
                    clf_kwargs={
                        **base_params,
                        "objective": "binary:logistic",
                        "eval_metric": "logloss",
                        "early_stopping_rounds": early_stopping_rounds,
                        "random_state": seed + seed_off + k * 10 + th,
                    },
                    x_tr=x_sub_tr,
                    y_tr=yb_tr,
                    w_tr=sub_tr_w,
                    x_va=x_sub_va,
                    y_va=yb_va,
                    use_early_stop=(np.unique(yb_va).size >= 2),
                )
                p_gt_va[:, col_i] = np.asarray(clf.predict_proba(x_va_d)[:, 1], dtype=np.float64)
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = np.asarray(clf.predict_proba(x_te_d)[:, 1], dtype=np.float64)

            out["va"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"s10_v5:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(cache_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(cache_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="pure_tabular_v5",
        formulation="xgb_ordinal_4thresh_hist",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s10["n_sim_trials"]),
        seed=seed,
        target_eval_n=int(s10["target_eval_n"]),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "n_dense_features": n_dense_ref,
            "n_block_a_cols": 0,
        },
        out_dir=out_dir,
    )


def build_wp1_comparison_report(
    results: list[ModelResult],
    s10: dict[str, Any],
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
) -> dict[str, Any]:
    """Compare the 5 Pure-Tabular v5 models against the 5 S4 v2 baselines and save JSON."""
    res_map = {r.name: r for r in results}
    s4_dir = Path(s10["models_s4_dir"])
    rows: list[dict[str, Any]] = []

    for v5_name, v2_name in _V5_TO_V2_PAIRING:
        r5 = res_map[v5_name]
        v2_res = load_model_result(v2_name, s4_dir)
        m5_l1, m5_l2 = r5.metrics_l1, r5.metrics_l2
        m2_l1, m2_l2 = v2_res.metrics_l1, v2_res.metrics_l2

        rows.append(
            {
                "v5_model": v5_name,
                "v2_baseline": v2_name,
                "v5_l1_mean_298": float(m5_l1["mean_298"]),
                "v5_l1_p10_298": float(m5_l1["p10_298"]),
                "v5_l1_binary_auc": float(m5_l1["binary_auc"]),
                "v5_l1_logloss_cal": float(m5_l1["logloss_cal"]),
                "v5_l2_mean_298": float(m5_l2["mean_298"]),
                "v5_l2_binary_auc": float(m5_l2["binary_auc"]),
                "v2_l1_mean_298": float(m2_l1["mean_298"]),
                "v2_l1_p10_298": float(m2_l1["p10_298"]),
                "v2_l1_binary_auc": float(m2_l1["binary_auc"]),
                "v2_l1_logloss_cal": float(m2_l1["logloss_cal"]),
                "v2_l2_mean_298": float(m2_l2["mean_298"]),
                "v2_l2_binary_auc": float(m2_l2["binary_auc"]),
                "delta_l1_mean_298": float(m5_l1["mean_298"] - m2_l1["mean_298"]),
                "delta_l1_p10_298": float(m5_l1["p10_298"] - m2_l1["p10_298"]),
                "delta_l1_binary_auc": float(m5_l1["binary_auc"] - m2_l1["binary_auc"]),
                "delta_l1_logloss_cal": float(m5_l1["logloss_cal"] - m2_l1["logloss_cal"]),
                "delta_l2_mean_298": float(m5_l2["mean_298"] - m2_l2["mean_298"]),
                "delta_l2_binary_auc": float(m5_l2["binary_auc"] - m2_l2["binary_auc"]),
            }
        )

    payload = {
        "n_cols": len(cache_l1["feature_names"]),
        "n_block_a_cols": 0,
        "block_counts": {
            "block1_s3_core_compact": len(cache_l1["block1_cols"]),
            "block2_deep_enrichment_v3": len(cache_l1["block2_cols"]),
            "block3_dual_view_plus_cars": len(cache_l1["block3_cols"]),
        },
        "n_l1_folds": int(cache_l1["n_folds"]),
        "n_l2_folds": int(cache_l2["n_folds"]),
        "use_overrides": False,
        "comparisons": rows,
    }
    out_path = Path(s10["artifacts_s10_dir"]) / "wp1_tabular_v5_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_pure_tabular_v5_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session10.yaml",
    force_rebuild_cache: bool = False,
    out_dir: Path | None = None,
) -> tuple[list[ModelResult], dict[str, Any]]:
    """Build/load Pure-Tabular v5 caches, train all 5 models, and save comparison JSON."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s10 = load_pure_tabular_v5_settings(active_cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(s10["models_s10_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    max_cols = int(s10["pure_tabular_v5"]["max_total_cols"])
    expected_l1 = int(s10["n_splits"]) * int(s10["n_repeats"])
    expected_l2 = int(s10["n_splits"])

    cache_l1 = build_or_load_pure_tabular_v5_cache(
        cfg=active_cfg,
        profile=active_profile,
        layer="layer1",
        config_path=config_path,
        force_rebuild=force_rebuild_cache,
    )
    cache_l2 = build_or_load_pure_tabular_v5_cache(
        cfg=active_cfg,
        profile=active_profile,
        layer="layer2",
        config_path=config_path,
        force_rebuild=force_rebuild_cache,
    )
    _validate_v5_cache(cache_l1, expected_folds=expected_l1, max_cols=max_cols)
    _validate_v5_cache(cache_l2, expected_folds=expected_l2, max_cols=max_cols)

    train_raw, _, _ = load_raw_datasets(active_cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=int(s10["id_threshold"]))

    res_dense = train_dense_v5_ord_compact_deepv3(
        active_cfg, active_profile, train_df, cache_l1, cache_l2, s10, out_dir=save_dir
    )
    res_cb = train_catboost_v5_ordinal_deepv3(
        active_cfg, active_profile, train_df, cache_l1, cache_l2, s10, out_dir=save_dir
    )
    res_lgb_ord = train_lgbm_v5_ordinal_deepv3(
        active_cfg, active_profile, train_df, cache_l1, cache_l2, s10, out_dir=save_dir
    )
    res_lgb_hur = train_lgbm_v5_hurdle_deepv3(
        active_cfg, active_profile, train_df, cache_l1, cache_l2, s10, out_dir=save_dir
    )
    res_xgb = train_xgb_v5_ordinal_deepv3(
        active_cfg, active_profile, train_df, cache_l1, cache_l2, s10, out_dir=save_dir
    )

    results = [res_dense, res_cb, res_lgb_ord, res_lgb_hur, res_xgb]
    comparison = build_wp1_comparison_report(results, s10, cache_l1, cache_l2)
    return results, comparison


_PURE_TABULAR_V5_MODEL_NAMES: tuple[str, ...] = (
    "dense_v5_ord_compact_deepv3",
    "catboost_v5_ordinal_deepv3",
    "lgbm_v5_ordinal_deepv3",
    "lgbm_v5_hurdle_deepv3",
    "xgb_v5_ordinal_deepv3",
)


def run_session10_pure_tabular_v5_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session10.yaml",
    force_rebuild: bool = False,
    skip_existing: bool = True,
    out_dir: Path | None = None,
) -> tuple[list[ModelResult], dict[str, Any]]:
    """Train or deterministically reload Session 10 Pure-Tabular v5 caches and 5 models."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s10 = load_pure_tabular_v5_settings(active_cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(s10["models_s10_dir"])
    art_dir = Path(s10["artifacts_s10_dir"])
    comp_path = art_dir / "wp1_tabular_v5_comparison.json"

    all_models_cached = all(
        (save_dir / f"{m}.json").exists() and (save_dir / f"{m}.npz").exists()
        for m in _PURE_TABULAR_V5_MODEL_NAMES
    )
    caches_exist = (
        (art_dir / "pure_tabular_v5_l1.npz").exists()
        and (art_dir / "pure_tabular_v5_l2.npz").exists()
    )

    if (not force_rebuild) and skip_existing and all_models_cached and caches_exist:
        max_cols = int(s10["pure_tabular_v5"]["max_total_cols"])
        expected_l1 = int(s10["n_splits"]) * int(s10["n_repeats"])
        expected_l2 = int(s10["n_splits"])
        cache_l1 = build_or_load_pure_tabular_v5_cache(
            cfg=active_cfg,
            profile=active_profile,
            layer="layer1",
            config_path=config_path,
            force_rebuild=False,
        )
        cache_l2 = build_or_load_pure_tabular_v5_cache(
            cfg=active_cfg,
            profile=active_profile,
            layer="layer2",
            config_path=config_path,
            force_rebuild=False,
        )
        _validate_v5_cache(cache_l1, expected_folds=expected_l1, max_cols=max_cols)
        _validate_v5_cache(cache_l2, expected_folds=expected_l2, max_cols=max_cols)
        results = [load_model_result(m, save_dir) for m in _PURE_TABULAR_V5_MODEL_NAMES]
        if comp_path.exists():
            comparison = json.loads(comp_path.read_text(encoding="utf-8"))
        else:
            comparison = build_wp1_comparison_report(results, s10, cache_l1, cache_l2)
        _LOGGER.info(
            "Loaded %d cached Pure-Tabular v5 models from %s (0 Block A cols, n_l1=%d, n_l2=%d).",
            len(results),
            save_dir,
            cache_l1["n_folds"],
            cache_l2["n_folds"],
        )
        return results, comparison

    return run_pure_tabular_v5_models(
        cfg=active_cfg,
        profile=active_profile,
        config_path=config_path,
        force_rebuild_cache=force_rebuild,
        out_dir=out_dir,
    )


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Session 10 Pure-Tabular v5 models.")
    parser.add_argument("--config", type=str, default="configs/session10.yaml", help="YAML config path.")
    parser.add_argument("--force-rebuild-cache", action="store_true", help="Rebuild Pure-Tabular v5 cache.")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU runtime profile.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=bool(args.force_cpu))

    results, comparison = run_pure_tabular_v5_models(
        cfg=cfg,
        profile=profile,
        config_path=args.config,
        force_rebuild_cache=bool(args.force_rebuild_cache),
    )
    print(json.dumps(comparison, indent=2))
    for r in results:
        _LOGGER.info(
            "Saved %s: L1 298=%.5f p10=%.5f AUC=%.5f CalLL=%.5f | L2 298=%.5f AUC=%.5f",
            r.name,
            r.metrics_l1["mean_298"],
            r.metrics_l1["p10_298"],
            r.metrics_l1["binary_auc"],
            r.metrics_l1["logloss_cal"],
            r.metrics_l2["mean_298"],
            r.metrics_l2["binary_auc"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

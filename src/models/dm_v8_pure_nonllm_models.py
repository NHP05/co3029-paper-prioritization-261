"""Session 15 WP2: Pure Data Mining v8 Models & Clean Non-LLM vs S13-LLM Residual Models.

Trains and persists to ``artifacts/session15_dm/models/`` (0 LLM training hours):
1. ``w_lt713`` Domain Sensitivity Ablation across ``{0.0, 0.25, 0.50, 0.75}``.
2. 6 Pure Data Mining v8 models (0 LLM, 0 fine-tuned neural encoder features):
   - ``lgbm_v8_dm_ordinal_ge713``
   - ``lgbm_v8_dm_hurdle_sep``
   - ``catboost_v8_dm_ordinal``
   - ``catboost_v8_dm_yetirank_hybrid``
   - ``xgb_v8_dm_ordinal_ge713``
   - ``sparse_v8_fixed_authors_and_graph_linear``
3. 2 Stage-2 Residual v8 models (cleanly separated):
   - ``lgbm_v8_residual_nonllm_only`` (100% 0 LLM)
   - ``lgbm_v8_residual_v8_plus_s13llm`` (Non-LLM v8 + S13 Top-2 LLMs)

Every model is evaluated across L1 (ge713), L2_legacy, AND L2_true_author_group.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit, logit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, normalize

from src.features.dm_v8_entity_graph_and_tracks import (
    _align_split_df,
    build_dm_v8_context,
    build_or_load_dm_v8_caches,
    load_session15_dm_settings,
)
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    inner_train_val_split,
    load_model_result,
    ordinal_gt_to_probs,
    save_model_result,
)
from src.models.xgb_models import _fit_xgb_with_fallback
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _normalize_probs(p: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0)
    return arr / np.sum(arr, axis=1, keepdims=True)


def _probs_to_cum_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    arr = _normalize_probs(p)
    cdf = np.cumsum(arr, axis=1)[:, :4]
    p_gt = np.clip(1.0 - cdf, eps, 1.0 - eps)
    return logit(p_gt)


def _stratified_inner_split(y_arr: np.ndarray, *, val_frac: float = 0.15, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    y_int = np.asarray(y_arr, dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=float(val_frac), random_state=int(seed))
    tr_rel, va_rel = next(sss.split(np.zeros(len(y_int)), y_int))
    return tr_rel.astype(np.int64), va_rel.astype(np.int64)


def _apply_w_lt713_mask(
    train_idx: np.ndarray,
    ids_all: np.ndarray,
    id_thresh: int,
    w_lt713: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return local mask & sample weights inside train_idx for a target w_lt713."""
    is_ge = ids_all[train_idx] >= id_thresh
    if float(w_lt713) <= 0.0:
        keep_mask = is_ge
        weights = np.ones(int(np.sum(keep_mask)), dtype=np.float32)
        return keep_mask, weights
    keep_mask = np.ones(len(train_idx), dtype=bool)
    weights = np.where(is_ge, 1.0, float(w_lt713)).astype(np.float32)
    return keep_mask, weights


def _subvenue_aucs(
    y_ge: np.ndarray,
    p_worth: np.ndarray,
    venues_ge: np.ndarray,
    sub_venues_ge: np.ndarray | None,
) -> dict[str, float]:
    yb = (y_ge > 1).astype(np.int64)
    out = {"overall": round(float(roc_auc_score(yb, p_worth)), 5)}
    v_low = np.array([str(v).strip().lower() for v in venues_ge], dtype=object)
    sv_low = (
        np.array([str(s).strip().lower() for s in sub_venues_ge], dtype=object)
        if sub_venues_ge is not None
        else v_low
    )
    for tok, sv_key in (
        ("lics_main", "lics"),
        ("cav_main", "cav"),
        ("kr_main", "kr"),
        ("lpnmr_main", "lpnmr"),
    ):
        m = (v_low == sv_key) & (sv_low != "non_paper_header")
        if int(np.sum(m)) >= 5 and np.unique(yb[m]).size == 2:
            out[tok] = round(float(roc_auc_score(yb[m], p_worth[m])), 5)
        else:
            out[tok] = float("nan")
    return out


def _eval_and_build_result(
    *,
    name: str,
    family: str,
    formulation: str,
    oof_l1: np.ndarray,
    test_l1: np.ndarray,
    oof_l2_leg: np.ndarray,
    oof_l2_true: np.ndarray,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    sub_venues_ge: np.ndarray | None,
    seed: int,
    wall_s: float,
    params: dict[str, Any],
    models_dir: Path,
) -> tuple[ModelResult, dict[str, Any]]:
    p_l1 = _normalize_probs(oof_l1)
    p_te = _normalize_probs(test_l1)
    p_l2 = _normalize_probs(oof_l2_leg)
    p_l2t = _normalize_probs(oof_l2_true)

    m_l1 = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, p_l1, target_eval_n=298, n_trials=1000, seed=seed)
    m_l2 = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, p_l2, target_eval_n=298, n_trials=1000, seed=seed)
    m_l2t = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, p_l2t, target_eval_n=298, n_trials=1000, seed=seed)

    sv_l1 = _subvenue_aucs(y_ge, 1.0 - p_l1[:, 0], venues_ge, sub_venues_ge)
    m_l1["subvenue_aucs"] = sv_l1
    m_l2["l2_true_mean_298"] = float(m_l2t["mean_298"])
    m_l2["l2_true_binary_auc"] = float(m_l2t["binary_auc"])
    m_l2["l2_true_logloss_cal"] = float(m_l2t["logloss_cal"])

    res = ModelResult(
        name=name,
        family=family,
        formulation=formulation,
        oof_probs_l1=p_l1,
        oof_p_worth_l1=1.0 - p_l1[:, 0],
        oof_mu_gain_l1=p_l1 @ _GAINS,
        test_probs_l1=p_te,
        test_p_worth_l1=1.0 - p_te[:, 0],
        test_mu_gain_l1=p_te @ _GAINS,
        oof_probs_l2=p_l2,
        oof_p_worth_l2=1.0 - p_l2[:, 0],
        oof_mu_gain_l2=p_l2 @ _GAINS,
        metrics_l1=m_l1,
        metrics_l2=m_l2,
        wall_seconds=round(float(wall_s), 2),
        params=dict(params),
    )
    save_model_result(res, models_dir)
    np.savez_compressed(models_dir / f"{name}_l2_true.npz", oof_probs_l2_true=p_l2t.astype(np.float64))

    summary_row = {
        "name": name,
        "family": family,
        "formulation": formulation,
        "l1_mean_298": round(float(m_l1["mean_298"]), 5),
        "l1_p10_298": round(float(m_l1["p10_298"]), 5),
        "l1_auc": round(float(m_l1["binary_auc"]), 5),
        "l1_cal_ll": round(float(m_l1["logloss_cal"]), 5),
        "l2_legacy_mean_298": round(float(m_l2["mean_298"]), 5),
        "l2_legacy_auc": round(float(m_l2["binary_auc"]), 5),
        "l2_true_mean_298": round(float(m_l2t["mean_298"]), 5),
        "l2_true_auc": round(float(m_l2t["binary_auc"]), 5),
        "l2_true_cal_ll": round(float(m_l2t["logloss_cal"]), 5),
        "subvenue_aucs": sv_l1,
        "wall_seconds": round(float(wall_s), 2),
    }
    _LOGGER.info(
        "[WP2 %s] L1=%.5f AUC=%.5f CalLL=%.5f | L2_leg=%.5f | L2_true=%.5f (AUC=%.5f) | lp=%.4f cav=%.4f lics=%.4f kr=%.4f (%.1fs)",
        name,
        summary_row["l1_mean_298"],
        summary_row["l1_auc"],
        summary_row["l1_cal_ll"],
        summary_row["l2_legacy_mean_298"],
        summary_row["l2_true_mean_298"],
        summary_row["l2_true_auc"],
        sv_l1["lpnmr_main"],
        sv_l1["cav_main"],
        sv_l1["lics_main"],
        sv_l1["kr_main"],
        wall_s,
    )
    return res, summary_row


def _train_lgbm_ordinal_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    max_folds: int | None = None,
    init_score_ge: np.ndarray | None = None,
    init_score_te: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 4-threshold ordinal LightGBM (optionally residual with init_score_ge/te)."""
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds)) if max_folds is not None else n_folds_all
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = int(cache_npz["X_te_0"].shape[0])

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    base_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": float(params_cfg.get("learning_rate", 0.025)),
        "num_leaves": int(params_cfg.get("num_leaves", 23)),
        "min_child_samples": int(params_cfg.get("min_child_samples", 28)),
        "subsample": float(params_cfg.get("subsample", 0.75)),
        "subsample_freq": 1,
        "colsample_bytree": float(params_cfg.get("colsample_bytree", 0.38)),
        "reg_alpha": float(params_cfg.get("reg_alpha", 1.5)),
        "reg_lambda": float(params_cfg.get("reg_lambda", 12.0)),
        "extra_trees": bool(params_cfg.get("extra_trees", True)),
        "n_jobs": int(n_jobs),
        "verbose": -1,
    }
    n_est = int(params_cfg.get("n_estimators", 1400))
    es_rounds = int(params_cfg.get("early_stopping_rounds", 80))

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        eff_w = 0.0 if init_score_ge is not None else float(w_lt713)
        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, eff_w)
        tr_eff_idx = tr_idx[keep_m]
        X_tr = X_tr_raw[keep_m]
        y_tr = y_all[tr_eff_idx]

        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=seed + 13 * fi)
        p_gt_va = np.zeros((len(va_idx), 4), dtype=np.float64)
        p_gt_te = np.zeros((n_te, 4), dtype=np.float64)

        for th_i, thresh in enumerate((1, 2, 3, 4)):
            yb_tr = (y_tr > thresh).astype(np.int64)
            init_tr_th = init_score_ge[g2ge[tr_eff_idx], th_i] if init_score_ge is not None else None
            init_va_th = init_score_ge[g2ge[va_idx], th_i] if init_score_ge is not None else None
            init_te_th = init_score_te[:, th_i] if init_score_te is not None else None

            dtr = lgb.Dataset(
                X_tr[in_tr],
                label=yb_tr[in_tr],
                weight=w_tr[in_tr],
                init_score=(init_tr_th[in_tr] if init_tr_th is not None else None),
            )
            dva = lgb.Dataset(
                X_tr[in_va],
                label=yb_tr[in_va],
                weight=w_tr[in_va],
                init_score=(init_tr_th[in_va] if init_tr_th is not None else None),
                reference=dtr,
            )
            params = {**base_params, "seed": seed + 100 * fi + th_i}
            booster = lgb.train(
                params,
                dtr,
                num_boost_round=n_est,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            best_it = booster.best_iteration or n_est
            raw_va = booster.predict(X_va, num_iteration=best_it, raw_score=True)
            raw_te = booster.predict(X_te, num_iteration=best_it, raw_score=True)
            if init_va_th is not None:
                raw_va = raw_va + init_va_th
            if init_te_th is not None:
                raw_te = raw_te + init_te_th
            p_gt_va[:, th_i] = expit(raw_va)
            p_gt_te[:, th_i] = expit(raw_te)

        pr_va = _normalize_probs(ordinal_gt_to_probs(p_gt_va))
        pr_te = _normalize_probs(ordinal_gt_to_probs(p_gt_te))
        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += pr_va
        oof_cnt[va_ge] += 1.0
        te_sum += pr_te / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _train_lgbm_hurdle_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hurdle model: binary P(y>1) + conditional (y>1 only) Huber gain & 3-threshold ordinal."""
    n_folds = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = int(cache_npz["X_te_0"].shape[0])

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    common = {
        "boosting_type": "gbdt",
        "learning_rate": float(params_cfg.get("learning_rate", 0.025)),
        "num_leaves": int(params_cfg.get("num_leaves", 23)),
        "min_child_samples": int(params_cfg.get("min_child_samples", 25)),
        "subsample": float(params_cfg.get("subsample", 0.75)),
        "subsample_freq": 1,
        "colsample_bytree": float(params_cfg.get("colsample_bytree", 0.40)),
        "reg_alpha": float(params_cfg.get("reg_alpha", 1.5)),
        "reg_lambda": float(params_cfg.get("reg_lambda", 10.0)),
        "extra_trees": bool(params_cfg.get("extra_trees", True)),
        "n_jobs": int(n_jobs),
        "verbose": -1,
    }
    n_est = int(params_cfg.get("n_estimators", 1400))
    es_rounds = int(params_cfg.get("early_stopping_rounds", 80))

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        X_tr = X_tr_raw[keep_m]
        y_tr = y_all[tr_eff_idx]

        # Stage A: Binary Worth-Reading P(y > 1)
        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=seed + 19 * fi)
        yb_tr = (y_tr > 1).astype(np.int64)
        dtr_b = lgb.Dataset(X_tr[in_tr], label=yb_tr[in_tr], weight=w_tr[in_tr])
        dva_b = lgb.Dataset(X_tr[in_va], label=yb_tr[in_va], weight=w_tr[in_va], reference=dtr_b)
        m_bin = lgb.train(
            {**common, "objective": "binary", "metric": "binary_logloss", "seed": seed + 200 * fi},
            dtr_b,
            num_boost_round=n_est,
            valid_sets=[dva_b],
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        pw_va = np.clip(m_bin.predict(X_va, num_iteration=m_bin.best_iteration or n_est), 1e-5, 1.0 - 1e-5)
        pw_te = np.clip(m_bin.predict(X_te, num_iteration=m_bin.best_iteration or n_est), 1e-5, 1.0 - 1e-5)

        # Stage B: Strictly Positive (y > 1) Conditional Models -> Huber E[g|y>1] + 3 Ordinal thresholds (y>2,3,4 | y>1)
        pos_mask = y_tr > 1
        X_pos = X_tr[pos_mask]
        y_pos = y_tr[pos_mask]
        w_pos = w_tr[pos_mask]
        g_pos = _GAINS[y_pos - 1]
        pin_tr, pin_va = _stratified_inner_split(y_pos, val_frac=0.15, seed=seed + 29 * fi)

        # Huber regression on conditional gain E[g | y > 1]
        dtr_h = lgb.Dataset(X_pos[pin_tr], label=g_pos[pin_tr], weight=w_pos[pin_tr])
        dva_h = lgb.Dataset(X_pos[pin_va], label=g_pos[pin_va], weight=w_pos[pin_va], reference=dtr_h)
        m_hub = lgb.train(
            {**common, "objective": "huber", "metric": "l2", "seed": seed + 200 * fi + 10},
            dtr_h,
            num_boost_round=n_est,
            valid_sets=[dva_h],
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        gh_va = np.clip(m_hub.predict(X_va, num_iteration=m_hub.best_iteration or n_est), 0.25, 1.0)
        gh_te = np.clip(m_hub.predict(X_te, num_iteration=m_hub.best_iteration or n_est), 0.25, 1.0)
        gh_pos_in = np.clip(m_hub.predict(X_pos[pin_va], num_iteration=m_hub.best_iteration or n_est), 0.25, 1.0)

        # 3 Conditional ordinal thresholds P(y > th | y > 1)
        q_gt_va = np.zeros((len(va_idx), 3), dtype=np.float64)
        q_gt_te = np.zeros((n_te, 3), dtype=np.float64)
        for ti, th in enumerate((2, 3, 4)):
            yb_p = (y_pos > th).astype(np.int64)
            dtr_c = lgb.Dataset(X_pos[pin_tr], label=yb_p[pin_tr], weight=w_pos[pin_tr])
            dva_c = lgb.Dataset(X_pos[pin_va], label=yb_p[pin_va], weight=w_pos[pin_va], reference=dtr_c)
            m_c = lgb.train(
                {**common, "objective": "binary", "metric": "binary_logloss", "seed": seed + 200 * fi + 20 + ti},
                dtr_c,
                num_boost_round=n_est,
                valid_sets=[dva_c],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            p_ord_va = m_c.predict(X_va, num_iteration=m_c.best_iteration or n_est)
            p_ord_te = m_c.predict(X_te, num_iteration=m_c.best_iteration or n_est)
            # Blend conditional ordinal probability with Huber-calibrated conditional probability (70/30)
            lr_h = LogisticRegression(C=2.0, max_iter=500, random_state=seed + fi)
            lr_h.fit(gh_pos_in[:, None], yb_p[pin_va])
            p_hub_va = lr_h.predict_proba(gh_va[:, None])[:, 1]
            p_hub_te = lr_h.predict_proba(gh_te[:, None])[:, 1]
            q_gt_va[:, ti] = 0.70 * p_ord_va + 0.30 * p_hub_va
            q_gt_te[:, ti] = 0.70 * p_ord_te + 0.30 * p_hub_te

        # Convert (pw, q_gt[2,3,4]) -> valid 5-class probabilities
        def _hurdle_to_5(pw: np.ndarray, q_gt: np.ndarray) -> np.ndarray:
            q_mono = np.minimum.accumulate(np.clip(q_gt, 1e-5, 1.0 - 1e-5), axis=1)
            p1 = 1.0 - pw
            p2 = pw * np.clip(1.0 - q_mono[:, 0], 1e-5, 1.0)
            p3 = pw * np.clip(q_mono[:, 0] - q_mono[:, 1], 1e-5, 1.0)
            p4 = pw * np.clip(q_mono[:, 1] - q_mono[:, 2], 1e-5, 1.0)
            p5 = pw * np.clip(q_mono[:, 2], 1e-5, 1.0)
            return _normalize_probs(np.column_stack([p1, p2, p3, p4, p5]))

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _hurdle_to_5(pw_va, q_gt_va)
        oof_cnt[va_ge] += 1.0
        te_sum += _hurdle_to_5(pw_te, q_gt_te) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _assemble_cb_df(
    X_num: np.ndarray,
    cat_arr: np.ndarray,
    text_arr: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    text_cols: list[str],
) -> pd.DataFrame:
    df = pd.DataFrame(X_num.astype(np.float32), columns=num_cols)
    for j, c in enumerate(cat_cols):
        df[c] = cat_arr[:, j].astype(str)
    for j, t in enumerate(text_cols):
        df[t] = text_arr[:, j].astype(str)
    return df


def _train_catboost_ordinal_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    max_folds: int = 15,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train joint 4-threshold ordinal CatBoost (MultiLogloss) with 5 categorical + 2 text features on dm_v8."""
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds))
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    cat_tr_all = cache_npz["cat_tr"]
    cat_te_all = cache_npz["cat_te"]
    text_tr_all = cache_npz["text_tr"][:, :2]
    text_te_all = cache_npz["text_te"][:, :2]
    num_cols = [f"f_{i}" for i in range(cache_npz["X_tr_0"].shape[1])]
    cat_cols = [str(x) for x in cache_npz["cat_feature_names"]]
    text_cols = [str(x) for x in cache_npz["text_feature_names"]][:2]
    n_te = len(cat_te_all)

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        y_tr = y_all[tr_eff_idx]
        y_ord = np.column_stack([(y_tr > th).astype(np.int64) for th in (1, 2, 3, 4)])
        df_tr = _assemble_cb_df(X_tr_raw[keep_m], cat_tr_all[tr_eff_idx], text_tr_all[tr_eff_idx], num_cols, cat_cols, text_cols)
        df_va = _assemble_cb_df(X_va, cat_tr_all[va_idx], text_tr_all[va_idx], num_cols, cat_cols, text_cols)
        df_te = _assemble_cb_df(X_te, cat_te_all, text_te_all, num_cols, cat_cols, text_cols)

        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=seed + 31 * fi)
        p_tr = Pool(
            df_tr.iloc[in_tr],
            label=y_ord[in_tr],
            weight=w_tr[in_tr],
            cat_features=cat_cols,
            text_features=text_cols,
        )
        p_iv = Pool(
            df_tr.iloc[in_va],
            label=y_ord[in_va],
            weight=w_tr[in_va],
            cat_features=cat_cols,
            text_features=text_cols,
        )
        pool_va = Pool(df_va, cat_features=cat_cols, text_features=text_cols)
        pool_te = Pool(df_te, cat_features=cat_cols, text_features=text_cols)

        cb_kw = dict(
            loss_function="MultiLogloss",
            eval_metric="MultiLogloss",
            iterations=min(int(params_cfg.get("iterations", 900)), 900),
            learning_rate=0.05,
            depth=min(int(params_cfg.get("depth", 5)), 5),
            l2_leaf_reg=float(params_cfg.get("l2_leaf_reg", 12.0)),
            random_seed=seed + 300 * fi,
            verbose=False,
            allow_writing_files=False,
        )
        es_r = 65
        try:
            clf = CatBoostClassifier(task_type=("GPU" if use_gpu else "CPU"), thread_count=int(n_jobs), **cb_kw)
            clf.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es_r, verbose=False)
        except Exception:
            clf = CatBoostClassifier(task_type="CPU", thread_count=int(n_jobs), **cb_kw)
            clf.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es_r, verbose=False)

        p_gt_va = np.asarray(clf.predict_proba(pool_va), dtype=np.float64)
        p_gt_te = np.asarray(clf.predict_proba(pool_te), dtype=np.float64)

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _normalize_probs(ordinal_gt_to_probs(p_gt_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(ordinal_gt_to_probs(p_gt_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _make_stratified_ltr_groups(venues: np.ndarray, group_size: int, seed: int) -> np.ndarray:
    """Partition rows into venue-stratified ranking groups of ~group_size."""
    n = len(venues)
    n_groups = max(2, int(round(n / max(15, int(group_size)))))
    rng = np.random.default_rng(int(seed))
    gids = np.zeros(n, dtype=np.int64)
    # Assign within each venue round-robin after shuffle so every group mirrors venue mix
    v_str = np.array([str(v).strip().lower() for v in venues], dtype=object)
    offset = 0
    for v_tok in sorted(set(v_str.tolist())):
        idxs = np.flatnonzero(v_str == v_tok)
        rng.shuffle(idxs)
        for pos, r_i in enumerate(idxs):
            gids[r_i] = (pos + offset) % n_groups
        offset += 1
    return gids


def _train_catboost_yetirank_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    max_folds: int = 25,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train CatBoost YetiRank LTR with inner-fold ordinal logistic calibration to 5-class probs."""
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds))
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    cat_tr_all = cache_npz["cat_tr"]
    cat_te_all = cache_npz["cat_te"]
    num_cols = [f"f_{i}" for i in range(cache_npz["X_tr_0"].shape[1])]
    cat_cols = [str(x) for x in cache_npz["cat_feature_names"]]
    text_cols: list[str] = []
    venue_col_idx = cat_cols.index("venue") if "venue" in cat_cols else 0
    n_te = len(cat_te_all)
    g_sz = int(params_cfg.get("group_size", 60))

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        y_tr = y_all[tr_eff_idx]
        g_tr = _GAINS[y_tr - 1]
        ven_tr = cat_tr_all[tr_eff_idx, venue_col_idx]

        df_tr = _assemble_cb_df(X_tr_raw[keep_m], cat_tr_all[tr_eff_idx], np.empty((len(tr_eff_idx), 0), dtype=object), num_cols, cat_cols, text_cols)
        df_va = _assemble_cb_df(X_va, cat_tr_all[va_idx], np.empty((len(va_idx), 0), dtype=object), num_cols, cat_cols, text_cols)
        df_te = _assemble_cb_df(X_te, cat_te_all, np.empty((n_te, 0), dtype=object), num_cols, cat_cols, text_cols)

        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.18, seed=seed + 41 * fi)
        gids_in_tr = _make_stratified_ltr_groups(ven_tr[in_tr], g_sz, seed=seed + 400 * fi)
        gids_in_va = _make_stratified_ltr_groups(ven_tr[in_va], g_sz, seed=seed + 400 * fi + 1)

        ord_tr = np.argsort(gids_in_tr, kind="mergesort")
        ord_va = np.argsort(gids_in_va, kind="mergesort")
        p_tr = Pool(
            df_tr.iloc[in_tr[ord_tr]],
            label=g_tr[in_tr[ord_tr]],
            group_id=gids_in_tr[ord_tr],
            weight=w_tr[in_tr[ord_tr]],
            cat_features=cat_cols,
        )
        p_iv = Pool(
            df_tr.iloc[in_va[ord_va]],
            label=g_tr[in_va[ord_va]],
            group_id=gids_in_va[ord_va],
            weight=w_tr[in_va[ord_va]],
            cat_features=cat_cols,
        )
        rk_kw = dict(
            loss_function="YetiRank",
            iterations=min(int(params_cfg.get("iterations", 900)), 900),
            learning_rate=max(float(params_cfg.get("learning_rate", 0.04)), 0.04),
            depth=min(int(params_cfg.get("depth", 5)), 5),
            l2_leaf_reg=float(params_cfg.get("l2_leaf_reg", 10.0)),
            random_seed=seed + 400 * fi,
            verbose=False,
            allow_writing_files=False,
        )
        try:
            ranker = CatBoostRanker(task_type=("GPU" if use_gpu else "CPU"), thread_count=int(n_jobs), **rk_kw)
            ranker.fit(p_tr, eval_set=p_iv, early_stopping_rounds=70, verbose=False)
        except Exception:
            ranker = CatBoostRanker(task_type="CPU", thread_count=int(n_jobs), **rk_kw)
            ranker.fit(p_tr, eval_set=p_iv, early_stopping_rounds=70, verbose=False)

        s_iv = ranker.predict(Pool(df_tr.iloc[in_va], cat_features=cat_cols))
        s_va = ranker.predict(Pool(df_va, cat_features=cat_cols))
        s_te = ranker.predict(Pool(df_te, cat_features=cat_cols))

        # Calibrate rank score + venue one-hot strictly on inner_val -> 4 ordinal thresholds
        ohe_v = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        v_iv_oh = ohe_v.fit_transform(ven_tr[in_va][:, None])
        v_va_oh = ohe_v.transform(cat_tr_all[va_idx, venue_col_idx][:, None])
        v_te_oh = ohe_v.transform(cat_te_all[:, venue_col_idx][:, None])

        mu_s, sd_s = float(np.mean(s_iv)), float(np.std(s_iv)) + 1e-8
        Xcal_iv = np.column_stack([(s_iv - mu_s) / sd_s, v_iv_oh])
        Xcal_va = np.column_stack([(s_va - mu_s) / sd_s, v_va_oh])
        Xcal_te = np.column_stack([(s_te - mu_s) / sd_s, v_te_oh])

        p_gt_va = np.zeros((len(va_idx), 4), dtype=np.float64)
        p_gt_te = np.zeros((n_te, 4), dtype=np.float64)
        for ti, th in enumerate((1, 2, 3, 4)):
            lr_cal = LogisticRegression(C=1.0, max_iter=500, random_state=seed + fi)
            lr_cal.fit(Xcal_iv, (y_tr[in_va] > th).astype(np.int64))
            p_gt_va[:, ti] = lr_cal.predict_proba(Xcal_va)[:, 1]
            p_gt_te[:, ti] = lr_cal.predict_proba(Xcal_te)[:, 1]

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _normalize_probs(ordinal_gt_to_probs(p_gt_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(ordinal_gt_to_probs(p_gt_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _train_xgb_ordinal_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    use_gpu: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 4-threshold ordinal XGBoost hist on dm_v8 features."""
    n_folds = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = int(cache_npz["X_te_0"].shape[0])

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "learning_rate": float(params_cfg.get("learning_rate", 0.025)),
        "max_depth": int(params_cfg.get("max_depth", 4)),
        "min_child_weight": float(params_cfg.get("min_child_weight", 10.0)),
        "subsample": float(params_cfg.get("subsample", 0.75)),
        "colsample_bytree": float(params_cfg.get("colsample_bytree", 0.35)),
        "reg_alpha": float(params_cfg.get("reg_alpha", 1.5)),
        "reg_lambda": float(params_cfg.get("reg_lambda", 15.0)),
        "n_estimators": int(params_cfg.get("n_estimators", 1400)),
        "early_stopping_rounds": int(params_cfg.get("early_stopping_rounds", 80)),
        "tree_method": "hist",
        "n_jobs": int(n_jobs),
    }

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        X_tr = X_tr_raw[keep_m]
        y_tr = y_all[tr_eff_idx]

        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=seed + 53 * fi)
        p_gt_va = np.zeros((len(va_idx), 4), dtype=np.float64)
        p_gt_te = np.zeros((n_te, 4), dtype=np.float64)

        for ti, th in enumerate((1, 2, 3, 4)):
            yb_tr = (y_tr > th).astype(np.int64)
            clf_kw = {
                **xgb_params,
                "random_state": seed + 500 * fi + ti,
                "device": ("cuda" if use_gpu else "cpu"),
            }
            clf = _fit_xgb_with_fallback(
                clf_kw,
                X_tr[in_tr],
                yb_tr[in_tr],
                w_tr[in_tr],
                X_tr[in_va],
                yb_tr[in_va],
                use_early_stop=True,
            )
            p_gt_va[:, ti] = clf.predict_proba(X_va)[:, 1]
            p_gt_te[:, ti] = clf.predict_proba(X_te)[:, 1]

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _normalize_probs(ordinal_gt_to_probs(p_gt_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(ordinal_gt_to_probs(p_gt_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _build_sparse_v8_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ctx: dict[str, Any],
    s15: dict[str, Any],
) -> tuple[csr_matrix, csr_matrix]:
    """Build block-L2-normalized sparse matrix with fixed entity authors + graph + text + tracks."""
    n_tr = len(train_df)
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    v3_df = pd.read_parquet(s15["deep_enrichment_v3_path"])
    v3_all = pd.concat(
        [_align_split_df(train_df, v3_df, "train"), _align_split_df(test_df, v3_df, "test")],
        ignore_index=True,
    )
    enr_df = pd.read_parquet(s15["external_enrichment_path"])
    enr_all = pd.concat(
        [_align_split_df(train_df, enr_df, "train"), _align_split_df(test_df, enr_df, "test")],
        ignore_index=True,
    )
    s1_dir = Path(s15["artifacts_dir"])
    doi_all = pd.concat(
        [
            pd.read_parquet(s1_dir / "doi_forensics_train.parquet"),
            pd.read_parquet(s1_dir / "doi_forensics_test.parquet"),
        ],
        ignore_index=True,
    )

    # 1. Text blocks: Title + Abstract/Recovered Abstract + OA Intro (word + char TF-IDF)
    titles = all_df["clean_title"].fillna("").astype(str).tolist()
    abstracts = [
        (a if a else b)
        for a, b in zip(
            v3_all["recovered_abstract_v3"].fillna("").astype(str).tolist(),
            enr_all["abstract"].fillna("").astype(str).tolist(),
        )
    ]
    intros = v3_all["oa_intro_snippet"].fillna("").astype(str).tolist()
    full_text = [f"{t}. {a[:1500]} {i[:800]}".strip() for t, a, i in zip(titles, abstracts, intros)]

    tv_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=45000, sublinear_tf=True)
    X_word = normalize(tv_word.fit_transform(full_text).astype(np.float32), norm="l2", axis=1)

    tv_title = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=20000, sublinear_tf=True)
    X_title = normalize(tv_title.fit_transform(titles).astype(np.float32), norm="l2", axis=1)

    tv_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=30000, sublinear_tf=True)
    X_char = normalize(tv_char.fit_transform(titles).astype(np.float32), norm="l2", axis=1)

    # 2. Fixed Author Entities + Author Entities x Venue (0 wipeout!)
    ents = ctx["author_entities"]
    vens = ctx["venues_all"].tolist()
    ents_x_v = [[f"{v}__{e}" for e in elist] for v, elist in zip(vens, ents)]
    mlb_a = MultiLabelBinarizer(sparse_output=True)
    X_auth = normalize(mlb_a.fit_transform(ents).astype(np.float32).tocsr(), norm="l2", axis=1)
    mlb_av = MultiLabelBinarizer(sparse_output=True)
    X_auth_v = normalize(mlb_av.fit_transform(ents_x_v).astype(np.float32).tocsr(), norm="l2", axis=1)

    # 3. Bibliographic Coupling + Co-Citation sparse TF-IDF blocks (already L2 normalized)
    X_bib = ctx["bib_tfidf"].astype(np.float32)
    X_cocit = ctx["cocit_tfidf"].astype(np.float32)

    # 4. Categorical Proceedings/Springer ISBN OneHot
    cat_df = pd.DataFrame(
        {
            "venue": vens,
            "sub_venue": doi_all["sub_venue"].fillna("unknown").astype(str).tolist(),
            "doi_prefix": doi_all["doi_prefix"].fillna("none").astype(str).tolist(),
            "springer_isbn": ctx["springer_isbn_all"].astype(str).tolist(),
        }
    )
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X_cat = normalize(ohe.fit_transform(cat_df).astype(np.float32).tocsr(), norm="l2", axis=1)

    X_all = hstack(
        [
            X_word * 1.15,
            X_title * 1.00,
            X_char * 0.70,
            X_auth * 0.90,
            X_auth_v * 0.65,
            X_bib * 0.95,
            X_cocit * 0.85,
            X_cat * 0.70,
        ],
        format="csr",
        dtype=np.float32,
    )
    return X_all[:n_tr].tocsr(), X_all[n_tr:].tocsr()


def _train_sparse_v8_on_cache(
    X_tr_sparse: csr_matrix,
    X_te_sparse: csr_matrix,
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 4-threshold tuned Ordinal LogisticRegression + Ridge blend on sparse_v8 matrix."""
    n_folds = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = X_te_sparse.shape[0]
    c_grid = [float(c) for c in params_cfg.get("C_grid", (0.15, 0.35, 0.75, 1.50))]

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        y_tr = y_all[tr_eff_idx]
        X_tr_f = X_tr_sparse[tr_eff_idx]
        X_va_f = X_tr_sparse[va_idx]

        # Inner tune C on Fold 0 (reuse per repeat/layer for speed & stability)
        if fi % 5 == 0:
            skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fi)
            best_c, best_ll = c_grid[0], float("inf")
            yb_worth = (y_tr > 1).astype(np.int64)
            for c_val in c_grid:
                p_in = np.zeros(len(y_tr), dtype=np.float64)
                for itr, iva in skf_in.split(X_tr_f, yb_worth):
                    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
                    clf.fit(X_tr_f[itr], yb_worth[itr], sample_weight=w_tr[itr])
                    p_in[iva] = clf.predict_proba(X_tr_f[iva])[:, 1]
                ll = float(log_loss(yb_worth, np.clip(p_in, 1e-6, 1.0 - 1e-6)))
                if ll < best_ll:
                    best_ll = ll
                    best_c = c_val

        p_gt_va = np.zeros((len(va_idx), 4), dtype=np.float64)
        p_gt_te = np.zeros((n_te, 4), dtype=np.float64)
        for ti, th in enumerate((1, 2, 3, 4)):
            yb = (y_tr > th).astype(np.int64)
            clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed + fi)
            clf.fit(X_tr_f, yb, sample_weight=w_tr)
            p_gt_va[:, ti] = clf.predict_proba(X_va_f)[:, 1]
            p_gt_te[:, ti] = clf.predict_proba(X_te_sparse)[:, 1]

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _normalize_probs(ordinal_gt_to_probs(p_gt_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(ordinal_gt_to_probs(p_gt_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _load_consensus_probs(
    model_names: Sequence[str],
    search_dirs: Sequence[Path],
    s15_models_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and equal-logit-average OOF L1, Test, OOF L2_legacy, and OOF L2_true probs."""
    l1_list, te_list, l2_list, l2t_list = [], [], [], []
    for nm in model_names:
        res = None
        for d in search_dirs:
            if (d / f"{nm}.npz").exists():
                res = load_model_result(nm, d)
                break
        if res is None:
            raise FileNotFoundError(f"Consensus model '{nm}' not found in search_dirs.")
        p1 = _normalize_probs(res.oof_probs_l1)
        pt = _normalize_probs(res.test_probs_l1)
        p2 = _normalize_probs(res.oof_probs_l2)
        l2t_p = s15_models_dir / f"{nm}_l2_true.npz"
        p2t = _normalize_probs(np.load(l2t_p)["oof_probs_l2_true"]) if l2t_p.exists() else p2
        l1_list.append(np.log(p1) - np.mean(np.log(p1), axis=1, keepdims=True))
        te_list.append(np.log(pt) - np.mean(np.log(pt), axis=1, keepdims=True))
        l2_list.append(np.log(p2) - np.mean(np.log(p2), axis=1, keepdims=True))
        l2t_list.append(np.log(p2t) - np.mean(np.log(p2t), axis=1, keepdims=True))

    def _smax(logits: np.ndarray) -> np.ndarray:
        z = logits - np.max(logits, axis=1, keepdims=True)
        e = np.exp(z)
        return _normalize_probs(e / np.sum(e, axis=1, keepdims=True))

    return (
        _smax(np.mean(l1_list, axis=0)),
        _smax(np.mean(te_list, axis=0)),
        _smax(np.mean(l2_list, axis=0)),
        _smax(np.mean(l2t_list, axis=0)),
    )


def run_w_lt713_ablation(
    l1_npz: Any,
    l2t_npz: Any,
    *,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    sub_venues_ge: np.ndarray | None,
    s15: dict[str, Any],
    n_jobs: int,
) -> tuple[float, list[dict[str, Any]]]:
    """Run domain-clean w_lt713 ablation over {0.0, 0.25, 0.50, 0.75} on lgbm_v8_dm_ordinal."""
    m_cfg = dict(s15["dm_v8_models"])
    grid = [float(x) for x in m_cfg.get("w_lt713_ablation_grid", (0.0, 0.25, 0.50, 0.75))]
    seed = int(s15["seed"])
    id_thresh = int(s15["id_threshold"])
    lgb_cfg = dict(m_cfg.get("lgbm_ordinal", {}) or {})

    rows: list[dict[str, Any]] = []
    best_w = 0.0
    best_score = -1e9
    for w_val in grid:
        oof_l1, _ = _train_lgbm_ordinal_on_cache(
            l1_npz, w_lt713=w_val, id_thresh=id_thresh, params_cfg=lgb_cfg, seed=seed, n_jobs=n_jobs, max_folds=5
        )
        oof_l2t, _ = _train_lgbm_ordinal_on_cache(
            l2t_npz, w_lt713=w_val, id_thresh=id_thresh, params_cfg=lgb_cfg, seed=seed, n_jobs=n_jobs
        )
        m1 = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, oof_l1, target_eval_n=298, n_trials=500, seed=seed)
        m2t = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, oof_l2t, target_eval_n=298, n_trials=500, seed=seed)
        sv = _subvenue_aucs(y_ge, 1.0 - oof_l1[:, 0], venues_ge, sub_venues_ge)
        comp_score = float(m1["mean_298"]) + 0.50 * float(m2t["mean_298"]) + 0.20 * float(m1["binary_auc"]) - 0.15 * float(m1["logloss_cal"])
        row = {
            "w_lt713": w_val,
            "l1_mean_298": round(float(m1["mean_298"]), 5),
            "l1_auc": round(float(m1["binary_auc"]), 5),
            "l1_cal_ll": round(float(m1["logloss_cal"]), 5),
            "l2_true_mean_298": round(float(m2t["mean_298"]), 5),
            "l2_true_auc": round(float(m2t["binary_auc"]), 5),
            "subvenue_aucs": sv,
            "composite_score": round(comp_score, 5),
        }
        rows.append(row)
        _LOGGER.info(
            "[w_lt713=%.2f] L1=%.5f AUC=%.5f CalLL=%.5f | L2_true=%.5f | lics=%.4f cav=%.4f kr=%.4f lp=%.4f",
            w_val,
            row["l1_mean_298"],
            row["l1_auc"],
            row["l1_cal_ll"],
            row["l2_true_mean_298"],
            sv["lics_main"],
            sv["cav_main"],
            sv["kr_main"],
            sv["lpnmr_main"],
        )
        if comp_score > best_score:
            best_score = comp_score
            best_w = w_val
    return best_w, rows


def train_all_session15_dm_v8_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session15_dm.yaml",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Run WP2: w_lt713 ablation + train/load all 8 Pure DM v8 & Residual v8 models."""
    eff_cfg = cfg if cfg is not None else load_config(config_path)
    eff_prof = profile if profile is not None else detect_hardware_profile()
    s15 = load_session15_dm_settings(eff_cfg, config_path=config_path)
    seed = int(s15["seed"])
    id_thresh = int(s15["id_threshold"])
    set_global_determinism(seed, use_gpu=False)

    s15_dir = Path(s15["artifacts_s15_dir"])
    models_dir = Path(s15["models_s15_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    summary_p = s15_dir / "wp2_dm_v8_models_summary.json"
    abl_p = s15_dir / "w_lt713_ablation.json"

    caches = build_or_load_dm_v8_caches(cfg=eff_cfg, config_path=config_path, force_rebuild=False)
    l1_npz = np.load(caches["l1_path"], allow_pickle=True)
    l2_leg_npz = np.load(caches["l2_legacy_path"], allow_pickle=True)
    l2_true_npz = np.load(caches["l2_true_path"], allow_pickle=True)

    s1_dir = Path(s15["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    doi_tr = pd.read_parquet(s1_dir / "doi_forensics_train.parquet")
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh
    train_ge = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge["Label"].to_numpy(dtype=np.int64)
    fzm_ge = (train_ge["is_non_paper_header"].to_numpy() == 1)
    venues_ge = train_ge["venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = doi_tr.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()

    m_cfg = dict(s15["dm_v8_models"])
    n_jobs = max(1, int(eff_prof.n_jobs))

    # 1. w_lt713 Domain Sensitivity Ablation
    if (not force_retrain) and abl_p.exists():
        abl_data = json.loads(abl_p.read_text(encoding="utf-8"))
        best_w = float(abl_data["selected_w_lt713"])
        abl_rows = list(abl_data["rows"])
    else:
        with resource_monitor("s15_wp2_w_lt713_ablation", _LOGGER):
            best_w, abl_rows = run_w_lt713_ablation(
                l1_npz,
                l2_true_npz,
                ids_ge=ids_ge,
                y_ge=y_ge,
                fzm_ge=fzm_ge,
                venues_ge=venues_ge,
                sub_venues_ge=sub_venues_ge,
                s15=s15,
                n_jobs=n_jobs,
            )
        abl_p.write_text(
            json.dumps({"selected_w_lt713": best_w, "rows": abl_rows}, indent=2), encoding="utf-8"
        )

    common_eval_kw = dict(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
        seed=seed,
        models_dir=models_dir,
    )
    model_rows: list[dict[str, Any]] = []

    def _maybe_load(nm: str) -> dict[str, Any] | None:
        if (not force_retrain) and (models_dir / f"{nm}.npz").exists() and (models_dir / f"{nm}_l2_true.npz").exists():
            res = load_model_result(nm, models_dir)
            m1, m2 = res.metrics_l1, res.metrics_l2
            return {
                "name": nm,
                "family": res.family,
                "formulation": res.formulation,
                "l1_mean_298": round(float(m1.get("mean_298", 0.0)), 5),
                "l1_p10_298": round(float(m1.get("p10_298", 0.0)), 5),
                "l1_auc": round(float(m1.get("binary_auc", 0.0)), 5),
                "l1_cal_ll": round(float(m1.get("logloss_cal", 0.0)), 5),
                "l2_legacy_mean_298": round(float(m2.get("mean_298", 0.0)), 5),
                "l2_legacy_auc": round(float(m2.get("binary_auc", 0.0)), 5),
                "l2_true_mean_298": round(float(m2.get("l2_true_mean_298", 0.0)), 5),
                "l2_true_auc": round(float(m2.get("l2_true_binary_auc", 0.0)), 5),
                "l2_true_cal_ll": round(float(m2.get("l2_true_logloss_cal", 0.0)), 5),
                "subvenue_aucs": m1.get("subvenue_aucs", {}),
                "wall_seconds": round(float(res.wall_seconds), 2),
            }
        return None

    # Model 1: lgbm_v8_dm_ordinal_ge713
    nm = "lgbm_v8_dm_ordinal_ge713"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_lgbm_ordinal_on_cache(l1_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_ordinal"], seed=seed, n_jobs=n_jobs)
        o2, _ = _train_lgbm_ordinal_on_cache(l2_leg_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_ordinal"], seed=seed, n_jobs=n_jobs)
        o2t, _ = _train_lgbm_ordinal_on_cache(l2_true_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_ordinal"], seed=seed, n_jobs=n_jobs)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_lgbm_dm_v8", formulation="ordinal_4thresh",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": best_w, **m_cfg["lgbm_ordinal"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 2: lgbm_v8_dm_hurdle_sep
    nm = "lgbm_v8_dm_hurdle_sep"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_lgbm_hurdle_on_cache(l1_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], seed=seed, n_jobs=n_jobs)
        o2, _ = _train_lgbm_hurdle_on_cache(l2_leg_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], seed=seed, n_jobs=n_jobs)
        o2t, _ = _train_lgbm_hurdle_on_cache(l2_true_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], seed=seed, n_jobs=n_jobs)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_lgbm_hurdle_v8", formulation="hurdle_binary_plus_huber_cond_ord",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": best_w, **m_cfg["lgbm_hurdle"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 3: catboost_v8_dm_ordinal
    nm = "catboost_v8_dm_ordinal"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_catboost_ordinal_on_cache(l1_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["catboost_ordinal"], seed=seed, n_jobs=n_jobs, max_folds=10, use_gpu=eff_prof.use_gpu)
        o2, _ = _train_catboost_ordinal_on_cache(l2_leg_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["catboost_ordinal"], seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu)
        o2t, _ = _train_catboost_ordinal_on_cache(l2_true_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["catboost_ordinal"], seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_catboost_dm_v8", formulation="ordinal_4thresh_cat_text",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": best_w, **m_cfg["catboost_ordinal"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 4: catboost_v8_dm_yetirank_hybrid
    nm = "catboost_v8_dm_yetirank_hybrid"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_catboost_yetirank_on_cache(l1_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["catboost_yetirank"], seed=seed, n_jobs=n_jobs, max_folds=25, use_gpu=eff_prof.use_gpu)
        o2, _ = _train_catboost_yetirank_on_cache(l2_leg_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["catboost_yetirank"], seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu)
        o2t, _ = _train_catboost_yetirank_on_cache(l2_true_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["catboost_yetirank"], seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu)
        _, row = _eval_and_build_result(
            name=nm, family="ltr_catboost_yetirank_v8", formulation="yetirank_ltr_calibrated",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": best_w, **m_cfg["catboost_yetirank"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 5: xgb_v8_dm_ordinal_ge713
    nm = "xgb_v8_dm_ordinal_ge713"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_xgb_ordinal_on_cache(l1_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["xgb_ordinal"], seed=seed, n_jobs=n_jobs, use_gpu=eff_prof.use_gpu)
        o2, _ = _train_xgb_ordinal_on_cache(l2_leg_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["xgb_ordinal"], seed=seed, n_jobs=n_jobs, use_gpu=eff_prof.use_gpu)
        o2t, _ = _train_xgb_ordinal_on_cache(l2_true_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["xgb_ordinal"], seed=seed, n_jobs=n_jobs, use_gpu=eff_prof.use_gpu)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_xgb_dm_v8", formulation="ordinal_4thresh",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": best_w, **m_cfg["xgb_ordinal"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 6: sparse_v8_fixed_authors_and_graph_linear
    nm = "sparse_v8_fixed_authors_and_graph_linear"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        ctx_sp = build_dm_v8_context(train_df, test_df, s15)
        X_sp_tr, X_sp_te = _build_sparse_v8_matrix(train_df, test_df, ctx_sp, s15)
        o1, te = _train_sparse_v8_on_cache(X_sp_tr, X_sp_te, l1_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["sparse_v8"], seed=seed)
        o2, _ = _train_sparse_v8_on_cache(X_sp_tr, X_sp_te, l2_leg_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["sparse_v8"], seed=seed)
        o2t, _ = _train_sparse_v8_on_cache(X_sp_tr, X_sp_te, l2_true_npz, w_lt713=best_w, id_thresh=id_thresh, params_cfg=m_cfg["sparse_v8"], seed=seed)
        _, row = _eval_and_build_result(
            name=nm, family="sparse_linear_dm_v8", formulation="ordinal_l2_fixed_authors_graph",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": best_w, "n_sparse_cols": int(X_sp_tr.shape[1])}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 7: lgbm_v8_residual_nonllm_only (100% 0 LLM!)
    nm = "lgbm_v8_residual_nonllm_only"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_names = list(m_cfg["residual_nonllm_consensus_models"])
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(c_names, s15["model_search_dirs"], models_dir)
        res_params = {**m_cfg["lgbm_ordinal"], "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 35, "reg_lambda": 20.0}
        o1, te = _train_lgbm_ordinal_on_cache(
            l1_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 7, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l1), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2, _ = _train_lgbm_ordinal_on_cache(
            l2_leg_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 7, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2t, _ = _train_lgbm_ordinal_on_cache(
            l2_true_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 7, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2t), init_score_te=_probs_to_cum_logit(c_te),
        )
        _, row = _eval_and_build_result(
            name=nm, family="stage2_v8_residual_nonllm", formulation="residual_ordinal_0llm",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"consensus": c_names, **res_params}, **common_eval_kw,
        )
        model_rows.append(row)

    # Model 8: lgbm_v8_residual_v8_plus_s13llm
    nm = "lgbm_v8_residual_v8_plus_s13llm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_names = list(m_cfg["residual_s13llm_consensus_models"])
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(c_names, s15["model_search_dirs"], models_dir)
        res_params = {**m_cfg["lgbm_ordinal"], "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 35, "reg_lambda": 20.0}
        o1, te = _train_lgbm_ordinal_on_cache(
            l1_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 11, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l1), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2, _ = _train_lgbm_ordinal_on_cache(
            l2_leg_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 11, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2t, _ = _train_lgbm_ordinal_on_cache(
            l2_true_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 11, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2t), init_score_te=_probs_to_cum_logit(c_te),
        )
        _, row = _eval_and_build_result(
            name=nm, family="stage2_v8_residual_s13llm", formulation="residual_ordinal_s13top2llm",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"consensus": c_names, **res_params}, **common_eval_kw,
        )
        model_rows.append(row)

    payload = {
        "session": "session15_dm_v8",
        "selected_w_lt713": best_w,
        "w_lt713_ablation": abl_rows,
        "models": model_rows,
    }
    summary_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Session 15 WP2 Pure Data Mining v8 Models (0 LLM training).")
    parser.add_argument("--config", type=str, default="configs/session15_dm.yaml")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "laptop", "pc"])
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    cfg = load_config(args.config)
    prof = detect_hardware_profile(force_cpu=(args.profile == "laptop"))
    out = train_all_session15_dm_v8_models(cfg=cfg, profile=prof, config_path=args.config, force_retrain=args.force_retrain)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

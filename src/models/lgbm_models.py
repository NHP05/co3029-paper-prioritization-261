"""Family 3: Conservative LightGBM Two-Stage Hurdle (+ LambdaRank) and Ordinal models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge

from src.features.nested_oof_cache import build_or_load_nested_oof_cache, get_fold_dense_matrices
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    inner_train_val_split,
    load_session2_settings,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
    save_model_result,
)
from src.utils.config import ProjectConfig
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def _group_counts_and_order(
    venues: np.ndarray, years: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    """Return permutation sorting rows by (venue, year) and corresponding group sizes."""
    keys = [f"{v}_{int(y)}" for v, y in zip(venues, years)]
    order = np.argsort(np.array(keys, dtype=object), kind="mergesort")
    sorted_keys = [keys[int(i)] for i in order]
    counts: list[int] = []
    prev = None
    for k in sorted_keys:
        if k == prev:
            counts[-1] += 1
        else:
            counts.append(1)
            prev = k
    return order.astype(np.int64), counts


def _extract_lgbm_params(s2: dict[str, Any], profile: RuntimeProfile) -> tuple[dict[str, Any], int, float, float]:
    hp = dict(s2.get("models", {}).get("lgbm", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    huber_w = float(hp.get("hurdle_huber_weight", 0.7))
    rank_w = float(hp.get("hurdle_rank_weight", 0.3))
    base_params: dict[str, Any] = {
        "num_leaves": int(hp.get("num_leaves", 19)),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_samples": int(hp.get("min_child_samples", 30)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.55)),
        "subsample": float(hp.get("subsample", 0.80)),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "extra_trees": bool(hp.get("extra_trees", True)),
        "reg_alpha": float(hp.get("reg_alpha", 1.0)),
        "reg_lambda": float(hp.get("reg_lambda", 6.0)),
        "learning_rate": float(hp.get("learning_rate", 0.03)),
        "n_estimators": int(hp.get("n_estimators", 700)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }
    return base_params, early_stopping_rounds, huber_w, rank_w


def _fit_lgb_binary(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    base_params: dict[str, Any],
    early_stopping_rounds: int,
    seed: int,
) -> lgb.LGBMClassifier | float:
    """Fit binary LGBMClassifier with early stopping on inner val, handling single-class safely."""
    if np.unique(y_tr).size < 2:
        return float(np.average(y_tr.astype(np.float64), weights=w_tr))
    clf = lgb.LGBMClassifier(objective="binary", random_state=int(seed), **base_params)
    if np.unique(y_va).size >= 2 and len(x_va) >= 5:
        clf.fit(
            x_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(x_va, y_va)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
    else:
        clf.fit(x_tr, y_tr, sample_weight=w_tr)
    return clf


def _predict_binary(model: lgb.LGBMClassifier | float, x: np.ndarray) -> np.ndarray:
    if isinstance(model, float):
        return np.full(x.shape[0], model, dtype=np.float64)
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float64)


def train_lgbm_ordinal(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s2: dict[str, Any],
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train and evaluate lgbm_ordinal (4-threshold Binary Logloss) across Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s2.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds, _, _ = _extract_lgbm_params(s2, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))

    gain_importances: list[np.ndarray] = []
    feature_names_ref: list[str] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal feature_names_ref
        out: dict[str, list[np.ndarray]] = {"va_p": [], "te_p": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            if not feature_names_ref:
                feature_names_ref = list(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if is_l1 else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                clf_b = _fit_lgb_binary(
                    x_sub_tr, (y_sub_tr > th).astype(np.int64), sub_tr_w,
                    x_sub_va, (y_sub_va > th).astype(np.int64),
                    base_params=base_params, early_stopping_rounds=early_stopping_rounds, seed=seed + k * 10 + th,
                )
                if is_l1 and isinstance(clf_b, lgb.LGBMClassifier):
                    gain_importances.append(
                        np.asarray(clf_b.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
                    )
                p_gt_va[:, col_i] = _predict_binary(clf_b, x_va_d)
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = _predict_binary(clf_b, x_te_d)

            out["va_p"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te_p"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor("family3:lgbm_ordinal", logger=_LOGGER) as st:
        ord_l1 = _run_layer(cache_l1, is_l1=True)
        ord_l2 = _run_layer(cache_l2, is_l1=False)

    params_dict: dict[str, Any] = {
        **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
        "early_stopping_rounds": early_stopping_rounds,
        "n_dense_features": len(feature_names_ref),
    }
    if gain_importances:
        mean_imp = np.mean(np.stack(gain_importances, axis=0), axis=0)
        if len(mean_imp) == len(feature_names_ref):
            params_dict["top20_gain_features"] = [
                feature_names_ref[int(i)] for i in np.argsort(-mean_imp)[:20]
            ]

    return save_all_oof_test_eval_helper(
        name="lgbm_ordinal",
        family="lgbm",
        formulation="ordinal_4thresh",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=ord_l1["va_p"],
        l1_test_probs=ord_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=ord_l2["va_p"],
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params=params_dict,
        out_dir=out_dir,
    )


def train_lgbm_hurdle(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s2: dict[str, Any],
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train and evaluate lgbm_hurdle (Stage A worth + Stage B1 Huber + Stage B2 LambdaRank)."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s2.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds, huber_w, rank_w = _extract_lgbm_params(s2, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    venues_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    years_all = train_df["year"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {
            "va_p": [], "va_pw": [], "va_mu": [],
            "te_p": [], "te_pw": [], "te_mu": [],
        }
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            n_dense_ref = len(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            # Stage A: binary y > 1 -> p_worth
            clf_a = _fit_lgb_binary(
                x_sub_tr, (y_sub_tr > 1).astype(np.int64), sub_tr_w,
                x_sub_va, (y_sub_va > 1).astype(np.int64),
                base_params=base_params, early_stopping_rounds=early_stopping_rounds, seed=seed + k * 10 + 1,
            )
            pw_va = np.clip(_predict_binary(clf_a, x_va_d), 0.0, 1.0)
            pw_te = np.clip(_predict_binary(clf_a, x_te_d), 0.0, 1.0) if is_l1 else None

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
            reg_huber = lgb.LGBMRegressor(objective="huber", alpha=0.25, random_state=seed + k + 100, **base_params)
            if len(x_ge2_va) >= 5:
                reg_huber.fit(
                    x_ge2_tr, g_ge2_tr, sample_weight=w_ge2_tr,
                    eval_set=[(x_ge2_va, g_ge2_va)], eval_metric="huber",
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                reg_huber.fit(x_ge2_tr, g_ge2_tr, sample_weight=w_ge2_tr)

            g_hub_va = np.clip(reg_huber.predict(x_va_d), 0.0, 1.0)
            g_hub_te = np.clip(reg_huber.predict(x_te_d), 0.0, 1.0) if is_l1 else None

            # Stage B2: Auxiliary LGBMRanker grouped by (venue, year) strictly on y >= 2
            tr_ge2_global = tr_idx[sub_tr_pos][ge2_tr_mask]
            va_ge2_global = tr_idx[sub_va_pos][ge2_va_mask]
            ord_tr_r, grp_tr_r = _group_counts_and_order(venues_all[tr_ge2_global], years_all[tr_ge2_global])
            ord_va_r, grp_va_r = _group_counts_and_order(venues_all[va_ge2_global], years_all[va_ge2_global])

            rank_rel_tr = (y_ge2_tr[ord_tr_r] - 1).astype(np.int64)
            rank_rel_va = (y_ge2_va[ord_va_r] - 1).astype(np.int64)

            ranker = lgb.LGBMRanker(
                objective="lambdarank", label_gain=[0, 1, 2, 3, 4],
                random_state=seed + k + 200, **base_params,
            )
            if len(x_ge2_va) >= 10 and len(grp_va_r) >= 1:
                ranker.fit(
                    x_ge2_tr[ord_tr_r], rank_rel_tr, group=grp_tr_r, sample_weight=w_ge2_tr[ord_tr_r],
                    eval_set=[(x_ge2_va[ord_va_r], rank_rel_va)], eval_group=[grp_va_r],
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                ranker.fit(x_ge2_tr[ord_tr_r], rank_rel_tr, group=grp_tr_r, sample_weight=w_ge2_tr[ord_tr_r])

            if len(x_ge2_va) >= 15:
                cal_scores = np.asarray(ranker.predict(x_ge2_va), dtype=np.float64)
                cal_targets = g_ge2_va
            else:
                cal_scores = np.asarray(ranker.predict(x_ge2_tr), dtype=np.float64)
                cal_targets = g_ge2_tr

            if float(np.std(cal_scores)) > 1e-9:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_targets)
                g_rank_va = np.clip(iso.predict(ranker.predict(x_va_d)), 0.0, 1.0)
                g_rank_te = np.clip(iso.predict(ranker.predict(x_te_d)), 0.0, 1.0) if is_l1 else None
            else:
                lin = Ridge(alpha=1.0)
                lin.fit(cal_scores.reshape(-1, 1), cal_targets)
                g_rank_va = np.clip(lin.predict(np.asarray(ranker.predict(x_va_d)).reshape(-1, 1)), 0.0, 1.0)
                g_rank_te = np.clip(lin.predict(np.asarray(ranker.predict(x_te_d)).reshape(-1, 1)), 0.0, 1.0) if is_l1 else None

            g_cond_va = np.clip(huber_w * g_hub_va + rank_w * g_rank_va, 0.0, 1.0)
            mu_va = np.clip(pw_va * g_cond_va, 0.0, 1.0)

            q_gt_va = np.empty((len(va_idx), 3), dtype=np.float64)
            q_gt_te = np.empty((x_te_d.shape[0], 3), dtype=np.float64) if is_l1 else None
            for qi, th in enumerate((2, 3, 4)):
                clf_q = _fit_lgb_binary(
                    x_ge2_tr, (y_ge2_tr > th).astype(np.int64), w_ge2_tr,
                    x_ge2_va, (y_ge2_va > th).astype(np.int64),
                    base_params=base_params, early_stopping_rounds=early_stopping_rounds, seed=seed + k * 10 + th + 50,
                )
                q_gt_va[:, qi] = _predict_binary(clf_q, x_va_d)
                if q_gt_te is not None:
                    q_gt_te[:, qi] = _predict_binary(clf_q, x_te_d)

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

            out["va_p"].append(_combine_hurdle_probs(pw_va, q_gt_va))
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1 and pw_te is not None and g_hub_te is not None and g_rank_te is not None and q_gt_te is not None:
                g_cond_te = np.clip(huber_w * g_hub_te + rank_w * g_rank_te, 0.0, 1.0)
                mu_te = np.clip(pw_te * g_cond_te, 0.0, 1.0)
                out["te_p"].append(_combine_hurdle_probs(pw_te, q_gt_te))
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor("family3:lgbm_hurdle", logger=_LOGGER) as st:
        hur_l1 = _run_layer(cache_l1, is_l1=True)
        hur_l2 = _run_layer(cache_l2, is_l1=False)

    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    res = save_all_oof_test_eval_helper(
        name="lgbm_hurdle",
        family="lgbm",
        formulation="two_stage_hurdle_huber_lambdarank",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=hur_l1["va_p"],
        l1_test_probs=hur_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=hur_l2["va_p"],
        l1_val_p_worth=hur_l1["va_pw"],
        l1_val_mu_gain=hur_l1["va_mu"],
        l1_test_p_worth=hur_l1["te_pw"],
        l1_test_mu_gain=hur_l1["te_mu"],
        l2_val_p_worth=hur_l2["va_pw"],
        l2_val_mu_gain=hur_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "hurdle_huber_weight": huber_w,
            "hurdle_rank_weight": rank_w,
            "n_dense_features": n_dense_ref,
        },
        out_dir=None,
    )
    ge713_mask = ids_all >= id_thresh
    prob_derived_l1 = evaluate_model_predictions(
        ids_ge=ids_all[ge713_mask],
        y_ge=y_all[ge713_mask],
        force_zero_ge=(train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1),
        probs=res.oof_probs_l1,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    res.params["prob_derived_l1_mean_298"] = float(prob_derived_l1["mean_298"])
    res.params["override_l1_mean_298"] = float(res.metrics_l1["mean_298"])
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def run_lgbm_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    w_lt713: float | None = None,
    dup_weight: float | None = None,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    save_results: bool = True,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train and evaluate lgbm_hurdle and lgbm_ordinal across Layer 1 and Layer 2."""
    active_profile = profile or detect_hardware_profile()
    s2 = load_session2_settings(cfg)
    eff_w_lt713 = float(w_lt713 if w_lt713 is not None else s2["w_lt713"])
    eff_dup_w = float(dup_weight if dup_weight is not None else s2["dup_weight"])
    save_dir = (Path(out_dir) if out_dir is not None else Path(s2["models_dir"])) if save_results else None

    if cache_l1 is None:
        cache_l1 = build_or_load_nested_oof_cache(
            cfg, active_profile, w_lt713=eff_w_lt713, dup_weight=eff_dup_w, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_nested_oof_cache(
            cfg, active_profile, w_lt713=eff_w_lt713, dup_weight=eff_dup_w, layer="layer2"
        )

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)

    res_hurdle = train_lgbm_hurdle(
        cfg, active_profile, train_df, cache_l1, cache_l2, s2,
        feature_mask=feature_mask, out_dir=save_dir,
    )
    res_ord = train_lgbm_ordinal(
        cfg, active_profile, train_df, cache_l1, cache_l2, s2,
        feature_mask=feature_mask, out_dir=save_dir,
    )
    return [res_hurdle, res_ord]


def _load_session4_lgbm_settings(cfg: ProjectConfig, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Session 4 YAML settings for LightGBM v2 models."""
    s4 = load_session2_settings(cfg, config_path=config_path or "configs/session4.yaml")
    raw = s4.get("raw", {}) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})
    root = Path(s4["project_root"])
    val = raw.get("models_s4_dir", paths_cfg.get("models_s4_dir", "artifacts/session4/models"))
    p = Path(str(val))
    s4["models_s4_dir"] = p if p.is_absolute() else (root / p)
    return s4


def _extract_lgbm_v2_params(
    s4: dict[str, Any],
    profile: RuntimeProfile,
    *,
    colsample_override: float | None = None,
) -> tuple[dict[str, Any], int, float, float]:
    hp = dict(s4.get("models", {}).get("lgbm_v2", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 65))
    huber_w = float(hp.get("hurdle_huber_weight", 0.65))
    rank_w = float(hp.get("hurdle_rank_weight", 0.35))
    colsample = float(colsample_override if colsample_override is not None else hp.get("colsample_bytree", 0.45))
    base_params: dict[str, Any] = {
        "num_leaves": int(hp.get("num_leaves", 19)),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_samples": int(hp.get("min_child_samples", 30)),
        "colsample_bytree": colsample,
        "subsample": float(hp.get("subsample", 0.80)),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "extra_trees": bool(hp.get("extra_trees", True)),
        "reg_alpha": float(hp.get("reg_alpha", 1.5)),
        "reg_lambda": float(hp.get("reg_lambda", 8.0)),
        "learning_rate": float(hp.get("learning_rate", 0.03)),
        "n_estimators": int(hp.get("n_estimators", 800)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }
    return base_params, early_stopping_rounds, huber_w, rank_w


def train_lgbm_v2_ordinal(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s4: dict[str, Any],
    *,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v2_ordinal",
) -> ModelResult:
    """Train and evaluate Session 4 lgbm_v2_ordinal (4-threshold on view_all_dense)."""
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds, _, _ = _extract_lgbm_v2_params(
        s4, profile, colsample_override=0.45
    )

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))

    gain_importances: list[np.ndarray] = []
    feature_names_ref: list[str] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal feature_names_ref
        out: dict[str, list[np.ndarray]] = {"va_p": [], "te_p": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            if not feature_names_ref:
                feature_names_ref = list(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=eff_seed + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if is_l1 else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                clf_b = _fit_lgb_binary(
                    x_sub_tr, (y_sub_tr > th).astype(np.int64), sub_tr_w,
                    x_sub_va, (y_sub_va > th).astype(np.int64),
                    base_params=base_params, early_stopping_rounds=early_stopping_rounds,
                    seed=eff_seed + k * 10 + th,
                )
                if is_l1 and isinstance(clf_b, lgb.LGBMClassifier):
                    gain_importances.append(
                        np.asarray(clf_b.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
                    )
                p_gt_va[:, col_i] = _predict_binary(clf_b, x_va_d)
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = _predict_binary(clf_b, x_te_d)

            out["va_p"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te_p"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"family5:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(cache_l1, is_l1=True)
        ord_l2 = _run_layer(cache_l2, is_l1=False)

    params_dict: dict[str, Any] = {
        **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
        "early_stopping_rounds": early_stopping_rounds,
        "n_dense_features": len(feature_names_ref),
        "view": "view_all_dense" if feature_mask is None else "custom_feature_mask",
    }
    if gain_importances:
        mean_imp = np.mean(np.stack(gain_importances, axis=0), axis=0)
        if len(mean_imp) == len(feature_names_ref):
            params_dict["top20_gain_features"] = [
                feature_names_ref[int(i)] for i in np.argsort(-mean_imp)[:20]
            ]

    return save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v2",
        formulation="ordinal_4thresh_all_dense",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=ord_l1["va_p"],
        l1_test_probs=ord_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=ord_l2["va_p"],
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params=params_dict,
        out_dir=out_dir,
    )


def train_lgbm_v2_hurdle(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s4: dict[str, Any],
    *,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v2_hurdle",
) -> ModelResult:
    """Train and evaluate Session 4 lgbm_v2_hurdle (0.65 Huber + 0.35 LambdaRank on view_compact_dense)."""
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds, _, _ = _extract_lgbm_v2_params(
        s4, profile, colsample_override=0.45
    )
    huber_w = 0.65
    rank_w = 0.35

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    venues_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    years_all = train_df["year"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {
            "va_p": [], "va_pw": [], "va_mu": [],
            "te_p": [], "te_pw": [], "te_mu": [],
        }
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            n_dense_ref = len(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=eff_seed + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            clf_a = _fit_lgb_binary(
                x_sub_tr, (y_sub_tr > 1).astype(np.int64), sub_tr_w,
                x_sub_va, (y_sub_va > 1).astype(np.int64),
                base_params=base_params, early_stopping_rounds=early_stopping_rounds,
                seed=eff_seed + k * 10 + 1,
            )
            pw_va = np.clip(_predict_binary(clf_a, x_va_d), 0.0, 1.0)
            pw_te = np.clip(_predict_binary(clf_a, x_te_d), 0.0, 1.0) if is_l1 else None

            ge2_tr_mask = y_sub_tr >= 2
            ge2_va_mask = y_sub_va >= 2
            x_ge2_tr = x_sub_tr[ge2_tr_mask]
            y_ge2_tr = y_sub_tr[ge2_tr_mask]
            w_ge2_tr = sub_tr_w[ge2_tr_mask]
            g_ge2_tr = (y_ge2_tr - 1.0) / 4.0

            x_ge2_va = x_sub_va[ge2_va_mask]
            y_ge2_va = y_sub_va[ge2_va_mask]
            g_ge2_va = (y_ge2_va - 1.0) / 4.0

            reg_huber = lgb.LGBMRegressor(
                objective="huber", alpha=0.25, random_state=eff_seed + k + 100, **base_params
            )
            if len(x_ge2_va) >= 5:
                reg_huber.fit(
                    x_ge2_tr, g_ge2_tr, sample_weight=w_ge2_tr,
                    eval_set=[(x_ge2_va, g_ge2_va)], eval_metric="huber",
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                reg_huber.fit(x_ge2_tr, g_ge2_tr, sample_weight=w_ge2_tr)

            g_hub_va = np.clip(reg_huber.predict(x_va_d), 0.0, 1.0)
            g_hub_te = np.clip(reg_huber.predict(x_te_d), 0.0, 1.0) if is_l1 else None

            tr_ge2_global = tr_idx[sub_tr_pos][ge2_tr_mask]
            va_ge2_global = tr_idx[sub_va_pos][ge2_va_mask]
            ord_tr_r, grp_tr_r = _group_counts_and_order(venues_all[tr_ge2_global], years_all[tr_ge2_global])
            ord_va_r, grp_va_r = _group_counts_and_order(venues_all[va_ge2_global], years_all[va_ge2_global])

            rank_rel_tr = (y_ge2_tr[ord_tr_r] - 1).astype(np.int64)
            rank_rel_va = (y_ge2_va[ord_va_r] - 1).astype(np.int64)

            ranker = lgb.LGBMRanker(
                objective="lambdarank", label_gain=[0, 1, 2, 3, 4],
                random_state=eff_seed + k + 200, **base_params,
            )
            if len(x_ge2_va) >= 10 and len(grp_va_r) >= 1:
                ranker.fit(
                    x_ge2_tr[ord_tr_r], rank_rel_tr, group=grp_tr_r, sample_weight=w_ge2_tr[ord_tr_r],
                    eval_set=[(x_ge2_va[ord_va_r], rank_rel_va)], eval_group=[grp_va_r],
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                ranker.fit(x_ge2_tr[ord_tr_r], rank_rel_tr, group=grp_tr_r, sample_weight=w_ge2_tr[ord_tr_r])

            if len(x_ge2_va) >= 15:
                cal_scores = np.asarray(ranker.predict(x_ge2_va), dtype=np.float64)
                cal_targets = g_ge2_va
            else:
                cal_scores = np.asarray(ranker.predict(x_ge2_tr), dtype=np.float64)
                cal_targets = g_ge2_tr

            if float(np.std(cal_scores)) > 1e-9:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_targets)
                g_rank_va = np.clip(iso.predict(ranker.predict(x_va_d)), 0.0, 1.0)
                g_rank_te = np.clip(iso.predict(ranker.predict(x_te_d)), 0.0, 1.0) if is_l1 else None
            else:
                lin = Ridge(alpha=1.0)
                lin.fit(cal_scores.reshape(-1, 1), cal_targets)
                g_rank_va = np.clip(lin.predict(np.asarray(ranker.predict(x_va_d)).reshape(-1, 1)), 0.0, 1.0)
                g_rank_te = np.clip(lin.predict(np.asarray(ranker.predict(x_te_d)).reshape(-1, 1)), 0.0, 1.0) if is_l1 else None

            g_cond_va = np.clip(huber_w * g_hub_va + rank_w * g_rank_va, 0.0, 1.0)
            mu_va = np.clip(pw_va * g_cond_va, 0.0, 1.0)

            q_gt_va = np.empty((len(va_idx), 3), dtype=np.float64)
            q_gt_te = np.empty((x_te_d.shape[0], 3), dtype=np.float64) if is_l1 else None
            for qi, th in enumerate((2, 3, 4)):
                clf_q = _fit_lgb_binary(
                    x_ge2_tr, (y_ge2_tr > th).astype(np.int64), w_ge2_tr,
                    x_ge2_va, (y_ge2_va > th).astype(np.int64),
                    base_params=base_params, early_stopping_rounds=early_stopping_rounds,
                    seed=eff_seed + k * 10 + th + 50,
                )
                q_gt_va[:, qi] = _predict_binary(clf_q, x_va_d)
                if q_gt_te is not None:
                    q_gt_te[:, qi] = _predict_binary(clf_q, x_te_d)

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

            out["va_p"].append(_combine_hurdle_probs(pw_va, q_gt_va))
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1 and pw_te is not None and g_hub_te is not None and g_rank_te is not None and q_gt_te is not None:
                g_cond_te = np.clip(huber_w * g_hub_te + rank_w * g_rank_te, 0.0, 1.0)
                mu_te = np.clip(pw_te * g_cond_te, 0.0, 1.0)
                out["te_p"].append(_combine_hurdle_probs(pw_te, q_gt_te))
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"family5:{name}", logger=_LOGGER) as st:
        hur_l1 = _run_layer(cache_l1, is_l1=True)
        hur_l2 = _run_layer(cache_l2, is_l1=False)

    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    res = save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v2",
        formulation="two_stage_hurdle_huber_lambdarank_compact",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=hur_l1["va_p"],
        l1_test_probs=hur_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=hur_l2["va_p"],
        l1_val_p_worth=hur_l1["va_pw"],
        l1_val_mu_gain=hur_l1["va_mu"],
        l1_test_p_worth=hur_l1["te_pw"],
        l1_test_mu_gain=hur_l1["te_mu"],
        l2_val_p_worth=hur_l2["va_pw"],
        l2_val_mu_gain=hur_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "hurdle_huber_weight": huber_w,
            "hurdle_rank_weight": rank_w,
            "n_dense_features": n_dense_ref,
            "view": "view_compact_dense" if feature_mask is not None else "default",
        },
        out_dir=None,
    )
    ge713_mask = ids_all >= id_thresh
    prob_derived_l1 = evaluate_model_predictions(
        ids_ge=ids_all[ge713_mask],
        y_ge=y_all[ge713_mask],
        force_zero_ge=(train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1),
        probs=res.oof_probs_l1,
        n_trials=n_trials,
        seed=eff_seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    res.params["prob_derived_l1_mean_298"] = float(prob_derived_l1["mean_298"])
    res.params["override_l1_mean_298"] = float(res.metrics_l1["mean_298"])
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def run_session4_lgbm_v2_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    w_lt713: float | None = None,
    dup_weight: float | None = None,
    seed: int | None = None,
    save_results: bool = True,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 4 Family 5 models (lgbm_v2_ordinal on 682 cols, lgbm_v2_hurdle on 355 cols)."""
    from src.features.nested_oof_cache import (
        build_or_load_session3_nested_oof_cache,
        load_session3_feature_views,
    )

    active_profile = profile or detect_hardware_profile()
    s4 = _load_session4_lgbm_settings(cfg)
    eff_w_lt713 = float(w_lt713 if w_lt713 is not None else s4["w_lt713"])
    eff_dup_w = float(dup_weight if dup_weight is not None else s4["dup_weight"])
    save_dir = (Path(out_dir) if out_dir is not None else Path(s4["models_s4_dir"])) if save_results else None

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            cfg, active_profile, w_lt713=eff_w_lt713, dup_weight=eff_dup_w, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            cfg, active_profile, w_lt713=eff_w_lt713, dup_weight=eff_dup_w, layer="layer2"
        )

    views = load_session3_feature_views(cfg)
    compact_cols = list(views["view_compact_dense"])
    all_cols = list(views["view_all_dense"])

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)

    res_ord = train_lgbm_v2_ordinal(
        cfg, active_profile, train_df, cache_l1, cache_l2, s4,
        feature_mask=all_cols, seed=seed, out_dir=save_dir,
    )
    res_hurdle = train_lgbm_v2_hurdle(
        cfg, active_profile, train_df, cache_l1, cache_l2, s4,
        feature_mask=compact_cols, seed=seed, out_dir=save_dir,
    )
    return [res_ord, res_hurdle]


def _extract_lgbm_v3_params(
    s6: dict[str, Any],
    profile: RuntimeProfile,
) -> tuple[dict[str, Any], int, float, float, list[float]]:
    """Extract Session 6 LightGBM v3 hyperparameters from configs/session6.yaml."""
    hp = dict(s6.get("models_s6", {}).get("lgbm_v3", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    huber_w = float(hp.get("hurdle_huber_weight", 0.65))
    rank_w = float(hp.get("hurdle_rank_weight", 0.35))
    eta_grid = [float(e) for e in hp.get("residual_eta_grid", [0.15, 0.30, 0.50, 0.75, 1.00])]
    base_params: dict[str, Any] = {
        "num_leaves": int(hp.get("num_leaves", 15)),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_samples": int(hp.get("min_child_samples", 35)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.50)),
        "subsample": float(hp.get("subsample", 0.80)),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "extra_trees": bool(hp.get("extra_trees", True)),
        "reg_alpha": float(hp.get("reg_alpha", 1.5)),
        "reg_lambda": float(hp.get("reg_lambda", 10.0)),
        "learning_rate": float(hp.get("learning_rate", 0.025)),
        "n_estimators": int(hp.get("n_estimators", 800)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }
    return base_params, early_stopping_rounds, huber_w, rank_w, eta_grid


def _tilt_probs_to_target_p_and_mu(
    base_probs: np.ndarray,
    p_new: np.ndarray,
    mu_new: np.ndarray,
) -> np.ndarray:
    """Adjust 5-class probabilities via exponential tilting on y>=2 to align with (p_new, mu_new)."""
    p_arr = np.clip(np.asarray(p_new, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    mu_arr = np.clip(np.asarray(mu_new, dtype=np.float64), 0.0, 1.0)
    bp = np.clip(np.asarray(base_probs, dtype=np.float64), 1e-6, None)
    q_base = bp[:, 1:]
    q_base = q_base / np.sum(q_base, axis=1, keepdims=True)

    g_2to5 = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    target_cond = np.clip(mu_arr / np.maximum(p_arr, 1e-6), 0.25, 1.0)

    lo = np.full(len(p_arr), -12.0, dtype=np.float64)
    hi = np.full(len(p_arr), 12.0, dtype=np.float64)
    q_mid = q_base
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        w_q = q_base * np.exp(mid[:, None] * (g_2to5[None, :] - 0.625))
        q_mid = w_q / np.sum(w_q, axis=1, keepdims=True)
        mu_mid = q_mid @ g_2to5
        go_up = mu_mid < target_cond
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)

    probs = np.empty((len(p_arr), 5), dtype=np.float64)
    probs[:, 0] = 1.0 - p_arr
    probs[:, 1:] = p_arr[:, None] * q_mid
    probs = np.clip(probs, 1e-6, None)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def train_lgbm_v3_ordinal_stack(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v3_ordinal_stack",
) -> ModelResult:
    """Train Session 6 lgbm_v3_ordinal_stack (4-threshold ordinal on View S2-Full with Block-A jitter)."""
    from src.features.stage2_stack_features import apply_encoder_logit_jitter, get_stage2_fold_views

    eff_seed = int(s6.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))
    jitter_std = float(s6.get("stage2_features", {}).get("encoder_logit_jitter_std", 0.04))
    base_params, early_stopping_rounds, _, _, _ = _extract_lgbm_v3_params(s6, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s6.get("id_threshold", 713))

    gain_importances: list[np.ndarray] = []
    feature_names_ref: list[str] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal feature_names_ref
        out: dict[str, list[np.ndarray]] = {"va_p": [], "te_p": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_stage2_fold_views(cache, k, view="full")
            if not feature_names_ref:
                feature_names_ref = list(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            x_sub_tr = apply_encoder_logit_jitter(
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 31
            )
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
                    seed=eff_seed + seed_off + k * 10 + th,
                )
                if is_l1 and isinstance(clf_b, lgb.LGBMClassifier):
                    gain_importances.append(
                        np.asarray(clf_b.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
                    )
                p_gt_va[:, col_i] = _predict_binary(clf_b, x_va_d)
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = _predict_binary(clf_b, x_te_d)

            out["va_p"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te_p"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        ord_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    params_dict: dict[str, Any] = {
        **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
        "early_stopping_rounds": early_stopping_rounds,
        "encoder_logit_jitter_std": jitter_std,
        "n_dense_features": len(feature_names_ref),
        "view": "S2-Full",
    }
    if gain_importances:
        mean_imp = np.mean(np.stack(gain_importances, axis=0), axis=0)
        if len(mean_imp) == len(feature_names_ref):
            params_dict["top20_gain_features"] = [
                feature_names_ref[int(i)] for i in np.argsort(-mean_imp)[:20]
            ]

    return save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v3",
        formulation="ordinal_4thresh_s2_full_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=ord_l1["va_p"],
        l1_test_probs=ord_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=ord_l2["va_p"],
        use_overrides=False,
        n_trials=int(s6.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s6.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params=params_dict,
        out_dir=out_dir,
    )


def train_lgbm_v3_hurdle_298rank(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v3_hurdle_298rank",
) -> ModelResult:
    """Train Session 6 lgbm_v3_hurdle_298rank (Stage A worth + Huber + Stratified-298 LGBMRanker)."""
    from src.features.stage2_stack_features import (
        apply_encoder_logit_jitter,
        build_stratified_298_groups,
        get_stage2_fold_views,
    )

    eff_seed = int(s6.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))
    jitter_std = float(s6.get("stage2_features", {}).get("encoder_logit_jitter_std", 0.04))
    ltr_cfg = dict(s6.get("ltr_298", {}) or {})
    group_size = int(ltr_cfg.get("group_size", 298))
    n_perms = int(ltr_cfg.get("n_perms", 3))

    base_params, early_stopping_rounds, huber_w, rank_w, _ = _extract_lgbm_v3_params(s6, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    venues_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    id_thresh = int(s6.get("id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {
            "va_p": [],
            "va_pw": [],
            "va_mu": [],
            "te_p": [],
            "te_pw": [],
            "te_mu": [],
        }
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_stage2_fold_views(cache, k, view="full")
            n_dense_ref = len(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            x_sub_tr = apply_encoder_logit_jitter(
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 37
            )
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
                seed=eff_seed + seed_off + k * 10 + 1,
            )
            pw_va = np.clip(_predict_binary(clf_a, x_va_d), 0.0, 1.0)
            pw_te = np.clip(_predict_binary(clf_a, x_te_d), 0.0, 1.0) if is_l1 else None

            ge2_tr_mask = y_sub_tr >= 2
            ge2_va_mask = y_sub_va >= 2
            x_ge2_tr = x_sub_tr[ge2_tr_mask]
            y_ge2_tr = y_sub_tr[ge2_tr_mask]
            w_ge2_tr = sub_tr_w[ge2_tr_mask]
            g_ge2_tr = (y_ge2_tr - 1.0) / 4.0

            x_ge2_va = x_sub_va[ge2_va_mask]
            y_ge2_va = y_sub_va[ge2_va_mask]
            g_ge2_va = (y_ge2_va - 1.0) / 4.0

            # Stage B1: Huber regressor on y >= 2
            reg_huber = lgb.LGBMRegressor(
                objective="huber", alpha=0.25, random_state=eff_seed + seed_off + k + 100, **base_params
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

            g_hub_va = np.clip(reg_huber.predict(x_va_d), 0.0, 1.0)
            g_hub_te = np.clip(reg_huber.predict(x_te_d), 0.0, 1.0) if is_l1 else None

            # Stage B2: Stratified 298-batch LGBMRanker on y >= 2
            tr_ge2_global = tr_idx[sub_tr_pos][ge2_tr_mask]
            va_ge2_global = tr_idx[sub_va_pos][ge2_va_mask]
            idx_tr_r, y_tr_r, w_tr_r, grp_tr_r = build_stratified_298_groups(
                venues_all[tr_ge2_global],
                y_ge2_tr,
                w_ge2_tr,
                group_size=group_size,
                n_perms=n_perms,
                seed=eff_seed + seed_off + k + 200,
            )
            idx_va_r, y_va_r, _, grp_va_r = build_stratified_298_groups(
                venues_all[va_ge2_global],
                y_ge2_va,
                np.ones(len(y_ge2_va), dtype=np.float32),
                group_size=group_size,
                n_perms=1,
                seed=eff_seed + seed_off + k + 300,
            )

            rank_rel_tr = (y_tr_r - 1).astype(np.int64)
            rank_rel_va = (y_va_r - 1).astype(np.int64)

            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                label_gain=[0, 1, 2, 3, 4],
                random_state=eff_seed + seed_off + k + 200,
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
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_targets)
                g_rank_va = np.clip(iso.predict(ranker.predict(x_va_d)), 0.0, 1.0)
                g_rank_te = np.clip(iso.predict(ranker.predict(x_te_d)), 0.0, 1.0) if is_l1 else None
            else:
                lin = Ridge(alpha=1.0)
                lin.fit(cal_scores.reshape(-1, 1), cal_targets)
                g_rank_va = np.clip(lin.predict(np.asarray(ranker.predict(x_va_d)).reshape(-1, 1)), 0.0, 1.0)
                g_rank_te = (
                    np.clip(lin.predict(np.asarray(ranker.predict(x_te_d)).reshape(-1, 1)), 0.0, 1.0)
                    if is_l1
                    else None
                )

            g_cond_va = np.clip(huber_w * g_hub_va + rank_w * g_rank_va, 0.0, 1.0)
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
                    seed=eff_seed + seed_off + k * 10 + th + 50,
                )
                q_gt_va[:, qi] = _predict_binary(clf_q, x_va_d)
                if q_gt_te is not None:
                    q_gt_te[:, qi] = _predict_binary(clf_q, x_te_d)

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

            out["va_p"].append(_combine_hurdle_probs(pw_va, q_gt_va))
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1 and pw_te is not None and g_hub_te is not None and g_rank_te is not None and q_gt_te is not None:
                g_cond_te = np.clip(huber_w * g_hub_te + rank_w * g_rank_te, 0.0, 1.0)
                mu_te = np.clip(pw_te * g_cond_te, 0.0, 1.0)
                out["te_p"].append(_combine_hurdle_probs(pw_te, q_gt_te))
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        hur_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        hur_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    n_trials = int(s6.get("n_sim_trials", 1000))
    target_eval_n = int(s6.get("target_eval_n", 298))
    res = save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v3",
        formulation="two_stage_hurdle_huber_298rank_s2_full",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=hur_l1["va_p"],
        l1_test_probs=hur_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=hur_l2["va_p"],
        l1_val_p_worth=hur_l1["va_pw"],
        l1_val_mu_gain=hur_l1["va_mu"],
        l1_test_p_worth=hur_l1["te_pw"],
        l1_test_mu_gain=hur_l1["te_mu"],
        l2_val_p_worth=hur_l2["va_pw"],
        l2_val_mu_gain=hur_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "hurdle_huber_weight": huber_w,
            "hurdle_rank_weight": rank_w,
            "encoder_logit_jitter_std": jitter_std,
            "ltr_group_size": group_size,
            "ltr_n_perms": n_perms,
            "n_dense_features": n_dense_ref,
            "view": "S2-Full",
        },
        out_dir=None,
    )
    ge713_mask = ids_all >= id_thresh
    prob_derived_l1 = evaluate_model_predictions(
        ids_ge=ids_all[ge713_mask],
        y_ge=y_all[ge713_mask],
        force_zero_ge=(train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1),
        probs=res.oof_probs_l1,
        n_trials=n_trials,
        seed=eff_seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    res.params["prob_derived_l1_mean_298"] = float(prob_derived_l1["mean_298"])
    res.params["override_l1_mean_298"] = float(res.metrics_l1["mean_298"])
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def train_lgbm_v3_residual_boost(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v3_residual_boost",
) -> ModelResult:
    """Train Session 6 lgbm_v3_residual_boost strictly on View S2-Residual (Block B + C, 0 Block A cols)."""
    from sklearn.metrics import log_loss as sk_log_loss
    from src.features.stage2_stack_features import get_stage2_fold_views

    eff_seed = int(s6.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds, _, _, eta_grid = _extract_lgbm_v3_params(s6, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s6.get("id_threshold", 713))
    n_res_ref = 0
    selected_etas: list[dict[str, float]] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_res_ref
        out: dict[str, list[np.ndarray]] = {
            "va_p": [],
            "va_pw": [],
            "va_mu": [],
            "te_p": [],
            "te_pw": [],
            "te_mu": [],
        }
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            tr_w = fold["train_weights"]

            x_tr_r, x_va_r, x_te_r, r_cols = get_stage2_fold_views(cache, k, view="residual")
            if any(str(c).startswith("enc_") for c in r_cols):
                raise RuntimeError("View S2-Residual must contain ZERO Block A columns.")
            n_res_ref = len(r_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            x_sub_tr = x_tr_r[sub_tr_pos]
            x_sub_va = x_tr_r[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            bp_tr = fold["base_p_tr"][sub_tr_pos]
            bp_sub_va = fold["base_p_tr"][sub_va_pos]
            bm_tr = fold["base_mu_tr"][sub_tr_pos]
            bm_sub_va = fold["base_mu_tr"][sub_va_pos]

            res_p_tr = (y_sub_tr > 1).astype(np.float64) - bp_tr
            res_p_sub_va = (y_sub_va > 1).astype(np.float64) - bp_sub_va

            g_sub_tr = (y_sub_tr.astype(np.float64) - 1.0) / 4.0
            g_sub_va = (y_sub_va.astype(np.float64) - 1.0) / 4.0
            res_mu_tr = g_sub_tr - bm_tr
            res_mu_sub_va = g_sub_va - bm_sub_va

            reg_p = lgb.LGBMRegressor(
                objective="regression", random_state=eff_seed + seed_off + k + 10, **base_params
            )
            if len(x_sub_va) >= 5:
                reg_p.fit(
                    x_sub_tr,
                    res_p_tr,
                    sample_weight=sub_tr_w,
                    eval_set=[(x_sub_va, res_p_sub_va)],
                    eval_metric="l2",
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                reg_p.fit(x_sub_tr, res_p_tr, sample_weight=sub_tr_w)

            reg_mu = lgb.LGBMRegressor(
                objective="huber", alpha=0.25, random_state=eff_seed + seed_off + k + 20, **base_params
            )
            if len(x_sub_va) >= 5:
                reg_mu.fit(
                    x_sub_tr,
                    res_mu_tr,
                    sample_weight=sub_tr_w,
                    eval_set=[(x_sub_va, res_mu_sub_va)],
                    eval_metric="huber",
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                reg_mu.fit(x_sub_tr, res_mu_tr, sample_weight=sub_tr_w)

            # Tune shrinkage (eta_p, eta_mu) strictly on inner_val
            dp_sub_va = np.asarray(reg_p.predict(x_sub_va), dtype=np.float64)
            dmu_sub_va = np.asarray(reg_mu.predict(x_sub_va), dtype=np.float64)
            yw_sub_va = (y_sub_va > 1).astype(np.int64)

            best_eta_p = float(eta_grid[0])
            best_ll = float("inf")
            if len(x_sub_va) >= 5 and np.unique(yw_sub_va).size >= 2:
                for eta in eta_grid:
                    cand_p = np.clip(bp_sub_va + float(eta) * dp_sub_va, 1e-5, 1.0 - 1e-5)
                    ll = float(sk_log_loss(yw_sub_va, cand_p))
                    if ll < best_ll:
                        best_ll = ll
                        best_eta_p = float(eta)

            best_eta_mu = float(eta_grid[0])
            best_mse = float("inf")
            if len(x_sub_va) >= 5:
                for eta in eta_grid:
                    cand_mu = np.clip(bm_sub_va + float(eta) * dmu_sub_va, 0.0, 1.0)
                    mse = float(np.mean((cand_mu - g_sub_va) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_eta_mu = float(eta)

            if is_l1:
                selected_etas.append({"fold": float(k), "eta_p": best_eta_p, "eta_mu": best_eta_mu})

            dp_va = np.asarray(reg_p.predict(x_va_r), dtype=np.float64)
            dmu_va = np.asarray(reg_mu.predict(x_va_r), dtype=np.float64)
            pw_va = np.clip(fold["base_p_va"] + best_eta_p * dp_va, 1e-4, 1.0 - 1e-4)
            mu_va = np.clip(fold["base_mu_va"] + best_eta_mu * dmu_va, 0.0, 1.0)
            probs_va = _tilt_probs_to_target_p_and_mu(fold["base_probs_va"], pw_va, mu_va)

            out["va_p"].append(probs_va)
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1:
                dp_te = np.asarray(reg_p.predict(x_te_r), dtype=np.float64)
                dmu_te = np.asarray(reg_mu.predict(x_te_r), dtype=np.float64)
                pw_te = np.clip(fold["base_p_te"] + best_eta_p * dp_te, 1e-4, 1.0 - 1e-4)
                mu_te = np.clip(fold["base_mu_te"] + best_eta_mu * dmu_te, 0.0, 1.0)
                probs_te = _tilt_probs_to_target_p_and_mu(fold["base_probs_te"], pw_te, mu_te)
                out["te_p"].append(probs_te)
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    n_trials = int(s6.get("n_sim_trials", 1000))
    target_eval_n = int(s6.get("target_eval_n", 298))
    return save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v3",
        formulation="residual_boost_block_bc_only",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va_p"],
        l1_test_probs=res_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va_p"],
        l1_val_p_worth=res_l1["va_pw"],
        l1_val_mu_gain=res_l1["va_mu"],
        l1_test_p_worth=res_l1["te_pw"],
        l1_test_mu_gain=res_l1["te_mu"],
        l2_val_p_worth=res_l2["va_pw"],
        l2_val_mu_gain=res_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "residual_eta_grid": eta_grid,
            "selected_etas_l1": selected_etas,
            "n_dense_features": n_res_ref,
            "view": "S2-Residual",
        },
        out_dir=out_dir,
    )


def run_session6_lgbm_v3_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session6.yaml",
    force_rebuild: bool = False,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 6 LightGBM v3 models (ordinal_stack, hurdle_298rank, residual_boost)."""
    from src.features.stage2_stack_features import build_or_load_stage2_cache, load_session6_settings

    active_profile = profile or detect_hardware_profile()
    s6 = load_session6_settings(cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(s6["models_s6_dir"])

    stage2_l1 = build_or_load_stage2_cache(
        cfg=cfg, profile=active_profile, layer="layer1", config_path=config_path, force_rebuild=force_rebuild
    )
    stage2_l2 = build_or_load_stage2_cache(
        cfg=cfg, profile=active_profile, layer="layer2", config_path=config_path, force_rebuild=force_rebuild
    )

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=int(s6["id_threshold"]))

    res_ord = train_lgbm_v3_ordinal_stack(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s6, out_dir=save_dir
    )
    res_hurdle = train_lgbm_v3_hurdle_298rank(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s6, out_dir=save_dir
    )
    res_res = train_lgbm_v3_residual_boost(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s6, out_dir=save_dir
    )
    return [res_ord, res_hurdle, res_res]


def _extract_lgbm_v4_params(
    s8: dict[str, Any],
    profile: RuntimeProfile,
) -> tuple[dict[str, Any], int, float, float, list[float]]:
    """Extract Session 8 LightGBM v4 hyperparameters from configs/session8.yaml."""
    hp = dict(s8.get("models_s8", {}).get("lgbm_v4", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    huber_w = float(hp.get("hurdle_huber_weight", 0.65))
    rank_w = float(hp.get("hurdle_rank_weight", 0.35))
    eta_grid = [float(e) for e in hp.get("residual_eta_grid", [0.15, 0.30, 0.50, 0.75, 1.00])]
    base_params: dict[str, Any] = {
        "num_leaves": int(hp.get("num_leaves", 15)),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_samples": int(hp.get("min_child_samples", 35)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.50)),
        "subsample": float(hp.get("subsample", 0.80)),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "extra_trees": bool(hp.get("extra_trees", True)),
        "reg_alpha": float(hp.get("reg_alpha", 1.5)),
        "reg_lambda": float(hp.get("reg_lambda", 10.0)),
        "learning_rate": float(hp.get("learning_rate", 0.025)),
        "n_estimators": int(hp.get("n_estimators", 900)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }
    return base_params, early_stopping_rounds, huber_w, rank_w, eta_grid


def train_lgbm_v4_ordinal_full2494(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s8: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v4_ordinal_full2494",
) -> ModelResult:
    """Train Session 8 lgbm_v4_ordinal_full2494 (4-threshold ordinal on View Full with Block-A jitter)."""
    from src.features.stage2_full2494_bridge import get_stage2_v4_fold_data
    from src.features.stage2_stack_features import apply_encoder_logit_jitter

    eff_seed = int(s8.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))
    jitter_std = float(s8.get("stage2_v4", {}).get("encoder_logit_jitter_std", 0.04))
    base_params, early_stopping_rounds, _, _, _ = _extract_lgbm_v4_params(s8, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s8.get("id_threshold", 713))

    gain_importances: list[np.ndarray] = []
    feature_names_ref: list[str] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal feature_names_ref
        out: dict[str, list[np.ndarray]] = {"va_p": [], "te_p": []}
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v4_fold_data(cache, k, view="full")
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            if not feature_names_ref:
                feature_names_ref = list(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            x_sub_tr = apply_encoder_logit_jitter(
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 31
            )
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
                    seed=eff_seed + seed_off + k * 10 + th,
                )
                if is_l1 and isinstance(clf_b, lgb.LGBMClassifier):
                    gain_importances.append(
                        np.asarray(clf_b.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
                    )
                p_gt_va[:, col_i] = _predict_binary(clf_b, x_va_d)
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = _predict_binary(clf_b, x_te_d)

            out["va_p"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te_p"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"session8:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        ord_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    params_dict: dict[str, Any] = {
        **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
        "early_stopping_rounds": early_stopping_rounds,
        "encoder_logit_jitter_std": jitter_std,
        "n_dense_features": len(feature_names_ref),
        "view": "S2-v4-Full2494",
    }
    if gain_importances:
        mean_imp = np.mean(np.stack(gain_importances, axis=0), axis=0)
        if len(mean_imp) == len(feature_names_ref):
            params_dict["top20_gain_features"] = [
                feature_names_ref[int(i)] for i in np.argsort(-mean_imp)[:20]
            ]

    return save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v4",
        formulation="ordinal_4thresh_full2494_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=ord_l1["va_p"],
        l1_test_probs=ord_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=ord_l2["va_p"],
        use_overrides=False,
        n_trials=int(s8.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s8.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params=params_dict,
        out_dir=out_dir,
    )


def train_lgbm_v4_hurdle_full2494(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s8: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v4_hurdle_full2494",
) -> ModelResult:
    """Train Session 8 lgbm_v4_hurdle_full2494 (Stage A worth + Huber + Stratified-298 LGBMRanker)."""
    from src.features.stage2_full2494_bridge import get_stage2_v4_fold_data
    from src.features.stage2_stack_features import (
        apply_encoder_logit_jitter,
        build_stratified_298_groups,
    )

    eff_seed = int(s8.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))
    jitter_std = float(s8.get("stage2_v4", {}).get("encoder_logit_jitter_std", 0.04))
    ltr_cfg = dict(s8.get("ltr_298", {}) or {})
    group_size = int(ltr_cfg.get("group_size", 298))
    n_perms = int(ltr_cfg.get("n_perms", 3))

    base_params, early_stopping_rounds, huber_w, rank_w, _ = _extract_lgbm_v4_params(s8, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    venues_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    id_thresh = int(s8.get("id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {
            "va_p": [],
            "va_pw": [],
            "va_mu": [],
            "te_p": [],
            "te_pw": [],
            "te_mu": [],
        }
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v4_fold_data(cache, k, view="full")
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            n_dense_ref = len(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            x_sub_tr = apply_encoder_logit_jitter(
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 37
            )
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            clf_a = _fit_lgb_binary(
                x_sub_tr,
                (y_sub_tr > 1).astype(np.int64),
                sub_tr_w,
                x_sub_va,
                (y_sub_va > 1).astype(np.int64),
                base_params=base_params,
                early_stopping_rounds=early_stopping_rounds,
                seed=eff_seed + seed_off + k * 10 + 1,
            )
            pw_va = np.clip(_predict_binary(clf_a, x_va_d), 0.0, 1.0)
            pw_te = np.clip(_predict_binary(clf_a, x_te_d), 0.0, 1.0) if is_l1 else None

            ge2_tr_mask = y_sub_tr >= 2
            ge2_va_mask = y_sub_va >= 2
            x_ge2_tr = x_sub_tr[ge2_tr_mask]
            y_ge2_tr = y_sub_tr[ge2_tr_mask]
            w_ge2_tr = sub_tr_w[ge2_tr_mask]
            g_ge2_tr = (y_ge2_tr - 1.0) / 4.0

            x_ge2_va = x_sub_va[ge2_va_mask]
            y_ge2_va = y_sub_va[ge2_va_mask]
            g_ge2_va = (y_ge2_va - 1.0) / 4.0

            reg_huber = lgb.LGBMRegressor(
                objective="huber", alpha=0.25, random_state=eff_seed + seed_off + k + 100, **base_params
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

            g_hub_va = np.clip(reg_huber.predict(x_va_d), 0.0, 1.0)
            g_hub_te = np.clip(reg_huber.predict(x_te_d), 0.0, 1.0) if is_l1 else None

            tr_ge2_global = tr_idx[sub_tr_pos][ge2_tr_mask]
            va_ge2_global = tr_idx[sub_va_pos][ge2_va_mask]
            idx_tr_r, y_tr_r, w_tr_r, grp_tr_r = build_stratified_298_groups(
                venues_all[tr_ge2_global],
                y_ge2_tr,
                w_ge2_tr,
                group_size=group_size,
                n_perms=n_perms,
                seed=eff_seed + seed_off + k + 200,
            )
            idx_va_r, y_va_r, _, grp_va_r = build_stratified_298_groups(
                venues_all[va_ge2_global],
                y_ge2_va,
                np.ones(len(y_ge2_va), dtype=np.float32),
                group_size=group_size,
                n_perms=1,
                seed=eff_seed + seed_off + k + 300,
            )

            rank_rel_tr = (y_tr_r - 1).astype(np.int64)
            rank_rel_va = (y_va_r - 1).astype(np.int64)

            ranker = lgb.LGBMRanker(
                objective="lambdarank",
                label_gain=[0, 1, 2, 3, 4],
                random_state=eff_seed + seed_off + k + 200,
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
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_targets)
                g_rank_va = np.clip(iso.predict(ranker.predict(x_va_d)), 0.0, 1.0)
                g_rank_te = np.clip(iso.predict(ranker.predict(x_te_d)), 0.0, 1.0) if is_l1 else None
            else:
                lin = Ridge(alpha=1.0)
                lin.fit(cal_scores.reshape(-1, 1), cal_targets)
                g_rank_va = np.clip(lin.predict(np.asarray(ranker.predict(x_va_d)).reshape(-1, 1)), 0.0, 1.0)
                g_rank_te = (
                    np.clip(lin.predict(np.asarray(ranker.predict(x_te_d)).reshape(-1, 1)), 0.0, 1.0)
                    if is_l1
                    else None
                )

            g_cond_va = np.clip(huber_w * g_hub_va + rank_w * g_rank_va, 0.0, 1.0)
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
                    seed=eff_seed + seed_off + k * 10 + th + 50,
                )
                q_gt_va[:, qi] = _predict_binary(clf_q, x_va_d)
                if q_gt_te is not None:
                    q_gt_te[:, qi] = _predict_binary(clf_q, x_te_d)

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

            out["va_p"].append(_combine_hurdle_probs(pw_va, q_gt_va))
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1 and pw_te is not None and g_hub_te is not None and g_rank_te is not None and q_gt_te is not None:
                g_cond_te = np.clip(huber_w * g_hub_te + rank_w * g_rank_te, 0.0, 1.0)
                mu_te = np.clip(pw_te * g_cond_te, 0.0, 1.0)
                out["te_p"].append(_combine_hurdle_probs(pw_te, q_gt_te))
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"session8:{name}", logger=_LOGGER) as st:
        hur_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        hur_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    n_trials = int(s8.get("n_sim_trials", 1000))
    target_eval_n = int(s8.get("target_eval_n", 298))
    return save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v4",
        formulation="two_stage_hurdle_huber_298rank_full2494",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=hur_l1["va_p"],
        l1_test_probs=hur_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=hur_l2["va_p"],
        l1_val_p_worth=hur_l1["va_pw"],
        l1_val_mu_gain=hur_l1["va_mu"],
        l1_test_p_worth=hur_l1["te_pw"],
        l1_test_mu_gain=hur_l1["te_mu"],
        l2_val_p_worth=hur_l2["va_pw"],
        l2_val_mu_gain=hur_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "hurdle_huber_weight": huber_w,
            "hurdle_rank_weight": rank_w,
            "encoder_logit_jitter_std": jitter_std,
            "ltr_group_size": group_size,
            "ltr_n_perms": n_perms,
            "n_dense_features": n_dense_ref,
            "view": "S2-v4-Full2494",
        },
        out_dir=out_dir,
    )


def train_lgbm_v4_residual_bc(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s8: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v4_residual_bc",
) -> ModelResult:
    """Train Session 8 lgbm_v4_residual_bc strictly on View Residual (Block B + C, 0 Block A cols)."""
    from sklearn.metrics import log_loss as sk_log_loss
    from src.features.stage2_full2494_bridge import get_stage2_v4_fold_data

    eff_seed = int(s8.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds, _, _, eta_grid = _extract_lgbm_v4_params(s8, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s8.get("id_threshold", 713))
    n_res_ref = 0
    selected_etas: list[dict[str, float]] = []

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_res_ref
        g2ge = np.asarray(cache["global_to_ge"], dtype=np.int64)
        base_p_ge = np.asarray(cache["base_p_ge"], dtype=np.float64)
        base_mu_ge = np.asarray(cache["base_mu_ge"], dtype=np.float64)
        base_probs_ge = np.asarray(cache["base_probs_ge"], dtype=np.float64)
        base_p_te = np.asarray(cache["base_p_te"], dtype=np.float64)
        base_mu_te = np.asarray(cache["base_mu_te"], dtype=np.float64)
        base_probs_te = np.asarray(cache["base_probs_te"], dtype=np.float64)

        out: dict[str, list[np.ndarray]] = {
            "va_p": [],
            "va_pw": [],
            "va_mu": [],
            "te_p": [],
            "te_pw": [],
            "te_mu": [],
        }
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v4_fold_data(cache, k, view="residual")
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_r, x_va_r, x_te_r, r_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            if any(str(c).startswith(("enc_", "s2_enc_")) for c in r_cols):
                raise RuntimeError("View Residual must contain ZERO Block A columns.")
            n_res_ref = len(r_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            x_sub_tr = x_tr_r[sub_tr_pos]
            x_sub_va = x_tr_r[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            # Pure non-encoder B+C binary worth & Huber gain models fitted on full tr_idx
            clf_p = _fit_lgb_binary(
                x_sub_tr,
                (y_sub_tr > 1).astype(np.int64),
                sub_tr_w,
                x_sub_va,
                (y_sub_va > 1).astype(np.int64),
                base_params=base_params,
                early_stopping_rounds=early_stopping_rounds,
                seed=eff_seed + seed_off + k * 10 + 3,
            )
            g_sub_tr = (y_sub_tr.astype(np.float64) - 1.0) / 4.0
            g_sub_va = (y_sub_va.astype(np.float64) - 1.0) / 4.0
            reg_mu = lgb.LGBMRegressor(
                objective="huber", alpha=0.25, random_state=eff_seed + seed_off + k + 20, **base_params
            )
            if len(x_sub_va) >= 5:
                reg_mu.fit(
                    x_sub_tr,
                    g_sub_tr,
                    sample_weight=sub_tr_w,
                    eval_set=[(x_sub_va, g_sub_va)],
                    eval_metric="huber",
                    callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                )
            else:
                reg_mu.fit(x_sub_tr, g_sub_tr, sample_weight=sub_tr_w)

            # Tune blend weight eta_p, eta_mu strictly on inner_val (ge713)
            sub_va_ge = g2ge[tr_idx[sub_va_pos]]
            if np.any(sub_va_ge < 0):
                raise RuntimeError("inner_train_val_split sub_va_pos must be strictly id >= id_threshold.")
            bp_sub_va = base_p_ge[sub_va_ge]
            bm_sub_va = base_mu_ge[sub_va_ge]
            p_bc_sub_va = _predict_binary(clf_p, x_sub_va)
            mu_bc_sub_va = np.clip(np.asarray(reg_mu.predict(x_sub_va), dtype=np.float64), 0.0, 1.0)
            yw_sub_va = (y_sub_va > 1).astype(np.int64)

            best_eta_p = float(eta_grid[0])
            best_ll = float("inf")
            if len(x_sub_va) >= 5 and np.unique(yw_sub_va).size >= 2:
                for eta in eta_grid:
                    e = float(eta)
                    cand_p = np.clip((1.0 - e) * bp_sub_va + e * p_bc_sub_va, 1e-5, 1.0 - 1e-5)
                    ll = float(sk_log_loss(yw_sub_va, cand_p))
                    if ll < best_ll:
                        best_ll = ll
                        best_eta_p = e

            best_eta_mu = float(eta_grid[0])
            best_mse = float("inf")
            if len(x_sub_va) >= 5:
                for eta in eta_grid:
                    e = float(eta)
                    cand_mu = np.clip((1.0 - e) * bm_sub_va + e * mu_bc_sub_va, 0.0, 1.0)
                    mse = float(np.mean((cand_mu - g_sub_va) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_eta_mu = e

            if is_l1:
                selected_etas.append({"fold": float(k), "eta_p": best_eta_p, "eta_mu": best_eta_mu})

            va_ge = g2ge[va_idx]
            p_bc_va = _predict_binary(clf_p, x_va_r)
            mu_bc_va = np.clip(np.asarray(reg_mu.predict(x_va_r), dtype=np.float64), 0.0, 1.0)
            pw_va = np.clip((1.0 - best_eta_p) * base_p_ge[va_ge] + best_eta_p * p_bc_va, 1e-4, 1.0 - 1e-4)
            mu_va = np.clip((1.0 - best_eta_mu) * base_mu_ge[va_ge] + best_eta_mu * mu_bc_va, 0.0, 1.0)
            probs_va = _tilt_probs_to_target_p_and_mu(base_probs_ge[va_ge], pw_va, mu_va)

            out["va_p"].append(probs_va)
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1:
                p_bc_te = _predict_binary(clf_p, x_te_r)
                mu_bc_te = np.clip(np.asarray(reg_mu.predict(x_te_r), dtype=np.float64), 0.0, 1.0)
                pw_te = np.clip((1.0 - best_eta_p) * base_p_te + best_eta_p * p_bc_te, 1e-4, 1.0 - 1e-4)
                mu_te = np.clip((1.0 - best_eta_mu) * base_mu_te + best_eta_mu * mu_bc_te, 0.0, 1.0)
                probs_te = _tilt_probs_to_target_p_and_mu(base_probs_te, pw_te, mu_te)
                out["te_p"].append(probs_te)
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"session8:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    n_trials = int(s8.get("n_sim_trials", 1000))
    target_eval_n = int(s8.get("target_eval_n", 298))
    return save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v4",
        formulation="pure_bc_residual_blend_full2494",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va_p"],
        l1_test_probs=res_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va_p"],
        l1_val_p_worth=res_l1["va_pw"],
        l1_val_mu_gain=res_l1["va_mu"],
        l1_test_p_worth=res_l1["te_pw"],
        l1_test_mu_gain=res_l1["te_mu"],
        l2_val_p_worth=res_l2["va_pw"],
        l2_val_mu_gain=res_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "residual_eta_grid": eta_grid,
            "selected_etas_l1": selected_etas,
            "n_dense_features": n_res_ref,
            "view": "S2-v4-Residual-BC",
        },
        out_dir=out_dir,
    )


def run_session8_lgbm_v4_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session8.yaml",
    force_rebuild: bool = False,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 8 LightGBM v4 models (ordinal_full2494, hurdle_full2494, residual_bc)."""
    from src.features.stage2_full2494_bridge import (
        build_or_load_stage2_full2494_cache,
        load_session8_settings,
    )

    active_profile = profile or detect_hardware_profile()
    s8 = load_session8_settings(cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(s8["models_s8_dir"])

    stage2_l1 = build_or_load_stage2_full2494_cache(
        cfg=cfg, profile=active_profile, layer="layer1", config_path=config_path, force_rebuild=force_rebuild
    )
    stage2_l2 = build_or_load_stage2_full2494_cache(
        cfg=cfg, profile=active_profile, layer="layer2", config_path=config_path, force_rebuild=force_rebuild
    )

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=int(s8["id_threshold"]))

    res_ord = train_lgbm_v4_ordinal_full2494(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s8, out_dir=save_dir
    )
    res_hurdle = train_lgbm_v4_hurdle_full2494(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s8, out_dir=save_dir
    )
    res_res = train_lgbm_v4_residual_bc(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s8, out_dir=save_dir
    )
    return [res_ord, res_hurdle, res_res]

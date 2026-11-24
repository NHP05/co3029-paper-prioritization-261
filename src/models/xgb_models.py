"""Family 4: Conservative depth-wise XGBoost MultiClass and 4-threshold Ordinal models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.features.nested_oof_cache import build_or_load_nested_oof_cache, get_fold_dense_matrices
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_session2_settings,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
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


def _extract_xgb_params(s2: dict[str, Any], profile: RuntimeProfile) -> tuple[dict[str, Any], int]:
    hp = dict(s2.get("models", {}).get("xgb", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    base_params: dict[str, Any] = {
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_weight": float(hp.get("min_child_weight", 15)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.50)),
        "subsample": float(hp.get("subsample", 0.75)),
        "reg_alpha": float(hp.get("reg_alpha", 0.5)),
        "reg_lambda": float(hp.get("reg_lambda", 8.0)),
        "learning_rate": float(hp.get("learning_rate", 0.03)),
        "n_estimators": int(hp.get("n_estimators", 700)),
        "tree_method": str(hp.get("tree_method", "hist")),
        "device": str(profile.xgb_device),
        "n_jobs": int(profile.n_jobs),
    }
    return base_params, early_stopping_rounds


def _fit_xgb_with_fallback(
    clf_kwargs: dict[str, Any],
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    use_early_stop: bool,
) -> xgb.XGBClassifier:
    """Fit XGBClassifier with automatic CPU fallback if CUDA fails."""
    for dev in ([clf_kwargs.get("device", "cpu"), "cpu"] if clf_kwargs.get("device") == "cuda" else [clf_kwargs.get("device", "cpu")]):
        kw = dict(clf_kwargs)
        kw["device"] = dev
        try:
            clf = xgb.XGBClassifier(**kw)
            if use_early_stop and len(x_va) >= 5:
                clf.fit(x_tr, y_tr, sample_weight=w_tr, eval_set=[(x_va, y_va)], verbose=False)
            else:
                kw.pop("early_stopping_rounds", None)
                clf = xgb.XGBClassifier(**kw)
                clf.fit(x_tr, y_tr, sample_weight=w_tr, verbose=False)
            return clf
        except Exception as exc:
            if dev == "cuda":
                _LOGGER.warning("XGBoost CUDA failed (%s); falling back to CPU.", exc)
                continue
            raise
    raise RuntimeError("XGBoost fit failed unexpectedly.")


def train_xgb_multiclass(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s2: dict[str, Any],
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train and evaluate xgb_multiclass across Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s2.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds = _extract_xgb_params(s2, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            n_dense_ref = len(d_cols)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + k,
            )

            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]] - 1
            y_sub_va = y_all[tr_idx[sub_va_pos]] - 1

            clf = _fit_xgb_with_fallback(
                clf_kwargs={
                    **base_params,
                    "objective": "multi:softprob",
                    "num_class": 5,
                    "eval_metric": "mlogloss",
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_state": seed + k,
                },
                x_tr=x_sub_tr,
                y_tr=y_sub_tr,
                w_tr=sub_tr_w,
                x_va=x_sub_va,
                y_va=y_sub_va,
                use_early_stop=(np.unique(y_sub_va).size == 5),
            )
            p_va = np.clip(np.asarray(clf.predict_proba(x_va_d), dtype=np.float64), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            out["va"].append(p_va)
            if is_l1:
                p_te = np.clip(np.asarray(clf.predict_proba(x_te_d), dtype=np.float64), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                out["te"].append(p_te)
        return out

    with resource_monitor("family4:xgb_multiclass", logger=_LOGGER) as st:
        mc_l1 = _run_layer(cache_l1, is_l1=True)
        mc_l2 = _run_layer(cache_l2, is_l1=False)

    return save_all_oof_test_eval_helper(
        name="xgb_multiclass",
        family="xgb",
        formulation="multiclass_hist",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=mc_l1["va"],
        l1_test_probs=mc_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=mc_l2["va"],
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "n_dense_features": n_dense_ref,
        },
        out_dir=out_dir,
    )


def train_xgb_ordinal(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s2: dict[str, Any],
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train and evaluate xgb_ordinal (4-threshold binary:logistic) across Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s2.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds = _extract_xgb_params(s2, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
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
                        "random_state": seed + k * 10 + th,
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

    with resource_monitor("family4:xgb_ordinal", logger=_LOGGER) as st:
        ord_l1 = _run_layer(cache_l1, is_l1=True)
        ord_l2 = _run_layer(cache_l2, is_l1=False)

    return save_all_oof_test_eval_helper(
        name="xgb_ordinal",
        family="xgb",
        formulation="ordinal_4thresh_hist",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=ord_l1["va"],
        l1_test_probs=ord_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=ord_l2["va"],
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "n_dense_features": n_dense_ref,
        },
        out_dir=out_dir,
    )


def run_xgb_models(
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
    """Train and evaluate xgb_multiclass and xgb_ordinal across Layer 1 and Layer 2."""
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

    res_mc = train_xgb_multiclass(
        cfg, active_profile, train_df, cache_l1, cache_l2, s2,
        feature_mask=feature_mask, out_dir=save_dir,
    )
    res_ord = train_xgb_ordinal(
        cfg, active_profile, train_df, cache_l1, cache_l2, s2,
        feature_mask=feature_mask, out_dir=save_dir,
    )
    return [res_mc, res_ord]


def _load_session4_xgb_settings(cfg: ProjectConfig, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Session 4 YAML settings for XGBoost v2 models."""
    s4 = load_session2_settings(cfg, config_path=config_path or "configs/session4.yaml")
    raw = s4.get("raw", {}) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})
    root = Path(s4["project_root"])
    val = raw.get("models_s4_dir", paths_cfg.get("models_s4_dir", "artifacts/session4/models"))
    p = Path(str(val))
    s4["models_s4_dir"] = p if p.is_absolute() else (root / p)
    return s4


def _extract_xgb_v2_params(
    s4: dict[str, Any],
    profile: RuntimeProfile,
    *,
    min_child_weight_override: float | None = None,
) -> tuple[dict[str, Any], int]:
    hp = dict(s4.get("models", {}).get("xgb_v2", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 65))
    mcw = float(min_child_weight_override if min_child_weight_override is not None else hp.get("min_child_weight", 18))
    base_params: dict[str, Any] = {
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_weight": mcw,
        "colsample_bytree": float(hp.get("colsample_bytree", 0.45)),
        "subsample": float(hp.get("subsample", 0.75)),
        "reg_alpha": float(hp.get("reg_alpha", 1.0)),
        "reg_lambda": float(hp.get("reg_lambda", 10.0)),
        "learning_rate": float(hp.get("learning_rate", 0.03)),
        "n_estimators": int(hp.get("n_estimators", 800)),
        "tree_method": str(hp.get("tree_method", "hist")),
        "device": str(profile.xgb_device),
        "n_jobs": int(profile.n_jobs),
    }
    return base_params, early_stopping_rounds


def _group_order_counts_and_weights(
    venues: np.ndarray,
    years: np.ndarray,
    row_weights: np.ndarray,
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Sort rows by (venue, year) and return permutation, group sizes, and per-group weights."""
    keys = [f"{v}_{int(y)}" for v, y in zip(venues, years)]
    order = np.argsort(np.array(keys, dtype=object), kind="mergesort")
    sorted_keys = [keys[int(i)] for i in order]
    counts: list[int] = []
    grp_weights: list[float] = []
    prev = None
    cur_sum = 0.0
    cur_cnt = 0
    for pos, k in enumerate(sorted_keys):
        w_val = float(row_weights[int(order[pos])])
        if k == prev:
            counts[-1] += 1
            cur_sum += w_val
            cur_cnt += 1
        else:
            if prev is not None:
                grp_weights.append(cur_sum / max(1, cur_cnt))
            counts.append(1)
            prev = k
            cur_sum = w_val
            cur_cnt = 1
    if prev is not None:
        grp_weights.append(cur_sum / max(1, cur_cnt))
    return order.astype(np.int64), counts, np.asarray(grp_weights, dtype=np.float32)


def _fit_xgb_ranker_with_fallback(
    rank_kwargs: dict[str, Any],
    x_tr: np.ndarray,
    y_tr_rel: np.ndarray,
    grp_tr: list[int],
    grp_w_tr: np.ndarray,
    x_va: np.ndarray,
    y_va_rel: np.ndarray,
    grp_va: list[int],
    use_early_stop: bool,
) -> xgb.XGBRanker:
    """Fit XGBRanker with automatic CPU fallback if CUDA fails."""
    devs = [rank_kwargs.get("device", "cpu"), "cpu"] if rank_kwargs.get("device") == "cuda" else [rank_kwargs.get("device", "cpu")]
    for dev in devs:
        kw = dict(rank_kwargs)
        kw["device"] = dev
        try:
            if use_early_stop and len(x_va) >= 10 and len(grp_va) >= 1:
                ranker = xgb.XGBRanker(**kw)
                ranker.fit(
                    x_tr, y_tr_rel,
                    group=grp_tr,
                    sample_weight=grp_w_tr,
                    eval_set=[(x_va, y_va_rel)],
                    eval_group=[grp_va],
                    verbose=False,
                )
            else:
                kw.pop("early_stopping_rounds", None)
                ranker = xgb.XGBRanker(**kw)
                ranker.fit(x_tr, y_tr_rel, group=grp_tr, sample_weight=grp_w_tr, verbose=False)
            return ranker
        except Exception as exc:
            if dev == "cuda":
                _LOGGER.warning("XGBRanker CUDA failed (%s); falling back to CPU.", exc)
                continue
            raise
    raise RuntimeError("XGBRanker fit failed unexpectedly.")


def train_xgb_v2_ordinal(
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
    name: str = "xgb_v2_ordinal",
) -> ModelResult:
    """Train and evaluate Session 4 xgb_v2_ordinal (4-threshold on view_compact_dense)."""
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds = _extract_xgb_v2_params(
        s4, profile, min_child_weight_override=18.0
    )

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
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
                        "random_state": eff_seed + k * 10 + th,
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

    with resource_monitor(f"family6:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(cache_l1, is_l1=True)
        ord_l2 = _run_layer(cache_l2, is_l1=False)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v2",
        formulation="ordinal_4thresh_compact",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=ord_l1["va"],
        l1_test_probs=ord_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=ord_l2["va"],
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "n_dense_features": n_dense_ref,
        },
        out_dir=out_dir,
    )


def train_xgb_v2_multiclass(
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
    name: str = "xgb_v2_multiclass",
) -> ModelResult:
    """Train and evaluate Session 4 xgb_v2_multiclass (5-class on view_all_dense)."""
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds = _extract_xgb_v2_params(s4, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            n_dense_ref = len(d_cols)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=eff_seed + k,
            )

            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]] - 1
            y_sub_va = y_all[tr_idx[sub_va_pos]] - 1

            clf = _fit_xgb_with_fallback(
                clf_kwargs={
                    **base_params,
                    "objective": "multi:softprob",
                    "num_class": 5,
                    "eval_metric": "mlogloss",
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_state": eff_seed + k,
                },
                x_tr=x_sub_tr,
                y_tr=y_sub_tr,
                w_tr=sub_tr_w,
                x_va=x_sub_va,
                y_va=y_sub_va,
                use_early_stop=(np.unique(y_sub_va).size == 5),
            )
            p_va = np.clip(np.asarray(clf.predict_proba(x_va_d), dtype=np.float64), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            out["va"].append(p_va)
            if is_l1:
                p_te = np.clip(np.asarray(clf.predict_proba(x_te_d), dtype=np.float64), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                out["te"].append(p_te)
        return out

    with resource_monitor(f"family6:{name}", logger=_LOGGER) as st:
        mc_l1 = _run_layer(cache_l1, is_l1=True)
        mc_l2 = _run_layer(cache_l2, is_l1=False)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v2",
        formulation="multiclass_hist_all_dense",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=mc_l1["va"],
        l1_test_probs=mc_l1["te"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=mc_l2["va"],
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "n_dense_features": n_dense_ref,
        },
        out_dir=out_dir,
    )


def train_xgb_v2_rank_ndcg(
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
    name: str = "xgb_v2_rank_ndcg",
) -> ModelResult:
    """Train and evaluate Session 4 xgb_v2_rank_ndcg grouped by (venue, year)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression, Ridge

    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))
    base_params, early_stopping_rounds = _extract_xgb_v2_params(
        s4, profile, min_child_weight_override=18.0
    )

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

            tr_global = tr_idx[sub_tr_pos]
            va_global = tr_idx[sub_va_pos]
            ord_tr, grp_tr, grp_w_tr = _group_order_counts_and_weights(
                venues_all[tr_global], years_all[tr_global], sub_tr_w
            )
            sub_va_w = tr_w[sub_va_pos]
            ord_va, grp_va, _ = _group_order_counts_and_weights(
                venues_all[va_global], years_all[va_global], sub_va_w
            )

            rel_tr = (y_sub_tr[ord_tr] - 1).astype(np.int64)
            rel_va = (y_sub_va[ord_va] - 1).astype(np.int64)

            ranker = _fit_xgb_ranker_with_fallback(
                rank_kwargs={
                    **base_params,
                    "objective": "rank:ndcg",
                    "eval_metric": "ndcg@10",
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_state": eff_seed + k,
                },
                x_tr=x_sub_tr[ord_tr],
                y_tr_rel=rel_tr,
                grp_tr=grp_tr,
                grp_w_tr=grp_w_tr,
                x_va=x_sub_va[ord_va],
                y_va_rel=rel_va,
                grp_va=grp_va,
                use_early_stop=True,
            )

            use_val = len(x_sub_va) >= 20
            cal_x = x_sub_va if use_val else x_sub_tr
            cal_y = y_sub_va if use_val else y_sub_tr
            cal_scores = np.asarray(ranker.predict(cal_x), dtype=np.float64)
            cal_g = (cal_y.astype(np.float64) - 1.0) / 4.0

            s_va = np.asarray(ranker.predict(x_va_d), dtype=np.float64)
            s_te = np.asarray(ranker.predict(x_te_d), dtype=np.float64) if is_l1 else None

            if float(np.std(cal_scores)) > 1e-9:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_g)
                mu_va = np.clip(iso.predict(s_va), 0.0, 1.0)
                mu_te = np.clip(iso.predict(s_te), 0.0, 1.0) if s_te is not None else None
            else:
                rid = Ridge(alpha=1.0)
                rid.fit(cal_scores.reshape(-1, 1), cal_g)
                mu_va = np.clip(rid.predict(s_va.reshape(-1, 1)), 0.0, 1.0)
                mu_te = np.clip(rid.predict(s_te.reshape(-1, 1)), 0.0, 1.0) if s_te is not None else None

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if s_te is not None else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                yb = (cal_y > th).astype(np.int64)
                if np.unique(yb).size < 2 or float(np.std(cal_scores)) <= 1e-9:
                    const = float(np.mean(yb))
                    p_gt_va[:, col_i] = const
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = const
                else:
                    lr_cal = LogisticRegression(C=1.0, max_iter=500, random_state=eff_seed + k + th)
                    lr_cal.fit(cal_scores.reshape(-1, 1), yb)
                    p_gt_va[:, col_i] = lr_cal.predict_proba(s_va.reshape(-1, 1))[:, 1]
                    if p_gt_te is not None and s_te is not None:
                        p_gt_te[:, col_i] = lr_cal.predict_proba(s_te.reshape(-1, 1))[:, 1]

            probs_va = ordinal_gt_to_probs(p_gt_va)
            pw_va = np.clip(1.0 - probs_va[:, 0], 0.0, 1.0)
            out["va_p"].append(probs_va)
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1 and p_gt_te is not None and mu_te is not None:
                probs_te = ordinal_gt_to_probs(p_gt_te)
                pw_te = np.clip(1.0 - probs_te[:, 0], 0.0, 1.0)
                out["te_p"].append(probs_te)
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"family6:{name}", logger=_LOGGER) as st:
        rk_l1 = _run_layer(cache_l1, is_l1=True)
        rk_l2 = _run_layer(cache_l2, is_l1=False)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v2",
        formulation="rank_ndcg_isotonic_ordinal_compact",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=rk_l1["va_p"],
        l1_test_probs=rk_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=rk_l2["va_p"],
        l1_val_p_worth=rk_l1["va_pw"],
        l1_val_mu_gain=rk_l1["va_mu"],
        l1_test_p_worth=rk_l1["te_pw"],
        l1_test_mu_gain=rk_l1["te_mu"],
        l2_val_p_worth=rk_l2["va_pw"],
        l2_val_mu_gain=rk_l2["va_mu"],
        use_overrides=True,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "n_dense_features": n_dense_ref,
        },
        out_dir=out_dir,
    )


def run_session4_xgb_v2_models(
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
    """Train Session 4 Family 6 models (xgb_v2_ordinal, xgb_v2_multiclass, xgb_v2_rank_ndcg)."""
    from src.features.nested_oof_cache import (
        build_or_load_session3_nested_oof_cache,
        load_session3_feature_views,
    )

    active_profile = profile or detect_hardware_profile()
    s4 = _load_session4_xgb_settings(cfg)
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

    res_ord = train_xgb_v2_ordinal(
        cfg, active_profile, train_df, cache_l1, cache_l2, s4,
        feature_mask=compact_cols, seed=seed, out_dir=save_dir,
    )
    res_mc = train_xgb_v2_multiclass(
        cfg, active_profile, train_df, cache_l1, cache_l2, s4,
        feature_mask=all_cols, seed=seed, out_dir=save_dir,
    )
    res_rank = train_xgb_v2_rank_ndcg(
        cfg, active_profile, train_df, cache_l1, cache_l2, s4,
        feature_mask=compact_cols, seed=seed, out_dir=save_dir,
    )
    return [res_ord, res_mc, res_rank]


def _extract_xgb_v3_params(
    s6: dict[str, Any],
    profile: RuntimeProfile,
) -> tuple[dict[str, Any], int, bool]:
    """Extract Session 6 XGBoost v3 hyperparameters from configs/session6.yaml."""
    hp = dict(s6.get("models_s6", {}).get("xgb_v3", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    rank_ndcg_exp_gain = bool(hp.get("rank_ndcg_exp_gain", True))
    base_params: dict[str, Any] = {
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_weight": float(hp.get("min_child_weight", 20)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.45)),
        "subsample": float(hp.get("subsample", 0.75)),
        "reg_alpha": float(hp.get("reg_alpha", 1.0)),
        "reg_lambda": float(hp.get("reg_lambda", 12.0)),
        "learning_rate": float(hp.get("learning_rate", 0.025)),
        "n_estimators": int(hp.get("n_estimators", 800)),
        "tree_method": str(hp.get("tree_method", "hist")),
        "device": str(profile.xgb_device),
        "n_jobs": int(profile.n_jobs),
    }
    return base_params, early_stopping_rounds, rank_ndcg_exp_gain


def train_xgb_v3_ordinal_stack(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "xgb_v3_ordinal_stack",
) -> ModelResult:
    """Train Session 6 xgb_v3_ordinal_stack (4-threshold ordinal on View S2-Full)."""
    from src.features.stage2_stack_features import apply_encoder_logit_jitter, get_stage2_fold_views

    eff_seed = int(s6.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))
    jitter_std = float(s6.get("stage2_features", {}).get("encoder_logit_jitter_std", 0.04))
    base_params, early_stopping_rounds, _ = _extract_xgb_v3_params(s6, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s6.get("id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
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
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 31
            )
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
                        "random_state": eff_seed + seed_off + k * 10 + th,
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

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        ord_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v3",
        formulation="ordinal_4thresh_s2_full_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=ord_l1["va"],
        l1_test_probs=ord_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=ord_l2["va"],
        use_overrides=False,
        n_trials=int(s6.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s6.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "encoder_logit_jitter_std": jitter_std,
            "n_dense_features": n_dense_ref,
            "view": "S2-Full",
        },
        out_dir=out_dir,
    )


def train_xgb_v3_multiclass_stack(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "xgb_v3_multiclass_stack",
) -> ModelResult:
    """Train Session 6 xgb_v3_multiclass_stack (5-class multi:softprob on View S2-Full)."""
    from src.features.stage2_stack_features import apply_encoder_logit_jitter, get_stage2_fold_views

    eff_seed = int(s6.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))
    jitter_std = float(s6.get("stage2_features", {}).get("encoder_logit_jitter_std", 0.04))
    base_params, early_stopping_rounds, _ = _extract_xgb_v3_params(s6, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s6.get("id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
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
            y_sub_tr = y_all[tr_idx[sub_tr_pos]] - 1
            y_sub_va = y_all[tr_idx[sub_va_pos]] - 1

            clf = _fit_xgb_with_fallback(
                clf_kwargs={
                    **base_params,
                    "objective": "multi:softprob",
                    "num_class": 5,
                    "eval_metric": "mlogloss",
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_state": eff_seed + seed_off + k,
                },
                x_tr=x_sub_tr,
                y_tr=y_sub_tr,
                w_tr=sub_tr_w,
                x_va=x_sub_va,
                y_va=y_sub_va,
                use_early_stop=(np.unique(y_sub_va).size == 5),
            )
            p_va = np.clip(np.asarray(clf.predict_proba(x_va_d), dtype=np.float64), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            out["va"].append(p_va)
            if is_l1:
                p_te = np.clip(np.asarray(clf.predict_proba(x_te_d), dtype=np.float64), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                out["te"].append(p_te)
        return out

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        mc_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        mc_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v3",
        formulation="multiclass_softprob_s2_full_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=mc_l1["va"],
        l1_test_probs=mc_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=mc_l2["va"],
        use_overrides=False,
        n_trials=int(s6.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s6.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "encoder_logit_jitter_std": jitter_std,
            "n_dense_features": n_dense_ref,
            "view": "S2-Full",
        },
        out_dir=out_dir,
    )


def train_xgb_v3_298rank_ndcg(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s6: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "xgb_v3_298rank_ndcg",
) -> ModelResult:
    """Train Session 6 xgb_v3_298rank_ndcg (XGBRanker rank:ndcg with stratified 298 groups)."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
    from src.features.stage2_stack_features import (
        apply_encoder_logit_jitter,
        build_stratified_298_groups,
        compute_group_weights_from_counts,
        get_stage2_fold_views,
    )

    eff_seed = int(s6.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))
    jitter_std = float(s6.get("stage2_features", {}).get("encoder_logit_jitter_std", 0.04))
    ltr_cfg = dict(s6.get("ltr_298", {}) or {})
    group_size = int(ltr_cfg.get("group_size", 298))
    n_perms = int(ltr_cfg.get("n_perms", 3))
    eval_at = [int(e) for e in ltr_cfg.get("eval_at", [50, 100, 180])]
    rank_eval_metric = f"ndcg@{max(eval_at)}" if eval_at else "ndcg@180"
    base_params, early_stopping_rounds, rank_ndcg_exp_gain = _extract_xgb_v3_params(s6, profile)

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
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 41
            )
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            tr_global = tr_idx[sub_tr_pos]
            va_global = tr_idx[sub_va_pos]
            idx_tr_r, y_tr_r, w_tr_r, grp_tr_r = build_stratified_298_groups(
                venues_all[tr_global],
                y_sub_tr,
                sub_tr_w,
                group_size=group_size,
                n_perms=n_perms,
                seed=eff_seed + seed_off + k + 200,
            )
            grp_w_tr = compute_group_weights_from_counts(w_tr_r, grp_tr_r)

            idx_va_r, y_va_r, _, grp_va_r = build_stratified_298_groups(
                venues_all[va_global],
                y_sub_va,
                tr_w[sub_va_pos],
                group_size=group_size,
                n_perms=n_perms,
                seed=eff_seed + seed_off + k + 300,
            )

            rel_tr = (y_tr_r - 1).astype(np.int64)
            rel_va = (y_va_r - 1).astype(np.int64)

            ranker = _fit_xgb_ranker_with_fallback(
                rank_kwargs={
                    **base_params,
                    "objective": "rank:ndcg",
                    "eval_metric": rank_eval_metric,
                    "ndcg_exp_gain": rank_ndcg_exp_gain,
                    "lambdarank_num_pair_per_sample": 32,
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_state": eff_seed + seed_off + k,
                },
                x_tr=x_sub_tr[idx_tr_r],
                y_tr_rel=rel_tr,
                grp_tr=grp_tr_r,
                grp_w_tr=grp_w_tr,
                x_va=x_sub_va[idx_va_r],
                y_va_rel=rel_va,
                grp_va=grp_va_r,
                use_early_stop=True,
            )

            use_val = len(x_sub_va) >= 20
            cal_x = x_sub_va if use_val else x_sub_tr
            cal_y = y_sub_va if use_val else y_sub_tr
            cal_scores = np.asarray(ranker.predict(cal_x), dtype=np.float64)
            cal_g = (cal_y.astype(np.float64) - 1.0) / 4.0

            s_va = np.asarray(ranker.predict(x_va_d), dtype=np.float64)
            s_te = np.asarray(ranker.predict(x_te_d), dtype=np.float64) if is_l1 else None

            if float(np.std(cal_scores)) > 1e-9:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(cal_scores, cal_g)
                iso_va = np.clip(iso.predict(s_va), 0.0, 1.0)
                iso_te = np.clip(iso.predict(s_te), 0.0, 1.0) if s_te is not None else None
            else:
                rid = Ridge(alpha=1.0)
                rid.fit(cal_scores.reshape(-1, 1), cal_g)
                iso_va = np.clip(rid.predict(s_va.reshape(-1, 1)), 0.0, 1.0)
                iso_te = np.clip(rid.predict(s_te.reshape(-1, 1)), 0.0, 1.0) if s_te is not None else None

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_d.shape[0], 4), dtype=np.float64) if s_te is not None else None
            has_var = float(np.std(cal_scores)) > 1e-9
            if has_var:
                sc_cal = StandardScaler().fit(cal_scores.reshape(-1, 1))
                cal_z = sc_cal.transform(cal_scores.reshape(-1, 1))
                va_z = sc_cal.transform(s_va.reshape(-1, 1))
                te_z = sc_cal.transform(s_te.reshape(-1, 1)) if s_te is not None else None
            else:
                cal_z = cal_scores.reshape(-1, 1)
                va_z = s_va.reshape(-1, 1)
                te_z = s_te.reshape(-1, 1) if s_te is not None else None

            for col_i, th in enumerate((1, 2, 3, 4)):
                yb = (cal_y > th).astype(np.int64)
                if np.unique(yb).size < 2 or not has_var:
                    const = float(np.mean(yb))
                    p_gt_va[:, col_i] = const
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = const
                else:
                    lr_cal = LogisticRegression(C=2.0, max_iter=500, random_state=eff_seed + seed_off + k + th)
                    lr_cal.fit(cal_z, yb)
                    p_gt_va[:, col_i] = lr_cal.predict_proba(va_z)[:, 1]
                    if p_gt_te is not None and te_z is not None:
                        p_gt_te[:, col_i] = lr_cal.predict_proba(te_z)[:, 1]

            gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
            probs_va = ordinal_gt_to_probs(p_gt_va)
            pw_va = np.clip(1.0 - probs_va[:, 0], 0.0, 1.0)
            mu_va = np.clip(0.5 * iso_va + 0.5 * (probs_va @ gains), 0.0, 1.0)
            out["va_p"].append(probs_va)
            out["va_pw"].append(pw_va)
            out["va_mu"].append(mu_va)

            if is_l1 and p_gt_te is not None and iso_te is not None:
                probs_te = ordinal_gt_to_probs(p_gt_te)
                pw_te = np.clip(1.0 - probs_te[:, 0], 0.0, 1.0)
                mu_te = np.clip(0.5 * iso_te + 0.5 * (probs_te @ gains), 0.0, 1.0)
                out["te_p"].append(probs_te)
                out["te_pw"].append(pw_te)
                out["te_mu"].append(mu_te)
        return out

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        rk_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        rk_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v3",
        formulation="rank_ndcg_298stratified_isotonic_s2_full",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=rk_l1["va_p"],
        l1_test_probs=rk_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=rk_l2["va_p"],
        l1_val_p_worth=rk_l1["va_pw"],
        l1_val_mu_gain=rk_l1["va_mu"],
        l1_test_p_worth=rk_l1["te_pw"],
        l1_test_mu_gain=rk_l1["te_mu"],
        l2_val_p_worth=rk_l2["va_pw"],
        l2_val_mu_gain=rk_l2["va_mu"],
        use_overrides=True,
        n_trials=int(s6.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s6.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "rank_ndcg_exp_gain": rank_ndcg_exp_gain,
            "encoder_logit_jitter_std": jitter_std,
            "ltr_group_size": group_size,
            "ltr_n_perms": n_perms,
            "n_dense_features": n_dense_ref,
            "view": "S2-Full",
        },
        out_dir=out_dir,
    )


def run_session6_xgb_v3_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session6.yaml",
    force_rebuild: bool = False,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 6 XGBoost v3 models (ordinal_stack, multiclass_stack, 298rank_ndcg)."""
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

    res_ord = train_xgb_v3_ordinal_stack(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s6, out_dir=save_dir
    )
    res_mc = train_xgb_v3_multiclass_stack(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s6, out_dir=save_dir
    )
    res_rank = train_xgb_v3_298rank_ndcg(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s6, out_dir=save_dir
    )
    return [res_ord, res_mc, res_rank]


def _extract_xgb_v4_params(
    s8: dict[str, Any],
    profile: RuntimeProfile,
) -> tuple[dict[str, Any], int]:
    """Extract Session 8 XGBoost v4 hyperparameters from configs/session8.yaml."""
    hp = dict(s8.get("models_s8", {}).get("xgb_v4", {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    base_params: dict[str, Any] = {
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_weight": float(hp.get("min_child_weight", 20)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.45)),
        "subsample": float(hp.get("subsample", 0.75)),
        "reg_alpha": float(hp.get("reg_alpha", 1.0)),
        "reg_lambda": float(hp.get("reg_lambda", 12.0)),
        "learning_rate": float(hp.get("learning_rate", 0.025)),
        "n_estimators": int(hp.get("n_estimators", 900)),
        "tree_method": str(hp.get("tree_method", "hist")),
        "device": str(profile.xgb_device),
        "n_jobs": int(profile.n_jobs),
    }
    return base_params, early_stopping_rounds


def train_xgb_v4_ordinal_full2494(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s8: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "xgb_v4_ordinal_full2494",
) -> ModelResult:
    """Train Session 8 xgb_v4_ordinal_full2494 (4-threshold ordinal on View Full)."""
    from src.features.stage2_full2494_bridge import get_stage2_v4_fold_data
    from src.features.stage2_stack_features import apply_encoder_logit_jitter

    eff_seed = int(s8.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))
    jitter_std = float(s8.get("stage2_v4", {}).get("encoder_logit_jitter_std", 0.04))
    base_params, early_stopping_rounds = _extract_xgb_v4_params(s8, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s8.get("id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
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
                x_tr_d[sub_tr_pos], d_cols, std=jitter_std, seed=eff_seed + seed_off + k * 31
            )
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
                        "random_state": eff_seed + seed_off + k * 10 + th,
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

    with resource_monitor(f"session8:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        ord_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v4",
        formulation="ordinal_4thresh_full2494_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=ord_l1["va"],
        l1_test_probs=ord_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=ord_l2["va"],
        use_overrides=False,
        n_trials=int(s8.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s8.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "encoder_logit_jitter_std": jitter_std,
            "n_dense_features": n_dense_ref,
            "view": "S2-v4-Full2494",
        },
        out_dir=out_dir,
    )


def train_xgb_v4_multiclass_full2494(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s8: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "xgb_v4_multiclass_full2494",
) -> ModelResult:
    """Train Session 8 xgb_v4_multiclass_full2494 (5-class multi:softprob on View Full)."""
    from src.features.stage2_full2494_bridge import get_stage2_v4_fold_data
    from src.features.stage2_stack_features import apply_encoder_logit_jitter

    eff_seed = int(s8.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))
    jitter_std = float(s8.get("stage2_v4", {}).get("encoder_logit_jitter_std", 0.04))
    base_params, early_stopping_rounds = _extract_xgb_v4_params(s8, profile)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s8.get("id_threshold", 713))
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v4_fold_data(cache, k, view="full")
            tr_idx = fd["train_idx"]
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
            y_sub_tr = y_all[tr_idx[sub_tr_pos]] - 1
            y_sub_va = y_all[tr_idx[sub_va_pos]] - 1

            clf = _fit_xgb_with_fallback(
                clf_kwargs={
                    **base_params,
                    "objective": "multi:softprob",
                    "num_class": 5,
                    "eval_metric": "mlogloss",
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_state": eff_seed + seed_off + k,
                },
                x_tr=x_sub_tr,
                y_tr=y_sub_tr,
                w_tr=sub_tr_w,
                x_va=x_sub_va,
                y_va=y_sub_va,
                use_early_stop=(np.unique(y_sub_va).size == 5),
            )
            p_va = np.clip(np.asarray(clf.predict_proba(x_va_d), dtype=np.float64), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            out["va"].append(p_va)
            if is_l1:
                p_te = np.clip(np.asarray(clf.predict_proba(x_te_d), dtype=np.float64), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                out["te"].append(p_te)
        return out

    with resource_monitor(f"session8:{name}", logger=_LOGGER) as st:
        mc_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        mc_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    return save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v4",
        formulation="multiclass_softprob_full2494_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=mc_l1["va"],
        l1_test_probs=mc_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=mc_l2["va"],
        use_overrides=False,
        n_trials=int(s8.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s8.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "encoder_logit_jitter_std": jitter_std,
            "n_dense_features": n_dense_ref,
            "view": "S2-v4-Full2494",
        },
        out_dir=out_dir,
    )


def run_session8_xgb_v4_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session8.yaml",
    force_rebuild: bool = False,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 8 XGBoost v4 models (ordinal_full2494, multiclass_full2494)."""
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

    res_ord = train_xgb_v4_ordinal_full2494(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s8, out_dir=save_dir
    )
    res_mc = train_xgb_v4_multiclass_full2494(
        cfg, active_profile, train_df, stage2_l1, stage2_l2, s8, out_dir=save_dir
    )
    return [res_ord, res_mc]

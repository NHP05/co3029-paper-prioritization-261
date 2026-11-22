"""Family 6: Random Forest and ExtraTrees bagging models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from src.features.nested_oof_cache import get_fold_dense_matrices
from src.models.base import (
    ModelResult,
    load_session2_settings,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
)
from src.utils.hardware_runtime import RuntimeProfile, resource_monitor
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def _resolve_train_df(cfg: Any, train_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load cleaned training DataFrame from Session 1 cache or raw data."""
    if train_df is not None:
        return train_df
    s1_candidates = [
        Path(getattr(cfg, "artifacts_dir", cfg.project_root / "artifacts" / "session1")),
        cfg.project_root / "artifacts" / "session1",
    ]
    for p in s1_candidates:
        pq = p / "train_clean.parquet"
        if pq.exists():
            return pd.read_parquet(pq)
    raw_tr, _, _ = load_raw_datasets(cfg)
    return clean_dataframe(raw_tr, is_train=True, id_threshold=int(getattr(cfg, "id_threshold", 713)))


def _sanitize_dense(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure finite float32 arrays for tree ensemble fitting and inference."""
    return (
        np.nan_to_num(np.asarray(X_tr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(np.asarray(X_va, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(np.asarray(X_te, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
    )


def _predict_extratrees_ordinal_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    *,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: str | float,
    n_jobs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 4 binary ExtraTrees classifiers (y > 1..4) and convert to 5-class probs."""
    p_gt_va = np.empty((X_va.shape[0], 4), dtype=np.float64)
    p_gt_te = np.empty((X_te.shape[0], 4), dtype=np.float64)

    for th in (1, 2, 3, 4):
        y_bin = (y_tr > th).astype(np.int64)
        if len(np.unique(y_bin)) < 2:
            const_p = float(y_bin[0]) if len(y_bin) > 0 else 0.5
            p_gt_va[:, th - 1] = const_p
            p_gt_te[:, th - 1] = const_p
            continue

        clf = ExtraTreesClassifier(
            n_estimators=int(n_estimators),
            max_depth=max_depth,
            min_samples_leaf=int(min_samples_leaf),
            max_features=max_features,
            n_jobs=int(n_jobs),
            random_state=int(seed) + th,
        )
        clf.fit(X_tr, y_bin, sample_weight=w_tr)
        pos_col = int(np.where(clf.classes_ == 1)[0][0])
        p_gt_va[:, th - 1] = clf.predict_proba(X_va)[:, pos_col]
        p_gt_te[:, th - 1] = clf.predict_proba(X_te)[:, pos_col]

    return ordinal_gt_to_probs(p_gt_va), ordinal_gt_to_probs(p_gt_te)


def _align_5class_probs(raw_probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Map RandomForest predict_proba columns onto labels {1, 2, 3, 4, 5} safely."""
    out = np.full((raw_probs.shape[0], 5), 1e-6, dtype=np.float64)
    for idx, cls in enumerate(classes):
        cls_int = int(cls)
        if 1 <= cls_int <= 5:
            out[:, cls_int - 1] = raw_probs[:, idx]
    out = np.clip(out, 1e-6, None)
    out /= np.sum(out, axis=1, keepdims=True)
    return out


def _predict_rf_multiclass_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    *,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: str | float,
    n_jobs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 5-class RandomForestClassifier and return aligned probability matrices."""
    clf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        n_jobs=int(n_jobs),
        random_state=int(seed),
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    va_probs = _align_5class_probs(clf.predict_proba(X_va), clf.classes_)
    te_probs = _align_5class_probs(clf.predict_proba(X_te), clf.classes_)
    return va_probs, te_probs


def _run_bagging_layer(
    cache: dict[str, Any],
    y_all: np.ndarray,
    fold_fn: Any,
    *,
    feature_mask: np.ndarray | list[int] | list[str] | None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    """Run bagging fold_fn across all outer folds in nested OOF cache."""
    folds = cache["folds"]
    val_idx_list: list[np.ndarray] = []
    val_probs_list: list[np.ndarray] = []
    test_probs_list: list[np.ndarray] = []
    n_features_used = 0

    for fold_k, fold in enumerate(folds):
        tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
        va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
        w_tr = np.asarray(fold["train_weights"], dtype=np.float32)

        X_tr, X_va, X_te, feat_names = get_fold_dense_matrices(cache, fold_k, feature_mask=feature_mask)
        n_features_used = len(feat_names)
        X_tr_c, X_va_c, X_te_c = _sanitize_dense(X_tr, X_va, X_te)
        va_probs, te_probs = fold_fn(
            X_tr_c,
            y_all[tr_idx],
            w_tr,
            X_va_c,
            X_te_c,
            fold_k,
        )
        val_idx_list.append(va_idx)
        val_probs_list.append(va_probs)
        test_probs_list.append(te_probs)

    return val_idx_list, val_probs_list, test_probs_list, n_features_used


def run_extratrees_ordinal(
    cfg: Any,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    min_samples_leaf: int | None = None,
    max_features: str | float | None = None,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "extratrees_ordinal",
) -> ModelResult:
    """Train and evaluate 4-threshold ExtraTrees Ordinal across Layer 1 and Layer 2."""
    s2 = load_session2_settings(cfg)
    bag_cfg = dict(s2["models"].get("bagging", {}) or {})
    eff_n_est = int(bag_cfg.get("n_estimators", 400) if n_estimators is None else n_estimators)
    eff_depth = bag_cfg.get("max_depth", 12) if max_depth is None else max_depth
    eff_min_leaf = int(bag_cfg.get("min_samples_leaf", 5) if min_samples_leaf is None else min_samples_leaf)
    eff_max_feat = bag_cfg.get("max_features", "sqrt") if max_features is None else max_features

    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    save_dir = (out_dir or s2["models_dir"]) if save else None

    df_tr = _resolve_train_df(cfg, train_df)
    y_all = df_tr["Label"].to_numpy(dtype=np.int64)

    with resource_monitor(f"train:{name}", logger=_LOGGER) as st:
        def _fold_fn(X_tr, y_tr, w_tr, X_va, X_te, fold_k):
            return _predict_extratrees_ordinal_fold(
                X_tr,
                y_tr,
                w_tr,
                X_va,
                X_te,
                n_estimators=eff_n_est,
                max_depth=eff_depth,
                min_samples_leaf=eff_min_leaf,
                max_features=eff_max_feat,
                n_jobs=profile.n_jobs,
                seed=eff_seed + fold_k * 10,
            )

        l1_va_idx, l1_va_probs, l1_te_probs, n_feats = _run_bagging_layer(
            cache_l1, y_all, _fold_fn, feature_mask=feature_mask
        )
        l2_va_idx, l2_va_probs, _, _ = _run_bagging_layer(
            cache_l2, y_all, _fold_fn, feature_mask=feature_mask
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="bagging",
        formulation="4_threshold_ordinal_extratrees",
        train_df=df_tr,
        id_threshold=id_threshold,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "n_estimators": eff_n_est,
            "max_depth": eff_depth,
            "min_samples_leaf": eff_min_leaf,
            "max_features": str(eff_max_feat),
            "n_jobs": int(profile.n_jobs),
            "seed": eff_seed,
            "n_features": n_feats,
            "w_lt713": float(cache_l1.get("w_lt713", 0.5)),
            "dup_weight": float(cache_l1.get("dup_weight", 1.0)),
        },
        out_dir=save_dir,
    )


def run_rf_multiclass(
    cfg: Any,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    n_estimators: int | None = None,
    max_depth: int | None = None,
    min_samples_leaf: int | None = None,
    max_features: str | float | None = None,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "rf_multiclass",
) -> ModelResult:
    """Train and evaluate 5-class RandomForestClassifier across Layer 1 and Layer 2."""
    s2 = load_session2_settings(cfg)
    bag_cfg = dict(s2["models"].get("bagging", {}) or {})
    eff_n_est = int(bag_cfg.get("n_estimators", 400) if n_estimators is None else n_estimators)
    eff_depth = bag_cfg.get("max_depth", 12) if max_depth is None else max_depth
    eff_min_leaf = int(bag_cfg.get("min_samples_leaf", 5) if min_samples_leaf is None else min_samples_leaf)
    eff_max_feat = bag_cfg.get("max_features", "sqrt") if max_features is None else max_features

    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    save_dir = (out_dir or s2["models_dir"]) if save else None

    df_tr = _resolve_train_df(cfg, train_df)
    y_all = df_tr["Label"].to_numpy(dtype=np.int64)

    with resource_monitor(f"train:{name}", logger=_LOGGER) as st:
        def _fold_fn(X_tr, y_tr, w_tr, X_va, X_te, fold_k):
            return _predict_rf_multiclass_fold(
                X_tr,
                y_tr,
                w_tr,
                X_va,
                X_te,
                n_estimators=eff_n_est,
                max_depth=eff_depth,
                min_samples_leaf=eff_min_leaf,
                max_features=eff_max_feat,
                n_jobs=profile.n_jobs,
                seed=eff_seed + fold_k * 10,
            )

        l1_va_idx, l1_va_probs, l1_te_probs, n_feats = _run_bagging_layer(
            cache_l1, y_all, _fold_fn, feature_mask=feature_mask
        )
        l2_va_idx, l2_va_probs, _, _ = _run_bagging_layer(
            cache_l2, y_all, _fold_fn, feature_mask=feature_mask
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="bagging",
        formulation="5_class_random_forest",
        train_df=df_tr,
        id_threshold=id_threshold,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "n_estimators": eff_n_est,
            "max_depth": eff_depth,
            "min_samples_leaf": eff_min_leaf,
            "max_features": str(eff_max_feat),
            "n_jobs": int(profile.n_jobs),
            "seed": eff_seed,
            "n_features": n_feats,
            "w_lt713": float(cache_l1.get("w_lt713", 0.5)),
            "dup_weight": float(cache_l1.get("dup_weight", 1.0)),
        },
        out_dir=save_dir,
    )


def train_bagging_models(
    cfg: Any,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    seed: int | None = None,
) -> list[ModelResult]:
    """Train both Family 6 models (extratrees_ordinal and rf_multiclass)."""
    df_tr = _resolve_train_df(cfg, train_df)
    et_res = run_extratrees_ordinal(
        cfg, profile, cache_l1, cache_l2, train_df=df_tr, seed=seed, out_dir=out_dir, save=save
    )
    rf_res = run_rf_multiclass(
        cfg, profile, cache_l1, cache_l2, train_df=df_tr, seed=seed, out_dir=out_dir, save=save
    )
    return [et_res, rf_res]


def _load_session4_bagging_settings(cfg: Any, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Session 4 YAML settings for Bagging v2 models."""
    s4 = load_session2_settings(cfg, config_path=config_path or "configs/session4.yaml")
    raw = s4.get("raw", {}) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})
    root = Path(s4["project_root"])
    val = raw.get("models_s4_dir", paths_cfg.get("models_s4_dir", "artifacts/session4/models"))
    p = Path(str(val))
    s4["models_s4_dir"] = p if p.is_absolute() else (root / p)
    return s4


def prune_unlabeled_collinear_columns(
    cache: dict[str, Any],
    candidate_cols: list[str],
    corr_threshold: float = 0.96,
) -> list[str]:
    """Deterministically prune high-collinearity unlabeled columns strictly without labels."""
    unlab_cols = [str(c) for c in cache["unlabeled_cols"]]
    unlab_idx_map = {c: i for i, c in enumerate(unlab_cols)}
    cand_unlab = [c for c in candidate_cols if c in unlab_idx_map]
    if len(cand_unlab) <= 1:
        return list(candidate_cols)

    sel_u_idx = [unlab_idx_map[c] for c in cand_unlab]
    x_parts = [np.asarray(cache["X_unlabeled_tr"], dtype=np.float64)[:, sel_u_idx]]
    if "X_unlabeled_te" in cache and cache["X_unlabeled_te"] is not None:
        x_parts.append(np.asarray(cache["X_unlabeled_te"], dtype=np.float64)[:, sel_u_idx])
    X_u = np.nan_to_num(np.vstack(x_parts), nan=0.0, posinf=0.0, neginf=0.0)

    std = np.std(X_u, axis=0)
    active_pos = np.flatnonzero(std > 1e-12)
    dropped_set: set[str] = {
        cand_unlab[int(i)] for i in range(len(cand_unlab)) if std[i] <= 1e-12
    }

    if len(active_pos) > 1:
        corr = np.corrcoef(X_u[:, active_pos], rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 0.0)
        kept_pos: list[int] = []
        for pos_i, orig_i in enumerate(active_pos):
            if any(abs(float(corr[pos_i, kp])) > float(corr_threshold) for kp in kept_pos):
                dropped_set.add(cand_unlab[int(orig_i)])
            else:
                kept_pos.append(pos_i)

    return [c for c in candidate_cols if c not in dropped_set]


def run_session4_bagging_v2_models(
    cfg: Any,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    *,
    train_df: pd.DataFrame | None = None,
    corr_threshold: float = 0.96,
    out_dir: Path | None = None,
    save: bool = True,
    seed: int | None = None,
) -> list[ModelResult]:
    """Train Session 4 Family 8 models (extratrees_v2_ordinal and rf_v2_multiclass)."""
    from src.features.nested_oof_cache import (
        build_or_load_session3_nested_oof_cache,
        load_session3_feature_views,
    )
    from src.utils.hardware_runtime import detect_hardware_profile

    active_profile = profile or detect_hardware_profile()
    s4 = _load_session4_bagging_settings(cfg)
    eff_w_lt713 = float(s4.get("w_lt713", 0.75))
    eff_dup_w = float(s4.get("dup_weight", 0.5))
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    save_dir = (Path(out_dir) if out_dir is not None else Path(s4["models_s4_dir"])) if save else None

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
    pruned_cols = prune_unlabeled_collinear_columns(
        cache_l1, compact_cols, corr_threshold=float(corr_threshold)
    )
    df_tr = _resolve_train_df(cfg, train_df)
    y_all = df_tr["Label"].to_numpy(dtype=np.int64)

    with resource_monitor("train:extratrees_v2_ordinal", logger=_LOGGER) as st_et:
        def _et_fold_fn(X_tr, y_tr, w_tr, X_va, X_te, fold_k):
            return _predict_extratrees_ordinal_fold(
                X_tr, y_tr, w_tr, X_va, X_te,
                n_estimators=400, max_depth=14, min_samples_leaf=5,
                max_features="sqrt", n_jobs=active_profile.n_jobs,
                seed=eff_seed + fold_k * 10,
            )

        et_l1_va_i, et_l1_va_p, et_l1_te_p, n_feats = _run_bagging_layer(
            cache_l1, y_all, _et_fold_fn, feature_mask=pruned_cols
        )
        et_l2_va_i, et_l2_va_p, _, _ = _run_bagging_layer(
            cache_l2, y_all, _et_fold_fn, feature_mask=pruned_cols
        )

    et_res = save_all_oof_test_eval_helper(
        name="extratrees_v2_ordinal",
        family="bagging_v2",
        formulation="4_threshold_ordinal_extratrees_pruned",
        train_df=df_tr,
        id_threshold=id_threshold,
        l1_val_idx=et_l1_va_i,
        l1_val_probs=et_l1_va_p,
        l1_test_probs=et_l1_te_p,
        l2_val_idx=et_l2_va_i,
        l2_val_probs=et_l2_va_p,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_et["wall_seconds"]),
        peak_rss_mb=float(st_et["rss_peak_mb"]),
        params={
            "n_estimators": 400,
            "max_depth": 14,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "corr_threshold": float(corr_threshold),
            "n_features": n_feats,
            "n_dropped_unlabeled": len(compact_cols) - len(pruned_cols),
            "w_lt713": float(cache_l1.get("w_lt713", eff_w_lt713)),
            "dup_weight": float(cache_l1.get("dup_weight", eff_dup_w)),
        },
        out_dir=save_dir,
    )

    with resource_monitor("train:rf_v2_multiclass", logger=_LOGGER) as st_rf:
        def _rf_fold_fn(X_tr, y_tr, w_tr, X_va, X_te, fold_k):
            return _predict_rf_multiclass_fold(
                X_tr, y_tr, w_tr, X_va, X_te,
                n_estimators=400, max_depth=12, min_samples_leaf=5,
                max_features="sqrt", n_jobs=active_profile.n_jobs,
                seed=eff_seed + fold_k * 10,
            )

        rf_l1_va_i, rf_l1_va_p, rf_l1_te_p, _ = _run_bagging_layer(
            cache_l1, y_all, _rf_fold_fn, feature_mask=pruned_cols
        )
        rf_l2_va_i, rf_l2_va_p, _, _ = _run_bagging_layer(
            cache_l2, y_all, _rf_fold_fn, feature_mask=pruned_cols
        )

    rf_res = save_all_oof_test_eval_helper(
        name="rf_v2_multiclass",
        family="bagging_v2",
        formulation="5_class_random_forest_pruned",
        train_df=df_tr,
        id_threshold=id_threshold,
        l1_val_idx=rf_l1_va_i,
        l1_val_probs=rf_l1_va_p,
        l1_test_probs=rf_l1_te_p,
        l2_val_idx=rf_l2_va_i,
        l2_val_probs=rf_l2_va_p,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_rf["wall_seconds"]),
        peak_rss_mb=float(st_rf["rss_peak_mb"]),
        params={
            "n_estimators": 400,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "corr_threshold": float(corr_threshold),
            "n_features": n_feats,
            "n_dropped_unlabeled": len(compact_cols) - len(pruned_cols),
            "w_lt713": float(cache_l1.get("w_lt713", eff_w_lt713)),
            "dup_weight": float(cache_l1.get("dup_weight", eff_dup_w)),
        },
        out_dir=save_dir,
    )

    return [et_res, rf_res]

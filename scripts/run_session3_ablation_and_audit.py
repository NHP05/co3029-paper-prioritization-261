"""Session 3 Gate 3 Pipeline: 9-Pillar Ablation, Multi-Field Sparse Evaluation, Calibration Fix & Prior-Shift Audit."""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message=".*eval_set.*")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features.doi_forensics import build_doi_forensic_features
from src.features.nested_oof_cache import (
    build_or_load_session3_nested_oof_cache,
    get_fold_dense_matrices,
    load_session3_feature_views,
)
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    inner_train_val_split,
    load_model_result,
    load_session2_settings,
    ordinal_gt_to_probs,
    probs_to_p_worth_and_mu,
    save_all_oof_test_eval_helper,
)
from src.models.baseline_linear import SparseOrdinalLinearBaseline
from src.models.sparse_linear import (
    SESSION3_SPARSE_BLOCK_NAMES,
    build_session2_sparse_matrices,
    evaluate_multifield_sparse_linear,
)
from src.optimization.blending import (
    DirichletSimplexBlender,
    evaluate_layer2_ensemble,
    evaluate_nested_meta_cv,
)
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature,
    compute_train_test_prior_shift_audit,
)
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile, set_global_determinism
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _evaluate_dense_ord_logreg_view(
    view_name: str,
    feature_cols: list[str],
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    cfg: Any,
    c_grid: tuple[float, ...] = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.025),
    n_trials: int = 1000,
) -> tuple[ModelResult, float]:
    """Tune C on repeat-0 inner splits and evaluate 4-threshold Ordinal LogReg on L1 & L2."""
    seed = int(getattr(cfg, "seed", 42))
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= id_thresh

    # Fast C selection on repeat-0 (first 5 folds)
    rep0_folds = [f for f in cache_l1["folds"] if int(f["repeat_idx"]) == 0][:5]
    best_c = float(c_grid[0])
    best_score = -1.0
    best_ll = float("inf")

    ge_indices = np.flatnonzero(ge_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    n_ge = len(ge_indices)
    y_ge = y_all[ge_indices]
    ids_ge = ids_all[ge_indices]
    fzm_ge = train_df["is_non_paper_header"].to_numpy()[ge_indices] == 1

    # Pre-scale repeat-0 fold matrices once across C grid
    scaled_rep0: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for f in rep0_folds:
        k = int(f["fold_k"])
        x_tr, x_va, _x_te, _cols = get_fold_dense_matrices(cache_l1, k, feature_mask=feature_cols)
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(np.nan_to_num(x_tr, nan=0.0, posinf=0.0, neginf=0.0))
        x_va_s = scaler.transform(np.nan_to_num(x_va, nan=0.0, posinf=0.0, neginf=0.0))
        scaled_rep0.append(
            (x_tr_s, x_va_s, y_all[f["train_idx"]], f["train_weights"], f["val_idx"])
        )

    for c_val in c_grid:
        oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
        oof_cnt = np.zeros(n_ge, dtype=np.int64)
        for x_tr_s, x_va_s, y_tr_f, w_tr_f, va_idx_f in scaled_rep0:
            mdl = SparseOrdinalLinearBaseline(C=float(c_val), max_iter=1000, seed=seed)
            mdl.fit(x_tr_s, y_tr_f, sample_weight=w_tr_f)
            va_p = mdl.predict_proba(x_va_s)
            for li, gi in enumerate(va_idx_f):
                gp = pos_in_ge.get(int(gi))
                if gp is not None:
                    oof_sum[gp] += va_p[li]
                    oof_cnt[gp] += 1
        oof_p = oof_sum / np.maximum(1, oof_cnt)[:, None]
        st = evaluate_model_predictions(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            probs=oof_p,
            n_trials=min(200, n_trials),
            seed=seed,
            use_overrides=False,
            target_eval_n=target_eval_n,
        )
        if (st["mean_298"], -st["logloss_cal"]) > (best_score, -best_ll):
            best_score = float(st["mean_298"])
            best_ll = float(st["logloss_cal"])
            best_c = float(c_val)

    t0 = time.perf_counter()
    l1_va_p, l1_te_p, l2_va_p = [], [], []
    for f in cache_l1["folds"]:
        k = int(f["fold_k"])
        x_tr, x_va, x_te, _ = get_fold_dense_matrices(cache_l1, k, feature_mask=feature_cols)
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(np.nan_to_num(x_tr, nan=0.0, posinf=0.0, neginf=0.0))
        x_va_s = scaler.transform(np.nan_to_num(x_va, nan=0.0, posinf=0.0, neginf=0.0))
        x_te_s = scaler.transform(np.nan_to_num(x_te, nan=0.0, posinf=0.0, neginf=0.0))
        mdl = SparseOrdinalLinearBaseline(C=best_c, max_iter=1000, seed=seed)
        mdl.fit(x_tr_s, y_all[f["train_idx"]], sample_weight=f["train_weights"])
        l1_va_p.append(mdl.predict_proba(x_va_s))
        l1_te_p.append(mdl.predict_proba(x_te_s))

    for f in cache_l2["folds"]:
        k = int(f["fold_k"])
        x_tr, x_va, _x_te, _ = get_fold_dense_matrices(cache_l2, k, feature_mask=feature_cols)
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(np.nan_to_num(x_tr, nan=0.0, posinf=0.0, neginf=0.0))
        x_va_s = scaler.transform(np.nan_to_num(x_va, nan=0.0, posinf=0.0, neginf=0.0))
        mdl = SparseOrdinalLinearBaseline(C=best_c, max_iter=1000, seed=seed)
        mdl.fit(x_tr_s, y_all[f["train_idx"]], sample_weight=f["train_weights"])
        l2_va_p.append(mdl.predict_proba(x_va_s))

    wall = time.perf_counter() - t0
    res = save_all_oof_test_eval_helper(
        name=f"s3_ord_logreg_{view_name}",
        family="dense_linear",
        formulation="ordinal_4thresh_standardized",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=wall,
        peak_rss_mb=0.0,
        params={"C": best_c, "n_features": len(feature_cols), "view": view_name},
        out_dir=None,
    )
    return res, best_c


def _evaluate_dense_lgbm_view(
    view_name: str,
    feature_cols: list[str],
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    cfg: Any,
    profile: Any,
    s2_settings: dict[str, Any],
    n_trials: int = 1000,
) -> ModelResult:
    """Evaluate conservative 4-threshold ordinal LightGBM reference probe on a dense view."""
    seed = int(getattr(cfg, "seed", 42))
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    inner_val_frac = float(s2_settings.get("inner_val_frac", 0.15))

    hp = dict(s2_settings.get("models", {}).get("lgbm", {}) or {})
    lgb_params: dict[str, Any] = {
        "num_leaves": int(hp.get("num_leaves", 19)),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_samples": int(hp.get("min_child_samples", 30)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.55)),
        "subsample": float(hp.get("subsample", 0.80)),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "extra_trees": bool(hp.get("extra_trees", True)),
        "reg_alpha": float(hp.get("reg_alpha", 1.0)),
        "reg_lambda": float(hp.get("reg_lambda", 6.0)),
        "learning_rate": float(hp.get("learning_rate", 0.04)),
        "n_estimators": int(hp.get("n_estimators", 500)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 50))

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)

    def _run_cache(cache: dict[str, Any], is_l1: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
        va_list: list[np.ndarray] = []
        te_list: list[np.ndarray] = []
        for f in cache["folds"]:
            k = int(f["fold_k"])
            tr_idx = f["train_idx"]
            tr_w = f["train_weights"]
            x_tr_d, x_va_d, x_te_d, _ = get_fold_dense_matrices(cache, k, feature_mask=feature_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=seed + k,
            )
            x_sub_tr = x_tr_d[sub_tr_pos]
            x_sub_va = x_tr_d[sub_va_pos]
            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            p_gt_va = np.empty((x_va_d.shape[0], 4), dtype=np.float64)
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
                clf = lgb.LGBMClassifier(
                    objective="binary",
                    random_state=seed + k * 10 + th,
                    **lgb_params,
                )
                if np.unique(yb_va).size >= 2 and len(x_sub_va) >= 5:
                    clf.fit(
                        x_sub_tr,
                        yb_tr,
                        sample_weight=sub_tr_w,
                        eval_set=[(x_sub_va, yb_va)],
                        eval_metric="binary_logloss",
                        callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
                    )
                else:
                    clf.fit(x_sub_tr, yb_tr, sample_weight=sub_tr_w)
                p_gt_va[:, col_i] = clf.predict_proba(x_va_d)[:, 1]
                if p_gt_te is not None:
                    p_gt_te[:, col_i] = clf.predict_proba(x_te_d)[:, 1]

            va_list.append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                te_list.append(ordinal_gt_to_probs(p_gt_te))
        return va_list, te_list

    t0 = time.perf_counter()
    l1_va_p, l1_te_p = _run_cache(cache_l1, is_l1=True)
    l2_va_p, _ = _run_cache(cache_l2, is_l1=False)
    wall = time.perf_counter() - t0

    return save_all_oof_test_eval_helper(
        name=f"s3_lgbm_ord_{view_name}",
        family="lgbm",
        formulation="ordinal_4thresh_conservative",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=wall,
        peak_rss_mb=0.0,
        params={"n_features": len(feature_cols), "view": view_name},
        out_dir=None,
    )


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def _evaluate_raw_all3_embeddings_ord_logreg(
    train_df: pd.DataFrame,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    cfg: Any,
    C: float = 2.0,
    n_trials: int = 1000,
) -> ModelResult:
    """Evaluate 4-threshold Ordinal LogReg on concatenated 2560-d raw embeddings with fold-centered SPECTER2."""
    seed = int(getattr(cfg, "seed", 42))
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    y_all = train_df["Label"].to_numpy(dtype=np.int64)

    emb_dir = cfg.project_root / "artifacts" / "session3" / "embeddings"
    with np.load(emb_dir / "specter2.npz", allow_pickle=False) as zf:
        sp_tr = zf["X_train"].astype(np.float32)
        sp_te = zf["X_test"].astype(np.float32)
    with np.load(emb_dir / "bge_large.npz", allow_pickle=False) as zf:
        bge_tr = _l2_normalize_rows(zf["X_train"])
        bge_te = _l2_normalize_rows(zf["X_test"])
    with np.load(emb_dir / "scibert.npz", allow_pickle=False) as zf:
        sci_tr = _l2_normalize_rows(zf["X_train"])
        sci_te = _l2_normalize_rows(zf["X_test"])

    t0 = time.perf_counter()
    l1_va_p, l1_te_p, l2_va_p = [], [], []

    for f in cache_l1["folds"]:
        tr_idx = f["train_idx"]
        va_idx = f["val_idx"]
        mu_fit = np.mean(sp_tr[tr_idx], axis=0, keepdims=True).astype(np.float32)
        x_tr_2560 = np.hstack(
            [_l2_normalize_rows(sp_tr[tr_idx] - mu_fit), bge_tr[tr_idx], sci_tr[tr_idx]]
        )
        x_va_2560 = np.hstack(
            [_l2_normalize_rows(sp_tr[va_idx] - mu_fit), bge_tr[va_idx], sci_tr[va_idx]]
        )
        x_te_2560 = np.hstack(
            [_l2_normalize_rows(sp_te - mu_fit), bge_te, sci_te]
        )
        mdl = SparseOrdinalLinearBaseline(C=float(C), max_iter=1000, seed=seed)
        mdl.fit(x_tr_2560, y_all[tr_idx], sample_weight=f["train_weights"])
        l1_va_p.append(mdl.predict_proba(x_va_2560))
        l1_te_p.append(mdl.predict_proba(x_te_2560))

    for f in cache_l2["folds"]:
        tr_idx = f["train_idx"]
        va_idx = f["val_idx"]
        mu_fit = np.mean(sp_tr[tr_idx], axis=0, keepdims=True).astype(np.float32)
        x_tr_2560 = np.hstack(
            [_l2_normalize_rows(sp_tr[tr_idx] - mu_fit), bge_tr[tr_idx], sci_tr[tr_idx]]
        )
        x_va_2560 = np.hstack(
            [_l2_normalize_rows(sp_tr[va_idx] - mu_fit), bge_tr[va_idx], sci_tr[va_idx]]
        )
        mdl = SparseOrdinalLinearBaseline(C=float(C), max_iter=1000, seed=seed)
        mdl.fit(x_tr_2560, y_all[tr_idx], sample_weight=f["train_weights"])
        l2_va_p.append(mdl.predict_proba(x_va_2560))

    wall = time.perf_counter() - t0
    return save_all_oof_test_eval_helper(
        name="s3_raw_all3_emb_ord_logreg",
        family="dense_linear",
        formulation="ordinal_4thresh_raw_embeddings_2560d",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in cache_l1["folds"]],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[f["val_idx"] for f in cache_l2["folds"]],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=wall,
        peak_rss_mb=0.0,
        params={"C": float(C), "n_features": 2560, "specter2_centered": True},
        out_dir=None,
    )


def _ablation_row(
    stage_name: str,
    model_type: str,
    n_features: int,
    res: ModelResult,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    m1 = res.metrics_l1
    m2 = res.metrics_l2
    row = {
        "stage": stage_name,
        "model_type": model_type,
        "n_features": int(n_features),
        "l1_mean_298": float(m1["mean_298"]),
        "l1_std_298": float(m1["std_298"]),
        "l1_p10_298": float(m1["p10_298"]),
        "l1_mean_Q": float(m1["mean_Q"]),
        "l1_mean_R": float(m1["mean_R"]),
        "l1_kept_pct": float(m1["mean_kept_pct"]),
        "l1_binary_auc": float(m1["binary_auc"]),
        "l1_spearman_rho": float(m1["spearman_rho"]),
        "l1_logloss_cal": float(m1["logloss_cal"]),
        "l1_temperature": float(m1["temperature"]),
        "l2_mean_298": float(m2["mean_298"]),
        "l2_binary_auc": float(m2["binary_auc"]),
        "l2_spearman_rho": float(m2["spearman_rho"]),
        "l2_logloss_cal": float(m2["logloss_cal"]),
        "wall_seconds": float(res.wall_seconds),
    }
    if extra:
        row.update(extra)
    return row


def run_ablation_and_audit(n_trials: int = 1000) -> dict[str, Any]:
    cfg = load_config("configs/session3.yaml")
    profile = detect_hardware_profile()
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    s2 = load_session2_settings(cfg, "configs/session3.yaml")

    s3_dir = cfg.project_root / "artifacts" / "session3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    doi_train_df, doi_test_df = build_doi_forensic_features(train_df, test_df, cfg)

    enr_path = cfg.project_root / "data" / "external" / "scholarly_enrichment.parquet"
    enrichment_df = pd.read_parquet(enr_path)

    cache_l1 = build_or_load_session3_nested_oof_cache(
        cfg, profile=profile, w_lt713=0.75, dup_weight=0.5, layer="layer1"
    )
    cache_l2 = build_or_load_session3_nested_oof_cache(
        cfg, profile=profile, w_lt713=0.75, dup_weight=0.5, layer="layer2"
    )
    views = load_session3_feature_views(cfg)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= int(cfg.id_threshold)
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = train_df["is_non_paper_header"].to_numpy()[ge_mask] == 1
    fzm_test = test_df["is_non_paper_header"].to_numpy() == 1
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)

    # Partition Pillar 9 embedding OOF columns cleanly
    emb_oof_cols = list(views["view_embeddings_oof"])
    specter2_cols = [c for c in emb_oof_cols if "specter2" in c]
    bge_cols = [c for c in emb_oof_cols if "bge_large" in c]
    scibert_cols = [c for c in emb_oof_cols if "scibert" in c]
    cons_cols = [c for c in emb_oof_cols if "_cons_" in c]

    v_meta = list(views["view_metadata_graph"])
    v_abs = list(views["view_abstract_text"])
    v_cit = list(views["view_citations"])
    v_all = list(views["view_all_dense"])
    v_compact = list(views["view_compact_dense"])

    ablation_stages: list[tuple[str, list[str]]] = [
        ("01_s2_meta_graph", v_meta),
        ("02_plus_abstract_text", v_meta + v_abs),
        ("03_plus_citations", v_meta + v_abs + v_cit),
        ("04_plus_specter2", v_meta + v_abs + v_cit + specter2_cols),
        ("05_plus_bge_large", v_meta + v_abs + v_cit + specter2_cols + bge_cols),
        ("06_plus_scibert_all_9pillars", v_all),
        ("07_compact_all_9pillars", v_compact),
        ("standalone_abstract_text", v_abs),
        ("standalone_citations", v_cit),
        ("standalone_embeddings_oof", emb_oof_cols),
    ]

    print("=== Part A: 9-Pillar Stepwise Ablation (Ordinal LogReg + Conservative LightGBM) ===")
    ablation_rows: list[dict[str, Any]] = []
    l2_ablation_rows: list[dict[str, Any]] = []
    dense_results: dict[str, ModelResult] = {}

    for stage_name, cols in ablation_stages:
        res_lr, best_c = _evaluate_dense_ord_logreg_view(
            view_name=stage_name,
            feature_cols=cols,
            train_df=train_df,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            cfg=cfg,
            n_trials=n_trials,
        )
        res_lgb = _evaluate_dense_lgbm_view(
            view_name=stage_name,
            feature_cols=cols,
            train_df=train_df,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            cfg=cfg,
            profile=profile,
            s2_settings=s2,
            n_trials=n_trials,
        )
        dense_results[f"lr_{stage_name}"] = res_lr
        dense_results[f"lgb_{stage_name}"] = res_lgb

        row_lr = _ablation_row(stage_name, "ordinal_logreg", len(cols), res_lr, {"best_C": best_c})
        row_lgb = _ablation_row(stage_name, "lgbm_ordinal", len(cols), res_lgb, {"best_C": np.nan})
        ablation_rows.extend([row_lr, row_lgb])

        for r_full in (row_lr, row_lgb):
            l2_ablation_rows.append(
                {
                    "stage": r_full["stage"],
                    "model_type": r_full["model_type"],
                    "n_features": r_full["n_features"],
                    "l2_mean_298": r_full["l2_mean_298"],
                    "l2_binary_auc": r_full["l2_binary_auc"],
                    "l2_spearman_rho": r_full["l2_spearman_rho"],
                    "l2_logloss_cal": r_full["l2_logloss_cal"],
                    "l1_mean_298": r_full["l1_mean_298"],
                    "l1_binary_auc": r_full["l1_binary_auc"],
                }
            )

        print(
            f"[{stage_name} ({len(cols)} cols)] "
            f"LogReg(C={best_c}): L1={row_lr['l1_mean_298']:.4f} AUC={row_lr['l1_binary_auc']:.4f} LL={row_lr['l1_logloss_cal']:.4f} L2={row_lr['l2_mean_298']:.4f} | "
            f"LGBM: L1={row_lgb['l1_mean_298']:.4f} AUC={row_lgb['l1_binary_auc']:.4f} LL={row_lgb['l1_logloss_cal']:.4f} L2={row_lgb['l2_mean_298']:.4f}"
        )

    res_raw_all3_emb = _evaluate_raw_all3_embeddings_ord_logreg(
        train_df=train_df,
        cache_l1=cache_l1,
        cache_l2=cache_l2,
        cfg=cfg,
        C=2.0,
        n_trials=n_trials,
    )
    row_raw_emb = _ablation_row(
        "standalone_raw_all3_embeddings",
        "raw_emb_ord_logreg",
        2560,
        res_raw_all3_emb,
        {"best_C": 2.0},
    )
    ablation_rows.append(row_raw_emb)
    l2_ablation_rows.append(
        {
            "stage": row_raw_emb["stage"],
            "model_type": row_raw_emb["model_type"],
            "n_features": row_raw_emb["n_features"],
            "l2_mean_298": row_raw_emb["l2_mean_298"],
            "l2_binary_auc": row_raw_emb["l2_binary_auc"],
            "l2_spearman_rho": row_raw_emb["l2_spearman_rho"],
            "l2_logloss_cal": row_raw_emb["l2_logloss_cal"],
            "l1_mean_298": row_raw_emb["l1_mean_298"],
            "l1_binary_auc": row_raw_emb["l1_binary_auc"],
        }
    )
    print(
        f"[standalone_raw_all3_embeddings (2560 cols)] "
        f"LogReg(C=2.0): L1={row_raw_emb['l1_mean_298']:.4f} AUC={row_raw_emb['l1_binary_auc']:.4f} LL={row_raw_emb['l1_logloss_cal']:.4f} L2={row_raw_emb['l2_mean_298']:.4f}"
    )

    # Part B: Multi-Field sparse_linear.py (Bug 2 Remediation)
    print("\n=== Part B: Multi-Field Sparse Linear (Session 2 vs Uniform vs CV-Tuned Blocks) ===")
    splits_l1 = cache_l1["splits"]
    splits_l2 = cache_l2["splits"]

    x_s2_tr, x_s2_te, _ = build_session2_sparse_matrices(
        train_df, test_df, doi_train_df, doi_test_df, cfg=cfg
    )
    from src.models.sparse_linear import train_sparse_ordinal_logreg

    res_s2_sp = train_sparse_ordinal_logreg(
        cfg=cfg,
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        s2=s2,
        out_dir=None,
        x_tr_sp=x_s2_tr,
        x_te_sp=x_s2_te,
    )

    uniform_weights = {k: 1.0 for k in SESSION3_SPARSE_BLOCK_NAMES}
    s3_sp_uniform_list, uniform_info = evaluate_multifield_sparse_linear(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        cfg=cfg,
        profile=profile,
        s2_settings=s2,
        block_weights=uniform_weights,
        tune_weights=False,
        out_dir=None,
        name_prefix="s3_unif_",
    )
    s3_sp_tuned_list, tuned_info = evaluate_multifield_sparse_linear(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        cfg=cfg,
        profile=profile,
        s2_settings=s2,
        block_weights=None,
        tune_weights=True,
        out_dir=None,
        name_prefix="s3_tuned_",
    )

    sparse_comparison = [
        {
            "variant": "s2_title_only_ord_logreg",
            "n_cols": int(x_s2_tr.shape[1]),
            "l1_mean_298": float(res_s2_sp.metrics_l1["mean_298"]),
            "l1_binary_auc": float(res_s2_sp.metrics_l1["binary_auc"]),
            "l1_spearman_rho": float(res_s2_sp.metrics_l1["spearman_rho"]),
            "l1_logloss_cal": float(res_s2_sp.metrics_l1["logloss_cal"]),
            "l2_mean_298": float(res_s2_sp.metrics_l2["mean_298"]),
        }
    ]
    for r in s3_sp_uniform_list + s3_sp_tuned_list:
        sparse_comparison.append(
            {
                "variant": r.name,
                "n_cols": int(r.params.get("n_sparse_cols", 0)),
                "l1_mean_298": float(r.metrics_l1["mean_298"]),
                "l1_binary_auc": float(r.metrics_l1["binary_auc"]),
                "l1_spearman_rho": float(r.metrics_l1["spearman_rho"]),
                "l1_logloss_cal": float(r.metrics_l1["logloss_cal"]),
                "l2_mean_298": float(r.metrics_l2["mean_298"]),
            }
        )
    for sc in sparse_comparison:
        print(
            f"  {sc['variant']:30s} | cols={sc['n_cols']:6d} | L1={sc['l1_mean_298']:.4f} | AUC={sc['l1_binary_auc']:.4f} | rho={sc['l1_spearman_rho']:.4f} | LL={sc['l1_logloss_cal']:.4f} | L2={sc['l2_mean_298']:.4f}"
        )

    # Part C: Patched postprocess.py + Gate 3 Reference Blend & Prior Shift
    print("\n=== Part C: Patched Postprocess + Gate 3 Reference Blend & Prior Shift ===")
    # 1) Compare Session 2 saved models under patched postprocess.py
    s2_models_dir = cfg.project_root / "artifacts" / "session2" / "models_final"
    s2_saved = [
        load_model_result(jp.stem, s2_models_dir)
        for jp in sorted(s2_models_dir.glob("*.json"))
    ]
    s2_meta_patched = evaluate_nested_meta_cv(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=s2_saved,
        reg_lambda=float(s2.get("blending_reg_lambda", 0.05)),
        n_meta_folds=5,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=int(cfg.target_eval_n),
    )
    s2_l2_patched = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=s2_saved,
        weights_probs=s2_meta_patched["weights_probs_vec"],
        weights_p=s2_meta_patched["weights_p_vec"],
        weights_mu=s2_meta_patched["weights_mu_vec"],
        temperature=s2_meta_patched["temperature"],
        use_overrides=s2_meta_patched["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=int(cfg.target_eval_n),
        postprocessor=s2_meta_patched["post_primary"],
    )

    # 2) Gate 3 Session 3 Reference Blend (diverse views & model families)
    gate3_pool: list[ModelResult] = [
        s3_sp_tuned_list[0],  # s3_tuned_sparse_ordinal_logreg
        s3_sp_tuned_list[2],  # s3_tuned_sparse_ridge_nbsvm (decoupled overrides)
        dense_results["lr_02_plus_abstract_text"],
        dense_results["lr_07_compact_all_9pillars"],
        dense_results["lgb_02_plus_abstract_text"],
        dense_results["lgb_06_plus_scibert_all_9pillars"],
        dense_results["lgb_07_compact_all_9pillars"],
        dense_results["lr_standalone_embeddings_oof"],
        res_raw_all3_emb,
    ]
    s3_meta = evaluate_nested_meta_cv(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=gate3_pool,
        reg_lambda=float(s2.get("blending_reg_lambda", 0.05)),
        n_meta_folds=5,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=int(cfg.target_eval_n),
    )
    s3_l2 = evaluate_layer2_ensemble(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=fzm_ge,
        results=gate3_pool,
        weights_probs=s3_meta["weights_probs_vec"],
        weights_p=s3_meta["weights_p_vec"],
        weights_mu=s3_meta["weights_mu_vec"],
        temperature=s3_meta["temperature"],
        use_overrides=s3_meta["use_overrides"],
        n_trials=n_trials,
        seed=seed,
        target_eval_n=int(cfg.target_eval_n),
        postprocessor=s3_meta["post_primary"],
    )

    # Also evaluate pre-fix raw uncalibrated override behavior on s3_meta for direct ablation of Bug 1
    from src.optimization.metrics import simulate_kaggle_298_splits

    post_uncal_bug1 = OptimalPriorityPostProcessor(
        target_eval_n=int(cfg.target_eval_n), decoupled=True
    )
    post_uncal_bug1.temperature_ = 1.0  # bypasses calibration as in Session 2 Bug 1
    s3_nested_uncal_sim = simulate_kaggle_298_splits(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=s3_meta["predictions"]["nested_oof_probs_raw"],
        postprocessor=post_uncal_bug1,
        force_zero_mask=fzm_ge,
        n_trials=n_trials,
        seed=seed,
        p_worth_override=s3_meta["predictions"]["nested_oof_p_ovr_raw"],
        mu_gain_override=s3_meta["predictions"]["nested_oof_mu_ovr_raw"],
    )
    y_worth_ge = (y_ge > 1).astype(np.float64)
    raw_p_clip = np.clip(s3_meta["predictions"]["nested_oof_p_ovr_raw"], 1e-12, 1.0 - 1e-12)
    raw_b_ll = float(-np.mean(y_worth_ge * np.log(raw_p_clip) + (1.0 - y_worth_ge) * np.log(1.0 - raw_p_clip)))

    post_comp_rows = [
        {
            "ensemble": "session2_14models_patched_override",
            "mode": "decoupled=True (Platt+Affine)",
            "mean_298": float(s2_meta_patched["nested_override_decoupled"]["mean_298"]),
            "std_298": float(s2_meta_patched["nested_override_decoupled"]["std_298"]),
            "p10_298": float(s2_meta_patched["nested_override_decoupled"]["p10_298"]),
            "mean_Q": float(s2_meta_patched["nested_override_decoupled"]["mean_Q"]),
            "mean_R": float(s2_meta_patched["nested_override_decoupled"]["mean_R"]),
            "mean_kept_pct": float(s2_meta_patched["nested_override_decoupled"]["mean_kept_pct"]),
            "binary_auc": float(s2_meta_patched["nested_override_decoupled"]["binary_auc"]),
            "binary_logloss": float(s2_meta_patched["nested_override_decoupled"]["binary_logloss"]),
            "logloss_cal": float(s2_meta_patched["nested_override_decoupled"]["logloss_cal"]),
            "spearman_rho": float(s2_meta_patched["nested_override_decoupled"]["spearman_rho"]),
            "l2_mean_298": float(s2_l2_patched["mean_298"]),
        },
        {
            "ensemble": "session2_14models_pure_mu_hedge",
            "mode": "decoupled=False (Pure mu-prefix)",
            "mean_298": float(s2_meta_patched["nested_hedge"]["mean_298"]),
            "std_298": float(s2_meta_patched["nested_hedge"]["std_298"]),
            "p10_298": float(s2_meta_patched["nested_hedge"]["p10_298"]),
            "mean_Q": float(s2_meta_patched["nested_hedge"]["mean_Q"]),
            "mean_R": float(s2_meta_patched["nested_hedge"]["mean_R"]),
            "mean_kept_pct": float(s2_meta_patched["nested_hedge"]["mean_kept_pct"]),
            "binary_auc": float(s2_meta_patched["nested_hedge"]["binary_auc"]),
            "binary_logloss": float(s2_meta_patched["nested_hedge"]["binary_logloss"]),
            "logloss_cal": float(s2_meta_patched["nested_hedge"]["logloss_cal"]),
            "spearman_rho": float(s2_meta_patched["nested_hedge"]["spearman_rho"]),
            "l2_mean_298": float(s2_l2_patched["mean_298"]),
        },
        {
            "ensemble": "session3_gate3_uncalibrated_override_bug1",
            "mode": "decoupled=True (Uncalibrated Pre-Fix)",
            "mean_298": float(s3_nested_uncal_sim["mean_298"]),
            "std_298": float(s3_nested_uncal_sim["std_298"]),
            "p10_298": float(s3_nested_uncal_sim["p10_298"]),
            "mean_Q": float(s3_nested_uncal_sim["mean_Q"]),
            "mean_R": float(s3_nested_uncal_sim["mean_R"]),
            "mean_kept_pct": float(s3_nested_uncal_sim["mean_kept_pct"]),
            "binary_auc": float(s3_meta["nested_override_decoupled"]["binary_auc"]),
            "binary_logloss": raw_b_ll,
            "logloss_cal": float(s3_meta["nested_override_decoupled"]["logloss_cal"]),
            "spearman_rho": float(s3_meta["nested_override_decoupled"]["spearman_rho"]),
            "l2_mean_298": float(s3_l2["mean_298"]),
        },
        {
            "ensemble": "session3_gate3_calibrated_override",
            "mode": "decoupled=True (Platt+Affine)",
            "mean_298": float(s3_meta["nested_override_decoupled"]["mean_298"]),
            "std_298": float(s3_meta["nested_override_decoupled"]["std_298"]),
            "p10_298": float(s3_meta["nested_override_decoupled"]["p10_298"]),
            "mean_Q": float(s3_meta["nested_override_decoupled"]["mean_Q"]),
            "mean_R": float(s3_meta["nested_override_decoupled"]["mean_R"]),
            "mean_kept_pct": float(s3_meta["nested_override_decoupled"]["mean_kept_pct"]),
            "binary_auc": float(s3_meta["nested_override_decoupled"]["binary_auc"]),
            "binary_logloss": float(s3_meta["nested_override_decoupled"]["binary_logloss"]),
            "logloss_cal": float(s3_meta["nested_override_decoupled"]["logloss_cal"]),
            "spearman_rho": float(s3_meta["nested_override_decoupled"]["spearman_rho"]),
            "l2_mean_298": float(s3_l2["mean_298"]),
        },
        {
            "ensemble": "session3_gate3_pure_mu_hedge",
            "mode": "decoupled=False (Pure mu-prefix)",
            "mean_298": float(s3_meta["nested_hedge"]["mean_298"]),
            "std_298": float(s3_meta["nested_hedge"]["std_298"]),
            "p10_298": float(s3_meta["nested_hedge"]["p10_298"]),
            "mean_Q": float(s3_meta["nested_hedge"]["mean_Q"]),
            "mean_R": float(s3_meta["nested_hedge"]["mean_R"]),
            "mean_kept_pct": float(s3_meta["nested_hedge"]["mean_kept_pct"]),
            "binary_auc": float(s3_meta["nested_hedge"]["binary_auc"]),
            "binary_logloss": float(s3_meta["nested_hedge"]["binary_logloss"]),
            "logloss_cal": float(s3_meta["nested_hedge"]["logloss_cal"]),
            "spearman_rho": float(s3_meta["nested_hedge"]["spearman_rho"]),
            "l2_mean_298": float(s3_l2["mean_298"]),
        },
    ]
    for r in post_comp_rows:
        print(
            f"  {r['ensemble']:42s} | mean_298={r['mean_298']:.4f} | kept={r['mean_kept_pct']:.2f}% | "
            f"AUC={r['binary_auc']:.4f} | bLL={r['binary_logloss']:.4f} | calLL={r['logloss_cal']:.4f} | L2={r['l2_mean_298']:.4f}"
        )

    # Prior Shift Audit on Gate 3 Reference Blend (in memory only)
    blender_s3 = DirichletSimplexBlender()
    test_probs_raw = blender_s3.blend_probs(
        [r.test_probs_l1 for r in gate3_pool], weights=s3_meta["weights_probs_vec"]
    )
    test_p_ovr_raw, test_mu_ovr_raw = blender_s3.blend_channels(
        [r.test_p_worth_l1 for r in gate3_pool],
        [r.test_mu_gain_l1 for r in gate3_pool],
        weights_p=s3_meta["weights_p_vec"],
        weights_mu=s3_meta["weights_mu_vec"],
    )
    post_primary = s3_meta["post_primary"]
    use_ovr = bool(s3_meta["use_overrides"])
    test_prios = post_primary.transform(
        test_probs_raw,
        p_worth_override=test_p_ovr_raw if use_ovr else None,
        mu_gain_override=test_mu_ovr_raw if use_ovr else None,
        force_zero_mask=fzm_test,
    )
    test_probs_cal = _apply_temperature(test_probs_raw, float(post_primary.temperature_))
    test_p_cal = (
        post_primary.calibrate_p_worth(test_p_ovr_raw)
        if use_ovr
        else np.clip(1.0 - test_probs_cal[:, 0], 0.0, 1.0)
    )

    post_oof_eval = OptimalPriorityPostProcessor(
        target_eval_n=int(cfg.target_eval_n), decoupled=use_ovr
    )
    post_oof_eval.temperature_ = 1.0
    post_oof_eval.temperature_probs_ = 1.0
    oof_prios_ge = post_oof_eval.transform(
        s3_meta["predictions"]["nested_oof_probs_cal"],
        p_worth_override=s3_meta["predictions"]["nested_oof_p_ovr"] if use_ovr else None,
        mu_gain_override=s3_meta["predictions"]["nested_oof_mu_ovr"] if use_ovr else None,
        force_zero_mask=fzm_ge,
    )
    oof_p_cal = (
        s3_meta["predictions"]["nested_oof_p_ovr"]
        if use_ovr
        else np.clip(1.0 - s3_meta["predictions"]["nested_oof_probs_cal"][:, 0], 0.0, 1.0)
    )

    prior_shift_df = compute_train_test_prior_shift_audit(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_p_cal,
        test_p_worth=test_p_cal,
        oof_prios=oof_prios_ge,
        test_prios=test_prios,
    )
    print("\n=== Prior Shift Audit (Gate 3 Reference Blend OOF id>=713 vs Test 596) ===")
    print(prior_shift_df.to_string(index=False))

    # Save CSV & JSON outputs
    ablation_df = pd.DataFrame(ablation_rows)
    l2_ablation_df = pd.DataFrame(l2_ablation_rows)
    post_comp_df = pd.DataFrame(post_comp_rows)

    ablation_df.to_csv(s3_dir / "ablation_9pillars.csv", index=False)
    l2_ablation_df.to_csv(s3_dir / "layer2_ablation_9pillars.csv", index=False)
    post_comp_df.to_csv(s3_dir / "postprocess_fix_comparison.csv", index=False)
    prior_shift_df.to_csv(s3_dir / "prior_shift_audit.csv", index=False)

    summary_payload = {
        "session": "session3_gate3",
        "n_train_ge713": int(len(ids_ge)),
        "n_test": int(len(test_df)),
        "n_trials": int(n_trials),
        "feature_view_counts": views["counts"],
        "sparse_block_dims": tuned_info["block_dims"],
        "sparse_tuned_weights": tuned_info["block_weights"],
        "sparse_tuning_trials": tuned_info["tuning_df"].to_dict(orient="records"),
        "sparse_comparison": sparse_comparison,
        "ablation_9pillars": ablation_rows,
        "layer2_ablation_9pillars": l2_ablation_rows,
        "postprocess_fix_comparison": post_comp_rows,
        "prior_shift_audit": prior_shift_df.to_dict(orient="records"),
        "gate3_reference_blend": {
            "models": [r.name for r in gate3_pool],
            "winning_channel_mode": s3_meta["winning_channel_mode"],
            "use_overrides": bool(s3_meta["use_overrides"]),
            "temperature": float(s3_meta["temperature"]),
            "platt_p": s3_meta["platt_p"],
            "affine_mu": s3_meta["affine_mu"],
            "weights_probs": s3_meta["weights_probs"],
            "weights_p": s3_meta["weights_p"],
            "weights_mu": s3_meta["weights_mu"],
            "nested_primary": s3_meta["nested_primary"],
            "nested_hedge": s3_meta["nested_hedge"],
            "full_primary": s3_meta["full_primary"],
            "full_hedge": s3_meta["full_hedge"],
            "layer2_ensemble": s3_l2,
        },
        "session2_patched_recheck": {
            "winning_channel_mode": s2_meta_patched["winning_channel_mode"],
            "temperature": float(s2_meta_patched["temperature"]),
            "platt_p": s2_meta_patched["platt_p"],
            "affine_mu": s2_meta_patched["affine_mu"],
            "nested_primary": s2_meta_patched["nested_primary"],
            "nested_hedge": s2_meta_patched["nested_hedge"],
            "layer2_ensemble": s2_l2_patched,
        },
    }
    (s3_dir / "session3_gate3_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    print(f"\nSaved all Session 3 Gate 3 artifacts to {s3_dir}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Session 3 9-pillar ablation and Gate 3 audit.")
    parser.add_argument("--n-trials", type=int, default=1000)
    args = parser.parse_args()
    run_ablation_and_audit(n_trials=int(args.n_trials))


if __name__ == "__main__":
    main()

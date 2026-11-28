"""Session 11 WP2: 4 Clean Stage-2 v6 Models on Full-2494 L1 + Author-GroupKFold L2."""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import Pool
from scipy.special import expit, logit

from src.features.stage2_full2494_bridge_v6 import (
    build_or_load_stage2_full2494_v6_cache,
    get_stage2_v6_fold_data,
    load_stage2_v6_settings,
)
from src.features.stage2_stack_features import apply_encoder_logit_jitter
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_model_result,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
    save_model_result,
)
from src.models.catboost_models import _assemble_cb_v4_df, _fit_cb_v2_classifier
from src.models.venue_specialists import (
    _compute_per_venue_aucs,
    _fit_lgb_binary_weighted,
    _select_es_inner_val_for_threshold,
    compute_specialist_sample_weights,
    route_venue_to_specialist_group,
)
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

_STAGE2_V6_MODEL_NAMES: tuple[str, ...] = (
    "lgbm_v6_residual_bc_clean",
    "catboost_v6_multiclass_clean",
    "xgb_v6_multiclass_clean",
    "venue_specialist_routed_v6",
)

_S8_BASELINE_PAIRING: tuple[tuple[str, str], ...] = (
    ("lgbm_v6_residual_bc_clean", "lgbm_v4_residual_bc"),
    ("catboost_v6_multiclass_clean", "catboost_v4_multiclass_full2494"),
    ("xgb_v6_multiclass_clean", "xgb_v4_multiclass_full2494"),
    ("venue_specialist_routed_v6", "venue_specialist_routed_v4"),
)


def _jitter_block_a_matrix(
    x_tr: np.ndarray,
    col_names: Sequence[str],
    block_a_mask: np.ndarray,
    std: float,
    seed: int,
) -> np.ndarray:
    """Reuse `apply_encoder_logit_jitter` across all `block_a_mask` columns (including `s2_v6_*`)."""
    mask = np.asarray(block_a_mask, dtype=bool)
    if len(mask) != len(col_names):
        raise ValueError(f"block_a_mask length {len(mask)} != col_names length {len(col_names)}")
    tagged_names = [
        (c if str(c).startswith(("enc_", "s2_enc_")) else f"s2_enc_{c}") if bool(mask[i]) else str(c)
        for i, c in enumerate(col_names)
    ]
    return apply_encoder_logit_jitter(x_tr, tagged_names, std=float(std), seed=int(seed))


def _load_clean_train_test(cfg: ProjectConfig, s11: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    id_thresh = int(s11["id_threshold"])
    s1_dir = Path(s11["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        return pd.read_parquet(p_tr), pd.read_parquet(p_te)
    raw_tr, raw_te, _ = load_raw_datasets(cfg)
    return (
        clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh),
        clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh),
    )


def _attach_per_venue_aucs(
    res: ModelResult,
    train_df: pd.DataFrame,
    id_thresh: int,
) -> ModelResult:
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    venues_all = np.asarray(
        [str(v).strip().lower() for v in train_df["venue"].fillna("unknown").tolist()],
        dtype=object,
    )
    ge_mask = ids_all >= int(id_thresh)
    y_ge = y_all[ge_mask]
    venues_ge = venues_all[ge_mask]

    res.params.update(_compute_per_venue_aucs(y_ge, res.oof_p_worth_l1, venues_ge, suffix="_main"))
    res.params.update(_compute_per_venue_aucs(y_ge, res.oof_p_worth_l2, venues_ge, suffix="_main_l2"))
    return res


def _lookup_base_probs(
    g_idx: np.ndarray,
    is_l1: bool,
    g2ge: np.ndarray,
    bp_ge: np.ndarray,
    bp_all2494: np.ndarray | None,
) -> np.ndarray:
    """Retrieve equal-weighted Block-A consensus probs aligned to global train indices."""
    if is_l1 and bp_all2494 is not None:
        return bp_all2494[g_idx]
    ge_local = g2ge[g_idx]
    if np.any(ge_local < 0):
        raise RuntimeError("Encountered id < id_threshold index without base_probs.")
    return bp_ge[ge_local]


def train_lgbm_v6_residual_bc_clean(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s11: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "lgbm_v6_residual_bc_clean",
) -> ModelResult:
    """Train 4-threshold ordinal LightGBM residual on `view='residual'` (Block B+C ONLY, 0 Block A cols)."""
    eff_seed = int(s11.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s11.get("inner_val_frac", 0.15))
    id_thresh = int(s11.get("id_threshold", 713))

    hp = dict(s11.get("models_s11", {}).get(name, {}) or {})
    logit_shrinkage = float(hp.get("logit_shrinkage", 0.65))
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 60))
    base_params: dict[str, Any] = {
        "num_leaves": int(hp.get("num_leaves", 15)),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_samples": int(hp.get("min_child_samples", 30)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.50)),
        "subsample": float(hp.get("subsample", 0.80)),
        "subsample_freq": int(hp.get("subsample_freq", 1)),
        "extra_trees": bool(hp.get("extra_trees", True)),
        "reg_alpha": float(hp.get("reg_alpha", 1.5)),
        "reg_lambda": float(hp.get("reg_lambda", 10.0)),
        "learning_rate": float(hp.get("learning_rate", 0.025)),
        "n_estimators": int(hp.get("n_estimators", 700)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    n_res_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_res_ref
        g2ge = np.asarray(cache["global_to_ge"], dtype=np.int64)
        bp_ge = np.asarray(cache["base_probs_ge"], dtype=np.float64)
        bp_te = np.asarray(cache["base_probs_te"], dtype=np.float64)
        bp_all = (
            np.asarray(cache["base_probs_all2494"], dtype=np.float64)
            if cache.get("base_probs_all2494") is not None
            else None
        )

        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v6_fold_data(cache, k, view="residual")
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_r, x_va_r, x_te_r, r_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            if any(str(c).startswith(("enc_", "s2_enc_", "s2_v6_")) for c in r_cols):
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
            sub_tr_g = tr_idx[sub_tr_pos]
            sub_va_g = tr_idx[sub_va_pos]

            # Use rows with defined consensus base_probs (all 2494 in L1, ge713 in L2)
            if is_l1 and bp_all is not None:
                keep_tr_mask = np.ones(len(sub_tr_g), dtype=bool)
            else:
                keep_tr_mask = g2ge[sub_tr_g] >= 0

            fit_pos = sub_tr_pos[keep_tr_mask]
            fit_g = sub_tr_g[keep_tr_mask]
            fit_w = sub_tr_w[keep_tr_mask]
            x_sub_tr = x_tr_r[fit_pos]
            x_sub_va = x_tr_r[sub_va_pos]
            y_sub_tr = y_all[fit_g]
            y_sub_va = y_all[sub_va_g]

            bp_sub_tr = _lookup_base_probs(fit_g, is_l1, g2ge, bp_ge, bp_all)
            bp_sub_va = _lookup_base_probs(sub_va_g, is_l1, g2ge, bp_ge, bp_all)
            bp_outer_va = _lookup_base_probs(va_idx, is_l1, g2ge, bp_ge, bp_all)

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((x_te_r.shape[0], 4), dtype=np.float64) if is_l1 else None

            for col_i, th in enumerate((1, 2, 3, 4)):
                yb_tr = (y_sub_tr > th).astype(np.int64)
                yb_va = (y_sub_va > th).astype(np.int64)
                p0_tr = np.clip(np.sum(bp_sub_tr[:, th:], axis=1), 1e-4, 1.0 - 1e-4)
                p0_va = np.clip(np.sum(bp_sub_va[:, th:], axis=1), 1e-4, 1.0 - 1e-4)
                p0_ova = np.clip(np.sum(bp_outer_va[:, th:], axis=1), 1e-4, 1.0 - 1e-4)
                init_tr = logit(p0_tr)
                init_va = logit(p0_va)
                init_ova = logit(p0_ova)

                if np.unique(yb_tr).size < 2:
                    p_gt_va[:, col_i] = p0_ova
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = np.clip(np.sum(bp_te[:, th:], axis=1), 1e-4, 1.0 - 1e-4)
                    continue

                clf = lgb.LGBMClassifier(
                    objective="binary",
                    random_state=eff_seed + seed_off + k * 10 + th,
                    **base_params,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=UserWarning)
                    if np.unique(yb_va).size >= 2 and len(x_sub_va) >= 5:
                        clf.fit(
                            x_sub_tr,
                            yb_tr,
                            sample_weight=fit_w,
                            init_score=init_tr,
                            eval_set=[(x_sub_va, yb_va)],
                            eval_init_score=[init_va],
                            eval_metric="binary_logloss",
                            callbacks=[
                                lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
                            ],
                        )
                    else:
                        clf.fit(x_sub_tr, yb_tr, sample_weight=fit_w, init_score=init_tr)

                raw_ova = np.asarray(clf.predict(x_va_r, raw_score=True), dtype=np.float64)
                p_gt_va[:, col_i] = expit(init_ova + logit_shrinkage * raw_ova)
                if p_gt_te is not None:
                    init_te = logit(np.clip(np.sum(bp_te[:, th:], axis=1), 1e-4, 1.0 - 1e-4))
                    raw_te = np.asarray(clf.predict(x_te_r, raw_score=True), dtype=np.float64)
                    p_gt_te[:, col_i] = expit(init_te + logit_shrinkage * raw_te)

            out["va"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"session11:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    res = save_all_oof_test_eval_helper(
        name=name,
        family="lgbm_v6",
        formulation="ordinal_4thresh_initscore_residual_bc_clean",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s11.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s11.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k not in {"n_jobs", "verbose"}},
            "early_stopping_rounds": early_stopping_rounds,
            "logit_shrinkage": logit_shrinkage,
            "n_dense_features": n_res_ref,
            "n_block_a_cols": 0,
            "view": "S2-v6-Residual-BC",
        },
        out_dir=None,
    )
    _attach_per_venue_aucs(res, train_df, id_thresh)
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def train_catboost_v6_multiclass_clean(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s11: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "catboost_v6_multiclass_clean",
) -> ModelResult:
    """Train 5-class CatBoost MultiClass on Clean Bridge v6 (`view='full'`) + 5 cat + 3 text."""
    eff_seed = int(s11.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s11.get("inner_val_frac", 0.15))
    id_thresh = int(s11.get("id_threshold", 713))
    jitter_std = float(s11.get("stage2_v6", {}).get("encoder_logit_jitter_std", 0.08))

    hp = dict(s11.get("models_s11", {}).get(name, {}) or {})
    depth = int(hp.get("depth", 5))
    l2_leaf_reg = float(hp.get("l2_leaf_reg", 12.0))
    learning_rate = float(hp.get("learning_rate", 0.035))
    iterations = int(hp.get("iterations", 950))
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 80))

    cat_cols = [str(c) for c in stage2_l1["cat_feature_names"]]
    text_cols = [str(c) for c in stage2_l1["text_feature_names"]]
    used_task_type = str(profile.catboost_task_type)
    thread_count = int(profile.n_jobs)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal used_task_type, n_dense_ref
        cat_tr = np.asarray(cache["cat_tr"], dtype=str)
        cat_te = np.asarray(cache["cat_te"], dtype=str)
        text_tr = np.asarray(cache["text_tr"], dtype=str)
        text_te = np.asarray(cache["text_te"], dtype=str)

        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v6_fold_data(cache, k, view="full")
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            block_a_mask = fd["block_a_mask"]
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
            x_sub_tr = _jitter_block_a_matrix(
                x_tr_d[sub_tr_pos], d_cols, block_a_mask, std=jitter_std, seed=eff_seed + seed_off + k * 37
            )

            sub_tr_g = tr_idx[sub_tr_pos]
            sub_va_g = tr_idx[sub_va_pos]
            df_sub_tr = _assemble_cb_v4_df(
                cat_tr[sub_tr_g], text_tr[sub_tr_g], cat_cols, text_cols, x_sub_tr, d_cols
            )
            df_sub_va = _assemble_cb_v4_df(
                cat_tr[sub_va_g], text_tr[sub_va_g], cat_cols, text_cols, x_tr_d[sub_va_pos], d_cols
            )
            df_outer_va = _assemble_cb_v4_df(
                cat_tr[va_idx], text_tr[va_idx], cat_cols, text_cols, x_va_d, d_cols
            )
            df_te = (
                _assemble_cb_v4_df(cat_te, text_te, cat_cols, text_cols, x_te_d, d_cols)
                if is_l1
                else None
            )

            tr_pool = Pool(
                df_sub_tr, label=(y_all[sub_tr_g] - 1), weight=sub_tr_w, cat_features=cat_cols, text_features=text_cols
            )
            va_pool = Pool(
                df_sub_va, label=(y_all[sub_va_g] - 1), cat_features=cat_cols, text_features=text_cols
            )
            outer_va_pool = Pool(df_outer_va, cat_features=cat_cols, text_features=text_cols)
            te_pool = (
                Pool(df_te, cat_features=cat_cols, text_features=text_cols) if df_te is not None else None
            )

            params = {
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "early_stopping_rounds": early_stopping_rounds,
                "random_seed": eff_seed + seed_off + k,
                "allow_writing_files": False,
            }
            clf, actual_tt = _fit_cb_v2_classifier(
                tr_pool, va_pool, params, task_type=used_task_type, thread_count=thread_count
            )
            used_task_type = actual_tt
            p_va = np.clip(clf.predict_proba(outer_va_pool), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            out["va"].append(p_va)
            if te_pool is not None:
                p_te = np.clip(clf.predict_proba(te_pool), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                out["te"].append(p_te)
        return out

    with resource_monitor(f"session11:{name}", logger=_LOGGER) as st:
        mc_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        mc_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    res = save_all_oof_test_eval_helper(
        name=name,
        family="catboost_v6",
        formulation="multiclass_full2494_v6_5cat_3text",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=mc_l1["va"],
        l1_test_probs=mc_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=mc_l2["va"],
        use_overrides=False,
        n_trials=int(s11.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s11.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "learning_rate": learning_rate,
            "iterations": iterations,
            "early_stopping_rounds": early_stopping_rounds,
            "encoder_logit_jitter_std": jitter_std,
            "task_type": used_task_type,
            "n_dense_features": n_dense_ref,
            "n_cat_features": len(cat_cols),
            "n_text_features": len(text_cols),
            "cat_features": cat_cols,
            "text_features": text_cols,
            "view": "S2-v6-Full2494",
        },
        out_dir=None,
    )
    _attach_per_venue_aucs(res, train_df, id_thresh)
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def train_xgb_v6_multiclass_clean(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s11: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "xgb_v6_multiclass_clean",
) -> ModelResult:
    """Train 5-class XGBoost (`multi:softprob`, `hist`) on Clean Bridge v6 (`view='full'`)."""
    eff_seed = int(s11.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s11.get("inner_val_frac", 0.15))
    id_thresh = int(s11.get("id_threshold", 713))
    jitter_std = float(s11.get("stage2_v6", {}).get("encoder_logit_jitter_std", 0.08))

    hp = dict(s11.get("models_s11", {}).get(name, {}) or {})
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 65))
    base_params: dict[str, Any] = {
        "tree_method": str(hp.get("tree_method", "hist")),
        "max_depth": int(hp.get("max_depth", 4)),
        "min_child_weight": float(hp.get("min_child_weight", 20.0)),
        "colsample_bytree": float(hp.get("colsample_bytree", 0.40)),
        "subsample": float(hp.get("subsample", 0.75)),
        "reg_alpha": float(hp.get("reg_alpha", 1.5)),
        "reg_lambda": float(hp.get("reg_lambda", 12.0)),
        "learning_rate": float(hp.get("learning_rate", 0.025)),
        "n_estimators": int(hp.get("n_estimators", 800)),
        "device": str(profile.xgb_device),
        "n_jobs": int(profile.n_jobs),
    }

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    n_dense_ref = 0

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
        nonlocal n_dense_ref
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v6_fold_data(cache, k, view="full")
            tr_idx = fd["train_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            block_a_mask = fd["block_a_mask"]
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
            x_sub_tr = _jitter_block_a_matrix(
                x_tr_d[sub_tr_pos], d_cols, block_a_mask, std=jitter_std, seed=eff_seed + seed_off + k * 37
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

    with resource_monitor(f"session11:{name}", logger=_LOGGER) as st:
        mc_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        mc_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    res = save_all_oof_test_eval_helper(
        name=name,
        family="xgb_v6",
        formulation="multiclass_softprob_full2494_v6_jitter",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=mc_l1["va"],
        l1_test_probs=mc_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=mc_l2["va"],
        use_overrides=False,
        n_trials=int(s11.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s11.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            **{k: v for k, v in base_params.items() if k != "n_jobs"},
            "early_stopping_rounds": early_stopping_rounds,
            "encoder_logit_jitter_std": jitter_std,
            "n_dense_features": n_dense_ref,
            "view": "S2-v6-Full2494",
        },
        out_dir=None,
    )
    _attach_per_venue_aucs(res, train_df, id_thresh)
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def _tune_beta_ordinal_bce(
    global_p_gt: np.ndarray,
    local_p_gt: np.ndarray,
    y_sub_va: np.ndarray,
    beta_grid: Sequence[float],
    min_rows: int = 8,
) -> float:
    """Select shrinkage weight beta minimizing inner-val 4-threshold ordinal BCE log-loss."""
    if len(y_sub_va) < int(min_rows):
        return 0.0
    g_logit = logit(np.clip(np.asarray(global_p_gt, dtype=np.float64), 1e-5, 1.0 - 1e-5))
    l_logit = logit(np.clip(np.asarray(local_p_gt, dtype=np.float64), 1e-5, 1.0 - 1e-5))
    yb = np.column_stack([(np.asarray(y_sub_va, dtype=np.int64) > th).astype(np.float64) for th in (1, 2, 3, 4)])

    best_beta = 0.0
    best_bce = float("inf")
    for b in beta_grid:
        bf = float(b)
        p_cand = expit((1.0 - bf) * g_logit + bf * l_logit)
        p_cand = np.clip(p_cand, 1e-6, 1.0 - 1e-6)
        bce = float(-np.mean(yb * np.log(p_cand) + (1.0 - yb) * np.log(1.0 - p_cand)))
        if bce < best_bce - 1e-12:
            best_bce = bce
            best_beta = bf
    return best_beta


def train_venue_specialist_routed_v6(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
    stage2_l2: dict[str, Any],
    s11: dict[str, Any],
    *,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "venue_specialist_routed_v6",
) -> ModelResult:
    """Train Soft-Routed Hierarchical Shrinkage Venue Specialists (`venue_specialist_routed_v6`)."""
    eff_seed = int(s11.get("seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s11.get("inner_val_frac", 0.15))
    id_thresh = int(s11.get("id_threshold", 713))
    jitter_std = float(s11.get("stage2_v6", {}).get("encoder_logit_jitter_std", 0.08))

    vs_cfg = dict(s11.get("models_s11", {}).get(name, {}) or {})
    raw_groups = dict(vs_cfg.get("groups", {}) or {})
    groups = {str(k): [str(v).strip().lower() for v in vals] for k, vals in raw_groups.items()}
    if not groups:
        raise ValueError(f"models_s11.{name}.groups must not be empty.")
    fallback_group = str(vs_cfg.get("fallback_group", "kr_lpnmr"))
    other_w = float(vs_cfg.get("other_venue_weight", 0.25))
    blend_w = float(vs_cfg.get("lgbm_cat_blend", 0.50))
    beta_grid = [float(b) for b in vs_cfg.get("beta_grid", [0.0, 0.15, 0.30, 0.45, 0.60, 0.75])]

    lgb_raw = dict(vs_cfg.get("lgbm", {}) or {})
    lgb_es = int(lgb_raw.get("early_stopping_rounds", 60))
    lgb_params: dict[str, Any] = {
        "num_leaves": int(lgb_raw.get("num_leaves", 15)),
        "max_depth": int(lgb_raw.get("max_depth", 4)),
        "min_child_samples": int(lgb_raw.get("min_child_samples", 25)),
        "colsample_bytree": float(lgb_raw.get("colsample_bytree", 0.50)),
        "subsample": float(lgb_raw.get("subsample", 0.80)),
        "subsample_freq": int(lgb_raw.get("subsample_freq", 1)),
        "extra_trees": bool(lgb_raw.get("extra_trees", True)),
        "reg_alpha": float(lgb_raw.get("reg_alpha", 2.0)),
        "reg_lambda": float(lgb_raw.get("reg_lambda", 12.0)),
        "learning_rate": float(lgb_raw.get("learning_rate", 0.025)),
        "n_estimators": int(lgb_raw.get("n_estimators", 800)),
        "n_jobs": int(profile.n_jobs),
        "verbose": -1,
    }

    cb_raw = dict(vs_cfg.get("catboost", {}) or {})
    cb_params: dict[str, Any] = {
        "depth": int(cb_raw.get("depth", 4)),
        "l2_leaf_reg": float(cb_raw.get("l2_leaf_reg", 14.0)),
        "learning_rate": float(cb_raw.get("learning_rate", 0.03)),
        "iterations": int(cb_raw.get("iterations", 850)),
        "early_stopping_rounds": int(cb_raw.get("early_stopping_rounds", 65)),
        "random_strength": float(cb_raw.get("random_strength", 1.5)),
    }

    cat_cols = [str(c) for c in stage2_l1["cat_feature_names"]]
    text_cols = [str(c) for c in stage2_l1["text_feature_names"]]
    used_cb_task_type = str(profile.catboost_task_type)
    cb_threads = int(profile.n_jobs)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    venues_all = np.asarray(
        [str(v).strip().lower() for v in train_df["venue"].fillna("unknown").tolist()],
        dtype=object,
    )
    venues_test = np.asarray(
        [str(v).strip().lower() for v in test_df["venue"].fillna("unknown").tolist()],
        dtype=object,
    )
    routed_test_groups = route_venue_to_specialist_group(venues_test, groups, fallback_group=fallback_group)
    n_dense_ref = 0

    def _fit_ordinal_lgb_cb(
        *,
        x_sub_tr: np.ndarray,
        df_sub_tr: pd.DataFrame,
        sub_tr_w: np.ndarray,
        y_sub_tr: np.ndarray,
        tr_idx: np.ndarray,
        sub_va_pos: np.ndarray,
        x_tr_d: np.ndarray,
        cat_tr: np.ndarray,
        text_tr: np.ndarray,
        d_cols: list[str],
        eval_x_list: list[np.ndarray],
        eval_pool_list: list[Pool | None],
        target_venues: Sequence[str] | None,
        seed_base: int,
    ) -> list[np.ndarray | None]:
        """Fit 4-threshold LGBM+CatBoost ordinal ensemble and return blended p_gt per eval batch."""
        nonlocal used_cb_task_type
        n_batches = len(eval_x_list)
        p_lgb = [
            np.empty((len(x_b), 4), dtype=np.float64) if len(x_b) > 0 else None for x_b in eval_x_list
        ]
        p_cb = [
            np.empty((len(x_b), 4), dtype=np.float64) if (len(x_b) > 0 and eval_pool_list[bi] is not None) else None
            for bi, x_b in enumerate(eval_x_list)
        ]

        for col_i, th in enumerate((1, 2, 3, 4)):
            yb_tr = (y_sub_tr > th).astype(np.int64)
            if target_venues is None:
                es_pos = sub_va_pos
                yb_va = (y_all[tr_idx[es_pos]] > th).astype(np.int64)
                w_va = np.ones(len(es_pos), dtype=np.float32)
            else:
                es_pos, yb_va, w_va = _select_es_inner_val_for_threshold(
                    sub_va_pos=sub_va_pos,
                    tr_idx=tr_idx,
                    venues_all=venues_all,
                    target_venues=target_venues,
                    other_venue_weight=other_w,
                    y_all=y_all,
                    threshold=th,
                )
            x_es_va = x_tr_d[es_pos]
            es_global = tr_idx[es_pos]
            seed_th = int(seed_base + th)

            # 1) LightGBM binary threshold
            clf_lgb = _fit_lgb_binary_weighted(
                x_sub_tr,
                yb_tr,
                sub_tr_w,
                x_es_va,
                yb_va,
                w_va,
                base_params=lgb_params,
                early_stopping_rounds=lgb_es,
                seed=seed_th,
            )
            for bi, x_b in enumerate(eval_x_list):
                if p_lgb[bi] is not None:
                    p_lgb[bi][:, col_i] = (
                        np.full(len(x_b), clf_lgb, dtype=np.float64)
                        if isinstance(clf_lgb, float)
                        else np.asarray(clf_lgb.predict_proba(x_b)[:, 1], dtype=np.float64)
                    )

            # 2) CatBoost binary threshold (with cat + text features)
            if np.unique(yb_tr).size < 2 or np.unique(yb_va).size < 2:
                const_p = float(np.average(yb_tr.astype(np.float64), weights=sub_tr_w))
                for bi in range(n_batches):
                    if p_cb[bi] is not None:
                        p_cb[bi][:, col_i] = const_p
            else:
                df_es_va = _assemble_cb_v4_df(
                    cat_tr[es_global], text_tr[es_global], cat_cols, text_cols, x_es_va, d_cols
                )
                tr_pool_b = Pool(
                    df_sub_tr, label=yb_tr, weight=sub_tr_w, cat_features=cat_cols, text_features=text_cols
                )
                va_pool_b = Pool(
                    df_es_va, label=yb_va, weight=w_va, cat_features=cat_cols, text_features=text_cols
                )
                b_params = {
                    "loss_function": "Logloss",
                    "eval_metric": "Logloss",
                    "iterations": cb_params["iterations"],
                    "learning_rate": cb_params["learning_rate"],
                    "depth": cb_params["depth"],
                    "l2_leaf_reg": cb_params["l2_leaf_reg"],
                    "random_strength": cb_params["random_strength"],
                    "early_stopping_rounds": cb_params["early_stopping_rounds"],
                    "random_seed": seed_th,
                    "allow_writing_files": False,
                }
                clf_cb, actual_tt = _fit_cb_v2_classifier(
                    tr_pool_b,
                    va_pool_b,
                    b_params,
                    task_type=used_cb_task_type,
                    thread_count=cb_threads,
                )
                used_cb_task_type = actual_tt
                for bi, ev_pool in enumerate(eval_pool_list):
                    if p_cb[bi] is not None and ev_pool is not None:
                        p_cb[bi][:, col_i] = clf_cb.predict_proba(ev_pool)[:, 1]

        out_p_gt: list[np.ndarray | None] = []
        for bi in range(n_batches):
            if p_lgb[bi] is not None and p_cb[bi] is not None:
                mixed = blend_w * p_lgb[bi] + (1.0 - blend_w) * p_cb[bi]
                out_p_gt.append(np.clip(mixed, 1e-5, 1.0 - 1e-5))
            else:
                out_p_gt.append(None)
        return out_p_gt

    def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, Any]:
        nonlocal n_dense_ref
        cat_tr = np.asarray(cache["cat_tr"], dtype=str)
        cat_te = np.asarray(cache["cat_te"], dtype=str)
        text_tr = np.asarray(cache["text_tr"], dtype=str)
        text_te = np.asarray(cache["text_te"], dtype=str)

        out_va: list[np.ndarray] = []
        out_te: list[np.ndarray] = []
        betas_per_fold: list[dict[str, float]] = []

        for k in range(int(cache["n_folds"])):
            fd = get_stage2_v6_fold_data(cache, k, view="full")
            tr_idx = fd["train_idx"]
            va_idx = fd["val_idx"]
            tr_w = fd["train_weights"]
            x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
            block_a_mask = fd["block_a_mask"]
            n_dense_ref = len(d_cols)

            sub_tr_pos, sub_va_pos, sub_tr_w_base = inner_train_val_split(
                train_idx=tr_idx,
                train_weights=tr_w,
                y_all=y_all,
                ids_all=ids_all,
                id_threshold=id_thresh,
                val_frac=inner_val_frac,
                seed=eff_seed + seed_off + k,
            )
            sub_tr_g = tr_idx[sub_tr_pos]
            sub_va_g = tr_idx[sub_va_pos]
            y_sub_tr = y_all[sub_tr_g]
            y_sub_va = y_all[sub_va_g]

            routed_sub_va = route_venue_to_specialist_group(
                venues_all[sub_va_g], groups, fallback_group=fallback_group
            )
            routed_va = route_venue_to_specialist_group(
                venues_all[va_idx], groups, fallback_group=fallback_group
            )

            # 1) Global ordinal LGBM+CatBoost ensemble -> global_p_gt on sub_va, va_idx, te
            x_sub_tr_glob = _jitter_block_a_matrix(
                x_tr_d[sub_tr_pos],
                d_cols,
                block_a_mask,
                std=jitter_std,
                seed=eff_seed + seed_off + k * 31,
            )
            df_sub_tr_glob = _assemble_cb_v4_df(
                cat_tr[sub_tr_g], text_tr[sub_tr_g], cat_cols, text_cols, x_sub_tr_glob, d_cols
            )
            sub_va_pool = Pool(
                _assemble_cb_v4_df(
                    cat_tr[sub_va_g], text_tr[sub_va_g], cat_cols, text_cols, x_tr_d[sub_va_pos], d_cols
                ),
                cat_features=cat_cols,
                text_features=text_cols,
            )
            outer_va_pool = Pool(
                _assemble_cb_v4_df(
                    cat_tr[va_idx], text_tr[va_idx], cat_cols, text_cols, x_va_d, d_cols
                ),
                cat_features=cat_cols,
                text_features=text_cols,
            )
            te_pool = (
                Pool(
                    _assemble_cb_v4_df(cat_te, text_te, cat_cols, text_cols, x_te_d, d_cols),
                    cat_features=cat_cols,
                    text_features=text_cols,
                )
                if is_l1
                else None
            )
            eval_x_glob = [x_tr_d[sub_va_pos], x_va_d, x_te_d if is_l1 else np.empty((0, len(d_cols)), dtype=np.float32)]
            eval_p_glob = [sub_va_pool, outer_va_pool, te_pool]

            global_p_gt_sub_va, global_p_gt_va, global_p_gt_te = _fit_ordinal_lgb_cb(
                x_sub_tr=x_sub_tr_glob,
                df_sub_tr=df_sub_tr_glob,
                sub_tr_w=sub_tr_w_base,
                y_sub_tr=y_sub_tr,
                tr_idx=tr_idx,
                sub_va_pos=sub_va_pos,
                x_tr_d=x_tr_d,
                cat_tr=cat_tr,
                text_tr=text_tr,
                d_cols=d_cols,
                eval_x_list=eval_x_glob,
                eval_pool_list=eval_p_glob,
                target_venues=None,
                seed_base=eff_seed + seed_off + k * 100,
            )
            assert global_p_gt_sub_va is not None and global_p_gt_va is not None

            # 2) Local venue-group specialists + inner-val beta_g tuning + soft routing
            p_gt_va_final = np.array(global_p_gt_va, dtype=np.float64, copy=True)
            p_gt_te_final = (
                np.array(global_p_gt_te, dtype=np.float64, copy=True)
                if (is_l1 and global_p_gt_te is not None)
                else None
            )
            fold_betas: dict[str, float] = {}

            for grp_i, (grp_name, grp_venues) in enumerate(groups.items()):
                sub_va_mask = routed_sub_va == grp_name
                va_mask = routed_va == grp_name
                te_mask = (
                    (routed_test_groups == grp_name)
                    if is_l1
                    else np.zeros(len(test_df), dtype=bool)
                )
                if not np.any(va_mask) and not np.any(te_mask):
                    fold_betas[grp_name] = 0.0
                    continue

                tr_w_spec = compute_specialist_sample_weights(
                    venues_all[tr_idx], tr_w, grp_venues, other_w
                )
                sub_tr_w_g = tr_w_spec[sub_tr_pos]

                x_sub_tr_g = _jitter_block_a_matrix(
                    x_tr_d[sub_tr_pos],
                    d_cols,
                    block_a_mask,
                    std=jitter_std,
                    seed=eff_seed + seed_off + k * 31 + (grp_i + 1) * 7,
                )
                df_sub_tr_g = _assemble_cb_v4_df(
                    cat_tr[sub_tr_g], text_tr[sub_tr_g], cat_cols, text_cols, x_sub_tr_g, d_cols
                )

                x_sva_g = x_tr_d[sub_va_pos[sub_va_mask]] if np.any(sub_va_mask) else np.empty((0, len(d_cols)), dtype=np.float32)
                p_sva_g = (
                    Pool(
                        _assemble_cb_v4_df(
                            cat_tr[sub_va_g[sub_va_mask]],
                            text_tr[sub_va_g[sub_va_mask]],
                            cat_cols,
                            text_cols,
                            x_sva_g,
                            d_cols,
                        ),
                        cat_features=cat_cols,
                        text_features=text_cols,
                    )
                    if np.any(sub_va_mask)
                    else None
                )
                x_ova_g = x_va_d[va_mask] if np.any(va_mask) else np.empty((0, len(d_cols)), dtype=np.float32)
                p_ova_g = (
                    Pool(
                        _assemble_cb_v4_df(
                            cat_tr[va_idx[va_mask]],
                            text_tr[va_idx[va_mask]],
                            cat_cols,
                            text_cols,
                            x_ova_g,
                            d_cols,
                        ),
                        cat_features=cat_cols,
                        text_features=text_cols,
                    )
                    if np.any(va_mask)
                    else None
                )
                x_te_g = x_te_d[te_mask] if np.any(te_mask) else np.empty((0, len(d_cols)), dtype=np.float32)
                p_te_g = (
                    Pool(
                        _assemble_cb_v4_df(
                            cat_te[te_mask], text_te[te_mask], cat_cols, text_cols, x_te_g, d_cols
                        ),
                        cat_features=cat_cols,
                        text_features=text_cols,
                    )
                    if np.any(te_mask)
                    else None
                )

                loc_sva, loc_va, loc_te = _fit_ordinal_lgb_cb(
                    x_sub_tr=x_sub_tr_g,
                    df_sub_tr=df_sub_tr_g,
                    sub_tr_w=sub_tr_w_g,
                    y_sub_tr=y_sub_tr,
                    tr_idx=tr_idx,
                    sub_va_pos=sub_va_pos,
                    x_tr_d=x_tr_d,
                    cat_tr=cat_tr,
                    text_tr=text_tr,
                    d_cols=d_cols,
                    eval_x_list=[x_sva_g, x_ova_g, x_te_g],
                    eval_pool_list=[p_sva_g, p_ova_g, p_te_g],
                    target_venues=grp_venues,
                    seed_base=eff_seed + seed_off + k * 100 + (grp_i + 1) * 10,
                )

                if loc_sva is not None and int(np.sum(sub_va_mask)) >= 8:
                    beta_g = _tune_beta_ordinal_bce(
                        global_p_gt=global_p_gt_sub_va[sub_va_mask],
                        local_p_gt=loc_sva,
                        y_sub_va=y_sub_va[sub_va_mask],
                        beta_grid=beta_grid,
                        min_rows=8,
                    )
                else:
                    beta_g = 0.0
                fold_betas[grp_name] = float(beta_g)

                if np.any(va_mask) and loc_va is not None and beta_g > 0.0:
                    g_l = logit(np.clip(global_p_gt_va[va_mask], 1e-5, 1.0 - 1e-5))
                    l_l = logit(np.clip(loc_va, 1e-5, 1.0 - 1e-5))
                    p_gt_va_final[va_mask] = expit((1.0 - beta_g) * g_l + beta_g * l_l)

                if p_gt_te_final is not None and np.any(te_mask) and loc_te is not None and beta_g > 0.0:
                    g_l = logit(np.clip(global_p_gt_te[te_mask], 1e-5, 1.0 - 1e-5))
                    l_l = logit(np.clip(loc_te, 1e-5, 1.0 - 1e-5))
                    p_gt_te_final[te_mask] = expit((1.0 - beta_g) * g_l + beta_g * l_l)

            betas_per_fold.append(fold_betas)
            out_va.append(ordinal_gt_to_probs(p_gt_va_final))
            if p_gt_te_final is not None:
                out_te.append(ordinal_gt_to_probs(p_gt_te_final))

        return {"va": out_va, "te": out_te, "betas_per_fold": betas_per_fold}

    with resource_monitor(f"session11:{name}", logger=_LOGGER) as st:
        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    beta_means_l1 = {
        g: float(np.mean([fb.get(g, 0.0) for fb in res_l1["betas_per_fold"]])) for g in groups
    }
    beta_means_l2 = {
        g: float(np.mean([fb.get(g, 0.0) for fb in res_l2["betas_per_fold"]])) for g in groups
    }

    res = save_all_oof_test_eval_helper(
        name=name,
        family="venue_specialists_v6",
        formulation="soft_routed_hierarchical_shrinkage_ordinal_v6",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s11.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s11.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "other_venue_weight": other_w,
            "lgbm_cat_blend": blend_w,
            "beta_grid": beta_grid,
            "beta_means_l1": beta_means_l1,
            "beta_means_l2": beta_means_l2,
            "betas_per_fold_l1": res_l1["betas_per_fold"],
            "betas_per_fold_l2": res_l2["betas_per_fold"],
            "groups": groups,
            "fallback_group": fallback_group,
            "lgbm_params": {k: v for k, v in lgb_params.items() if k not in {"n_jobs", "verbose"}},
            "lgbm_early_stopping_rounds": lgb_es,
            "catboost_params": cb_params,
            "cat_features": cat_cols,
            "text_features": text_cols,
            "encoder_logit_jitter_std": jitter_std,
            "catboost_task_type": used_cb_task_type,
            "n_dense_features": n_dense_ref,
            "view": "S2-v6-Full2494",
        },
        out_dir=None,
    )
    _attach_per_venue_aucs(res, train_df, id_thresh)
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def build_wp2_comparison_report(
    v6_results: Sequence[ModelResult],
    s11: dict[str, Any],
    train_df: pd.DataFrame,
    stage2_l1: dict[str, Any],
) -> dict[str, Any]:
    """Build & save `artifacts/session11/wp2_stage2_v6_comparison.json` vs S8 v4 baselines."""
    id_thresh = int(s11["id_threshold"])
    s8_dir = Path(s11["models_s8_dir"])
    art_s11_dir = Path(s11["artifacts_s11_dir"])

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    venues_all = np.asarray(
        [str(v).strip().lower() for v in train_df["venue"].fillna("unknown").tolist()],
        dtype=object,
    )
    ge_mask = ids_all >= id_thresh
    y_ge = y_all[ge_mask]
    venues_ge = venues_all[ge_mask]

    def _summarize(res: ModelResult) -> dict[str, Any]:
        # Ensure per-venue AUCs exist (some S8 models did not persist *_main in params)
        if all(k in res.params for k in ("lics_main", "cav_main", "kr_main", "lpnmr_main")):
            v_aucs = {k: float(res.params[k]) for k in ("lics_main", "cav_main", "kr_main", "lpnmr_main")}
        else:
            v_aucs = _compute_per_venue_aucs(y_ge, res.oof_p_worth_l1, venues_ge, suffix="_main")

        return {
            "name": res.name,
            "l1_mean_298": float(res.metrics_l1["mean_298"]),
            "l1_p10_298": float(res.metrics_l1["p10_298"]),
            "l1_auc": float(res.metrics_l1["binary_auc"]),
            "lics_main": float(v_aucs["lics_main"]),
            "cav_main": float(v_aucs["cav_main"]),
            "kr_main": float(v_aucs["kr_main"]),
            "lpnmr_main": float(v_aucs["lpnmr_main"]),
            "cal_ll": float(res.metrics_l1["logloss_cal"]),
            "l2_mean_298": float(res.metrics_l2["mean_298"]),
            "l2_auc": float(res.metrics_l2["binary_auc"]),
            "wall_seconds": float(res.wall_seconds),
            "beta_means_l1": res.params.get("beta_means_l1"),
            "beta_means_l2": res.params.get("beta_means_l2"),
        }

    v6_by_name = {r.name: r for r in v6_results}
    pairs: list[dict[str, Any]] = []
    for v6_name, s8_name in _S8_BASELINE_PAIRING:
        r_v6 = v6_by_name[v6_name]
        s_v6 = _summarize(r_v6)
        entry: dict[str, Any] = {"v6": s_v6}
        if (s8_dir / f"{s8_name}.json").exists() and (s8_dir / f"{s8_name}.npz").exists():
            r_s8 = load_model_result(s8_name, s8_dir)
            s_s8 = _summarize(r_s8)
            entry["s8_baseline"] = s_s8
            entry["delta_v6_minus_s8"] = {
                "l1_mean_298": s_v6["l1_mean_298"] - s_s8["l1_mean_298"],
                "l1_auc": s_v6["l1_auc"] - s_s8["l1_auc"],
                "lics_main": s_v6["lics_main"] - s_s8["lics_main"],
                "cav_main": s_v6["cav_main"] - s_s8["cav_main"],
                "kr_main": s_v6["kr_main"] - s_s8["kr_main"],
                "lpnmr_main": s_v6["lpnmr_main"] - s_s8["lpnmr_main"],
                "cal_ll": s_v6["cal_ll"] - s_s8["cal_ll"],
                "l2_mean_298": s_v6["l2_mean_298"] - s_s8["l2_mean_298"],
                "l2_auc": s_v6["l2_auc"] - s_s8["l2_auc"],
            }
        pairs.append(entry)

    report = {
        "bridge_v6": {
            "n_total_cols": len(stage2_l1["feature_names"]),
            "n_block_a_cols": len(stage2_l1["block_a_cols"]),
            "n_block_b_cols": len(stage2_l1["block_b_cols"]),
            "n_block_c_cols": len(stage2_l1["block_c_cols"]),
            "selected_encoders": list(stage2_l1["selected_encoders"]),
            "selected_encoder_aucs": [float(a) for a in stage2_l1["selected_encoder_aucs"]],
            "zero_weak_encoders_lt_0785": bool(
                all(float(a) >= 0.785 for a in stage2_l1["selected_encoder_aucs"])
            ),
        },
        "models_comparison": pairs,
    }
    comp_path = art_s11_dir / "wp2_stage2_v6_comparison.json"
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_session11_stage2_v6_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session11.yaml",
    force_rebuild: bool = False,
    skip_existing: bool = True,
    out_dir: Path | None = None,
) -> tuple[list[ModelResult], dict[str, Any]]:
    """Train or deterministically reload all 4 Session 11 Stage-2 v6 models."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s11 = load_stage2_v6_settings(active_cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(s11["models_s11_dir"])
    art_s11_dir = Path(s11["artifacts_s11_dir"])
    comp_path = art_s11_dir / "wp2_stage2_v6_comparison.json"

    stage2_l1 = build_or_load_stage2_full2494_v6_cache(
        cfg=active_cfg,
        profile=active_profile,
        layer="layer1",
        config_path=config_path,
        force_rebuild=force_rebuild,
    )
    stage2_l2 = build_or_load_stage2_full2494_v6_cache(
        cfg=active_cfg,
        profile=active_profile,
        layer="layer2",
        config_path=config_path,
        force_rebuild=force_rebuild,
    )

    all_cached = all(
        (save_dir / f"{m}.json").exists() and (save_dir / f"{m}.npz").exists()
        for m in _STAGE2_V6_MODEL_NAMES
    )
    if (not force_rebuild) and skip_existing and all_cached:
        results = [load_model_result(m, save_dir) for m in _STAGE2_V6_MODEL_NAMES]
        if comp_path.exists():
            comparison = json.loads(comp_path.read_text(encoding="utf-8"))
        else:
            train_df, _ = _load_clean_train_test(active_cfg, s11)
            comparison = build_wp2_comparison_report(results, s11, train_df, stage2_l1)
        _LOGGER.info("Loaded %d cached Stage-2 v6 models from %s.", len(results), save_dir)
        return results, comparison

    train_df, test_df = _load_clean_train_test(active_cfg, s11)

    def _get_or_train(model_name: str, fn: Any) -> ModelResult:
        if (not force_rebuild) and skip_existing and (save_dir / f"{model_name}.json").exists() and (save_dir / f"{model_name}.npz").exists():
            _LOGGER.info("Reusing cached %s from %s", model_name, save_dir)
            return load_model_result(model_name, save_dir)
        return fn()

    res_lgb = _get_or_train(
        "lgbm_v6_residual_bc_clean",
        lambda: train_lgbm_v6_residual_bc_clean(
            active_cfg, active_profile, train_df, stage2_l1, stage2_l2, s11, out_dir=save_dir
        ),
    )
    res_cb = _get_or_train(
        "catboost_v6_multiclass_clean",
        lambda: train_catboost_v6_multiclass_clean(
            active_cfg, active_profile, train_df, test_df, stage2_l1, stage2_l2, s11, out_dir=save_dir
        ),
    )
    res_xgb = _get_or_train(
        "xgb_v6_multiclass_clean",
        lambda: train_xgb_v6_multiclass_clean(
            active_cfg, active_profile, train_df, stage2_l1, stage2_l2, s11, out_dir=save_dir
        ),
    )
    res_vs = _get_or_train(
        "venue_specialist_routed_v6",
        lambda: train_venue_specialist_routed_v6(
            active_cfg, active_profile, train_df, test_df, stage2_l1, stage2_l2, s11, out_dir=save_dir
        ),
    )

    results = [res_lgb, res_cb, res_xgb, res_vs]
    comparison = build_wp2_comparison_report(results, s11, train_df, stage2_l1)
    return results, comparison


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train/reload Session 11 Stage-2 v6 models.")
    parser.add_argument("--config", type=str, default="configs/session11.yaml", help="YAML config path.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild Bridge v6 and retrain all 4 models.")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU hardware profile.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=bool(args.force_cpu))

    results, comparison = run_session11_stage2_v6_models(
        cfg=cfg,
        profile=profile,
        config_path=args.config,
        force_rebuild=bool(args.force_rebuild),
    )
    print(json.dumps(comparison, indent=2))
    for r in results:
        _LOGGER.info(
            "Model %s: L1 298=%.5f AUC=%.5f CalLL=%.5f | L2 298=%.5f AUC=%.5f",
            r.name,
            r.metrics_l1["mean_298"],
            r.metrics_l1["binary_auc"],
            r.metrics_l1["logloss_cal"],
            r.metrics_l2["mean_298"],
            r.metrics_l2["binary_auc"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

"""Session 8 WP2: Sample-weighted Venue-Routed Specialists (`venue_specialist_routed_v4`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import roc_auc_score

from src.features.stage2_full2494_bridge import (
    build_or_load_stage2_full2494_cache,
    get_stage2_v4_fold_data,
    load_session8_settings,
)
from src.features.stage2_stack_features import apply_encoder_logit_jitter
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
    save_model_result,
)
from src.models.catboost_models import _assemble_cb_v4_df, _fit_cb_v2_classifier
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def compute_specialist_sample_weights(
    venues: Sequence[str] | np.ndarray,
    base_weights: np.ndarray,
    target_venues: Sequence[str],
    other_venue_weight: float,
) -> np.ndarray:
    """Compute fold-local specialist weights (1.0 for target group, other_venue_weight otherwise)."""
    v_arr = np.asarray([str(v).strip().lower() for v in venues], dtype=object)
    target_set = {str(t).strip().lower() for t in target_venues}
    is_target = np.isin(v_arr, list(target_set))
    mult = np.where(is_target, 1.0, float(other_venue_weight)).astype(np.float32)
    return (np.asarray(base_weights, dtype=np.float32) * mult).astype(np.float32)


def route_venue_to_specialist_group(
    venues: Sequence[str] | np.ndarray,
    groups: dict[str, Sequence[str]],
    fallback_group: str = "kr_lpnmr",
) -> np.ndarray:
    """Route each venue string strictly by venue name to its specialist group key."""
    venue_to_group: dict[str, str] = {}
    for g_name, v_list in groups.items():
        for v in v_list:
            venue_to_group[str(v).strip().lower()] = str(g_name)
    eff_fallback = fallback_group if fallback_group in groups else next(iter(groups.keys()))
    routed = [venue_to_group.get(str(v).strip().lower(), eff_fallback) for v in venues]
    return np.asarray(routed, dtype=object)


def _extract_venue_specialist_cfg(
    s8: dict[str, Any],
    profile: RuntimeProfile,
) -> dict[str, Any]:
    """Extract all venue specialist hyperparameters, groups, and feature lists from YAML."""
    vs_cfg = dict(s8.get("models_s8", {}).get("venue_specialists", {}) or {})
    s2_cfg = dict(s8.get("stage2_v4", {}) or {})
    cb_v4_cfg = dict(s8.get("models_s8", {}).get("catboost_v4", {}) or {})

    raw_groups = dict(vs_cfg.get("groups", {}) or {})
    groups = {str(k): [str(v).strip().lower() for v in vals] for k, vals in raw_groups.items()}
    if not groups:
        raise ValueError("models_s8.venue_specialists.groups must not be empty in configs/session8.yaml.")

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

    cat_features = [
        str(c) for c in vs_cfg.get("cat_features", cb_v4_cfg.get("cat_features", s2_cfg.get("cat_features", [])))
    ]
    text_features = [
        str(c) for c in vs_cfg.get("text_features", cb_v4_cfg.get("text_features", s2_cfg.get("text_features", [])))
    ]

    return {
        "other_venue_weight": float(vs_cfg.get("other_venue_weight", 0.25)),
        "lgbm_cat_blend": float(vs_cfg.get("lgbm_cat_blend", 0.50)),
        "groups": groups,
        "lgb_params": lgb_params,
        "lgb_early_stopping": lgb_es,
        "cb_params": cb_params,
        "cat_features": cat_features,
        "text_features": text_features,
    }


def _select_es_inner_val_for_threshold(
    sub_va_pos: np.ndarray,
    tr_idx: np.ndarray,
    venues_all: np.ndarray,
    target_venues: Sequence[str],
    other_venue_weight: float,
    y_all: np.ndarray,
    threshold: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select target-venue inner-val rows when viable (>= 8 rows & 2 classes), else weighted inner-val."""
    va_global = tr_idx[sub_va_pos]
    target_set = {str(v).strip().lower() for v in target_venues}
    is_target = np.isin(venues_all[va_global], list(target_set))

    if int(np.sum(is_target)) >= 8:
        pos_target = sub_va_pos[is_target]
        yb_target = (y_all[tr_idx[pos_target]] > threshold).astype(np.int64)
        if np.unique(yb_target).size >= 2:
            return pos_target, yb_target, np.ones(len(pos_target), dtype=np.float32)

    yb_full = (y_all[va_global] > threshold).astype(np.int64)
    w_full = np.where(is_target, 1.0, float(other_venue_weight)).astype(np.float32)
    return sub_va_pos, yb_full, w_full


def _fit_lgb_binary_weighted(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    w_va: np.ndarray,
    base_params: dict[str, Any],
    early_stopping_rounds: int,
    seed: int,
) -> lgb.LGBMClassifier | float:
    """Fit binary LightGBM with weighted inner-val early stopping."""
    if np.unique(y_tr).size < 2:
        return float(np.average(y_tr.astype(np.float64), weights=w_tr))
    clf = lgb.LGBMClassifier(objective="binary", random_state=int(seed), **base_params)
    if np.unique(y_va).size >= 2 and len(x_va) >= 5:
        clf.fit(
            x_tr,
            y_tr,
            sample_weight=w_tr,
            eval_set=[(x_va, y_va)],
            eval_sample_weight=[w_va],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
    else:
        clf.fit(x_tr, y_tr, sample_weight=w_tr)
    return clf


def _compute_per_venue_aucs(
    y_ge: np.ndarray,
    p_worth_ge: np.ndarray,
    venues_ge: np.ndarray,
    venue_names: Sequence[str] = ("lics", "cav", "kr", "lpnmr"),
    suffix: str = "_main",
) -> dict[str, float]:
    """Compute per-venue binary AUC (y > 1) diagnostics on ge713 rows."""
    y_worth = (np.asarray(y_ge, dtype=np.int64) > 1).astype(np.int64)
    v_arr = np.asarray([str(v).strip().lower() for v in venues_ge], dtype=object)
    out: dict[str, float] = {}
    for v_name in venue_names:
        mask = v_arr == str(v_name).lower()
        if int(np.sum(mask)) >= 2 and np.unique(y_worth[mask]).size >= 2:
            out[f"{v_name}{suffix}"] = float(roc_auc_score(y_worth[mask], p_worth_ge[mask]))
        else:
            out[f"{v_name}{suffix}"] = 0.5
    return out


def run_session8_venue_specialists(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session8.yaml",
    force_rebuild: bool = False,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train sample-weighted venue-routed LGBM+CatBoost ordinal specialists (`venue_specialist_routed_v4`)."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s8 = load_session8_settings(active_cfg, config_path=config_path)

    model_name = "venue_specialist_routed_v4"
    save_dir = Path(out_dir) if out_dir is not None else Path(s8["models_s8_dir"])
    eff_seed = int(s8.get("seed", 42))
    id_thresh = int(s8.get("id_threshold", 713))
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))
    jitter_std = float(s8.get("stage2_v4", {}).get("encoder_logit_jitter_std", 0.04))

    spec_cfg = _extract_venue_specialist_cfg(s8, active_profile)
    other_w = float(spec_cfg["other_venue_weight"])
    blend_w = float(spec_cfg["lgbm_cat_blend"])
    groups: dict[str, list[str]] = spec_cfg["groups"]
    lgb_params = spec_cfg["lgb_params"]
    lgb_es = int(spec_cfg["lgb_early_stopping"])
    cb_params = spec_cfg["cb_params"]
    cat_cols: list[str] = spec_cfg["cat_features"]
    text_cols: list[str] = spec_cfg["text_features"]

    set_global_determinism(eff_seed, use_gpu=active_profile.use_gpu)
    used_cb_task_type = str(active_profile.catboost_task_type)
    cb_threads = int(active_profile.n_jobs)

    with resource_monitor(f"session8:{model_name}", logger=_LOGGER) as st:
        stage2_l1 = build_or_load_stage2_full2494_cache(
            cfg=active_cfg, profile=active_profile, layer="layer1", config_path=config_path, force_rebuild=force_rebuild
        )
        stage2_l2 = build_or_load_stage2_full2494_cache(
            cfg=active_cfg, profile=active_profile, layer="layer2", config_path=config_path, force_rebuild=force_rebuild
        )

        s1_dir = Path(s8["artifacts_dir"])
        p_tr = s1_dir / "train_clean.parquet"
        p_te = s1_dir / "test_clean.parquet"
        if p_tr.exists() and p_te.exists():
            train_df = pd.read_parquet(p_tr)
            test_df = pd.read_parquet(p_te)
        else:
            raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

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
        routed_test_groups = route_venue_to_specialist_group(venues_test, groups)
        n_dense_ref = 0

        def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
            nonlocal used_cb_task_type, n_dense_ref
            cat_tr = np.asarray(cache["cat_tr"], dtype=str)
            cat_te = np.asarray(cache["cat_te"], dtype=str)
            text_tr = np.asarray(cache["text_tr"], dtype=str)
            text_te = np.asarray(cache["text_te"], dtype=str)

            out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
            for k in range(int(cache["n_folds"])):
                fd = get_stage2_v4_fold_data(cache, k, view="full")
                tr_idx = fd["train_idx"]
                va_idx = fd["val_idx"]
                tr_w_base = fd["train_weights"]
                x_tr_d, x_va_d, x_te_d, d_cols = fd["X_tr"], fd["X_va"], fd["X_te"], fd["col_names"]
                n_dense_ref = len(d_cols)

                routed_va_groups = route_venue_to_specialist_group(venues_all[va_idx], groups)
                va_probs_fold = np.zeros((len(va_idx), 5), dtype=np.float64)
                te_probs_fold = np.zeros((len(test_df), 5), dtype=np.float64) if is_l1 else None

                sub_tr_pos, sub_va_pos, _ = inner_train_val_split(
                    train_idx=tr_idx,
                    train_weights=tr_w_base,
                    y_all=y_all,
                    ids_all=ids_all,
                    id_threshold=id_thresh,
                    val_frac=inner_val_frac,
                    seed=eff_seed + seed_off + k,
                )
                sub_tr_global = tr_idx[sub_tr_pos]

                for grp_i, (grp_name, grp_venues) in enumerate(groups.items()):
                    va_mask = routed_va_groups == grp_name
                    te_mask = (routed_test_groups == grp_name) if is_l1 else np.zeros(len(test_df), dtype=bool)
                    if not np.any(va_mask) and not np.any(te_mask):
                        continue

                    tr_w_spec = compute_specialist_sample_weights(
                        venues_all[tr_idx], tr_w_base, grp_venues, other_w
                    )
                    sub_tr_w = tr_w_spec[sub_tr_pos]

                    x_sub_tr = apply_encoder_logit_jitter(
                        x_tr_d[sub_tr_pos],
                        d_cols,
                        std=jitter_std,
                        seed=eff_seed + seed_off + k * 31 + grp_i * 7,
                    )
                    y_sub_tr = y_all[sub_tr_global]

                    df_sub_tr = _assemble_cb_v4_df(
                        cat_tr[sub_tr_global], text_tr[sub_tr_global], cat_cols, text_cols, x_sub_tr, d_cols
                    )

                    x_va_g = x_va_d[va_mask]
                    va_idx_g = va_idx[va_mask]
                    outer_va_pool_g = (
                        Pool(
                            _assemble_cb_v4_df(
                                cat_tr[va_idx_g], text_tr[va_idx_g], cat_cols, text_cols, x_va_g, d_cols
                            ),
                            cat_features=cat_cols,
                            text_features=text_cols,
                        )
                        if np.any(va_mask)
                        else None
                    )

                    x_te_g = x_te_d[te_mask] if np.any(te_mask) else None
                    te_pool_g = (
                        Pool(
                            _assemble_cb_v4_df(
                                cat_te[te_mask], text_te[te_mask], cat_cols, text_cols, x_te_g, d_cols
                            ),
                            cat_features=cat_cols,
                            text_features=text_cols,
                        )
                        if (is_l1 and x_te_g is not None and np.any(te_mask))
                        else None
                    )

                    p_gt_lgb_va = np.empty((int(np.sum(va_mask)), 4), dtype=np.float64)
                    p_gt_cb_va = np.empty((int(np.sum(va_mask)), 4), dtype=np.float64)
                    p_gt_lgb_te = (
                        np.empty((int(np.sum(te_mask)), 4), dtype=np.float64)
                        if te_pool_g is not None
                        else None
                    )
                    p_gt_cb_te = (
                        np.empty((int(np.sum(te_mask)), 4), dtype=np.float64)
                        if te_pool_g is not None
                        else None
                    )

                    for col_i, th in enumerate((1, 2, 3, 4)):
                        yb_tr = (y_sub_tr > th).astype(np.int64)
                        es_pos, yb_va, w_va = _select_es_inner_val_for_threshold(
                            sub_va_pos=sub_va_pos,
                            tr_idx=tr_idx,
                            venues_all=venues_all,
                            target_venues=grp_venues,
                            other_venue_weight=other_w,
                            y_all=y_all,
                            threshold=th,
                        )
                        x_es_va = x_tr_d[es_pos]
                        es_global = tr_idx[es_pos]
                        seed_th = eff_seed + seed_off + k * 100 + grp_i * 10 + th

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
                        if np.any(va_mask):
                            p_gt_lgb_va[:, col_i] = (
                                np.full(int(np.sum(va_mask)), clf_lgb, dtype=np.float64)
                                if isinstance(clf_lgb, float)
                                else np.asarray(clf_lgb.predict_proba(x_va_g)[:, 1], dtype=np.float64)
                            )
                        if te_pool_g is not None and p_gt_lgb_te is not None and x_te_g is not None:
                            p_gt_lgb_te[:, col_i] = (
                                np.full(int(np.sum(te_mask)), clf_lgb, dtype=np.float64)
                                if isinstance(clf_lgb, float)
                                else np.asarray(clf_lgb.predict_proba(x_te_g)[:, 1], dtype=np.float64)
                            )

                        # 2) CatBoost binary threshold (with cat + text features)
                        if np.unique(yb_tr).size < 2 or np.unique(yb_va).size < 2:
                            const_p = float(np.average(yb_tr.astype(np.float64), weights=sub_tr_w))
                            if np.any(va_mask):
                                p_gt_cb_va[:, col_i] = const_p
                            if p_gt_cb_te is not None:
                                p_gt_cb_te[:, col_i] = const_p
                        else:
                            df_es_va = _assemble_cb_v4_df(
                                cat_tr[es_global], text_tr[es_global], cat_cols, text_cols, x_es_va, d_cols
                            )
                            tr_pool_b = Pool(
                                df_sub_tr,
                                label=yb_tr,
                                weight=sub_tr_w,
                                cat_features=cat_cols,
                                text_features=text_cols,
                            )
                            va_pool_b = Pool(
                                df_es_va,
                                label=yb_va,
                                weight=w_va,
                                cat_features=cat_cols,
                                text_features=text_cols,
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
                            if outer_va_pool_g is not None:
                                p_gt_cb_va[:, col_i] = clf_cb.predict_proba(outer_va_pool_g)[:, 1]
                            if te_pool_g is not None and p_gt_cb_te is not None:
                                p_gt_cb_te[:, col_i] = clf_cb.predict_proba(te_pool_g)[:, 1]

                    if np.any(va_mask):
                        probs_lgb_va = ordinal_gt_to_probs(p_gt_lgb_va)
                        probs_cb_va = ordinal_gt_to_probs(p_gt_cb_va)
                        probs_mix_va = blend_w * probs_lgb_va + (1.0 - blend_w) * probs_cb_va
                        probs_mix_va = np.clip(probs_mix_va, 1e-6, None)
                        probs_mix_va /= np.sum(probs_mix_va, axis=1, keepdims=True)
                        va_probs_fold[va_mask] = probs_mix_va

                    if te_probs_fold is not None and p_gt_lgb_te is not None and p_gt_cb_te is not None:
                        probs_lgb_te = ordinal_gt_to_probs(p_gt_lgb_te)
                        probs_cb_te = ordinal_gt_to_probs(p_gt_cb_te)
                        probs_mix_te = blend_w * probs_lgb_te + (1.0 - blend_w) * probs_cb_te
                        probs_mix_te = np.clip(probs_mix_te, 1e-6, None)
                        probs_mix_te /= np.sum(probs_mix_te, axis=1, keepdims=True)
                        te_probs_fold[te_mask] = probs_mix_te

                out["va"].append(va_probs_fold)
                if te_probs_fold is not None:
                    out["te"].append(te_probs_fold)
            return out

        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    res = save_all_oof_test_eval_helper(
        name=model_name,
        family="venue_specialists_v4",
        formulation="routed_lgbm_catboost_ordinal_full2494",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va"],
        l1_test_probs=res_l1["te"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va"],
        use_overrides=False,
        n_trials=int(s8.get("n_sim_trials", 1000)),
        seed=eff_seed,
        target_eval_n=int(s8.get("target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "other_venue_weight": other_w,
            "lgbm_cat_blend": blend_w,
            "groups": groups,
            "lgbm_params": {k: v for k, v in lgb_params.items() if k not in {"n_jobs", "verbose"}},
            "lgbm_early_stopping_rounds": lgb_es,
            "catboost_params": cb_params,
            "cat_features": cat_cols,
            "text_features": text_cols,
            "encoder_logit_jitter_std": jitter_std,
            "catboost_task_type": used_cb_task_type,
            "n_dense_features": n_dense_ref,
            "view": "S2-v4-Full2494",
        },
        out_dir=None,
    )

    ge713_mask = ids_all >= id_thresh
    y_ge = y_all[ge713_mask]
    venues_ge = venues_all[ge713_mask]
    aucs_l1 = _compute_per_venue_aucs(y_ge, res.oof_p_worth_l1, venues_ge, suffix="_main")
    aucs_l2 = _compute_per_venue_aucs(y_ge, res.oof_p_worth_l2, venues_ge, suffix="_main_l2")
    res.params.update(aucs_l1)
    res.params.update(aucs_l2)

    save_model_result(res, save_dir)
    return res

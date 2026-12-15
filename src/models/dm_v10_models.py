"""Session 17 WP3.1: Stage-2 & Pure Tabular Data Mining v10 Model Suite (0 LLM Training,
3-Layer CV: L1, L2_legacy, L2_true_author_group).

Trains 4 models on ``dm_v10_features_{l1,l2_legacy,l2_true}.npz`` (w_lt713=0.50, 3 seeds):
1. ``lgbm_v10_dm_hurdle_sep`` (Pure Tabular dm_v10 — 0 fine-tuned encoder, 0 LLM)
2. ``lgbm_v10_residual_nonllm_only`` (Stage-2 Residual 100% Non-LLM on 5 Non-LLM pillars)
3. ``catboost_v10_multiclass_nonllm`` (Stage-2 MultiClass 100% Non-LLM: Block A Non-LLM v10 + dm_v10 + 8 cat + 3 text)
4. ``lgbm_v10_residual_plus_s13llm`` (Stage-2 Residual on Non-LLM v10 + S13 Top-2 LLM ONLY — NO 8B/Gemma-4)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd

from src.features.dm_v10_reftitle_embeddings import (
    build_or_load_dm_v10_caches,
    load_session17_dm_settings,
)
from src.models.base import load_model_result
from src.models.dm_v8_pure_nonllm_models import (
    _apply_w_lt713_mask,
    _assemble_cb_df,
    _eval_and_build_result,
    _load_consensus_probs,
    _normalize_probs,
    _probs_to_cum_logit,
    _stratified_inner_split,
    _train_lgbm_hurdle_on_cache,
    _train_lgbm_ordinal_on_cache,
)
from src.models.dm_v9_models import _train_multi_seed_avg
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _load_block_a_nonllm_matrices(
    model_names: Sequence[str],
    search_dirs: Sequence[Path],
    primary_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load compact Block A features (logits + p_worth + mu_gain + entropy + cross-model stats)
    for strictly Non-LLM models across L1 (ge713), Test, L2_legacy, and L2_true."""
    for nm in model_names:
        if "llm_" in nm.lower():
            raise ValueError(f"Forbidden LLM model in Non-LLM Block A: {nm}")

    dirs = [primary_dir] + [d for d in search_dirs if d != primary_dir]
    l1_probs: list[np.ndarray] = []
    te_probs: list[np.ndarray] = []
    l2_probs: list[np.ndarray] = []
    l2t_probs: list[np.ndarray] = []

    for nm in model_names:
        found_dir = next((d for d in dirs if (d / f"{nm}.json").exists() and (d / f"{nm}.npz").exists()), None)
        if found_dir is None:
            raise FileNotFoundError(f"Block A model '{nm}' not found in {dirs}")
        res = load_model_result(nm, found_dir)
        p1 = _normalize_probs(res.oof_probs_l1)
        pt = _normalize_probs(res.test_probs_l1)
        p2 = _normalize_probs(res.oof_probs_l2)
        l2t_p = found_dir / f"{nm}_l2_true.npz"
        if l2t_p.exists():
            with np.load(l2t_p) as z:
                p2t = _normalize_probs(z["oof_probs_l2_true"])
        else:
            p2t = p2
        l1_probs.append(p1)
        te_probs.append(pt)
        l2_probs.append(p2)
        l2t_probs.append(p2t)

    def _featurize(prob_list: list[np.ndarray]) -> np.ndarray:
        cols: list[np.ndarray] = []
        pws: list[np.ndarray] = []
        mus: list[np.ndarray] = []
        ents: list[np.ndarray] = []
        for p in prob_list:
            lp = np.log(np.clip(p, 1e-6, 1.0))
            clog = lp - np.mean(lp, axis=1, keepdims=True)
            pw = 1.0 - p[:, 0]
            mu = p @ _GAINS
            ent = -np.sum(np.clip(p, 1e-7, 1.0) * np.log(np.clip(p, 1e-7, 1.0)), axis=1)
            cols.append(clog)
            cols.append(pw[:, None])
            cols.append(mu[:, None])
            cols.append(ent[:, None])
            pws.append(pw)
            mus.append(mu)
            ents.append(ent)
        pw_mat = np.column_stack(pws)
        mu_mat = np.column_stack(mus)
        ent_mat = np.column_stack(ents)
        summary = np.column_stack(
            [
                np.mean(pw_mat, axis=1),
                np.std(pw_mat, axis=1),
                np.max(pw_mat, axis=1) - np.min(pw_mat, axis=1),
                np.mean(mu_mat, axis=1),
                np.std(mu_mat, axis=1),
                np.max(mu_mat, axis=1) - np.min(mu_mat, axis=1),
                np.mean(ent_mat, axis=1),
            ]
        )
        cols.append(summary)
        return np.hstack(cols).astype(np.float32)

    return _featurize(l1_probs), _featurize(te_probs), _featurize(l2_probs), _featurize(l2t_probs)


def _train_catboost_stage2_nonllm_on_cache(
    cache_npz: Any,
    block_a_ge: np.ndarray,
    block_a_te: np.ndarray,
    *,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    max_folds: int = 10,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Stage-2 5-class CatBoost combining Block A Non-LLM v10 + dm_v10 + 8 cat + 3 text on ge713."""
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds))
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))

    cat_tr_all = cache_npz["cat_tr"]
    cat_te_all = cache_npz["cat_te"]
    text_tr_raw = cache_npz["text_tr"][:, :3]
    text_te_raw = cache_npz["text_te"][:, :3]
    text_tr_all = np.empty_like(text_tr_raw, dtype=object)
    text_te_all = np.empty_like(text_te_raw, dtype=object)
    for r in range(text_tr_raw.shape[0]):
        text_tr_all[r, 0] = str(text_tr_raw[r, 0] or "")[:200]
        text_tr_all[r, 1] = str(text_tr_raw[r, 1] or "")[:360]
        text_tr_all[r, 2] = str(text_tr_raw[r, 2] or "")[:200]
    for r in range(text_te_raw.shape[0]):
        text_te_all[r, 0] = str(text_te_raw[r, 0] or "")[:200]
        text_te_all[r, 1] = str(text_te_raw[r, 1] or "")[:360]
        text_te_all[r, 2] = str(text_te_raw[r, 2] or "")[:200]

    n_num = int(cache_npz["X_tr_0"].shape[1]) + int(block_a_ge.shape[1])
    num_cols = [f"f_{i}" for i in range(n_num)]
    cat_cols = [str(x) for x in cache_npz["cat_feature_names"]]
    text_cols = [str(x) for x in cache_npz["text_feature_names"]][:3]
    n_te = len(cat_te_all)

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    iters = int(params_cfg.get("iterations", 1100))
    lr = float(params_cfg.get("learning_rate", 0.042))
    depth = int(params_cfg.get("depth", 5))
    l2_reg = float(params_cfg.get("l2_leaf_reg", 14.0))
    es = int(params_cfg.get("early_stopping_rounds", 75))
    task_type = "GPU" if use_gpu else "CPU"

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va_raw = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te_raw = cache_npz[f"X_te_{fi}"].astype(np.float32)

        # Stage-2 trains strictly on ge713 rows so Block A OOF is 100% aligned & leak-free
        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, 0.0)
        tr_eff = tr_idx[keep_m]
        tr_ge = g2ge[tr_eff]
        va_ge = g2ge[va_idx]

        X_tr_full = np.hstack([X_tr_raw[keep_m], block_a_ge[tr_ge]]).astype(np.float32)
        X_va_full = np.hstack([X_va_raw, block_a_ge[va_ge]]).astype(np.float32)
        X_te_full = np.hstack([X_te_raw, block_a_te]).astype(np.float32)
        y_tr = y_all[tr_eff] - 1

        in_tr, in_va = _stratified_inner_split(y_tr + 1, val_frac=0.15, seed=seed + 37 * fi)
        df_tr = _assemble_cb_df(
            X_tr_full[in_tr], cat_tr_all[tr_eff[in_tr]], text_tr_all[tr_eff[in_tr]], num_cols, cat_cols, text_cols
        )
        df_iv = _assemble_cb_df(
            X_tr_full[in_va], cat_tr_all[tr_eff[in_va]], text_tr_all[tr_eff[in_va]], num_cols, cat_cols, text_cols
        )
        df_va = _assemble_cb_df(X_va_full, cat_tr_all[va_idx], text_tr_all[va_idx], num_cols, cat_cols, text_cols)
        df_te = _assemble_cb_df(X_te_full, cat_te_all, text_te_all, num_cols, cat_cols, text_cols)

        p_tr = Pool(df_tr, label=y_tr[in_tr], weight=w_tr[in_tr], cat_features=cat_cols, text_features=text_cols)
        p_iv = Pool(df_iv, label=y_tr[in_va], weight=w_tr[in_va], cat_features=cat_cols, text_features=text_cols)
        p_va = Pool(df_va, cat_features=cat_cols, text_features=text_cols)
        p_te = Pool(df_te, cat_features=cat_cols, text_features=text_cols)

        cb = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=iters,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=l2_reg,
            random_seed=seed + 100 * fi,
            task_type=task_type,
            thread_count=int(n_jobs),
            verbose=False,
        )
        try:
            cb.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es, verbose=False)
        except Exception:
            cb = CatBoostClassifier(
                loss_function="MultiClass",
                eval_metric="MultiClass",
                iterations=iters,
                learning_rate=lr,
                depth=depth,
                l2_leaf_reg=l2_reg,
                random_seed=seed + 100 * fi,
                task_type="CPU",
                thread_count=int(n_jobs),
                verbose=False,
            )
            cb.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es, verbose=False)

        oof_sum[va_ge] += _normalize_probs(cb.predict_proba(p_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(cb.predict_proba(p_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def train_all_session17_dm_v10_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session17_dm.yaml",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train or load all 4 Session 17 Stage-2 & Pure Tabular v10 models across L1, L2_legacy, and L2_true."""
    if cfg is None:
        cfg = load_config(config_path=config_path)
    eff_prof = profile or detect_hardware_profile()
    s17 = load_session17_dm_settings(cfg=cfg, config_path=config_path)
    s17_dir = s17["artifacts_s17_dir"]
    models_dir = s17["models_s17_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    summary_p = s17_dir / "wp3_dm_v10_models_summary.json"

    build_or_load_dm_v10_caches(cfg=cfg, config_path=config_path, force_rebuild=False)

    seed = int(s17["seed"])
    id_thresh = int(s17["id_threshold"])
    train_df = pd.read_parquet(s17["artifacts_dir"] / "train_clean.parquet")
    doi_tr = pd.read_parquet(s17["artifacts_dir"] / "doi_forensics_train.parquet")
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("").astype(str).to_numpy()
    sub_venues_ge = (
        doi_tr.loc[ge_mask, "sub_venue"].fillna("").astype(str).to_numpy()
        if "sub_venue" in doi_tr.columns
        else None
    )
    fzm_ge = (
        (train_df.loc[ge_mask, "is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    l1_npz = np.load(s17_dir / "dm_v10_features_l1.npz", allow_pickle=True)
    l2_leg_npz = np.load(s17_dir / "dm_v10_features_l2_legacy.npz", allow_pickle=True)
    l2_true_npz = np.load(s17_dir / "dm_v10_features_l2_true.npz", allow_pickle=True)

    m_cfg = dict(s17["dm_v10_models"])
    w_lt713 = float(m_cfg.get("w_lt713", 0.50))
    seeds_3 = [int(x) for x in m_cfg.get("seeds_3", [42, 1042, 2042])]
    n_jobs = int(eff_prof.n_jobs)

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

    # 1. lgbm_v10_dm_hurdle_sep (Pure Tabular dm_v10 — 0 fine-tuned encoder, 0 LLM, 3 seeds)
    nm = "lgbm_v10_dm_hurdle_sep"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_multi_seed_avg(
            _train_lgbm_hurdle_on_cache, seeds_3, l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs
        )
        o2, _ = _train_multi_seed_avg(
            _train_lgbm_hurdle_on_cache, seeds_3, l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs
        )
        o2t, _ = _train_multi_seed_avg(
            _train_lgbm_hurdle_on_cache, seeds_3, l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="gbdt_lgbm_hurdle_v10",
            formulation="hurdle_3seed_dm_v10_pure_tabular",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"w_lt713": w_lt713, "seeds": seeds_3, **m_cfg["lgbm_hurdle"]},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 2. lgbm_v10_residual_nonllm_only (Stage-2 Residual 100% Non-LLM, 3 seeds)
    nm = "lgbm_v10_residual_nonllm_only"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_names = list(m_cfg["residual_nonllm_consensus_models"])
        for cn in c_names:
            if "llm_" in cn.lower():
                raise ValueError(f"Forbidden LLM model in Non-LLM residual consensus: {cn}")
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(c_names, s17["model_search_dirs"], models_dir)
        res_params = dict(m_cfg["lgbm_residual"])
        o1, te = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l1_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=res_params,
            n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l1),
            init_score_te=_probs_to_cum_logit(c_te),
        )
        o2, _ = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l2_leg_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=res_params,
            n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2),
            init_score_te=_probs_to_cum_logit(c_te),
        )
        o2t, _ = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l2_true_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=res_params,
            n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2t),
            init_score_te=_probs_to_cum_logit(c_te),
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v10_residual_nonllm",
            formulation="residual_ordinal_3seed_0llm_v10",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"consensus": c_names, "seeds": seeds_3, **res_params},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 3. catboost_v10_multiclass_nonllm (Stage-2 MultiClass 100% Non-LLM: Block A Non-LLM + dm_v10 + 8 cat + 3 text)
    nm = "catboost_v10_multiclass_nonllm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        ba_names = list(m_cfg["block_a_nonllm_models"])
        ba_l1, ba_te, ba_l2, ba_l2t = _load_block_a_nonllm_matrices(ba_names, s17["model_search_dirs"], models_dir)
        cb_cfg = dict(m_cfg["catboost_stage2"])
        cb_max_l1 = int(cb_cfg.get("max_l1_folds", 10))
        o1, te = _train_catboost_stage2_nonllm_on_cache(
            l1_npz, ba_l1, ba_te, id_thresh=id_thresh, params_cfg=cb_cfg, seed=seed, n_jobs=n_jobs, max_folds=cb_max_l1, use_gpu=eff_prof.use_gpu
        )
        o2, _ = _train_catboost_stage2_nonllm_on_cache(
            l2_leg_npz, ba_l2, ba_te, id_thresh=id_thresh, params_cfg=cb_cfg, seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu
        )
        o2t, _ = _train_catboost_stage2_nonllm_on_cache(
            l2_true_npz, ba_l2t, ba_te, id_thresh=id_thresh, params_cfg=cb_cfg, seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v10_catboost_nonllm",
            formulation="multiclass_blocka_nonllm_dm_v10_8cat_3text",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"block_a_models": ba_names, **cb_cfg},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 4. lgbm_v10_residual_plus_s13llm (Stage-2 Residual on Non-LLM v10 + S13 Top-2 LLM ONLY — NO 8B / Gemma-4!)
    nm = "lgbm_v10_residual_plus_s13llm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_names = list(m_cfg["residual_s13llm_consensus_models"])
        for cn in c_names:
            if "qwen3_8b" in cn.lower() or "gemma4" in cn.lower():
                raise ValueError(f"Forbidden S14 LLM in S17 residual consensus: {cn}")
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(c_names, s17["model_search_dirs"], models_dir)
        res_params = dict(m_cfg["lgbm_residual"])
        o1, te = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l1_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=res_params,
            n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l1),
            init_score_te=_probs_to_cum_logit(c_te),
        )
        o2, _ = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l2_leg_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=res_params,
            n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2),
            init_score_te=_probs_to_cum_logit(c_te),
        )
        o2t, _ = _train_multi_seed_avg(
            _train_lgbm_ordinal_on_cache,
            seeds_3,
            l2_true_npz,
            w_lt713=0.0,
            id_thresh=id_thresh,
            params_cfg=res_params,
            n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2t),
            init_score_te=_probs_to_cum_logit(c_te),
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v10_residual_s13llm",
            formulation="residual_ordinal_3seed_s13top2llm_v10",
            oof_l1=o1,
            test_l1=te,
            oof_l2_leg=o2,
            oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"consensus": c_names, "seeds": seeds_3, **res_params},
            **common_eval_kw,
        )
        model_rows.append(row)

    payload = {
        "session": "session17_dm_v10",
        "w_lt713": w_lt713,
        "models": model_rows,
    }
    summary_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Session 17 WP3.1 Stage-2 & Pure Tabular v10 Models.")
    parser.add_argument("--config", type=str, default="configs/session17_dm.yaml")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "laptop", "pc"])
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    cfg = load_config(args.config)
    prof = detect_hardware_profile(force_cpu=(args.profile == "laptop"))
    out = train_all_session17_dm_v10_models(cfg=cfg, profile=prof, config_path=args.config, force_retrain=args.force_retrain)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

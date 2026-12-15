"""Session 19 WP2: Domain-Isolated Pure Tabular & Stage-2 Residual v12 Model Suite (0 Generative LLMs).

Trains and persists 4 models to ``artifacts/session19_dm/models/`` across all 3 CV layers
(L1 ge713, L2_legacy, L2_true_author_group), 3 seeds ``[42, 1042, 2042]``:
1. ``lgbm_v12_domain_routed_tabular`` — Pure Tabular (0 Encoder, 0 LLM): domain-isolated experts
   using ``w_lt713=0.0`` for ``cav+lics`` and ``w_lt713=0.50`` for ``kr+lpnmr`` (strictly in-fold).
2. ``lgbm_v12_residual_nonllm`` — Stage-2 LightGBM Residual on v12 Non-LLM Encoder Consensus +
   4 inter-encoder disagreement features + domain-isolated ``w_lt713`` + inner-val calibrated
   per-(venue,year) LambdaRank residual.
3. ``xgb_v12_residual_nonllm`` — Stage-2 XGBoost Ordinal Residual (``base_margin``) on v12 Non-LLM
   Encoder Consensus + 4 disagreement features + ``dm_v11``.
4. ``catboost_v12_residual_nonllm`` — Stage-2 CatBoost MultiClass on Block A v12 Non-LLM Encoders +
   4 disagreement features + ``dm_v11`` + 11 native cat features + 3 HTML-clean text features.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, logit
import xgboost as xgb
import yaml

from src.models.base import load_model_result, ordinal_gt_to_probs
from src.models.dm_v8_pure_nonllm_models import (
    _apply_w_lt713_mask,
    _eval_and_build_result,
    _normalize_probs,
    _probs_to_cum_logit,
    _stratified_inner_split,
)
from src.models.dm_v9_models import _train_multi_seed_avg
from src.models.dm_v10_models import (
    _load_block_a_nonllm_matrices,
    _train_catboost_stage2_nonllm_on_cache,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def load_session19_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session19_dm.yaml",
) -> dict[str, Any]:
    """Load Session 19 Pure Data Mining v12 YAML settings (0 LLMs)."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    p = Path(config_path)
    yaml_path = p if p.is_absolute() else (root / p)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 19 config YAML not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default_rel: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default_rel))
        pp = Path(str(val))
        return pp if pp.is_absolute() else (root / pp)

    model_search_dirs = [
        _res("models_s19_dir", "artifacts/session19_dm/models"),
        _res("models_s18_dir", "artifacts/session18_dm/models"),
        _res("models_s17_dir", "artifacts/session17_dm/models"),
        _res("models_s16_dir", "artifacts/session16_dm/models"),
        _res("models_s15_dir", "artifacts/session15_dm/models"),
        _res("models_s11_dir", "artifacts/session11/models"),
        _res("models_s10_dir", "artifacts/session10/models"),
        _res("models_s9_dir", "artifacts/session9/models"),
        _res("models_s8_dir", "artifacts/session8/models"),
        _res("models_s7_dir", "artifacts/session7/models"),
        _res("models_s6_dir", "artifacts/session6/models"),
        _res("models_s5_dir", "artifacts/session5/models"),
        _res("models_s4_final_dir", "artifacts/session4/models_final"),
        _res("models_s4_dir", "artifacts/session4/models"),
    ]
    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "w_lt713": float(raw.get("w_lt713", 0.50)),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s18_dir": _res("artifacts_s18_dir", "artifacts/session18_dm"),
        "artifacts_s19_dir": _res("artifacts_s19_dir", "artifacts/session19_dm"),
        "models_s18_dir": _res("models_s18_dir", "artifacts/session18_dm/models"),
        "models_s19_dir": _res("models_s19_dir", "artifacts/session19_dm/models"),
        "deep_enrichment_v5_path": _res("deep_enrichment_v5_path", "data/external/deep_scholarly_v5_struct.parquet"),
        "model_search_dirs": model_search_dirs,
        "dm_v12_models": dict(raw.get("dm_v12_models", {}) or {}),
        "optimization_s19_dm": dict(raw.get("optimization_s19_dm", {}) or {}),
    }


def _find_model_dir(name: str, search_dirs: Sequence[Path]) -> Path | None:
    for d in search_dirs:
        if (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
            return d
    return None


def discover_active_v12_encoders(
    candidate_names: Sequence[str],
    search_dirs: Sequence[Path],
    *,
    min_auc: float = 0.795,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Return strictly Non-LLM encoders passing `L1 AUC >= min_auc`, with audit details."""
    active: list[str] = []
    info: dict[str, dict[str, Any]] = {}
    for nm in candidate_names:
        low = str(nm).lower()
        if "llm_" in low or "qwen" in low or "gemma" in low or "nemotron" in low:
            raise ValueError(f"Session 19 WP2 forbids LLM encoder: {nm}")
        d = _find_model_dir(nm, search_dirs)
        if d is None:
            info[nm] = {"status": "MISSING_OR_ABORTED", "included": False}
            continue
        res = load_model_result(nm, d)
        auc = float(res.metrics_l1.get("binary_auc", 0.0))
        keep = auc >= float(min_auc)
        info[nm] = {
            "status": "INCLUDED" if keep else "BELOW_FLOOR",
            "included": bool(keep),
            "l1_auc": round(auc, 5),
            "l1_mean_298": round(float(res.metrics_l1.get("mean_298", 0.0)), 5),
            "dir": str(d),
        }
        if keep:
            active.append(nm)
    if not active:
        raise RuntimeError(f"No non-LLM encoders passed min_auc={min_auc} from {candidate_names}")
    return active, info


def _load_v12_encoder_consensus_and_disagreement(
    encoder_names: Sequence[str],
    search_dirs: Sequence[Path],
) -> dict[str, Any]:
    """Load consensus probs (ge713 + optional all2494) & 4 inter-encoder disagreement features.

    Disagreement features (4 cols):
      0: ``v12_enc_std_pw`` — std of ``p_worth`` across active encoders
      1: ``v12_ce_rag_minus_persona_mu`` — ``mu(CE-RAG) - mu(CE-Persona-3seed)``
      2: ``v12_ce_minus_bi1024_mu`` — ``mean_mu(CE) - mu(BGE-M3-1024 or BGE-Large)``
      3: ``v12_enc_entropy_mean`` — mean Shannon entropy across active encoders
    """
    per_l1: dict[str, np.ndarray] = {}
    per_all2494: dict[str, np.ndarray] = {}
    per_te: dict[str, np.ndarray] = {}
    per_l2: dict[str, np.ndarray] = {}
    per_l2t: dict[str, np.ndarray] = {}

    for nm in encoder_names:
        d = _find_model_dir(nm, search_dirs)
        if d is None:
            raise FileNotFoundError(f"Encoder '{nm}' not found in {search_dirs}")
        res = load_model_result(nm, d)
        per_l1[nm] = _normalize_probs(res.oof_probs_l1)
        per_te[nm] = _normalize_probs(res.test_probs_l1)
        per_l2[nm] = _normalize_probs(res.oof_probs_l2)

        with np.load(d / f"{nm}.npz") as z:
            if "oof_probs_all2494_l1" in z.files:
                per_all2494[nm] = _normalize_probs(z["oof_probs_all2494_l1"])

        l2t_p = d / f"{nm}_l2_true.npz"
        if l2t_p.exists():
            with np.load(l2t_p) as zt:
                per_l2t[nm] = _normalize_probs(zt["oof_probs_l2_true"])
        else:
            per_l2t[nm] = per_l2[nm]

    def _geom_consensus(p_map: dict[str, np.ndarray]) -> np.ndarray:
        logs = [np.log(np.clip(arr, 1e-6, 1.0)) for arr in p_map.values()]
        mean_log = np.mean(logs, axis=0)
        mean_log -= np.max(mean_log, axis=1, keepdims=True)
        ex = np.exp(mean_log)
        return _normalize_probs(ex / np.sum(ex, axis=1, keepdims=True))

    def _disagreement(p_map: dict[str, np.ndarray]) -> np.ndarray:
        names_k = list(p_map.keys())
        pws = np.column_stack([1.0 - p_map[k][:, 0] for k in names_k])
        mus = {k: p_map[k] @ _GAINS for k in names_k}
        ents = np.column_stack(
            [-np.sum(np.clip(p_map[k], 1e-7, 1.0) * np.log(np.clip(p_map[k], 1e-7, 1.0)), axis=1) for k in names_k]
        )
        std_pw = np.std(pws, axis=1)
        ent_mean = np.mean(ents, axis=1)

        if "ft_ce_rag_exemplar_bgem3_v12" in mus and "ft_ce_pair_persona_bgem3_v11_v4_3seed" in mus:
            ce_rag_diff = mus["ft_ce_rag_exemplar_bgem3_v12"] - mus["ft_ce_pair_persona_bgem3_v11_v4_3seed"]
        else:
            mu_mat = np.column_stack([mus[k] for k in names_k])
            ce_rag_diff = np.max(mu_mat, axis=1) - np.min(mu_mat, axis=1)

        ce_keys = [k for k in names_k if "_ce_" in k or "cross_encoder" in k]
        bi_key = (
            "ft_bge_m3_v12_rich_v4_1024"
            if "ft_bge_m3_v12_rich_v4_1024" in mus
            else ("ft_bge_large_v5_compact_swa" if "ft_bge_large_v5_compact_swa" in mus else names_k[-1])
        )
        ce_mu = np.mean([mus[k] for k in ce_keys], axis=0) if ce_keys else np.mean(list(mus.values()), axis=0)
        ce_minus_bi = ce_mu - mus[bi_key]

        return np.column_stack([std_pw, ce_rag_diff, ce_minus_bi, ent_mean]).astype(np.float32)

    all_have_2494 = len(per_all2494) == len(encoder_names)
    return {
        "cons_l1": _geom_consensus(per_l1),
        "cons_all2494": _geom_consensus(per_all2494) if all_have_2494 else None,
        "cons_te": _geom_consensus(per_te),
        "cons_l2": _geom_consensus(per_l2),
        "cons_l2t": _geom_consensus(per_l2t),
        "dis_l1": _disagreement(per_l1),
        "dis_all2494": _disagreement(per_all2494) if all_have_2494 else None,
        "dis_te": _disagreement(per_te),
        "dis_l2": _disagreement(per_l2),
        "dis_l2t": _disagreement(per_l2t),
        "dis_feature_names": [
            "v12_enc_std_pw",
            "v12_ce_rag_minus_persona_mu",
            "v12_ce_minus_bi1024_mu",
            "v12_enc_entropy_mean",
        ],
    }


def _fit_predict_hurdle_expert_single_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    *,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one Hurdle LightGBM expert (binary P(y>1) + conditional Huber + 3 ordinal thresholds)."""
    common = {
        "boosting_type": "gbdt",
        "learning_rate": float(params_cfg.get("learning_rate", 0.025)),
        "num_leaves": int(params_cfg.get("num_leaves", 23)),
        "min_child_samples": int(params_cfg.get("min_child_samples", 24)),
        "subsample": float(params_cfg.get("subsample", 0.75)),
        "subsample_freq": 1,
        "colsample_bytree": float(params_cfg.get("colsample_bytree", 0.35)),
        "reg_alpha": float(params_cfg.get("reg_alpha", 1.5)),
        "reg_lambda": float(params_cfg.get("reg_lambda", 12.0)),
        "extra_trees": bool(params_cfg.get("extra_trees", True)),
        "n_jobs": int(n_jobs),
        "verbose": -1,
    }
    n_est = int(params_cfg.get("n_estimators", 1400))
    es_rounds = int(params_cfg.get("early_stopping_rounds", 80))

    in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=seed + 19)
    yb_tr = (y_tr > 1).astype(np.int64)
    dtr_b = lgb.Dataset(X_tr[in_tr], label=yb_tr[in_tr], weight=w_tr[in_tr])
    dva_b = lgb.Dataset(X_tr[in_va], label=yb_tr[in_va], weight=w_tr[in_va], reference=dtr_b)
    m_bin = lgb.train(
        {**common, "objective": "binary", "metric": "binary_logloss", "seed": seed + 10},
        dtr_b,
        num_boost_round=n_est,
        valid_sets=[dva_b],
        callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
    )
    pw_va = np.clip(m_bin.predict(X_va, num_iteration=m_bin.best_iteration or n_est), 1e-5, 1.0 - 1e-5)
    pw_te = np.clip(m_bin.predict(X_te, num_iteration=m_bin.best_iteration or n_est), 1e-5, 1.0 - 1e-5)

    pos_mask = y_tr > 1
    X_pos = X_tr[pos_mask]
    y_pos = y_tr[pos_mask]
    w_pos = w_tr[pos_mask]
    pin_tr, pin_va = _stratified_inner_split(y_pos, val_frac=0.15, seed=seed + 29)

    q_gt_va = np.zeros((len(X_va), 3), dtype=np.float64)
    q_gt_te = np.zeros((len(X_te), 3), dtype=np.float64)
    for ti, th in enumerate((2, 3, 4)):
        yb_p = (y_pos > th).astype(np.int64)
        dtr_c = lgb.Dataset(X_pos[pin_tr], label=yb_p[pin_tr], weight=w_pos[pin_tr])
        dva_c = lgb.Dataset(X_pos[pin_va], label=yb_p[pin_va], weight=w_pos[pin_va], reference=dtr_c)
        mc = lgb.train(
            {**common, "objective": "binary", "metric": "binary_logloss", "seed": seed + 30 + ti},
            dtr_c,
            num_boost_round=n_est,
            valid_sets=[dva_c],
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        q_gt_va[:, ti] = np.clip(mc.predict(X_va, num_iteration=mc.best_iteration or n_est), 1e-5, 1.0 - 1e-5)
        q_gt_te[:, ti] = np.clip(mc.predict(X_te, num_iteration=mc.best_iteration or n_est), 1e-5, 1.0 - 1e-5)

    def _combine(pw: np.ndarray, q_gt: np.ndarray) -> np.ndarray:
        q_mono = np.minimum.accumulate(np.clip(q_gt, 1e-5, 1.0 - 1e-5), axis=1)
        p_gt = np.column_stack([pw, pw * q_mono[:, 0], pw * q_mono[:, 1], pw * q_mono[:, 2]])
        return _normalize_probs(ordinal_gt_to_probs(p_gt))

    return _combine(pw_va, q_gt_va), _combine(pw_te, q_gt_te)


def _train_lgbm_domain_routed_tabular_on_cache(
    cache_npz: Any,
    *,
    venues_tr_all: np.ndarray,
    venues_te_all: np.ndarray,
    cav_lics_venues: set[str],
    w_lt713_cav_lics: float,
    w_lt713_kr_lpnmr: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Domain-isolated Pure Tabular LightGBM Hurdle (0 Encoder, 0 LLM, strictly in-fold).

    Branch A (``cav + lics``) trains with ``w_lt713 = 0.0`` (removes 74.8%-worth iclp/kr<713 shift).
    Branch B (``kr + lpnmr``) trains with ``w_lt713 = 0.50`` (retains iclp->lpnmr & early kr signal).
    Routing uses ONLY unlabeled ``venue`` — 100% Zero-Leakage.
    """
    n_folds = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = int(cache_npz["X_te_0"].shape[0])

    v_tr_low = np.array([str(v).strip().lower() for v in venues_tr_all], dtype=object)
    v_te_low = np.array([str(v).strip().lower() for v in venues_te_all], dtype=object)
    te_is_cl = np.isin(v_te_low, list(cav_lics_venues))

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        # Branch A: cav + lics (w_lt713 = 0.0)
        keep_cl, w_cl = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, float(w_lt713_cav_lics))
        pr_va_cl, pr_te_cl = _fit_predict_hurdle_expert_single_fold(
            X_tr_raw[keep_cl], y_all[tr_idx[keep_cl]], w_cl, X_va, X_te,
            params_cfg=params_cfg, seed=seed + 300 * fi + 1, n_jobs=n_jobs,
        )

        # Branch B: kr + lpnmr (w_lt713 = 0.50)
        keep_kl, w_kl = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, float(w_lt713_kr_lpnmr))
        pr_va_kl, pr_te_kl = _fit_predict_hurdle_expert_single_fold(
            X_tr_raw[keep_kl], y_all[tr_idx[keep_kl]], w_kl, X_va, X_te,
            params_cfg=params_cfg, seed=seed + 300 * fi + 101, n_jobs=n_jobs,
        )

        va_is_cl = np.isin(v_tr_low[va_idx], list(cav_lics_venues))
        pr_va = np.where(va_is_cl[:, None], pr_va_cl, pr_va_kl)
        pr_te = np.where(te_is_cl[:, None], pr_te_cl, pr_te_kl)

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _normalize_probs(pr_va)
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(pr_te) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _train_lgbm_residual_v12_on_cache(
    cache_npz: Any,
    *,
    venues_tr_all: np.ndarray,
    venues_te_all: np.ndarray,
    years_tr_all: np.ndarray,
    cav_lics_venues: set[str],
    w_lt713_kr_lpnmr: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    init_score_ge: np.ndarray,
    init_score_te: np.ndarray,
    dis_ge: np.ndarray,
    dis_te: np.ndarray,
    init_score_all2494: np.ndarray | None = None,
    dis_all2494: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage-2 LightGBM Residual v12 with domain-isolated w_lt713 + disagreement + per-(venue,year) LambdaRank."""
    n_folds = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = int(cache_npz["X_te_0"].shape[0])

    v_tr_low = np.array([str(v).strip().lower() for v in venues_tr_all], dtype=object)
    v_te_low = np.array([str(v).strip().lower() for v in venues_te_all], dtype=object)
    te_is_cl = np.isin(v_te_low, list(cav_lics_venues))

    base_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": float(params_cfg.get("learning_rate", 0.024)),
        "num_leaves": int(params_cfg.get("num_leaves", 21)),
        "min_child_samples": int(params_cfg.get("min_child_samples", 26)),
        "subsample": float(params_cfg.get("subsample", 0.75)),
        "subsample_freq": 1,
        "colsample_bytree": float(params_cfg.get("colsample_bytree", 0.35)),
        "reg_alpha": float(params_cfg.get("reg_alpha", 1.8)),
        "reg_lambda": float(params_cfg.get("reg_lambda", 14.0)),
        "extra_trees": bool(params_cfg.get("extra_trees", True)),
        "n_jobs": int(n_jobs),
        "verbose": -1,
    }
    n_est = int(params_cfg.get("n_estimators", 1200))
    es_rounds = int(params_cfg.get("early_stopping_rounds", 75))
    rank_alpha_max = float(params_cfg.get("pairwise_rank_blend_alpha", 0.15))

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    def _fit_ordinal_branch(
        X_tr_aug: np.ndarray,
        y_tr: np.ndarray,
        w_tr: np.ndarray,
        init_tr: np.ndarray,
        X_va_aug: np.ndarray,
        init_va: np.ndarray,
        X_te_aug: np.ndarray,
        init_te: np.ndarray,
        tr_vy_keys: np.ndarray,
        branch_seed: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=branch_seed + 13)
        raw_iv = np.zeros((len(in_va), 4), dtype=np.float64)
        raw_va = np.zeros((len(X_va_aug), 4), dtype=np.float64)
        raw_te = np.zeros((len(X_te_aug), 4), dtype=np.float64)

        for th_i, thresh in enumerate((1, 2, 3, 4)):
            yb_tr = (y_tr > thresh).astype(np.int64)
            dtr = lgb.Dataset(X_tr_aug[in_tr], label=yb_tr[in_tr], weight=w_tr[in_tr], init_score=init_tr[in_tr, th_i])
            dva = lgb.Dataset(
                X_tr_aug[in_va], label=yb_tr[in_va], weight=w_tr[in_va], init_score=init_tr[in_va, th_i], reference=dtr
            )
            bst = lgb.train(
                {**base_params, "seed": branch_seed + 10 * th_i},
                dtr,
                num_boost_round=n_est,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            bi = bst.best_iteration or n_est
            raw_iv[:, th_i] = bst.predict(X_tr_aug[in_va], num_iteration=bi, raw_score=True) + init_tr[in_va, th_i]
            raw_va[:, th_i] = bst.predict(X_va_aug, num_iteration=bi, raw_score=True) + init_va[:, th_i]
            raw_te[:, th_i] = bst.predict(X_te_aug, num_iteration=bi, raw_score=True) + init_te[:, th_i]

        # Optional per-(venue, year) LambdaRank residual shift calibrated strictly on inner-val NLL
        if rank_alpha_max > 0.0 and len(in_tr) >= 50:
            order_tr = np.argsort(tr_vy_keys[in_tr], kind="mergesort")
            idx_tr_s = in_tr[order_tr]
            _, grp_tr = np.unique(tr_vy_keys[idx_tr_s], return_counts=True)
            order_iv = np.argsort(tr_vy_keys[in_va], kind="mergesort")
            idx_iv_s = in_va[order_iv]
            _, grp_iv = np.unique(tr_vy_keys[idx_iv_s], return_counts=True)

            dtr_rk = lgb.Dataset(X_tr_aug[idx_tr_s], label=(y_tr[idx_tr_s] - 1).astype(np.int32), group=grp_tr)
            dva_rk = lgb.Dataset(
                X_tr_aug[idx_iv_s], label=(y_tr[idx_iv_s] - 1).astype(np.int32), group=grp_iv, reference=dtr_rk
            )
            rk_params = {
                **base_params,
                "objective": "lambdarank",
                "metric": "ndcg",
                "ndcg_eval_at": [10, 25],
                "label_gain": [0, 1, 2, 3, 4],
                "seed": branch_seed + 77,
            }
            bst_rk = lgb.train(
                rk_params,
                dtr_rk,
                num_boost_round=min(500, n_est),
                valid_sets=[dva_rk],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            bi_rk = bst_rk.best_iteration or 100
            rk_iv = bst_rk.predict(X_tr_aug[in_va], num_iteration=bi_rk)
            rk_va = bst_rk.predict(X_va_aug, num_iteration=bi_rk)
            rk_te = bst_rk.predict(X_te_aug, num_iteration=bi_rk)
            rk_mean = float(np.mean(rk_iv))
            rk_std = max(float(np.std(rk_iv)), 1e-6)
            rk_iv_z = (rk_iv - rk_mean) / rk_std
            rk_va_z = (rk_va - rk_mean) / rk_std
            rk_te_z = (rk_te - rk_mean) / rk_std

            # Choose rank shift alpha strictly minimizing inner-val 5-class logloss
            best_a = 0.0
            best_ll = float("inf")
            y_iv_idx = y_tr[in_va] - 1
            for a in (0.0, 0.04, 0.08, 0.12, rank_alpha_max):
                p_try = _normalize_probs(ordinal_gt_to_probs(expit(raw_iv + a * rk_iv_z[:, None])))
                ll = float(-np.mean(np.log(np.clip(p_try[np.arange(len(y_iv_idx)), y_iv_idx], 1e-7, 1.0))))
                if ll < best_ll:
                    best_ll = ll
                    best_a = float(a)
            if best_a > 0.0:
                raw_va = raw_va + best_a * rk_va_z[:, None]
                raw_te = raw_te + best_a * rk_te_z[:, None]

        return _normalize_probs(ordinal_gt_to_probs(expit(raw_va))), _normalize_probs(ordinal_gt_to_probs(expit(raw_te)))

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va_raw = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te_raw = cache_npz[f"X_te_{fi}"].astype(np.float32)

        va_ge = g2ge[va_idx]
        X_va_aug = np.hstack([X_va_raw, dis_ge[va_ge]]).astype(np.float32)
        X_te_aug = np.hstack([X_te_raw, dis_te]).astype(np.float32)
        init_va = init_score_ge[va_ge]
        init_te = init_score_te

        # Branch A (cav + lics): strictly ge713 (w_lt713 = 0.0)
        keep_cl, w_cl = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, 0.0)
        tr_cl = tr_idx[keep_cl]
        tr_cl_ge = g2ge[tr_cl]
        X_tr_cl = np.hstack([X_tr_raw[keep_cl], dis_ge[tr_cl_ge]]).astype(np.float32)
        vy_cl = np.array([f"{v_tr_low[r]}_{int(years_tr_all[r])}" for r in tr_cl], dtype=object)
        pr_va_cl, pr_te_cl = _fit_ordinal_branch(
            X_tr_cl, y_all[tr_cl], w_cl, init_score_ge[tr_cl_ge],
            X_va_aug, init_va, X_te_aug, init_te, vy_cl, seed + 400 * fi + 1,
        )

        # Branch B (kr + lpnmr): w_lt713 = 0.50 when all2494 consensus available (L1), else ge713
        if init_score_all2494 is not None and dis_all2494 is not None and w_lt713_kr_lpnmr > 0.0:
            keep_kl, w_kl = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, float(w_lt713_kr_lpnmr))
            tr_kl = tr_idx[keep_kl]
            X_tr_kl = np.hstack([X_tr_raw[keep_kl], dis_all2494[tr_kl]]).astype(np.float32)
            init_kl = init_score_all2494[tr_kl]
            vy_kl = np.array([f"{v_tr_low[r]}_{int(years_tr_all[r])}" for r in tr_kl], dtype=object)
            pr_va_kl, pr_te_kl = _fit_ordinal_branch(
                X_tr_kl, y_all[tr_kl], w_kl, init_kl,
                X_va_aug, init_va, X_te_aug, init_te, vy_kl, seed + 400 * fi + 201,
            )
            va_is_cl = np.isin(v_tr_low[va_idx], list(cav_lics_venues))
            pr_va = np.where(va_is_cl[:, None], pr_va_cl, pr_va_kl)
            pr_te = np.where(te_is_cl[:, None], pr_te_cl, pr_te_kl)
        else:
            pr_va, pr_te = pr_va_cl, pr_te_cl

        oof_sum[va_ge] += _normalize_probs(pr_va)
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(pr_te) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def _train_xgb_residual_v12_on_cache(
    cache_npz: Any,
    *,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    init_score_ge: np.ndarray,
    init_score_te: np.ndarray,
    dis_ge: np.ndarray,
    dis_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage-2 XGBoost Ordinal Residual (base_margin) on v12 Non-LLM Consensus + disagreement + dm_v11."""
    n_folds = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    n_te = int(cache_npz["X_te_0"].shape[0])

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "learning_rate": float(params_cfg.get("learning_rate", 0.024)),
        "max_depth": int(params_cfg.get("max_depth", 4)),
        "min_child_weight": float(params_cfg.get("min_child_weight", 22.0)),
        "subsample": float(params_cfg.get("subsample", 0.75)),
        "colsample_bytree": float(params_cfg.get("colsample_bytree", 0.35)),
        "reg_alpha": float(params_cfg.get("reg_alpha", 1.8)),
        "reg_lambda": float(params_cfg.get("reg_lambda", 15.0)),
        "nthread": int(n_jobs),
        "verbosity": 0,
    }
    n_est = int(params_cfg.get("n_estimators", 1200))
    es_rounds = int(params_cfg.get("early_stopping_rounds", 75))

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va_raw = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te_raw = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, 0.0)
        tr_eff = tr_idx[keep_m]
        tr_ge = g2ge[tr_eff]
        va_ge = g2ge[va_idx]

        X_tr_aug = np.hstack([X_tr_raw[keep_m], dis_ge[tr_ge]]).astype(np.float32)
        X_va_aug = np.hstack([X_va_raw, dis_ge[va_ge]]).astype(np.float32)
        X_te_aug = np.hstack([X_te_raw, dis_te]).astype(np.float32)
        y_tr = y_all[tr_eff]

        in_tr, in_va = _stratified_inner_split(y_tr, val_frac=0.15, seed=seed + 23 * fi)
        p_gt_va = np.zeros((len(va_idx), 4), dtype=np.float64)
        p_gt_te = np.zeros((n_te, 4), dtype=np.float64)

        for th_i, thresh in enumerate((1, 2, 3, 4)):
            yb_tr = (y_tr > thresh).astype(np.int64)
            dtr = xgb.DMatrix(X_tr_aug[in_tr], label=yb_tr[in_tr], weight=w_tr[in_tr])
            dtr.set_base_margin(init_score_ge[tr_ge[in_tr], th_i].astype(np.float32))
            dva = xgb.DMatrix(X_tr_aug[in_va], label=yb_tr[in_va], weight=w_tr[in_va])
            dva.set_base_margin(init_score_ge[tr_ge[in_va], th_i].astype(np.float32))
            d_eval_va = xgb.DMatrix(X_va_aug)
            d_eval_va.set_base_margin(init_score_ge[va_ge, th_i].astype(np.float32))
            d_eval_te = xgb.DMatrix(X_te_aug)
            d_eval_te.set_base_margin(init_score_te[:, th_i].astype(np.float32))

            bst = xgb.train(
                {**xgb_params, "seed": seed + 100 * fi + th_i},
                dtr,
                num_boost_round=n_est,
                evals=[(dva, "val")],
                early_stopping_rounds=es_rounds,
                verbose_eval=False,
            )
            best_it = int(getattr(bst, "best_iteration", n_est - 1)) + 1
            p_gt_va[:, th_i] = np.clip(bst.predict(d_eval_va, iteration_range=(0, best_it)), 1e-5, 1.0 - 1e-5)
            p_gt_te[:, th_i] = np.clip(bst.predict(d_eval_te, iteration_range=(0, best_it)), 1e-5, 1.0 - 1e-5)

        oof_sum[va_ge] += _normalize_probs(ordinal_gt_to_probs(p_gt_va))
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(ordinal_gt_to_probs(p_gt_te)) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def train_all_session19_dm_v12_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session19_dm.yaml",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train or load all 4 Session 19 WP2 Domain-Isolated & Stage-2 Residual v12 models (0 LLMs)."""
    if cfg is None:
        cfg = load_config(config_path=config_path)
    eff_prof = profile or detect_hardware_profile()
    s19 = load_session19_dm_settings(cfg=cfg, config_path=config_path)
    root = Path(s19["project_root"])
    s19_dir = Path(s19["artifacts_s19_dir"])
    models_dir = Path(s19["models_s19_dir"])
    s19_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    summary_p = s19_dir / "wp2_dm_v12_models_summary.json"

    m_cfg = dict(s19["dm_v12_models"])
    seed = int(s19["seed"])
    id_thresh = int(s19["id_threshold"])
    seeds_3 = [int(x) for x in m_cfg.get("seeds_3", [42, 1042, 2042])]
    cav_lics_set = {str(v).strip().lower() for v in m_cfg.get("cav_lics_venues", ["cav", "lics"])}
    w_cl = float(m_cfg.get("w_lt713_cav_lics", 0.0))
    w_kl = float(m_cfg.get("w_lt713_kr_lpnmr", 0.50))
    min_enc_auc = float(m_cfg.get("min_encoder_auc_floor", 0.795))

    train_df = pd.read_parquet(Path(s19["artifacts_dir"]) / "train_clean.parquet")
    test_df = pd.read_parquet(Path(s19["artifacts_dir"]) / "test_clean.parquet")
    doi_tr = pd.read_parquet(Path(s19["artifacts_dir"]) / "doi_forensics_train.parquet")
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    venues_tr_all = train_df["venue"].fillna("").astype(str).to_numpy()
    venues_te_all = test_df["venue"].fillna("").astype(str).to_numpy()
    years_tr_all = pd.to_numeric(train_df["year"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    venues_ge = venues_tr_all[ge_mask]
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

    def _p(rel: str) -> Path:
        pp = Path(str(rel))
        return pp if pp.is_absolute() else (root / pp)

    l1_npz = np.load(_p(m_cfg.get("dm_v11_l1_path", "artifacts/session18_dm/dm_v11_features_l1.npz")), allow_pickle=True)
    l2_leg_npz = np.load(
        _p(m_cfg.get("dm_v11_l2_legacy_path", "artifacts/session18_dm/dm_v11_features_l2_legacy.npz")), allow_pickle=True
    )
    l2_true_npz = np.load(
        _p(m_cfg.get("dm_v11_l2_true_path", "artifacts/session18_dm/dm_v11_features_l2_true.npz")), allow_pickle=True
    )

    active_encoders, encoder_audit = discover_active_v12_encoders(
        m_cfg["candidate_v12_encoders"], s19["model_search_dirs"], min_auc=min_enc_auc
    )
    _LOGGER.info("[S19 WP2] Active non-LLM v12 encoders (>= %.3f AUC): %s", min_enc_auc, active_encoders)

    n_jobs = int(eff_prof.n_jobs)
    use_gpu = bool(eff_prof.use_gpu)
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

    # 1. lgbm_v12_domain_routed_tabular (Pure Tabular 0 Encoder, 0 LLM, cav/lics w=0.0 vs kr/lpnmr w=0.50)
    nm = "lgbm_v12_domain_routed_tabular"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        kw_dr = dict(
            venues_tr_all=venues_tr_all,
            venues_te_all=venues_te_all,
            cav_lics_venues=cav_lics_set,
            w_lt713_cav_lics=w_cl,
            w_lt713_kr_lpnmr=w_kl,
            id_thresh=id_thresh,
            params_cfg=m_cfg["lgbm_domain_routed_tabular"],
            n_jobs=n_jobs,
        )
        o1, te = _train_multi_seed_avg(_train_lgbm_domain_routed_tabular_on_cache, seeds_3, l1_npz, **kw_dr)
        o2, _ = _train_multi_seed_avg(_train_lgbm_domain_routed_tabular_on_cache, seeds_3, l2_leg_npz, **kw_dr)
        o2t, _ = _train_multi_seed_avg(_train_lgbm_domain_routed_tabular_on_cache, seeds_3, l2_true_npz, **kw_dr)
        _, row = _eval_and_build_result(
            name=nm,
            family="gbdt_lgbm_domain_routed_v12",
            formulation="pure_tabular_dm_v11_domain_routed_w0_cl_w05_kl_3seed_0llm",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"w_lt713_cav_lics": w_cl, "w_lt713_kr_lpnmr": w_kl, "seeds": seeds_3, "zero_llm": True, "zero_block_a": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    # Load v12 non-LLM encoder consensus & 4 disagreement features for the 3 Stage-2 models
    enc_ctx = _load_v12_encoder_consensus_and_disagreement(active_encoders, s19["model_search_dirs"])
    b1_tr = _probs_to_cum_logit(enc_ctx["cons_l1"])
    b1_te = _probs_to_cum_logit(enc_ctx["cons_te"])
    b2_tr = _probs_to_cum_logit(enc_ctx["cons_l2"])
    b2t_tr = _probs_to_cum_logit(enc_ctx["cons_l2t"])
    b1_all2494 = _probs_to_cum_logit(enc_ctx["cons_all2494"]) if enc_ctx["cons_all2494"] is not None else None

    # 2. lgbm_v12_residual_nonllm
    nm = "lgbm_v12_residual_nonllm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        kw_lr_base = dict(
            venues_tr_all=venues_tr_all,
            venues_te_all=venues_te_all,
            years_tr_all=years_tr_all,
            cav_lics_venues=cav_lics_set,
            w_lt713_kr_lpnmr=w_kl,
            id_thresh=id_thresh,
            params_cfg=m_cfg["lgbm_residual_v12"],
            n_jobs=n_jobs,
            init_score_te=b1_te,
            dis_te=enc_ctx["dis_te"],
        )
        o1, te = _train_multi_seed_avg(
            _train_lgbm_residual_v12_on_cache, seeds_3, l1_npz,
            init_score_ge=b1_tr, dis_ge=enc_ctx["dis_l1"],
            init_score_all2494=b1_all2494, dis_all2494=enc_ctx["dis_all2494"],
            **kw_lr_base,
        )
        o2, _ = _train_multi_seed_avg(
            _train_lgbm_residual_v12_on_cache, seeds_3, l2_leg_npz,
            init_score_ge=b2_tr, dis_ge=enc_ctx["dis_l2"],
            init_score_all2494=None, dis_all2494=None,
            **kw_lr_base,
        )
        o2t, _ = _train_multi_seed_avg(
            _train_lgbm_residual_v12_on_cache, seeds_3, l2_true_npz,
            init_score_ge=b2t_tr, dis_ge=enc_ctx["dis_l2t"],
            init_score_all2494=None, dis_all2494=None,
            **kw_lr_base,
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v12_lgbm_residual_nonllm",
            formulation="residual_on_v12_nonllm_encoders_domain_isolated_rank_3seed_0llm",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"consensus_models": active_encoders, "seeds": seeds_3, "zero_llm": True, "disagreement_cols": enc_ctx["dis_feature_names"]},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 3. xgb_v12_residual_nonllm
    nm = "xgb_v12_residual_nonllm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        kw_x = dict(
            id_thresh=id_thresh,
            params_cfg=m_cfg["xgb_residual_v12"],
            n_jobs=n_jobs,
            init_score_te=b1_te,
            dis_te=enc_ctx["dis_te"],
        )
        o1, te = _train_multi_seed_avg(
            _train_xgb_residual_v12_on_cache, seeds_3, l1_npz,
            init_score_ge=b1_tr, dis_ge=enc_ctx["dis_l1"], **kw_x,
        )
        o2, _ = _train_multi_seed_avg(
            _train_xgb_residual_v12_on_cache, seeds_3, l2_leg_npz,
            init_score_ge=b2_tr, dis_ge=enc_ctx["dis_l2"], **kw_x,
        )
        o2t, _ = _train_multi_seed_avg(
            _train_xgb_residual_v12_on_cache, seeds_3, l2_true_npz,
            init_score_ge=b2t_tr, dis_ge=enc_ctx["dis_l2t"], **kw_x,
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v12_xgb_residual_nonllm",
            formulation="xgb_ordinal_residual_on_v12_nonllm_encoders_3seed_0llm",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"consensus_models": active_encoders, "seeds": seeds_3, "zero_llm": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    # 4. catboost_v12_residual_nonllm
    nm = "catboost_v12_residual_nonllm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        ba_l1, ba_te, ba_l2, ba_l2t = _load_block_a_nonllm_matrices(
            active_encoders, search_dirs=s19["model_search_dirs"], primary_dir=models_dir
        )
        ba_l1 = np.hstack([ba_l1, enc_ctx["dis_l1"]]).astype(np.float32)
        ba_te = np.hstack([ba_te, enc_ctx["dis_te"]]).astype(np.float32)
        ba_l2 = np.hstack([ba_l2, enc_ctx["dis_l2"]]).astype(np.float32)
        ba_l2t = np.hstack([ba_l2t, enc_ctx["dis_l2t"]]).astype(np.float32)

        cb_r_cfg = dict(m_cfg["catboost_residual_v12"])
        max_f = int(cb_r_cfg.get("max_l1_folds", 10))
        o1, te = _train_multi_seed_avg(
            _train_catboost_stage2_nonllm_on_cache, seeds_3, l1_npz, ba_l1, ba_te,
            id_thresh=id_thresh, params_cfg=cb_r_cfg, n_jobs=n_jobs, max_folds=max_f, use_gpu=use_gpu,
        )
        o2, _ = _train_multi_seed_avg(
            _train_catboost_stage2_nonllm_on_cache, seeds_3, l2_leg_npz, ba_l2, ba_te,
            id_thresh=id_thresh, params_cfg=cb_r_cfg, n_jobs=n_jobs, max_folds=5, use_gpu=use_gpu,
        )
        o2t, _ = _train_multi_seed_avg(
            _train_catboost_stage2_nonllm_on_cache, seeds_3, l2_true_npz, ba_l2t, ba_te,
            id_thresh=id_thresh, params_cfg=cb_r_cfg, n_jobs=n_jobs, max_folds=5, use_gpu=use_gpu,
        )
        _, row = _eval_and_build_result(
            name=nm,
            family="stage2_v12_catboost_nonllm",
            formulation="stage2_catboost_on_v12_nonllm_encoders_dm_v11_3seed_0llm",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0,
            params={"block_a_models": active_encoders, "seeds": seeds_3, "zero_llm": True},
            **common_eval_kw,
        )
        model_rows.append(row)

    # A/B domain isolation comparison vs S18 lgbm_v11_dm_hurdle_sep (shared w_lt713=0.50)
    ab_domain_iso: dict[str, Any] = {}
    s18_dir = Path(s19["models_s18_dir"])
    if (s18_dir / "lgbm_v11_dm_hurdle_sep.npz").exists():
        r_old = load_model_result("lgbm_v11_dm_hurdle_sep", s18_dir)
        r_new = load_model_result("lgbm_v12_domain_routed_tabular", models_dir)
        sv_old = r_old.metrics_l1.get("subvenue_aucs", {})
        sv_new = r_new.metrics_l1.get("subvenue_aucs", {})
        ab_domain_iso = {
            "baseline_w050_shared": {
                "model": "lgbm_v11_dm_hurdle_sep",
                "l1_mean_298": round(float(r_old.metrics_l1.get("mean_298", 0.0)), 5),
                "l1_auc": round(float(r_old.metrics_l1.get("binary_auc", 0.0)), 5),
                "l2_true_mean_298": round(float(r_old.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                "cav_main": sv_old.get("cav_main"),
                "lics_main": sv_old.get("lics_main"),
                "kr_main": sv_old.get("kr_main"),
                "lpnmr_main": sv_old.get("lpnmr_main"),
            },
            "domain_isolated_w0_cl_w05_kl": {
                "model": "lgbm_v12_domain_routed_tabular",
                "l1_mean_298": round(float(r_new.metrics_l1.get("mean_298", 0.0)), 5),
                "l1_auc": round(float(r_new.metrics_l1.get("binary_auc", 0.0)), 5),
                "l2_true_mean_298": round(float(r_new.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                "cav_main": sv_new.get("cav_main"),
                "lics_main": sv_new.get("lics_main"),
                "kr_main": sv_new.get("kr_main"),
                "lpnmr_main": sv_new.get("lpnmr_main"),
            },
            "delta_cav_main": round(float(sv_new.get("cav_main", 0.0)) - float(sv_old.get("cav_main", 0.0)), 5),
            "delta_lics_main": round(float(sv_new.get("lics_main", 0.0)) - float(sv_old.get("lics_main", 0.0)), 5),
            "delta_l1_298": round(float(r_new.metrics_l1.get("mean_298", 0.0)) - float(r_old.metrics_l1.get("mean_298", 0.0)), 5),
        }

    summary = {
        "session": "session19_dm",
        "zero_llm": True,
        "w_lt713_cav_lics": w_cl,
        "w_lt713_kr_lpnmr": w_kl,
        "seeds_3": seeds_3,
        "active_v12_encoders": active_encoders,
        "encoder_discovery_audit": encoder_audit,
        "domain_isolation_ab": ab_domain_iso,
        "models": model_rows,
    }
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 19 WP2: Domain-Isolated & Stage-2 Residual v12 Models (0 LLMs)")
    parser.add_argument("--config", type=str, default="configs/session19_dm.yaml")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    prof = detect_hardware_profile(force_cpu=bool(args.force_cpu))
    summary = train_all_session19_dm_v12_models(config_path=args.config, profile=prof, force_retrain=bool(args.force_retrain))
    for r in summary["models"]:
        sv = r.get("subvenue_aucs", {})
        print(
            f"[S19 WP2] {r['name']:32s} | L1={r['l1_mean_298']:.5f} AUC={r['l1_auc']:.5f} "
            f"CalLL={r['l1_cal_ll']:.5f} | L2l={r['l2_legacy_mean_298']:.5f} L2t={r['l2_true_mean_298']:.5f} "
            f"| cav={sv.get('cav_main', 0):.4f} lics={sv.get('lics_main', 0):.4f} kr={sv.get('kr_main', 0):.4f} lp={sv.get('lpnmr_main', 0):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

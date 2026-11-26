"""Session 10 WP1: Pure-Tabular v5 Feature Matrix (<= 240 cols, 0 Block A cols, 25 L1 + 5 L2 folds)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from src.features.citation_graph import (
    _resolve_enrichment_splits,
    compute_within_venue_citation_features,
)
from src.features.doi_forensics import build_doi_forensic_features
from src.features.dual_view_clean import (
    compute_clean_dual_view_block,
    prepare_clean_dual_view_context,
)
from src.features.itemset_rules import build_session3_itemset_matrices
from src.features.nested_oof_cache import (
    _compute_author_component_ids,
    build_or_load_session3_nested_oof_cache,
    get_fold_dense_matrices,
)
from src.features.stage2_full2494_bridge import (
    _BLOCK_C_S3_CURATED_COLS,
    _DEEP_V3_NUMERIC_COLS,
    _DEEP_V3_TE_STRING_COLS,
    _WITHIN_VY_8_COLS,
    _augment_itemset_matrices_with_deep_v3,
    _build_inner_cv_splits,
    _extract_clean_text_side_array,
    _normalize_layer_name,
    _tokenize_comma_field,
    compute_deep_v3_te_fold_block,
    compute_upgraded_cars_fold_block,
)
from src.optimization.cv_splitter import (
    _build_strata,
    build_layer1_splits,
    build_layer2_author_group_splits,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_FORBIDDEN_BLOCK_A_PREFIXES: tuple[str, ...] = ("s2_enc_", "enc_", "ft_")
_FORBIDDEN_DENSE_SUBSTRS: tuple[str, ...] = ("_svd_", "_nmf_", "_lda_", "_pca_", "_skm_", "_kmeans_")


def load_pure_tabular_v5_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 10 YAML settings and `pure_tabular_v5` parameters without hardcoding."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session10.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 10 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    v5_cfg = dict(raw.get("pure_tabular_v5", {}) or {})
    if not v5_cfg:
        raise KeyError(f"Missing 'pure_tabular_v5' section in {yaml_path}")

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", cv_cfg.get("seed", 42))),
        "id_threshold": int(raw.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        "n_splits": int(v5_cfg.get("n_splits", cv_cfg.get("n_splits", 5))),
        "n_repeats": int(v5_cfg.get("n_repeats", cv_cfg.get("n_repeats", 5))),
        "w_lt713": float(v5_cfg.get("w_lt713", raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75)))),
        "dup_weight": float(v5_cfg.get("dup_weight", raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5)))),
        "inner_val_frac": float(v5_cfg.get("inner_val_frac", raw.get("inner_val_frac", cv_cfg.get("inner_val_frac", 0.15)))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", raw.get("n_sim_trials", 1000))),
        "target_eval_n": int(cv_cfg.get("target_eval_n", raw.get("target_eval_n", 298))),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s3_dir": _res("artifacts_s3_dir", "artifacts/session3"),
        "artifacts_s7_dir": _res("artifacts_s7_dir", "artifacts/session7"),
        "artifacts_s10_dir": _res("artifacts_s10_dir", "artifacts/session10"),
        "models_s10_dir": _res("models_s10_dir", "artifacts/session10/models"),
        "models_s4_dir": _res("models_s4_dir", "artifacts/session4/models"),
        "external_enrichment_path": _res(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "deep_enrichment_v3_path": _res(
            "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"
        ),
        "dual_view_clean_l1_path": _res(
            "dual_view_clean_l1_path", "artifacts/session7/dual_view_clean_l1.npz"
        ),
        "dual_view_clean_l2_path": _res(
            "dual_view_clean_l2_path", "artifacts/session7/dual_view_clean_l2.npz"
        ),
        "pure_tabular_v5": v5_cfg,
    }


def _assert_zero_block_a_and_clean_names(feature_names: Sequence[str]) -> None:
    """Enforce ZERO fine-tuned encoder columns (Block A) and valid non-empty names."""
    bad_a = [c for c in feature_names if str(c).startswith(_FORBIDDEN_BLOCK_A_PREFIXES)]
    if bad_a:
        raise AssertionError(f"Block A encoder columns forbidden in Pure-Tabular v5: {bad_a[:10]}")
    if len(set(feature_names)) != len(feature_names):
        raise AssertionError("Duplicate feature names detected in Pure-Tabular v5.")


def _select_block1_s3_cols(
    s3_available_cols: Sequence[str],
    artifacts_s3_dir: Path,
    budget_b1: int,
) -> list[str]:
    """Select curated Session 3 core compact columns (0 Block A cols) up to `budget_b1`."""
    avail_set = {str(c) for c in s3_available_cols}
    curated = [c for c in _BLOCK_C_S3_CURATED_COLS if c in avail_set]
    curated_set = set(curated)

    views_path = artifacts_s3_dir / "feature_views.json"
    if views_path.exists():
        fv = json.loads(views_path.read_text(encoding="utf-8"))
        compact_pool = [str(c) for c in fv.get("view_compact_dense", s3_available_cols)]
    else:
        compact_pool = [
            str(c)
            for c in s3_available_cols
            if not any(sub in str(c) for sub in _FORBIDDEN_DENSE_SUBSTRS)
        ]

    # Exclude any dimensionality-reduction artifacts or Block A prefixes
    compact_clean = [
        c
        for c in compact_pool
        if c in avail_set
        and c not in curated_set
        and not c.startswith(_FORBIDDEN_BLOCK_A_PREFIXES)
        and not any(sub in c for sub in _FORBIDDEN_DENSE_SUBSTRS)
    ]

    # Prioritize explicit high-signal OOF/compact groups requested for Block 1
    p_lin = [
        c
        for c in compact_clean
        if c.startswith("oof_lin_ord_gt")
        or c in {"oof_lin_cnb_worth", "oof_lin_nbsvm_high", "oof_cos_global_L45_minus_L1"}
    ]
    p_emb_cons = [c for c in compact_clean if c.startswith("oof_emb_cons_")]
    p_emb_spec_prio = [
        c
        for c in compact_clean
        if c.startswith("oof_emb_specter2_")
        and (
            "_ord_" in c
            or "_ridge_" in c
            or "_linsv" in c
            or "L5_minus_L1" in c
            or "knn_gain_k15" in c
            or "knn_worth_k15" in c
        )
    ]
    p_abs_prio = [
        c
        for c in compact_clean
        if c.startswith("oof_abs_")
        and (
            "_ord_" in c
            or "logreg_worth" in c
            or "nbsvm_" in c
            or "L5_minus_L1" in c
            or "knn_gain_k15" in c
            or "knn_worth_k15" in c
        )
    ]
    p_rest_emb_abs = [
        c
        for c in compact_clean
        if (c.startswith("oof_emb_specter2_") or c.startswith("oof_abs_"))
        and c not in set(p_emb_spec_prio)
        and c not in set(p_abs_prio)
    ]

    ordered_extras: list[str] = []
    seen = set(curated)
    for group in (p_lin, p_emb_cons, p_emb_spec_prio, p_abs_prio, p_rest_emb_abs):
        for col in group:
            if col not in seen:
                seen.add(col)
                ordered_extras.append(col)

    combined = curated + ordered_extras
    if len(combined) > budget_b1:
        combined = combined[:budget_b1]
    _assert_zero_block_a_and_clean_names(combined)
    return combined


def _build_cat_side_arrays(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_tr: pd.DataFrame,
    doi_te: pd.DataFrame,
    cat_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build 5-column native categorical side arrays including `auth_missing_cat`."""
    def _one(df: pd.DataFrame, doi_df: pd.DataFrame) -> np.ndarray:
        col_map = {
            "venue_cat": df["venue"].fillna("unknown").astype(str).to_numpy(dtype=str),
            "sub_venue_cat": doi_df["sub_venue"].fillna("unknown").astype(str).to_numpy(dtype=str),
            "doi_prefix_cat": doi_df["doi_prefix"].fillna("other").astype(str).to_numpy(dtype=str),
            "springer_isbn_cat": doi_df["springer_isbn"].fillna("none").astype(str).to_numpy(dtype=str),
            "auth_missing_cat": df["is_author_missing"].fillna(0).astype(int).astype(str).to_numpy(dtype=str),
        }
        missing = [c for c in cat_cols if c not in col_map]
        if missing:
            raise KeyError(f"Unsupported cat_features requested in Pure-Tabular v5: {missing}")
        return np.column_stack([col_map[c] for c in cat_cols]).astype(str)

    return _one(train_df, doi_tr), _one(test_df, doi_te)


def _fit_predict_tfidf_svd_fold(
    texts_fit: list[str],
    texts_eval_list: list[list[str]],
    svd_dim: int,
    max_features: int,
    seed: int,
) -> list[np.ndarray]:
    """Fit TF-IDF + TruncatedSVD strictly on `texts_fit` (unlabeled) and transform eval batches."""
    n_fit = len(texts_fit)
    has_text = sum(1 for t in texts_fit if t.strip()) >= 5
    if not has_text or n_fit < 5:
        return [np.zeros((len(texts_fit), svd_dim), dtype=np.float32)] + [
            np.zeros((len(t_ev), svd_dim), dtype=np.float32) for t_ev in texts_eval_list
        ]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=int(max_features),
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float32,
    )
    try:
        x_fit = vec.fit_transform(texts_fit)
    except ValueError:
        vec = TfidfVectorizer(
            ngram_range=(1, 1),
            min_df=1,
            max_features=int(max_features),
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        try:
            x_fit = vec.fit_transform(texts_fit)
        except ValueError:
            return [np.zeros((len(texts_fit), svd_dim), dtype=np.float32)] + [
                np.zeros((len(t_ev), svd_dim), dtype=np.float32) for t_ev in texts_eval_list
            ]

    n_feats = int(x_fit.shape[1])
    if n_feats < 2:
        return [np.zeros((len(texts_fit), svd_dim), dtype=np.float32)] + [
            np.zeros((len(t_ev), svd_dim), dtype=np.float32) for t_ev in texts_eval_list
        ]

    n_comp = min(int(svd_dim), n_feats - 1, max(1, n_fit - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=int(seed))
    z_fit = svd.fit_transform(x_fit).astype(np.float32)

    def _pad(arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] == svd_dim:
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        out = np.zeros((arr.shape[0], svd_dim), dtype=np.float32)
        out[:, : arr.shape[1]] = arr
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    outs = [_pad(z_fit)]
    for t_ev in texts_eval_list:
        if len(t_ev) == 0:
            outs.append(np.empty((0, svd_dim), dtype=np.float32))
        else:
            x_ev = vec.transform(t_ev)
            outs.append(_pad(svd.transform(x_ev).astype(np.float32)))
    return outs


def _fit_predict_text_probes_disjoint(
    texts_fit: list[str],
    y_fit: np.ndarray,
    w_fit: np.ndarray,
    texts_eval_list: list[list[str]],
    ridge_alpha: float,
    logreg_c: float,
    max_features: int,
    seed: int,
) -> list[np.ndarray]:
    """Fit TF-IDF + Ridge(gain) + LogReg(worth) strictly on `texts_fit` and predict eval batches."""
    w_arr = np.asarray(w_fit, dtype=np.float64)
    w_sum = max(float(np.sum(w_arr)), 1e-12)
    g_fit = (np.asarray(y_fit, dtype=np.float64) - 1.0) / 4.0
    y_worth = (np.asarray(y_fit, dtype=np.int64) > 1).astype(np.int64)
    prior_g = float(np.sum(w_arr * g_fit) / w_sum)
    prior_w = float(np.sum(w_arr * y_worth) / w_sum)

    if sum(1 for t in texts_fit if t.strip()) < 5:
        return [
            np.column_stack(
                [
                    np.full(len(t_ev), prior_g, dtype=np.float32),
                    np.full(len(t_ev), prior_w, dtype=np.float32),
                ]
            )
            for t_ev in texts_eval_list
        ]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=int(max_features),
        sublinear_tf=True,
        lowercase=True,
        dtype=np.float32,
    )
    try:
        x_fit = vec.fit_transform(texts_fit)
    except ValueError:
        vec = TfidfVectorizer(
            ngram_range=(1, 1),
            min_df=1,
            max_features=int(max_features),
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float32,
        )
        try:
            x_fit = vec.fit_transform(texts_fit)
        except ValueError:
            x_fit = None

    if x_fit is None or x_fit.shape[1] == 0:
        return [
            np.column_stack(
                [
                    np.full(len(t_ev), prior_g, dtype=np.float32),
                    np.full(len(t_ev), prior_w, dtype=np.float32),
                ]
            )
            for t_ev in texts_eval_list
        ]

    reg = Ridge(alpha=float(ridge_alpha), random_state=int(seed))
    reg.fit(x_fit, g_fit, sample_weight=w_arr)

    has_two_cls = np.unique(y_worth).size >= 2
    if has_two_cls:
        clf = LogisticRegression(C=float(logreg_c), max_iter=500, random_state=int(seed) + 1)
        clf.fit(x_fit, y_worth, sample_weight=w_arr)
    else:
        clf = None

    outs: list[np.ndarray] = []
    for t_ev in texts_eval_list:
        if len(t_ev) == 0:
            outs.append(np.empty((0, 2), dtype=np.float32))
            continue
        x_ev = vec.transform(t_ev)
        p_g = np.clip(reg.predict(x_ev), 0.0, 1.0).astype(np.float32)
        if clf is not None:
            p_w = np.clip(clf.predict_proba(x_ev)[:, 1], 0.0, 1.0).astype(np.float32)
        else:
            p_w = np.full(len(t_ev), prior_w, dtype=np.float32)
        outs.append(np.column_stack([p_g, p_w]).astype(np.float32))
    return outs


def compute_deep_v3_text_svd_and_probes_fold_block(
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    fit_weights: np.ndarray,
    oa_intro_tr: list[str],
    oa_intro_te: list[str],
    auth_topics_tr: list[str],
    auth_topics_te: list[str],
    y_all: np.ndarray,
    inner_groups: np.ndarray,
    inner_strata: np.ndarray,
    svd_dim: int = 12,
    ridge_alpha: float = 15.0,
    logreg_c: float = 0.25,
    max_features: int = 4000,
    inner_cv_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute 12-dim unlabeled TF-IDF SVD + 4 inner-OOF linear probes for Deep v3 text fields."""
    fit_arr = np.asarray(fit_idx, dtype=np.int64)
    va_arr = np.asarray(val_idx, dtype=np.int64)
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    y_fit = np.asarray(y_all, dtype=np.int64)[fit_arr]

    # 1. 12-dim TruncatedSVD on (oa_intro_snippet + " " + author_career_topics_summary) fit strictly on fit_idx
    joint_fit = [f"{oa_intro_tr[i]} {auth_topics_tr[i]}".strip() for i in fit_arr.tolist()]
    joint_va = [f"{oa_intro_tr[i]} {auth_topics_tr[i]}".strip() for i in va_arr.tolist()]
    joint_te = [f"{a} {b}".strip() for a, b in zip(oa_intro_te, auth_topics_te)]

    svd_tr, svd_va, svd_te = _fit_predict_tfidf_svd_fold(
        texts_fit=joint_fit,
        texts_eval_list=[joint_va, joint_te],
        svd_dim=svd_dim,
        max_features=max_features,
        seed=seed,
    )

    # 2. 4 inner-OOF linear probes computed via 5-fold inner CV inside fit_idx (never in-sample)
    inner_splits = _build_inner_cv_splits(
        fit_idx=fit_arr,
        y_fit=y_fit,
        inner_groups=inner_groups,
        inner_strata=inner_strata,
        n_inner_folds=inner_cv_folds,
        seed=seed + 19,
    )
    oa_fit_texts = [oa_intro_tr[i] for i in fit_arr.tolist()]
    au_fit_texts = [auth_topics_tr[i] for i in fit_arr.tolist()]
    oa_va_texts = [oa_intro_tr[i] for i in va_arr.tolist()]
    au_va_texts = [auth_topics_tr[i] for i in va_arr.tolist()]

    oa_oof = np.zeros((len(fit_arr), 2), dtype=np.float32)
    au_oof = np.zeros((len(fit_arr), 2), dtype=np.float32)
    for in_tr_pos, in_va_pos in inner_splits:
        pos_tr_list = in_tr_pos.tolist()
        pos_va_list = in_va_pos.tolist()
        [oa_va_pred] = _fit_predict_text_probes_disjoint(
            texts_fit=[oa_fit_texts[p] for p in pos_tr_list],
            y_fit=y_fit[in_tr_pos],
            w_fit=w_fit[in_tr_pos],
            texts_eval_list=[[oa_fit_texts[p] for p in pos_va_list]],
            ridge_alpha=ridge_alpha,
            logreg_c=logreg_c,
            max_features=max_features,
            seed=seed + 31,
        )
        [au_va_pred] = _fit_predict_text_probes_disjoint(
            texts_fit=[au_fit_texts[p] for p in pos_tr_list],
            y_fit=y_fit[in_tr_pos],
            w_fit=w_fit[in_tr_pos],
            texts_eval_list=[[au_fit_texts[p] for p in pos_va_list]],
            ridge_alpha=ridge_alpha,
            logreg_c=logreg_c,
            max_features=max_features,
            seed=seed + 47,
        )
        oa_oof[in_va_pos] = oa_va_pred
        au_oof[in_va_pos] = au_va_pred

    oa_va_full, oa_te_full = _fit_predict_text_probes_disjoint(
        texts_fit=oa_fit_texts,
        y_fit=y_fit,
        w_fit=w_fit,
        texts_eval_list=[oa_va_texts, oa_intro_te],
        ridge_alpha=ridge_alpha,
        logreg_c=logreg_c,
        max_features=max_features,
        seed=seed + 61,
    )
    au_va_full, au_te_full = _fit_predict_text_probes_disjoint(
        texts_fit=au_fit_texts,
        y_fit=y_fit,
        w_fit=w_fit,
        texts_eval_list=[au_va_texts, auth_topics_te],
        ridge_alpha=ridge_alpha,
        logreg_c=logreg_c,
        max_features=max_features,
        seed=seed + 73,
    )

    col_names = [f"dv3_oa_intro_svd_{i}" for i in range(int(svd_dim))] + [
        "dv3_oa_intro_ridge_gain",
        "dv3_oa_intro_logreg_worth",
        "dv3_auth_topics_ridge_gain",
        "dv3_auth_topics_logreg_worth",
    ]
    x_tr_blk = np.hstack([svd_tr, oa_oof, au_oof]).astype(np.float32)
    x_va_blk = np.hstack([svd_va, oa_va_full, au_va_full]).astype(np.float32)
    x_te_blk = np.hstack([svd_te, oa_te_full, au_te_full]).astype(np.float32)
    return x_tr_blk, x_va_blk, x_te_blk, col_names


def _save_pure_tabular_v5_npz(cache: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "layer": np.array([cache["layer"]]),
        "n_folds": np.array([cache["n_folds"]], dtype=np.int64),
        "feature_names": np.array(cache["feature_names"], dtype=str),
        "block1_cols": np.array(cache["block1_cols"], dtype=str),
        "block2_cols": np.array(cache["block2_cols"], dtype=str),
        "block3_cols": np.array(cache["block3_cols"], dtype=str),
        "cat_feature_names": np.array(cache["cat_feature_names"], dtype=str),
        "text_feature_names": np.array(cache["text_feature_names"], dtype=str),
        "cat_tr": np.asarray(cache["cat_tr"], dtype=str),
        "cat_te": np.asarray(cache["cat_te"], dtype=str),
        "text_tr": np.asarray(cache["text_tr"], dtype=str),
        "text_te": np.asarray(cache["text_te"], dtype=str),
        "ids_all": np.asarray(cache["ids_all"], dtype=np.int64),
        "y_all": np.asarray(cache["y_all"], dtype=np.int64),
        "global_to_ge": np.asarray(cache["global_to_ge"], dtype=np.int64),
    }
    for k, fold in enumerate(cache["folds"]):
        payload[f"repeat_idx_{k}"] = np.array([fold["repeat_idx"]], dtype=np.int64)
        payload[f"fold_idx_{k}"] = np.array([fold["fold_idx"]], dtype=np.int64)
        payload[f"train_idx_{k}"] = np.asarray(fold["train_idx"], dtype=np.int64)
        payload[f"val_idx_{k}"] = np.asarray(fold["val_idx"], dtype=np.int64)
        payload[f"train_weights_{k}"] = np.asarray(fold["train_weights"], dtype=np.float32)
        payload[f"X_tr_{k}"] = np.asarray(fold["X_tr"], dtype=np.float32)
        payload[f"X_va_{k}"] = np.asarray(fold["X_va"], dtype=np.float32)
        payload[f"X_te_{k}"] = np.asarray(fold["X_te"], dtype=np.float32)
    np.savez_compressed(path, **payload)


def _load_pure_tabular_v5_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        layer = str(zf["layer"][0])
        n_folds = int(zf["n_folds"][0])
        feature_names = [str(c) for c in zf["feature_names"].tolist()]
        _assert_zero_block_a_and_clean_names(feature_names)
        folds: list[dict[str, Any]] = []
        for k in range(n_folds):
            folds.append(
                {
                    "fold_k": k,
                    "repeat_idx": int(zf[f"repeat_idx_{k}"][0]),
                    "fold_idx": int(zf[f"fold_idx_{k}"][0]),
                    "train_idx": zf[f"train_idx_{k}"].astype(np.int64),
                    "val_idx": zf[f"val_idx_{k}"].astype(np.int64),
                    "train_weights": zf[f"train_weights_{k}"].astype(np.float32),
                    "X_tr": zf[f"X_tr_{k}"].astype(np.float32),
                    "X_va": zf[f"X_va_{k}"].astype(np.float32),
                    "X_te": zf[f"X_te_{k}"].astype(np.float32),
                }
            )
        return {
            "layer": layer,
            "n_folds": n_folds,
            "cache_path": str(path),
            "feature_names": feature_names,
            "block1_cols": [str(c) for c in zf["block1_cols"].tolist()],
            "block2_cols": [str(c) for c in zf["block2_cols"].tolist()],
            "block3_cols": [str(c) for c in zf["block3_cols"].tolist()],
            "cat_feature_names": [str(c) for c in zf["cat_feature_names"].tolist()],
            "text_feature_names": [str(c) for c in zf["text_feature_names"].tolist()],
            "cat_tr": zf["cat_tr"].astype(str),
            "cat_te": zf["cat_te"].astype(str),
            "text_tr": zf["text_tr"].astype(str),
            "text_te": zf["text_te"].astype(str),
            "ids_all": zf["ids_all"].astype(np.int64),
            "y_all": zf["y_all"].astype(np.int64),
            "global_to_ge": zf["global_to_ge"].astype(np.int64),
            "folds": folds,
        }


def get_pure_tabular_v5_fold_data(cache: dict[str, Any], fold_k: int) -> dict[str, Any]:
    """Return fold matrices, indices, and weights for Pure-Tabular v5 fold `fold_k`."""
    fold = cache["folds"][int(fold_k)]
    return {
        "fold_k": int(fold["fold_k"]),
        "repeat_idx": int(fold["repeat_idx"]),
        "fold_idx": int(fold["fold_idx"]),
        "X_tr": fold["X_tr"],
        "X_va": fold["X_va"],
        "X_te": fold["X_te"],
        "col_names": list(cache["feature_names"]),
        "train_idx": fold["train_idx"],
        "val_idx": fold["val_idx"],
        "train_weights": fold["train_weights"],
    }


def _load_matching_dv_cache(
    dv_npz_path: Path,
    expected_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[int, dict[str, np.ndarray]], list[str]]:
    """Load precomputed dual_view_clean folds ONLY where train_idx & val_idx match 100%."""
    matched: dict[int, dict[str, np.ndarray]] = {}
    dv_cols: list[str] = []
    if not dv_npz_path.exists():
        return matched, dv_cols
    with np.load(dv_npz_path, allow_pickle=False) as zf:
        dv_cols = [str(c) for c in zf["feature_names"].tolist()]
        n_dv = int(zf["n_folds"][0])
        for k in range(min(n_dv, len(expected_folds))):
            tr_exp, va_exp = expected_folds[k]
            tr_dv = zf[f"train_idx_{k}"].astype(np.int64)
            va_dv = zf[f"val_idx_{k}"].astype(np.int64)
            if np.array_equal(tr_dv, tr_exp) and np.array_equal(va_dv, va_exp):
                matched[k] = {
                    "X_tr": zf[f"X_tr_{k}"].astype(np.float32),
                    "X_va": zf[f"X_va_{k}"].astype(np.float32),
                    "X_te": zf[f"X_te_{k}"].astype(np.float32),
                }
    return matched, dv_cols


def build_or_load_pure_tabular_v5_cache(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    layer: str = "layer1",
    config_path: str | Path = "configs/session10.yaml",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load Pure-Tabular v5 zero-leakage cache (<= 240 cols, 0 Block A cols)."""
    norm_layer = _normalize_layer_name(layer)
    suffix = "l1" if norm_layer == "layer1" else "l2"

    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s10 = load_pure_tabular_v5_settings(active_cfg, config_path=config_path)

    cache_path = Path(s10["artifacts_s10_dir"]) / f"pure_tabular_v5_{suffix}.npz"
    if cache_path.exists() and not force_rebuild:
        _LOGGER.info("Loading cached Pure-Tabular v5 (%s) from %s", norm_layer, cache_path)
        return _load_pure_tabular_v5_npz(cache_path)

    v5_cfg = dict(s10["pure_tabular_v5"])
    max_total_cols = int(v5_cfg["max_total_cols"])
    inner_cv_folds = int(v5_cfg["inner_cv_folds"])
    te_m_smooth = float(v5_cfg["te_m_smooth"])
    svd_dim = int(v5_cfg["oa_intro_svd_dim"])
    ridge_alpha = float(v5_cfg["oa_intro_ridge_alpha"])
    logreg_c = float(v5_cfg["oa_intro_logreg_C"])
    tfidf_max_features = int(v5_cfg["oa_intro_tfidf_max_features"])
    car_min_support = float(v5_cfg["car_min_support"])
    car_min_lift = float(v5_cfg["car_min_lift"])
    car_max_len = int(v5_cfg["car_max_len"])
    car_top_terms = int(v5_cfg["car_top_terms"])
    car_cols = [str(c) for c in v5_cfg["car_cols"]]
    cat_feature_names = [str(c) for c in v5_cfg["cat_features"]]
    text_feature_names = [str(c) for c in v5_cfg["text_features"]]

    seed = int(s10["seed"])
    id_thresh = int(s10["id_threshold"])
    n_splits = int(s10["n_splits"])
    n_repeats = int(s10["n_repeats"])
    w_lt713 = float(s10["w_lt713"])
    dup_weight = float(s10["dup_weight"])

    train_raw, test_raw, _ = load_raw_datasets(active_cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=id_thresh)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=id_thresh)

    n_train = len(train_df)
    n_test = len(test_df)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)
    strata_all = _build_strata(train_df)
    author_comps = _compute_author_component_ids(train_df)
    inner_groups = dup_groups if norm_layer == "layer1" else author_comps

    ge_global_idx = np.flatnonzero(ids_all >= id_thresh).astype(np.int64)
    global_to_ge = np.full(n_train, -1, dtype=np.int64)
    global_to_ge[ge_global_idx] = np.arange(len(ge_global_idx), dtype=np.int64)

    # 1. Load S3 cache (25 folds L1 or 5 folds L2) and verify exact split parity
    s3_cache = build_or_load_session3_nested_oof_cache(
        active_cfg,
        active_profile,
        w_lt713=w_lt713,
        dup_weight=dup_weight,
        layer=norm_layer,
    )
    if norm_layer == "layer1":
        ref_splits = build_layer1_splits(
            train_df=train_df,
            n_splits=n_splits,
            n_repeats=n_repeats,
            seed=seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )
    else:
        ref_splits = build_layer2_author_group_splits(
            train_df=train_df,
            n_splits=n_splits,
            seed=seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )

    s3_folds = list(s3_cache["folds"])
    if len(s3_folds) != len(ref_splits):
        raise ValueError(f"S3 fold count mismatch: {len(s3_folds)} vs {len(ref_splits)}")
    for k, (sp, s3_f) in enumerate(zip(ref_splits, s3_folds)):
        if not (
            np.array_equal(np.asarray(s3_f["train_idx"], dtype=np.int64), sp.train_idx)
            and np.array_equal(np.asarray(s3_f["val_idx"], dtype=np.int64), sp.val_idx)
        ):
            raise AssertionError(f"S3 {norm_layer} fold {k} split alignment mismatch.")

    # Compute keep_pos per fold to guarantee strict 0% duplicate-group overlap between train_idx and val_idx
    fold_specs: list[dict[str, Any]] = []
    for k, s3_f in enumerate(s3_folds):
        tr_raw_idx = np.asarray(s3_f["train_idx"], dtype=np.int64)
        va_idx = np.asarray(s3_f["val_idx"], dtype=np.int64)
        tr_w_raw = np.asarray(s3_f["train_weights"], dtype=np.float32)

        val_dup_set = set(dup_groups[va_idx].tolist())
        keep_mask = np.array(
            [int(dup_groups[r]) not in val_dup_set for r in tr_raw_idx.tolist()],
            dtype=bool,
        )
        keep_pos = np.flatnonzero(keep_mask).astype(np.int64)
        tr_idx = tr_raw_idx[keep_pos]
        tr_w = tr_w_raw[keep_pos]

        overlap = set(dup_groups[tr_idx].tolist()) & val_dup_set
        if overlap:
            raise AssertionError(f"Fold {k} ({norm_layer}) duplicate overlap detected: {overlap}")

        fold_specs.append(
            {
                "fold_k": k,
                "repeat_idx": int(s3_f["repeat_idx"]),
                "fold_idx": int(s3_f["fold_idx"]),
                "tr_raw_idx": tr_raw_idx,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "tr_w": tr_w,
                "keep_pos": keep_pos,
            }
        )

    # 2. Load Deep Enrichment v3, Base Enrichment, DOI Forensics
    deep_v3_all = pd.read_parquet(Path(s10["deep_enrichment_v3_path"]))
    v3_tr, v3_te = _resolve_enrichment_splits(train_df, test_df, deep_v3_all, active_cfg)

    s1_enr_all = pd.read_parquet(Path(s10["external_enrichment_path"]))
    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, s1_enr_all, active_cfg)
    doi_tr, doi_te = build_doi_forensic_features(train_df, test_df, active_cfg)

    # Block 2.1: 26 unlabeled Deep v3 numeric cols (24 + has_oa_intro + has_abstract_v3)
    v3_num_cols = list(_DEEP_V3_NUMERIC_COLS) + ["has_oa_intro", "has_abstract_v3"]
    x_v3_num_tr = np.nan_to_num(
        v3_tr[v3_num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    x_v3_num_te = np.nan_to_num(
        v3_te[v3_num_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    # Block 2.2: Tokenized Deep v3 strings for 8 fold-local inner-OOF TE cols
    te_str_cols = list(_DEEP_V3_TE_STRING_COLS)
    tr_tokens = {col: [_tokenize_comma_field(v) for v in v3_tr[col].tolist()] for col in te_str_cols}
    te_tokens = {col: [_tokenize_comma_field(v) for v in v3_te[col].tolist()] for col in te_str_cols}
    te_col_names: list[str] = []
    for col in te_str_cols:
        te_col_names.extend([f"dv3_te_{col}_gain", f"dv3_te_{col}_worth"])

    # Block 2.3: 8 unlabeled within-(venue, year) citation signals
    wv_tr_df, wv_te_df = compute_within_venue_citation_features(
        train_df, test_df, enr_tr, enr_te, cfg=active_cfg
    )
    wv_cols = list(_WITHIN_VY_8_COLS)
    x_wv_tr = np.nan_to_num(
        wv_tr_df[wv_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    x_wv_te = np.nan_to_num(
        wv_te_df[wv_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)

    # Block 2.4: Raw strings for 12-dim SVD + 4 inner-OOF linear probes
    oa_intro_tr = [" ".join(str(x).split()) for x in v3_tr["oa_intro_snippet"].fillna("").tolist()]
    oa_intro_te = [" ".join(str(x).split()) for x in v3_te["oa_intro_snippet"].fillna("").tolist()]
    auth_topics_tr = [
        " ".join(str(x).split()) for x in v3_tr["author_career_topics_summary"].fillna("").tolist()
    ]
    auth_topics_te = [
        " ".join(str(x).split()) for x in v3_te["author_career_topics_summary"].fillna("").tolist()
    ]
    svd_probe_cols = [f"dv3_oa_intro_svd_{i}" for i in range(svd_dim)] + [
        "dv3_oa_intro_ridge_gain",
        "dv3_oa_intro_logreg_worth",
        "dv3_auth_topics_ridge_gain",
        "dv3_auth_topics_logreg_worth",
    ]
    block2_cols = v3_num_cols + te_col_names + wv_cols + svd_probe_cols

    # 3. Block 3: Clean Dual-View (24 cols) + Upgraded FP-Growth CARs (7 cols)
    dv_npz_path = Path(
        s10["dual_view_clean_l1_path"] if norm_layer == "layer1" else s10["dual_view_clean_l2_path"]
    )
    # Match strictly against zero-overlap (tr_idx, va_idx) so no dup-overlap rows ever pollute dv fit_idx
    expected_clean_pairs = [(fs["tr_idx"], fs["va_idx"]) for fs in fold_specs]
    matched_dv, dv_cols_cached = _load_matching_dv_cache(dv_npz_path, expected_clean_pairs)
    _LOGGER.info(
        "Clean Dual-View (%s): %d/%d folds reused directly from %s",
        norm_layer,
        len(matched_dv),
        len(fold_specs),
        dv_npz_path,
    )

    dv_ctx: dict[str, Any] | None = None
    if len(matched_dv) < len(fold_specs):
        dv_ctx = prepare_clean_dual_view_context(
            cfg=active_cfg,
            config_path=active_cfg.project_root / "configs" / "session7.yaml",
            train_df=train_df,
            test_df=test_df,
        )
        dv_cols = [f"dv_{e}_ord_mu_c02" for e in []]  # resolved below from ctx
        from src.features.dual_view_clean import get_clean_dual_view_feature_names

        dv_cols = get_clean_dual_view_feature_names(dv_ctx["encoders"])
    else:
        dv_cols = dv_cols_cached

    block3_cols = list(dv_cols) + list(car_cols)

    # Itemset matrices for Upgraded CARs
    base_struct_tr, base_struct_te, base_struct_names, tok_tr, tok_te, tok_names = (
        build_session3_itemset_matrices(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_tr,
            doi_test_df=doi_te,
            enrichment_df=s1_enr_all,
        )
    )
    aug_struct_tr, aug_struct_te, aug_struct_names = _augment_itemset_matrices_with_deep_v3(
        base_struct_tr, base_struct_te, base_struct_names, v3_tr, v3_te
    )

    # 4. Block 1: S3 Core Compact columns trimmed to <= max_total_cols
    budget_b1 = max_total_cols - len(block2_cols) - len(block3_cols)
    if budget_b1 <= 0:
        raise ValueError(
            f"Block 2 ({len(block2_cols)}) + Block 3 ({len(block3_cols)}) >= max_total_cols={max_total_cols}"
        )
    block1_cols = _select_block1_s3_cols(
        s3_available_cols=s3_cache["feature_names"],
        artifacts_s3_dir=Path(s10["artifacts_s3_dir"]),
        budget_b1=budget_b1,
    )
    feature_names = block1_cols + block2_cols + block3_cols
    n_total = len(feature_names)
    if n_total > max_total_cols:
        raise ValueError(f"Total cols {n_total} exceeds max_total_cols={max_total_cols}")
    _assert_zero_block_a_and_clean_names(feature_names)

    # 5. CatBoost categorical + text side arrays
    cat_tr, cat_te = _build_cat_side_arrays(train_df, test_df, doi_tr, doi_te, cat_feature_names)
    text_tr = _extract_clean_text_side_array(train_df, v3_tr, text_feature_names)
    text_te = _extract_clean_text_side_array(test_df, v3_te, text_feature_names)

    test_idx_arr = np.arange(n_test, dtype=np.int64)

    def _build_one_fold(fs: dict[str, Any]) -> dict[str, Any]:
        k = int(fs["fold_k"])
        tr_idx = fs["tr_idx"]
        va_idx = fs["va_idx"]
        tr_w = fs["tr_w"]
        keep_pos = fs["keep_pos"]

        # Block 1: S3 Core Compact
        x_tr_b1_raw, x_va_b1, x_te_b1, b1_got = get_fold_dense_matrices(
            s3_cache, k, feature_mask=block1_cols
        )
        assert b1_got == block1_cols
        x_tr_b1 = x_tr_b1_raw[keep_pos]

        # Block 2.2: 8 Deep v3 inner-OOF TE cols
        x_tr_te, [x_va_te, x_te_te], te_cols_got = compute_deep_v3_te_fold_block(
            fit_idx=tr_idx,
            fit_weights=tr_w,
            eval_batches=[va_idx, test_idx_arr],
            is_test_batch=[False, True],
            tr_tokens=tr_tokens,
            te_tokens=te_tokens,
            te_cols=te_str_cols,
            y_all=y_all,
            inner_groups=inner_groups,
            inner_strata=strata_all,
            te_m_smooth=te_m_smooth,
            inner_cv_folds=inner_cv_folds,
            seed=seed + 100 + k,
        )
        assert te_cols_got == te_col_names

        # Block 2.4: 12-dim SVD + 4 inner-OOF linear probes
        x_tr_sp, x_va_sp, x_te_sp, sp_cols_got = compute_deep_v3_text_svd_and_probes_fold_block(
            fit_idx=tr_idx,
            val_idx=va_idx,
            fit_weights=tr_w,
            oa_intro_tr=oa_intro_tr,
            oa_intro_te=oa_intro_te,
            auth_topics_tr=auth_topics_tr,
            auth_topics_te=auth_topics_te,
            y_all=y_all,
            inner_groups=inner_groups,
            inner_strata=strata_all,
            svd_dim=svd_dim,
            ridge_alpha=ridge_alpha,
            logreg_c=logreg_c,
            max_features=tfidf_max_features,
            inner_cv_folds=inner_cv_folds,
            seed=seed + 300 + k,
        )
        assert sp_cols_got == svd_probe_cols

        x_tr_b2 = np.hstack([x_v3_num_tr[tr_idx], x_tr_te, x_wv_tr[tr_idx], x_tr_sp]).astype(np.float32)
        x_va_b2 = np.hstack([x_v3_num_tr[va_idx], x_va_te, x_wv_tr[va_idx], x_va_sp]).astype(np.float32)
        x_te_b2 = np.hstack([x_v3_num_te, x_te_te, x_wv_te, x_te_sp]).astype(np.float32)

        # Block 3.1: 24 Clean Dual-View cols
        if k in matched_dv:
            x_tr_dv = matched_dv[k]["X_tr"]
            x_va_dv = matched_dv[k]["X_va"]
            x_te_dv = matched_dv[k]["X_te"]
        else:
            assert dv_ctx is not None
            [x_tr_dv, x_va_dv, x_te_dv], dv_cols_got = compute_clean_dual_view_block(
                fit_idx=tr_idx,
                fit_weights=tr_w.astype(np.float64),
                eval_idx_batches=[tr_idx, va_idx, test_idx_arr],
                is_test_batch=[False, False, True],
                ctx=dv_ctx,
            )
            assert dv_cols_got == dv_cols

        # Block 3.2: 7 Upgraded FP-Growth CARs
        x_tr_car, x_va_car, x_te_car = compute_upgraded_cars_fold_block(
            fit_idx=tr_idx,
            val_idx=va_idx,
            struct_tr=aug_struct_tr,
            struct_te=aug_struct_te,
            tok_tr=tok_tr,
            tok_te=tok_te,
            struct_names=aug_struct_names,
            tok_names=tok_names,
            y_all=y_all,
            inner_groups=inner_groups,
            inner_strata=strata_all,
            min_support=car_min_support,
            min_lift=car_min_lift,
            max_len=car_max_len,
            top_terms=car_top_terms,
            inner_cv_folds=inner_cv_folds,
            seed=seed + 200 + k,
        )

        x_tr_b3 = np.hstack([x_tr_dv, x_tr_car]).astype(np.float32)
        x_va_b3 = np.hstack([x_va_dv, x_va_car]).astype(np.float32)
        x_te_b3 = np.hstack([x_te_dv, x_te_car]).astype(np.float32)

        x_tr = np.nan_to_num(np.hstack([x_tr_b1, x_tr_b2, x_tr_b3]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        x_va = np.nan_to_num(np.hstack([x_va_b1, x_va_b2, x_va_b3]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        x_te = np.nan_to_num(np.hstack([x_te_b1, x_te_b2, x_te_b3]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_va)) and np.all(np.isfinite(x_te))):
            raise AssertionError(f"Non-finite values detected in Pure-Tabular v5 fold {k}")
        assert x_tr.shape[1] == n_total and x_va.shape[1] == n_total and x_te.shape[1] == n_total

        return {
            "fold_k": k,
            "repeat_idx": int(fs["repeat_idx"]),
            "fold_idx": int(fs["fold_idx"]),
            "train_idx": tr_idx,
            "val_idx": va_idx,
            "train_weights": tr_w,
            "X_tr": x_tr,
            "X_va": x_va,
            "X_te": x_te,
        }

    n_workers = min(int(active_profile.n_jobs), len(fold_specs), 8)
    if n_workers > 1:
        folds_out = Parallel(n_jobs=n_workers, prefer="threads")(
            delayed(_build_one_fold)(fs) for fs in fold_specs
        )
    else:
        folds_out = [_build_one_fold(fs) for fs in fold_specs]
    folds_out.sort(key=lambda d: int(d["fold_k"]))

    cache = {
        "layer": norm_layer,
        "n_folds": len(folds_out),
        "cache_path": str(cache_path),
        "feature_names": feature_names,
        "block1_cols": block1_cols,
        "block2_cols": block2_cols,
        "block3_cols": block3_cols,
        "cat_feature_names": cat_feature_names,
        "text_feature_names": text_feature_names,
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "ids_all": ids_all,
        "y_all": y_all,
        "global_to_ge": global_to_ge,
        "folds": folds_out,
    }
    _save_pure_tabular_v5_npz(cache, cache_path)
    _LOGGER.info(
        "Built Pure-Tabular v5 (%s): %d folds, %d cols (B1=%d, B2=%d, B3=%d), 0 Block A cols -> %s",
        norm_layer,
        len(folds_out),
        len(feature_names),
        len(block1_cols),
        len(block2_cols),
        len(block3_cols),
        cache_path,
    )
    return cache


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Session 10 Pure-Tabular v5 caches (L1 & L2).")
    parser.add_argument("--config", type=str, default="configs/session10.yaml", help="YAML config path.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild cached .npz files.")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU profile.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=bool(args.force_cpu))

    for layer_name in ("layer1", "layer2"):
        c = build_or_load_pure_tabular_v5_cache(
            cfg=cfg,
            profile=profile,
            layer=layer_name,
            config_path=args.config,
            force_rebuild=bool(args.force_rebuild),
        )
        print(
            f"[{layer_name}] folds={c['n_folds']} cols={len(c['feature_names'])} "
            f"(B1={len(c['block1_cols'])}, B2={len(c['block2_cols'])}, B3={len(c['block3_cols'])}) "
            f"fold0_tr={len(c['folds'][0]['train_idx'])} fold0_va={len(c['folds'][0]['val_idx'])} "
            f"path={c['cache_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

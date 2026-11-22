"""Family 2: CatBoost MultiClass and 4-threshold Ordinal models with native text & categorical features."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.features.doi_forensics import build_doi_forensic_features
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

_TEXT_COLS = ["clean_title", "clean_authors"]
_CAT_COLS = ["venue_cat", "sub_venue_cat", "doi_prefix_cat", "springer_isbn_cat"]


def _build_text_cat_frame(
    df: pd.DataFrame,
    doi_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract clean text and categorical columns for CatBoost native handling."""
    clean_authors = (
        df["canonical_authors_str"]
        .fillna("")
        .astype(str)
        .str.replace("|", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    clean_authors = clean_authors.where(clean_authors != "", "missing_authors")
    clean_title = df["clean_title"].fillna("").astype(str).str.strip()
    clean_title = clean_title.where(clean_title != "", "empty_title")

    return pd.DataFrame(
        {
            "clean_title": clean_title.to_numpy(),
            "clean_authors": clean_authors.to_numpy(),
            "venue_cat": df["venue"].fillna("unknown").astype(str).to_numpy(),
            "sub_venue_cat": doi_df["sub_venue"].fillna("unknown").astype(str).to_numpy(),
            "doi_prefix_cat": doi_df["doi_prefix"].fillna("other").astype(str).to_numpy(),
            "springer_isbn_cat": doi_df["springer_isbn"].fillna("none").astype(str).to_numpy(),
        }
    )


def _assemble_cb_df(
    tc_df: pd.DataFrame,
    dense_mat: np.ndarray,
    dense_cols: list[str],
) -> pd.DataFrame:
    """Combine text+categorical DataFrame with leak-free dense float32 matrix."""
    dense_df = pd.DataFrame(dense_mat, columns=dense_cols, dtype=np.float32)
    return pd.concat([tc_df.reset_index(drop=True), dense_df], axis=1)


def _fit_cb_classifier(
    tr_pool: Pool,
    va_pool: Pool,
    params: dict[str, Any],
    task_type: str,
) -> CatBoostClassifier:
    """Fit CatBoostClassifier with automatic CPU fallback if GPU fails."""
    safe_params = {"allow_writing_files": False, **params}
    try:
        clf = CatBoostClassifier(**safe_params, task_type=task_type)
        clf.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)
        return clf
    except Exception as exc:
        if task_type == "GPU":
            _LOGGER.warning("CatBoost GPU failed (%s); falling back to CPU.", exc)
            clf = CatBoostClassifier(**safe_params, task_type="CPU")
            clf.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)
            return clf
        raise


def _prepare_tc_frames(
    cfg: ProjectConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if doi_train_df is None or doi_test_df is None:
        doi_tr_full, doi_te_full = build_doi_forensic_features(train_df, test_df, cfg)
        doi_tr = doi_train_df if doi_train_df is not None else doi_tr_full
        doi_te = doi_test_df if doi_test_df is not None else doi_te_full
    else:
        doi_tr, doi_te = doi_train_df, doi_test_df
    return _build_text_cat_frame(train_df, doi_tr), _build_text_cat_frame(test_df, doi_te)


def train_catboost_multiclass(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s2: dict[str, Any],
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    out_dir: Path | None = None,
    doi_test_df: pd.DataFrame | None = None,
) -> ModelResult:
    """Train and evaluate catboost_multiclass on Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s2.get("inner_val_frac", 0.15))

    hp = dict(s2.get("models", {}).get("catboost", {}) or {})
    depth = int(hp.get("depth", 5))
    l2_leaf_reg = float(hp.get("l2_leaf_reg", 10.0))
    learning_rate = float(hp.get("learning_rate", 0.04))
    iterations = int(hp.get("iterations", 900))
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 80))

    task_type = str(profile.catboost_task_type)
    thread_count = int(profile.n_jobs)
    tc_train, tc_test = _prepare_tc_frames(cfg, train_df, test_df, doi_train_df, doi_test_df)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + k,
            )

            df_sub_tr = _assemble_cb_df(tc_train.iloc[tr_idx[sub_tr_pos]], x_tr_d[sub_tr_pos], d_cols)
            df_sub_va = _assemble_cb_df(tc_train.iloc[tr_idx[sub_va_pos]], x_tr_d[sub_va_pos], d_cols)
            df_outer_va = _assemble_cb_df(tc_train.iloc[va_idx], x_va_d, d_cols)
            df_te = _assemble_cb_df(tc_test, x_te_d, d_cols) if is_l1 else None

            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            tr_pool = Pool(df_sub_tr, label=(y_sub_tr - 1), weight=sub_tr_w, cat_features=_CAT_COLS, text_features=_TEXT_COLS)
            va_pool = Pool(df_sub_va, label=(y_sub_va - 1), cat_features=_CAT_COLS, text_features=_TEXT_COLS)
            outer_va_pool = Pool(df_outer_va, cat_features=_CAT_COLS, text_features=_TEXT_COLS)
            te_pool = Pool(df_te, cat_features=_CAT_COLS, text_features=_TEXT_COLS) if df_te is not None else None

            params = {
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "early_stopping_rounds": early_stopping_rounds,
                "random_seed": seed + k,
                "allow_writing_files": False,
            }
            if task_type == "CPU":
                params["thread_count"] = thread_count
            clf = _fit_cb_classifier(tr_pool, va_pool, params, task_type=task_type)
            p_va = np.clip(clf.predict_proba(outer_va_pool), 1e-6, None)
            p_va /= np.sum(p_va, axis=1, keepdims=True)
            out["va"].append(p_va)
            if te_pool is not None:
                p_te = np.clip(clf.predict_proba(te_pool), 1e-6, None)
                p_te /= np.sum(p_te, axis=1, keepdims=True)
                out["te"].append(p_te)
        return out

    with resource_monitor("family2:catboost_multiclass", logger=_LOGGER) as st:
        mc_l1 = _run_layer(cache_l1, is_l1=True)
        mc_l2 = _run_layer(cache_l2, is_l1=False)

    n_dense = int(get_fold_dense_matrices(cache_l1, 0, feature_mask=feature_mask)[0].shape[1])
    return save_all_oof_test_eval_helper(
        name="catboost_multiclass",
        family="catboost",
        formulation="multiclass_text_cat",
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
            "depth": depth, "l2_leaf_reg": l2_leaf_reg, "learning_rate": learning_rate,
            "iterations": iterations, "early_stopping_rounds": early_stopping_rounds,
            "task_type": task_type, "n_dense_features": n_dense,
        },
        out_dir=out_dir,
    )


def train_catboost_ordinal(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s2: dict[str, Any],
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    out_dir: Path | None = None,
    doi_test_df: pd.DataFrame | None = None,
) -> ModelResult:
    """Train and evaluate catboost_ordinal (4-threshold Logloss) on Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s2.get("inner_val_frac", 0.15))

    hp = dict(s2.get("models", {}).get("catboost", {}) or {})
    depth = int(hp.get("depth", 5))
    l2_leaf_reg = float(hp.get("l2_leaf_reg", 10.0))
    learning_rate = float(hp.get("learning_rate", 0.04))
    iterations = int(hp.get("iterations", 900))
    early_stopping_rounds = int(hp.get("early_stopping_rounds", 80))

    task_type = str(profile.catboost_task_type)
    thread_count = int(profile.n_jobs)
    tc_train, tc_test = _prepare_tc_frames(cfg, train_df, test_df, doi_train_df, doi_test_df)

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + k,
            )

            df_sub_tr = _assemble_cb_df(tc_train.iloc[tr_idx[sub_tr_pos]], x_tr_d[sub_tr_pos], d_cols)
            df_sub_va = _assemble_cb_df(tc_train.iloc[tr_idx[sub_va_pos]], x_tr_d[sub_va_pos], d_cols)
            df_outer_va = _assemble_cb_df(tc_train.iloc[va_idx], x_va_d, d_cols)
            df_te = _assemble_cb_df(tc_test, x_te_d, d_cols) if is_l1 else None

            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            outer_va_pool = Pool(df_outer_va, cat_features=_CAT_COLS, text_features=_TEXT_COLS)
            te_pool = Pool(df_te, cat_features=_CAT_COLS, text_features=_TEXT_COLS) if df_te is not None else None

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((len(test_df), 4), dtype=np.float64) if te_pool is not None else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                yb_tr = (y_sub_tr > th).astype(np.int64)
                yb_va = (y_sub_va > th).astype(np.int64)
                if np.unique(yb_tr).size < 2 or np.unique(yb_va).size < 2:
                    const = float(np.average(yb_tr.astype(np.float64), weights=sub_tr_w))
                    p_gt_va[:, col_i] = const
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = const
                    continue
                tr_pool_b = Pool(df_sub_tr, label=yb_tr, weight=sub_tr_w, cat_features=_CAT_COLS, text_features=_TEXT_COLS)
                va_pool_b = Pool(df_sub_va, label=yb_va, cat_features=_CAT_COLS, text_features=_TEXT_COLS)
                b_params = {
                    "loss_function": "Logloss",
                    "eval_metric": "Logloss",
                    "iterations": iterations,
                    "learning_rate": learning_rate,
                    "depth": depth,
                    "l2_leaf_reg": l2_leaf_reg,
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_seed": seed + k * 10 + th,
                    "allow_writing_files": False,
                }
                if task_type == "CPU":
                    b_params["thread_count"] = thread_count
                clf_b = _fit_cb_classifier(tr_pool_b, va_pool_b, b_params, task_type=task_type)
                p_gt_va[:, col_i] = clf_b.predict_proba(outer_va_pool)[:, 1]
                if te_pool is not None and p_gt_te is not None:
                    p_gt_te[:, col_i] = clf_b.predict_proba(te_pool)[:, 1]

            out["va"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor("family2:catboost_ordinal", logger=_LOGGER) as st:
        ord_l1 = _run_layer(cache_l1, is_l1=True)
        ord_l2 = _run_layer(cache_l2, is_l1=False)

    n_dense = int(get_fold_dense_matrices(cache_l1, 0, feature_mask=feature_mask)[0].shape[1])
    return save_all_oof_test_eval_helper(
        name="catboost_ordinal",
        family="catboost",
        formulation="ordinal_4thresh_text_cat",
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
            "depth": depth, "l2_leaf_reg": l2_leaf_reg, "learning_rate": learning_rate,
            "iterations": iterations, "early_stopping_rounds": early_stopping_rounds,
            "task_type": task_type, "n_dense_features": n_dense,
        },
        out_dir=out_dir,
    )


def run_catboost_models(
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
    """Train and evaluate catboost_multiclass and catboost_ordinal on Layer 1 and Layer 2."""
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

    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    doi_train_df, doi_test_df = build_doi_forensic_features(train_df, test_df, cfg)

    res_mc = train_catboost_multiclass(
        cfg, active_profile, train_df, test_df, doi_train_df, cache_l1, cache_l2, s2,
        feature_mask=feature_mask, out_dir=save_dir, doi_test_df=doi_test_df,
    )
    res_ord = train_catboost_ordinal(
        cfg, active_profile, train_df, test_df, doi_train_df, cache_l1, cache_l2, s2,
        feature_mask=feature_mask, out_dir=save_dir, doi_test_df=doi_test_df,
    )
    return [res_mc, res_ord]


_V2_TEXT_COLS = [
    "clean_title",
    "clean_authors_recovered",
    "tldr_or_abstract_snippet",
    "topics_text",
]
_V2_CAT_COLS = [
    "venue_cat",
    "sub_venue_cat",
    "doi_prefix_cat",
    "springer_isbn_cat",
    "primary_institution_cat",
]


def _load_session4_cb_settings(cfg: ProjectConfig, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Session 4 YAML settings for CatBoost v2 models."""
    s4 = load_session2_settings(cfg, config_path=config_path or "configs/session4.yaml")
    raw = s4.get("raw", {}) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})
    root = Path(s4["project_root"])

    def _res_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    s4["models_s4_dir"] = _res_path("models_s4_dir", "artifacts/session4/models")
    s4["external_enrichment_path"] = _res_path(
        "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
    )
    return s4


def _build_v2_text_cat_frame(
    df: pd.DataFrame,
    doi_df: pd.DataFrame,
    enr_split_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build multi-modal text+categorical frame aligned with df, doi_df, and enrichment."""
    import json
    import re
    from src.utils.io_cleaner import canonicalize_author

    clean_title = df["clean_title"].fillna("").astype(str).str.strip()
    clean_title = clean_title.where(clean_title != "", "empty_title")

    raw_authors = df["canonical_authors_str"].fillna("").astype(str).tolist()
    rec_raw = enr_split_df["recovered_authors_json"].fillna("[]").tolist()
    authors_merged: list[str] = []
    for raw_a, rec_j in zip(raw_authors, rec_raw):
        seen: set[str] = set()
        tokens: list[str] = []
        for part in raw_a.split("|"):
            p = part.strip()
            if p and p not in seen:
                seen.add(p)
                tokens.append(p)
        try:
            rec_list = json.loads(str(rec_j)) if rec_j else []
        except Exception:
            rec_list = []
        if isinstance(rec_list, list):
            for item in rec_list:
                ca = canonicalize_author(str(item))
                if ca and ca not in seen:
                    seen.add(ca)
                    tokens.append(ca)
        joined = " ".join(tokens).strip()
        authors_merged.append(joined if joined else "missing_authors")

    tldrs = enr_split_df["tldr"].fillna("").astype(str).tolist()
    abstracts = enr_split_df["abstract"].fillna("").astype(str).tolist()
    snippets: list[str] = []
    for tl, ab in zip(tldrs, abstracts):
        raw_txt = tl.strip() if tl.strip() else ab.strip()
        raw_txt = re.sub(r"\s+", " ", raw_txt).strip()[:400]
        snippets.append(raw_txt if raw_txt else "no_abstract")

    topics_raw = enr_split_df["topics_json"].fillna("[]").tolist()
    topics_text: list[str] = []
    for tj in topics_raw:
        try:
            t_list = json.loads(str(tj)) if tj else []
        except Exception:
            t_list = []
        cleaned = [str(t).strip().lower() for t in t_list if t is not None and str(t).strip()] if isinstance(t_list, list) else []
        topics_text.append(" ".join(cleaned) if cleaned else "no_topics")

    insts_raw = enr_split_df["institutions_json"].fillna("[]").tolist()
    primary_inst: list[str] = []
    for ij in insts_raw:
        try:
            i_list = json.loads(str(ij)) if ij else []
        except Exception:
            i_list = []
        first_inst = ""
        if isinstance(i_list, list):
            for item in i_list:
                s = str(item).strip().lower()
                if s:
                    first_inst = s
                    break
        primary_inst.append(first_inst if first_inst else "unknown_inst")

    return pd.DataFrame(
        {
            "clean_title": clean_title.to_numpy(),
            "clean_authors_recovered": np.asarray(authors_merged, dtype=object),
            "tldr_or_abstract_snippet": np.asarray(snippets, dtype=object),
            "topics_text": np.asarray(topics_text, dtype=object),
            "venue_cat": df["venue"].fillna("unknown").astype(str).to_numpy(),
            "sub_venue_cat": doi_df["sub_venue"].fillna("unknown").astype(str).to_numpy(),
            "doi_prefix_cat": doi_df["doi_prefix"].fillna("other").astype(str).to_numpy(),
            "springer_isbn_cat": doi_df["springer_isbn"].fillna("none").astype(str).to_numpy(),
            "primary_institution_cat": np.asarray(primary_inst, dtype=object),
        }
    )


def _fit_cb_v2_classifier(
    tr_pool: Pool,
    va_pool: Pool,
    params: dict[str, Any],
    task_type: str,
    thread_count: int,
) -> tuple[CatBoostClassifier, str]:
    """Fit CatBoostClassifier on GPU with clean CPU fallback (using thread_count)."""
    safe_params = {"allow_writing_files": False, **params}
    try:
        fit_params = dict(safe_params)
        if task_type == "CPU":
            fit_params["thread_count"] = int(thread_count)
        clf = CatBoostClassifier(**fit_params, task_type=task_type)
        clf.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)
        return clf, task_type
    except Exception as exc:
        if task_type == "GPU":
            _LOGGER.warning("CatBoost v2 GPU failed (%s); falling back to CPU (threads=%d).", exc, thread_count)
            cpu_params = {**safe_params, "thread_count": int(thread_count)}
            clf = CatBoostClassifier(**cpu_params, task_type="CPU")
            clf.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)
            return clf, "CPU"
        raise


def _prepare_v2_tc_frames(
    cfg: ProjectConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
    enrichment_df: pd.DataFrame | None,
    s4: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from src.features.citation_graph import _resolve_enrichment_splits

    if doi_train_df is None or doi_test_df is None:
        doi_tr_full, doi_te_full = build_doi_forensic_features(train_df, test_df, cfg)
        doi_tr = doi_train_df if doi_train_df is not None else doi_tr_full
        doi_te = doi_test_df if doi_test_df is not None else doi_te_full
    else:
        doi_tr, doi_te = doi_train_df, doi_test_df

    if enrichment_df is None:
        enr_path = Path(s4["external_enrichment_path"])
        if not enr_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found: {enr_path}")
        enrichment_df = pd.read_parquet(enr_path)

    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)
    return (
        _build_v2_text_cat_frame(train_df, doi_tr, enr_tr),
        _build_v2_text_cat_frame(test_df, doi_te, enr_te),
    )


def train_catboost_v2_ordinal(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s4: dict[str, Any],
    *,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    enrichment_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "catboost_v2_ordinal",
) -> ModelResult:
    """Train and evaluate Session 4 catboost_v2_ordinal (4-threshold multi-modal)."""
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))

    depth = 5
    l2_leaf_reg = 12.0
    learning_rate = 0.04
    iterations = 900
    early_stopping_rounds = 80

    task_type = str(profile.catboost_task_type)
    thread_count = int(profile.n_jobs)
    tc_train, tc_test = _prepare_v2_tc_frames(
        cfg, train_df, test_df, doi_train_df, doi_test_df, enrichment_df, s4
    )

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    used_task_type = task_type

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal used_task_type
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=eff_seed + k,
            )

            df_sub_tr = _assemble_cb_df(tc_train.iloc[tr_idx[sub_tr_pos]], x_tr_d[sub_tr_pos], d_cols)
            df_sub_va = _assemble_cb_df(tc_train.iloc[tr_idx[sub_va_pos]], x_tr_d[sub_va_pos], d_cols)
            df_outer_va = _assemble_cb_df(tc_train.iloc[va_idx], x_va_d, d_cols)
            df_te = _assemble_cb_df(tc_test, x_te_d, d_cols) if is_l1 else None

            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            outer_va_pool = Pool(df_outer_va, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS)
            te_pool = Pool(df_te, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS) if df_te is not None else None

            p_gt_va = np.empty((len(va_idx), 4), dtype=np.float64)
            p_gt_te = np.empty((len(test_df), 4), dtype=np.float64) if te_pool is not None else None
            for col_i, th in enumerate((1, 2, 3, 4)):
                yb_tr = (y_sub_tr > th).astype(np.int64)
                yb_va = (y_sub_va > th).astype(np.int64)
                if np.unique(yb_tr).size < 2 or np.unique(yb_va).size < 2:
                    const = float(np.average(yb_tr.astype(np.float64), weights=sub_tr_w))
                    p_gt_va[:, col_i] = const
                    if p_gt_te is not None:
                        p_gt_te[:, col_i] = const
                    continue
                tr_pool_b = Pool(df_sub_tr, label=yb_tr, weight=sub_tr_w, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS)
                va_pool_b = Pool(df_sub_va, label=yb_va, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS)
                b_params = {
                    "loss_function": "Logloss",
                    "eval_metric": "Logloss",
                    "iterations": iterations,
                    "learning_rate": learning_rate,
                    "depth": depth,
                    "l2_leaf_reg": l2_leaf_reg,
                    "early_stopping_rounds": early_stopping_rounds,
                    "random_seed": eff_seed + k * 10 + th,
                    "allow_writing_files": False,
                }
                clf_b, actual_tt = _fit_cb_v2_classifier(
                    tr_pool_b, va_pool_b, b_params, task_type=used_task_type, thread_count=thread_count
                )
                used_task_type = actual_tt
                p_gt_va[:, col_i] = clf_b.predict_proba(outer_va_pool)[:, 1]
                if te_pool is not None and p_gt_te is not None:
                    p_gt_te[:, col_i] = clf_b.predict_proba(te_pool)[:, 1]

            out["va"].append(ordinal_gt_to_probs(p_gt_va))
            if p_gt_te is not None:
                out["te"].append(ordinal_gt_to_probs(p_gt_te))
        return out

    with resource_monitor(f"family4:{name}", logger=_LOGGER) as st:
        ord_l1 = _run_layer(cache_l1, is_l1=True)
        ord_l2 = _run_layer(cache_l2, is_l1=False)

    n_dense = int(get_fold_dense_matrices(cache_l1, 0, feature_mask=feature_mask)[0].shape[1])
    return save_all_oof_test_eval_helper(
        name=name,
        family="catboost_v2",
        formulation="ordinal_4thresh_multimodal_text_cat",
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
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "learning_rate": learning_rate,
            "iterations": iterations,
            "early_stopping_rounds": early_stopping_rounds,
            "task_type": used_task_type,
            "n_dense_features": n_dense,
            "n_text_features": len(_V2_TEXT_COLS),
            "n_cat_features": len(_V2_CAT_COLS),
        },
        out_dir=out_dir,
    )


def train_catboost_v2_multiclass(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    s4: dict[str, Any],
    *,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    enrichment_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    name: str = "catboost_v2_multiclass",
) -> ModelResult:
    """Train and evaluate Session 4 catboost_v2_multiclass (5-class multi-modal)."""
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    set_global_determinism(eff_seed, use_gpu=profile.use_gpu)
    inner_val_frac = float(s4.get("inner_val_frac", 0.15))

    depth = 5
    l2_leaf_reg = 12.0
    learning_rate = 0.04
    iterations = 900
    early_stopping_rounds = 80

    task_type = str(profile.catboost_task_type)
    thread_count = int(profile.n_jobs)
    tc_train, tc_test = _prepare_v2_tc_frames(
        cfg, train_df, test_df, doi_train_df, doi_test_df, enrichment_df, s4
    )

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    used_task_type = task_type

    def _run_layer(cache: dict[str, Any], is_l1: bool) -> dict[str, list[np.ndarray]]:
        nonlocal used_task_type
        out: dict[str, list[np.ndarray]] = {"va": [], "te": []}
        for k, fold in enumerate(cache["folds"]):
            tr_idx = fold["train_idx"]
            va_idx = fold["val_idx"]
            tr_w = fold["train_weights"]

            x_tr_d, x_va_d, x_te_d, d_cols = get_fold_dense_matrices(cache, k, feature_mask=feature_mask)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                train_idx=tr_idx, train_weights=tr_w, y_all=y_all, ids_all=ids_all,
                id_threshold=id_thresh, val_frac=inner_val_frac, seed=eff_seed + k,
            )

            df_sub_tr = _assemble_cb_df(tc_train.iloc[tr_idx[sub_tr_pos]], x_tr_d[sub_tr_pos], d_cols)
            df_sub_va = _assemble_cb_df(tc_train.iloc[tr_idx[sub_va_pos]], x_tr_d[sub_va_pos], d_cols)
            df_outer_va = _assemble_cb_df(tc_train.iloc[va_idx], x_va_d, d_cols)
            df_te = _assemble_cb_df(tc_test, x_te_d, d_cols) if is_l1 else None

            y_sub_tr = y_all[tr_idx[sub_tr_pos]]
            y_sub_va = y_all[tr_idx[sub_va_pos]]

            tr_pool = Pool(df_sub_tr, label=(y_sub_tr - 1), weight=sub_tr_w, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS)
            va_pool = Pool(df_sub_va, label=(y_sub_va - 1), cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS)
            outer_va_pool = Pool(df_outer_va, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS)
            te_pool = Pool(df_te, cat_features=_V2_CAT_COLS, text_features=_V2_TEXT_COLS) if df_te is not None else None

            params = {
                "loss_function": "MultiClass",
                "eval_metric": "MultiClass",
                "iterations": iterations,
                "learning_rate": learning_rate,
                "depth": depth,
                "l2_leaf_reg": l2_leaf_reg,
                "early_stopping_rounds": early_stopping_rounds,
                "random_seed": eff_seed + k,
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

    with resource_monitor(f"family4:{name}", logger=_LOGGER) as st:
        mc_l1 = _run_layer(cache_l1, is_l1=True)
        mc_l2 = _run_layer(cache_l2, is_l1=False)

    n_dense = int(get_fold_dense_matrices(cache_l1, 0, feature_mask=feature_mask)[0].shape[1])
    return save_all_oof_test_eval_helper(
        name=name,
        family="catboost_v2",
        formulation="multiclass_multimodal_text_cat",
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
            "depth": depth,
            "l2_leaf_reg": l2_leaf_reg,
            "learning_rate": learning_rate,
            "iterations": iterations,
            "early_stopping_rounds": early_stopping_rounds,
            "task_type": used_task_type,
            "n_dense_features": n_dense,
            "n_text_features": len(_V2_TEXT_COLS),
            "n_cat_features": len(_V2_CAT_COLS),
        },
        out_dir=out_dir,
    )


def run_session4_catboost_v2_models(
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
    """Train Session 4 Family 4 models (catboost_v2_ordinal and catboost_v2_multiclass)."""
    from src.features.nested_oof_cache import (
        build_or_load_session3_nested_oof_cache,
        load_session3_feature_views,
    )

    active_profile = profile or detect_hardware_profile()
    s4 = _load_session4_cb_settings(cfg)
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

    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    doi_train_df, doi_test_df = build_doi_forensic_features(train_df, test_df, cfg)

    enr_path = Path(s4["external_enrichment_path"])
    enrichment_df = pd.read_parquet(enr_path)

    res_ord = train_catboost_v2_ordinal(
        cfg, active_profile, train_df, test_df, doi_train_df, cache_l1, cache_l2, s4,
        feature_mask=compact_cols, enrichment_df=enrichment_df, doi_test_df=doi_test_df,
        seed=seed, out_dir=save_dir,
    )
    res_mc = train_catboost_v2_multiclass(
        cfg, active_profile, train_df, test_df, doi_train_df, cache_l1, cache_l2, s4,
        feature_mask=compact_cols, enrichment_df=enrichment_df, doi_test_df=doi_test_df,
        seed=seed, out_dir=save_dir,
    )
    return [res_ord, res_mc]

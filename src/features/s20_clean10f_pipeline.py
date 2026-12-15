"""Session 20 WP1: Clean Single-Split 10-Fold CV + DBLP Sub-Block + Multi-Graph + Compact Matrix.

STRICT INVARIANTS:
  - 0 Generative LLMs, 0 Qwen3, 0 PyTorch Fine-Tuning, 0 API Calls.
  - 0 legacy 5x5 OOF predictions or fine-tuned encoder features inside X_s20_compact.
  - Single-split 10-Fold StratifiedGroupKFold on train_ge713 (1,781 rows), id < 713 train-only.
  - Parallel Layer-2 True Author-Group 5-Fold CV (`L2_true`, 0% author_oa_id overlap).
  - Exact validation label-perturbation invariance (delta == 0.0) verified on Fold 0.
"""

from __future__ import annotations

from collections import defaultdict
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import normalize

from src.features.dblp_subblock_segmentation import (
    compute_subblock_fold_features,
    evaluate_standalone_subblock_auc,
    segment_dblp_subblocks,
)
from src.features.dm_v8_entity_graph_and_tracks import build_dm_v8_context, load_session15_dm_settings
from src.features.doi_forensics import build_doi_forensic_features
from src.features.multilayer_graph_diffusion import (
    build_4layer_unlabeled_graphs,
    compute_multigraph_fold_features,
    evaluate_standalone_multigraph_auc,
)
from src.optimization.cv_splitter import FoldSplit, build_true_author_group_splits
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import set_global_determinism
from src.utils.io_cleaner import (
    build_duplicate_group_ids,
    clean_dataframe,
    load_raw_datasets,
    normalize_str_sequence,
)

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def load_session20_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load `configs/session20_fast.yaml` with absolute path resolution."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = (
        (root / "configs" / "session20_fast.yaml")
        if config_path is None
        else (Path(config_path) if Path(config_path).is_absolute() else root / config_path)
    )
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    paths = dict(raw.get("paths", {}) or {})

    def _p(key: str, default: str) -> Path:
        v = Path(str(paths.get(key, default)))
        return v if v.is_absolute() else (root / v)

    frozen_embs = []
    for item in raw.get("frozen_embeddings", []) or []:
        ep = Path(str(item["path"]))
        frozen_embs.append({"name": str(item["name"]), "path": ep if ep.is_absolute() else (root / ep)})

    return {
        "raw": raw,
        "root": root,
        "config_path": str(yaml_path),
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_s20_dir": _p("artifacts_s20_dir", "artifacts/session20_fast"),
        "models_s20_dir": _p("models_s20_dir", "artifacts/session20_fast/models"),
        "train_clean_v20_path": _p("train_clean_v20_path", "artifacts/session20_fast/train_clean_v20.parquet"),
        "test_clean_v20_path": _p("test_clean_v20_path", "artifacts/session20_fast/test_clean_v20.parquet"),
        "splits_10fold_path": _p("splits_10fold_path", "artifacts/session20_fast/splits_10fold.npz"),
        "external_enrichment_path": _p("external_enrichment_path", "data/external/scholarly_enrichment.parquet"),
        "deep_enrichment_v3_path": _p("deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"),
        "deep_enrichment_v4_path": _p("deep_enrichment_v4_path", "data/external/deep_scholarly_v4.parquet"),
        "deep_enrichment_v5_path": _p("deep_enrichment_v5_path", "data/external/deep_scholarly_v5_struct.parquet"),
        "author_profiles_path": _p("author_profiles_path", "data/external/author_profiles.parquet"),
        "v3_cache_dir": _p("v3_cache_dir", "data/external/v3_cache"),
        "s18_ce_3seed_dir": _p("s18_ce_3seed_dir", "artifacts/session18_dm/models"),
        "s13_hedge_archive_path": _p("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s16_hedge_archive_path": _p("s16_hedge_archive_path", "submissions/archive/session16_hedge_066810.csv"),
        "s18_primary_archive_path": _p("s18_primary_archive_path", "submissions/archive/session18_primary_066615.csv"),
        "s19_primary_archive_path": _p("s19_primary_archive_path", "submissions/archive/session19_primary_066348.csv"),
        "s19_hedge_archive_path": _p("s19_hedge_archive_path", "submissions/archive/session19_hedge_066650.csv"),
        "audit_xlsx_s20": _p("audit_xlsx_s20", "reports/tables/session20_zero_ft_clean10f_audit.xlsx"),
        "frozen_embeddings": frozen_embs,
        "cv_s20": dict(raw.get("cv_s20", {}) or {}),
        "dblp_subblock": dict(raw.get("dblp_subblock", {}) or {}),
        "multilayer_graph": dict(raw.get("multilayer_graph", {}) or {}),
        "compact_matrix": dict(raw.get("compact_matrix", {}) or {}),
        "models_s20": dict(raw.get("models_s20", {}) or {}),
        "optimization_s20": dict(raw.get("optimization_s20", {}) or {}),
    }


def _align_ext(df: pd.DataFrame, ext_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    sub = ext_df[ext_df["split"] == split_name].copy()
    if len(sub) == len(df) and "row_idx" in sub.columns:
        return sub.sort_values("row_idx").reset_index(drop=True)
    return sub.set_index("id", drop=False).reindex(df["id"].to_numpy()).reset_index(drop=True)


def load_or_build_clean_v20_frames(cfg: ProjectConfig, s20: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load symmetrically normalized Session 20 train/test DataFrames (building if missing)."""
    tr_p = Path(s20["train_clean_v20_path"])
    te_p = Path(s20["test_clean_v20_path"])
    if tr_p.exists() and te_p.exists():
        return pd.read_parquet(tr_p), pd.read_parquet(te_p)
    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    tr_c = clean_dataframe(tr_raw, is_train=True, id_threshold=int(s20["id_threshold"]))
    te_c = clean_dataframe(te_raw, is_train=False, id_threshold=int(s20["id_threshold"]))
    all_c = pd.concat([tr_c.drop(columns=["Label"]), te_c], ignore_index=True)
    gids = build_duplicate_group_ids(all_c)
    tr_c["duplicate_group"] = gids[: len(tr_c)]
    te_c["duplicate_group"] = gids[len(tr_c) :]
    tr_p.parent.mkdir(parents=True, exist_ok=True)
    tr_c.to_parquet(tr_p, index=False)
    te_c.to_parquet(te_p, index=False)
    return tr_c, te_c


def build_clean_10fold_splits(
    train_df: pd.DataFrame,
    *,
    n_splits: int = 10,
    seed: int = 42,
    id_threshold: int = 713,
    w_lt713: float = 0.50,
) -> list[FoldSplit]:
    """Build SINGLE-SPLIT 10-Fold StratifiedGroupKFold on train_ge713 (id < 713 train-only)."""
    ids = train_df["id"].to_numpy(dtype=np.int64)
    ge_idx = np.flatnonzero(ids >= id_threshold).astype(np.int64)
    lt_idx = np.flatnonzero(ids < id_threshold).astype(np.int64)
    dup_groups = (
        train_df["duplicate_group"].to_numpy(dtype=np.int64)
        if "duplicate_group" in train_df.columns
        else build_duplicate_group_ids(train_df)
    )
    venues = train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    labels = train_df["Label"].to_numpy(dtype=np.int64)
    strata_ge = np.array([f"{venues[i]}_{labels[i]}" for i in ge_idx], dtype=object)

    sgkf = StratifiedGroupKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    splits: list[FoldSplit] = []
    for f_idx, (tr_rel, va_rel) in enumerate(sgkf.split(ge_idx, strata_ge, dup_groups[ge_idx])):
        tr_ge = ge_idx[tr_rel]
        va_ge = ge_idx[va_rel]
        val_dups = set(dup_groups[va_ge].tolist())
        lt_keep = np.array([idx for idx in lt_idx if int(dup_groups[idx]) not in val_dups], dtype=np.int64)
        tr_full = np.concatenate([lt_keep, tr_ge]).astype(np.int64)
        w_full = np.concatenate(
            [np.full(len(lt_keep), float(w_lt713), dtype=np.float32), np.ones(len(tr_ge), dtype=np.float32)]
        )
        splits.append(FoldSplit(repeat_idx=0, fold_idx=f_idx, train_idx=tr_full, val_idx=va_ge, train_weights=w_full))
    return splits


def load_all_frozen_embeddings(s20: dict[str, Any], n_tr: int, n_te: int) -> dict[str, np.ndarray]:
    """Load all 7 pre-cached frozen embedding NPZ files on disk (0 GPU encoding)."""
    out: dict[str, np.ndarray] = {}
    for item in s20["frozen_embeddings"]:
        p = Path(item["path"])
        if not p.exists():
            raise FileNotFoundError(f"Frozen embedding missing: {p}")
        z = np.load(p, allow_pickle=True)
        X_tr = np.asarray(z["X_train"], dtype=np.float32)
        X_te = np.asarray(z["X_test"], dtype=np.float32)
        assert X_tr.shape[0] == n_tr and X_te.shape[0] == n_te, f"Shape mismatch in {p}"
        X_all = normalize(np.vstack([X_tr, X_te]), norm="l2", axis=1).astype(np.float32)
        out[str(item["name"])] = X_all
    return out


def _compute_frozen_emb_oof_probes(
    frozen_embs_all: dict[str, np.ndarray],
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_tr: int,
    *,
    inner_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute strictly in-fold Ridge(gain), LogReg(worth), and Cosine-kNN(k=15) probes on frozen embeddings."""
    n_all = next(iter(frozen_embs_all.values())).shape[0]
    test_idx = np.arange(n_tr, n_all, dtype=np.int64)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    y_fit = y_train_all[fit_idx]

    # Build concatenated views for fast joint probes + per-view probes
    view_order = list(frozen_embs_all.keys())
    feat_names: list[str] = []
    for vn in view_order:
        feat_names.extend([f"femb_{vn}_ridge_gain", f"femb_{vn}_logreg_worth", f"femb_{vn}_knn15_worth", f"femb_{vn}_proto_diff"])
    feat_names.extend(["femb_concat_ridge_gain", "femb_concat_logreg_worth", "femb_concat_p1", "femb_concat_p45"])

    X_concat = normalize(np.hstack([frozen_embs_all[vn] for vn in view_order]), norm="l2", axis=1).astype(np.float32)

    def _fit_pred_single(X_all_v: np.ndarray, ref_i: np.ndarray, qry_i: np.ndarray, is_concat: bool = False) -> np.ndarray:
        Xr = X_all_v[ref_i]
        Xq = X_all_v[qry_i]
        yr = y_train_all[ref_i]
        yw = (yr > 1).astype(np.int64)
        yg = _GAINS[np.clip(yr - 1, 0, 4)]

        ridge = Ridge(alpha=12.0 if not is_concat else 20.0)
        ridge.fit(Xr, yg)
        pg = np.clip(ridge.predict(Xq), 0.0, 1.0).astype(np.float32)

        lr = LogisticRegression(C=1.5 if not is_concat else 1.0, max_iter=500, random_state=seed)
        lr.fit(Xr, yw)
        pw = lr.predict_proba(Xq)[:, 1].astype(np.float32)

        if is_concat:
            lr_m = LogisticRegression(C=0.8, max_iter=500, random_state=seed)
            lr_m.fit(Xr, yr)
            pm = lr_m.predict_proba(Xq)
            p1 = pm[:, 0].astype(np.float32)
            p45 = (pm[:, 3] + pm[:, 4]).astype(np.float32)
            return np.column_stack([pg, pw, p1, p45]).astype(np.float32)

        # Top-15 cosine kNN worth + L5-L1 centroid contrast
        sim = Xq @ Xr.T
        k_eff = min(15, Xr.shape[0])
        top = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
        row_arange = np.arange(Xq.shape[0])[:, None]
        w_knn = np.maximum(sim[row_arange, top], 0.0) ** 2
        w_sum = np.maximum(np.sum(w_knn, axis=1), 1e-8)
        knn_w = (np.sum(w_knn * yw[top], axis=1) / w_sum).astype(np.float32)

        m5 = yr >= 4
        m1 = yr == 1
        c5 = normalize(np.mean(Xr[m5], axis=0, keepdims=True), norm="l2")[0] if np.any(m5) else np.zeros(Xr.shape[1], dtype=np.float32)
        c1 = normalize(np.mean(Xr[m1], axis=0, keepdims=True), norm="l2")[0] if np.any(m1) else np.zeros(Xr.shape[1], dtype=np.float32)
        pdiff = (Xq @ (c5 - c1)).astype(np.float32)
        return np.column_stack([pg, pw, knn_w, pdiff]).astype(np.float32)

    d_tot = len(feat_names)
    X_fit = np.zeros((len(fit_idx), d_tot), dtype=np.float32)
    X_val = np.zeros((len(val_idx), d_tot), dtype=np.float32)
    X_test = np.zeros((len(test_idx), d_tot), dtype=np.float32)

    min_cls = int(np.min(np.bincount(y_fit)[1:]))
    skf = StratifiedKFold(n_splits=min(inner_folds, max(2, min_cls)), shuffle=True, random_state=seed)
    for itr, iva in skf.split(fit_idx, y_fit):
        r_in = fit_idx[itr]
        q_in = fit_idx[iva]
        ptr = 0
        for vn in view_order:
            X_fit[iva, ptr : ptr + 4] = _fit_pred_single(frozen_embs_all[vn], r_in, q_in, is_concat=False)
            ptr += 4
        X_fit[iva, ptr : ptr + 4] = _fit_pred_single(X_concat, r_in, q_in, is_concat=True)

    ptr = 0
    for vn in view_order:
        X_val[:, ptr : ptr + 4] = _fit_pred_single(frozen_embs_all[vn], fit_idx, val_idx, is_concat=False)
        X_test[:, ptr : ptr + 4] = _fit_pred_single(frozen_embs_all[vn], fit_idx, test_idx, is_concat=False)
        ptr += 4
    X_val[:, ptr : ptr + 4] = _fit_pred_single(X_concat, fit_idx, val_idx, is_concat=True)
    X_test[:, ptr : ptr + 4] = _fit_pred_single(X_concat, fit_idx, test_idx, is_concat=True)

    return X_fit, X_val, X_test, feat_names


def _fit_pred_nbsvm_worth(X_tr: csr_matrix, yw_tr: np.ndarray, X_q: csr_matrix, C: float = 1.5, seed: int = 42) -> np.ndarray:
    """Fast exact Naive-Bayes Log-Count-Ratio weighted Logistic Regression (NB-SVM)."""
    pos = yw_tr == 1
    neg = ~pos
    p_vec = np.asarray(X_tr[pos].sum(axis=0)).ravel() + 1.0
    q_vec = np.asarray(X_tr[neg].sum(axis=0)).ravel() + 1.0
    r = np.log((p_vec / p_vec.sum()) / (q_vec / q_vec.sum())).astype(np.float32)
    X_tr_nb = X_tr.multiply(r)
    X_q_nb = X_q.multiply(r)
    lr = LogisticRegression(C=C, max_iter=500, random_state=seed)
    lr.fit(X_tr_nb, yw_tr)
    return lr.predict_proba(X_q_nb)[:, 1].astype(np.float32)


def _build_symmetric_tfidf_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enr_all: pd.DataFrame,
    v4_all: pd.DataFrame,
    cat_df: pd.DataFrame,
) -> dict[str, csr_matrix]:
    """Build 100% label-free TF-IDF sparse views on symmetrically normalized train+test text."""
    titles = pd.concat([train_df["clean_title"], test_df["clean_title"]], ignore_index=True).fillna("").astype(str).tolist()
    auths = pd.concat([train_df["authors"], test_df["authors"]], ignore_index=True).fillna("").astype(str).tolist()
    venues = cat_df["venue_cat"].astype(str).tolist()
    subv = cat_df["sub_venue_cat"].astype(str).tolist()
    arx = cat_df["arxiv_primary_cat"].astype(str).tolist()
    years = pd.concat([train_df["year"], test_df["year"]], ignore_index=True).fillna(0).astype(int).astype(str).tolist()

    docs_tm = [
        f"VENUE_{v} SUBV_{sv} YEAR_{yr} ARX_{ax} {t} {a}"
        for v, sv, yr, ax, t, a in zip(venues, subv, years, arx, titles, auths)
    ]
    X_tm_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True).fit_transform(docs_tm)
    X_tm_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_features=30000, sublinear_tf=True).fit_transform(docs_tm)
    X_tm = normalize(hstack([X_tm_w, 0.75 * X_tm_c], format="csr"), norm="l2", axis=1).astype(np.float32)

    abs_s = enr_all["abstract"].fillna("").astype(str).tolist()
    tldr_s = enr_all["tldr"].fillna("").astype(str).tolist()
    cits_s = v4_all["cited_titles_concat"].fillna("").astype(str).tolist()
    kws_s = v4_all["paper_keywords"].fillna("").astype(str).tolist()
    con_s = v4_all["top_concepts_json"].fillna("").astype(str).tolist()

    docs_abs = [f"{t} | {(ab if ab else tl)[:1800]}" for t, ab, tl in zip(titles, abs_s, tldr_s)]
    X_abs = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True).fit_transform(docs_abs).astype(np.float32)

    docs_rc = [f"{kw} | {con} | {ct[:1600]}" for kw, con, ct in zip(kws_s, con_s, cits_s)]
    X_rc = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True).fit_transform(docs_rc).astype(np.float32)
    return {"title_meta": X_tm, "abs_text": X_abs, "refs_concepts": X_rc}


def _compute_tfidf_oof_probes_fold(
    tfidf_mats: dict[str, csr_matrix],
    joint_bib_cocit_tfidf: csr_matrix,
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_tr: int,
    *,
    inner_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly in-fold TF-IDF Ridge / NB-SVM / ComplementNB / LogReg / Ordinal probes (delta == 0.0)."""
    n_all = joint_bib_cocit_tfidf.shape[0]
    test_idx = np.arange(n_tr, n_all, dtype=np.int64)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    y_fit = y_train_all[fit_idx]

    names = [
        "tfidf_tm_ridge_gain",
        "tfidf_tm_nbsvm_worth",
        "tfidf_tm_cnb_worth",
        "tfidf_tm_logreg_worth",
        "tfidf_tm_ord_mu",
        "tfidf_abs_ridge_gain",
        "tfidf_abs_nbsvm_worth",
        "tfidf_abs_logreg_worth",
        "tfidf_rc_ridge_gain",
        "tfidf_rc_nbsvm_worth",
        "tfidf_rc_logreg_worth",
        "tfidf_bibcocit_ridge_gain",
        "tfidf_bibcocit_logreg_worth",
    ]
    X_tm = tfidf_mats["title_meta"]
    X_abs = tfidf_mats["abs_text"]
    X_rc = tfidf_mats["refs_concepts"]

    def _fit_pred_block(ref_i: np.ndarray, qry_i: np.ndarray) -> np.ndarray:
        yr = y_train_all[ref_i]
        yw = (yr > 1).astype(np.int64)
        yg = _GAINS[np.clip(yr - 1, 0, 4)]

        # 1) Title + Meta view (strongest pure text/metadata signal)
        r_tm = Ridge(alpha=2.5).fit(X_tm[ref_i], yg).predict(X_tm[qry_i])
        nb_tm = _fit_pred_nbsvm_worth(X_tm[ref_i], yw, X_tm[qry_i], C=1.5, seed=seed)
        cnb_tm = ComplementNB(alpha=0.5).fit(X_tm[ref_i], yw).predict_proba(X_tm[qry_i])[:, 1]
        lr_tm = LogisticRegression(C=2.5, max_iter=500, random_state=seed).fit(X_tm[ref_i], yw).predict_proba(X_tm[qry_i])[:, 1]
        ord_sum = np.zeros(len(qry_i), dtype=np.float64)
        for k_th in range(1, 5):
            ord_sum += LogisticRegression(C=2.0, max_iter=400, random_state=seed + k_th).fit(X_tm[ref_i], (yr > k_th).astype(int)).predict_proba(X_tm[qry_i])[:, 1]
        ord_tm = 0.25 * ord_sum

        # 2) Abstract + Title view
        r_ab = Ridge(alpha=3.5).fit(X_abs[ref_i], yg).predict(X_abs[qry_i])
        nb_ab = _fit_pred_nbsvm_worth(X_abs[ref_i], yw, X_abs[qry_i], C=1.2, seed=seed)
        lr_ab = LogisticRegression(C=2.0, max_iter=500, random_state=seed).fit(X_abs[ref_i], yw).predict_proba(X_abs[qry_i])[:, 1]

        # 3) Cited-Titles + Concepts + Keywords view
        r_rc = Ridge(alpha=3.5).fit(X_rc[ref_i], yg).predict(X_rc[qry_i])
        nb_rc = _fit_pred_nbsvm_worth(X_rc[ref_i], yw, X_rc[qry_i], C=1.2, seed=seed)
        lr_rc = LogisticRegression(C=2.0, max_iter=500, random_state=seed).fit(X_rc[ref_i], yw).predict_proba(X_rc[qry_i])[:, 1]

        # 4) Joint Bib-Coupling + Co-Citation TF-IDF
        r_bc = Ridge(alpha=4.0).fit(joint_bib_cocit_tfidf[ref_i], yg).predict(joint_bib_cocit_tfidf[qry_i])
        lr_bc = LogisticRegression(C=1.5, max_iter=500, random_state=seed).fit(joint_bib_cocit_tfidf[ref_i], yw).predict_proba(joint_bib_cocit_tfidf[qry_i])[:, 1]

        return np.column_stack([r_tm, nb_tm, cnb_tm, lr_tm, ord_tm, r_ab, nb_ab, lr_ab, r_rc, nb_rc, lr_rc, r_bc, lr_bc]).astype(np.float32)

    X_fit = np.zeros((len(fit_idx), len(names)), dtype=np.float32)
    min_cls = int(np.min(np.bincount(y_fit)[1:]))
    skf = StratifiedKFold(n_splits=min(inner_folds, max(2, min_cls)), shuffle=True, random_state=seed)
    for itr, iva in skf.split(fit_idx, y_fit):
        X_fit[iva] = _fit_pred_block(fit_idx[itr], fit_idx[iva])
    X_val = _fit_pred_block(fit_idx, val_idx)
    X_test = _fit_pred_block(fit_idx, test_idx)
    return X_fit, X_val, X_test, names


def _compute_venue_aware_idlag_fold(
    ids_all: np.ndarray,
    venues_all: np.ndarray,
    years_all: np.ndarray,
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_tr: int,
    *,
    inner_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Venue-aware ultra-local ID-Lag strictly inside fold (hard zeroed on LICS!)."""
    n_all = len(ids_all)
    test_idx = np.arange(n_tr, n_all, dtype=np.int64)
    names = ["idlag_s15_worth", "idlag_s40_worth", "idlag_s40_gain", "idlag_nearest_lr_worth", "idlag_nearest_dist_log"]

    def _query_lag(ref_i: np.ndarray, qry_i: np.ndarray) -> np.ndarray:
        out = np.zeros((len(qry_i), 5), dtype=np.float32)
        vy_ref: dict[tuple[str, int], list[tuple[int, float, float]]] = defaultdict(list)
        for ri in ref_i.tolist():
            v = str(venues_all[ri])
            if v == "lics":
                continue
            yw = 1.0 if int(y_train_all[ri]) > 1 else 0.0
            yg = float(_GAINS[min(4, max(0, int(y_train_all[ri]) - 1))])
            vy_ref[(v, int(years_all[ri]))].append((int(ids_all[ri]), yw, yg))
        for k in vy_ref:
            vy_ref[k].sort(key=lambda t: t[0])

        for qi_pos, qi in enumerate(qry_i.tolist()):
            v = str(venues_all[qi])
            if v == "lics":
                continue  # Hard 0.0 on alphabetical LICS!
            recs = vy_ref.get((v, int(years_all[qi])))
            if not recs:
                continue
            qid = int(ids_all[qi])
            r_ids = np.array([t[0] for t in recs], dtype=np.float64)
            r_w = np.array([t[1] for t in recs], dtype=np.float64)
            r_g = np.array([t[2] for t in recs], dtype=np.float64)
            dists = np.abs(r_ids - float(qid))
            # Exclude exact self if present
            mask = dists > 0.0
            if not np.any(mask):
                continue
            dists, r_w, r_g = dists[mask], r_w[mask], r_g[mask]
            w15 = np.exp(-dists / 1.5)
            w40 = np.exp(-dists / 4.0)
            out[qi_pos, 0] = float((np.sum(w15 * r_w) + 0.5 * 0.6) / (np.sum(w15) + 0.5))
            out[qi_pos, 1] = float((np.sum(w40 * r_w) + 0.5 * 0.6) / (np.sum(w40) + 0.5))
            out[qi_pos, 2] = float((np.sum(w40 * r_g) + 0.5 * 0.35) / (np.sum(w40) + 0.5))
            # Nearest left and right neighbor average
            nearest = np.argsort(dists)[:2]
            out[qi_pos, 3] = float(np.mean(r_w[nearest]))
            out[qi_pos, 4] = float(math.log1p(float(np.min(dists))))
        return out

    X_fit = np.zeros((len(fit_idx), 5), dtype=np.float32)
    y_fit = y_train_all[fit_idx]
    skf = StratifiedKFold(n_splits=min(inner_folds, max(2, int(np.min(np.bincount(y_fit)[1:])))), shuffle=True, random_state=seed)
    for itr, iva in skf.split(fit_idx, y_fit):
        X_fit[iva] = _query_lag(fit_idx[itr], fit_idx[iva])
    X_val = _query_lag(fit_idx, val_idx)
    X_test = _query_lag(fit_idx, test_idx)
    return X_fit, X_val, X_test, names


def _compute_entity_te_fold(
    author_entities: list[list[str]],
    inst_entities: list[list[str]],
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_tr: int,
    *,
    inner_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """5-fold inner-OOF Empirical-Bayes TE for Author OA IDs (m=2.5) and Institution OA IDs (m=4.0)."""
    n_all = len(author_entities)
    test_idx = np.arange(n_tr, n_all, dtype=np.int64)
    names = [
        "auth_te_worth_max",
        "auth_te_worth_mean",
        "auth_te_gain_max",
        "auth_cnt_l45_minus_l1",
        "auth_n_tr_log",
        "inst_te_worth_mean",
        "inst_te_gain_mean",
        "inst_n_tr_log",
    ]

    def _query(ref_i: np.ndarray, qry_i: np.ndarray) -> np.ndarray:
        yr = y_train_all[ref_i]
        gw = float(np.mean(yr > 1))
        gg = float(np.mean(_GAINS[np.clip(yr - 1, 0, 4)]))

        a_cnt: dict[str, float] = defaultdict(float)
        a_w: dict[str, float] = defaultdict(float)
        a_g: dict[str, float] = defaultdict(float)
        a_net: dict[str, float] = defaultdict(float)
        for ri in ref_i.tolist():
            yi = int(y_train_all[ri])
            wi = 1.0 if yi > 1 else 0.0
            gi = float(_GAINS[min(4, max(0, yi - 1))])
            ni = 1.0 if yi >= 4 else (-1.0 if yi == 1 else 0.0)
            for a in author_entities[ri]:
                a_cnt[a] += 1.0
                a_w[a] += wi
                a_g[a] += gi
                a_net[a] += ni

        i_cnt: dict[str, float] = defaultdict(float)
        i_w: dict[str, float] = defaultdict(float)
        i_g: dict[str, float] = defaultdict(float)
        for ri in ref_i.tolist():
            yi = int(y_train_all[ri])
            wi = 1.0 if yi > 1 else 0.0
            gi = float(_GAINS[min(4, max(0, yi - 1))])
            for ins in inst_entities[ri]:
                i_cnt[ins] += 1.0
                i_w[ins] += wi
                i_g[ins] += gi

        out = np.zeros((len(qry_i), 8), dtype=np.float32)
        for p, qi in enumerate(qry_i.tolist()):
            ents = author_entities[qi]
            if ents:
                ws = [(a_w.get(a, 0.0) + 2.5 * gw) / (a_cnt.get(a, 0.0) + 2.5) for a in ents]
                gs = [(a_g.get(a, 0.0) + 2.5 * gg) / (a_cnt.get(a, 0.0) + 2.5) for a in ents]
                ns = [a_net.get(a, 0.0) for a in ents]
                cs = [a_cnt.get(a, 0.0) for a in ents]
                out[p, 0] = max(ws)
                out[p, 1] = float(np.mean(ws))
                out[p, 2] = max(gs)
                out[p, 3] = float(np.sum(ns))
                out[p, 4] = math.log1p(max(cs))
            else:
                out[p, 0] = gw
                out[p, 1] = gw
                out[p, 2] = gg

            ients = inst_entities[qi]
            if ients:
                iws = [(i_w.get(x, 0.0) + 4.0 * gw) / (i_cnt.get(x, 0.0) + 4.0) for x in ients]
                igs = [(i_g.get(x, 0.0) + 4.0 * gg) / (i_cnt.get(x, 0.0) + 4.0) for x in ients]
                ics = [i_cnt.get(x, 0.0) for x in ients]
                out[p, 5] = float(np.mean(iws))
                out[p, 6] = float(np.mean(igs))
                out[p, 7] = math.log1p(max(ics))
            else:
                out[p, 5] = gw
                out[p, 6] = gg
        return out

    X_fit = np.zeros((len(fit_idx), 8), dtype=np.float32)
    y_fit = y_train_all[fit_idx]
    skf = StratifiedKFold(n_splits=min(inner_folds, max(2, int(np.min(np.bincount(y_fit)[1:])))), shuffle=True, random_state=seed)
    for itr, iva in skf.split(fit_idx, y_fit):
        X_fit[iva] = _query(fit_idx[itr], fit_idx[iva])
    X_val = _query(fit_idx, val_idx)
    X_test = _query(fit_idx, test_idx)
    return X_fit, X_val, X_test, names


def _build_unlabeled_core_tabular(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enr_all: pd.DataFrame,
    v3_all: pd.DataFrame,
    v4_all: pd.DataFrame,
    v5_all: pd.DataFrame,
    cfg: ProjectConfig,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Build clean unlabeled structural/bibliometric tabular features + categorical frame."""
    doi_tr, doi_te = build_doi_forensic_features(train_df, test_df, cfg)
    doi_all = pd.concat([doi_tr, doi_te], ignore_index=True)

    df_all = pd.concat([train_df.drop(columns=["Label"]), test_df], ignore_index=True)
    n_all = len(df_all)

    cols: dict[str, np.ndarray] = {}
    cols["year_norm"] = (df_all["year"].to_numpy(dtype=np.float32) - 2020.0) / 5.0
    cols["is_author_missing"] = df_all["is_author_missing"].to_numpy(dtype=np.float32)
    cols["is_non_paper_header"] = df_all["is_non_paper_header"].to_numpy(dtype=np.float32)
    cols["is_corrupted_ceur_url"] = df_all["is_corrupted_ceur_url"].to_numpy(dtype=np.float32)
    cols["title_len_chars"] = df_all["clean_title"].fillna("").astype(str).str.len().to_numpy(dtype=np.float32)
    cols["title_n_words"] = df_all["clean_title"].fillna("").astype(str).str.split().str.len().to_numpy(dtype=np.float32)
    cols["n_authors"] = df_all["canonical_authors"].map(lambda x: len(normalize_str_sequence(x))).to_numpy(dtype=np.float32)

    venues_l = df_all["venue"].fillna("").astype(str).str.strip().str.lower()
    for v in ("cav", "kr", "lics", "lpnmr", "iclp"):
        cols[f"venue_is_{v}"] = (venues_l == v).to_numpy(dtype=np.float32)

    # DOI forensics numeric flags
    for c in ("is_cavs", "is_kr4hc", "is_eptcs", "is_springer", "is_ieee", "is_acm", "is_ceur", "is_missing_doi"):
        if c in doi_all.columns:
            cols[f"doi_{c}"] = pd.to_numeric(doi_all[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

    # v3 scholarly signals
    for c in (
        "has_cited_venues",
        "has_citing_venues",
        "cited_ai_ml_venue_ratio",
        "citing_ai_ml_venue_ratio",
        "cited_pure_theory_hw_ratio",
        "citing_pure_theory_hw_ratio",
        "cited_verif_fm_ratio",
        "citing_verif_fm_ratio",
        "cited_ai_minus_theory_ratio",
        "citing_ai_minus_theory_ratio",
        "first_auth_h_index",
        "max_auth_h_index",
        "mean_auth_ai_ml_share",
        "mean_auth_theory_share",
        "author_ai_minus_theory_share",
        "has_oa_intro",
    ):
        if c in v3_all.columns:
            arr = pd.to_numeric(v3_all[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if "h_index" in c:
                arr = np.log1p(np.maximum(arr, 0.0))
            cols[f"v3_{c}"] = arr

    # v4 OpenAlex labs / FWCI / keywords
    for c in ("n_institutions", "has_institution", "fwci", "cit_norm_pctl", "is_top10pct_cit", "n_keywords", "n_cited_titles_matched"):
        if c in v4_all.columns:
            arr = pd.to_numeric(v4_all[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if c in ("fwci", "n_cited_titles_matched"):
                arr = np.log1p(np.maximum(arr, 0.0))
            cols[f"v4_{c}"] = arr

    # v5 biblio pages / arXiv / structural flags
    for c in (
        "page_count",
        "has_page_count",
        "is_short_paper_lt8p",
        "is_full_paper_ge15p",
        "log1p_ref_count",
        "cit_per_ref_ratio",
        "pub_month",
        "has_arxiv",
        "is_arxiv_cs_ai_lg",
        "is_arxiv_cs_lo_only",
        "n_arxiv_cats",
        "has_colon_tool_style",
        "is_short_or_demo_title",
        "is_invited_or_tutorial_title",
        "is_s2_url_doi",
    ):
        if c in v5_all.columns:
            cols[f"v5_{c}"] = pd.to_numeric(v5_all[c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)

    # Enrichment citation counts
    cols["enr_log1p_cit"] = np.log1p(np.maximum(pd.to_numeric(enr_all["cited_by_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32), 0.0))
    cols["enr_log1p_inf_cit"] = np.log1p(np.maximum(pd.to_numeric(enr_all["influential_citation_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32), 0.0))

    # Relative position inside (venue, year)
    vy_rel = np.zeros(n_all, dtype=np.float32)
    ids_all = df_all["id"].to_numpy(dtype=np.int64)
    for (_, _), grp in df_all.groupby([venues_l, df_all["year"]]):
        idx_s = grp.index.to_numpy()[np.argsort(ids_all[grp.index.to_numpy()])]
        if len(idx_s) > 1:
            vy_rel[idx_s] = np.linspace(0.0, 1.0, len(idx_s), dtype=np.float32)
        else:
            vy_rel[idx_s] = 0.5
    cols["vy_rel_pos"] = vy_rel

    names = list(cols.keys())
    X = np.column_stack([cols[k] for k in names]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Categorical metadata frame for CatBoost
    cat_df = pd.DataFrame(
        {
            "venue_cat": venues_l.astype(str),
            "sub_venue_cat": doi_all["sub_venue"].fillna("unknown").astype(str) if "sub_venue" in doi_all.columns else venues_l.astype(str),
            "arxiv_primary_cat": v5_all["arxiv_primary_cat"].fillna("none").astype(str),
            "oa_type_cat": v5_all["oa_type_cat"].fillna("unknown").astype(str),
            "page_bucket_cat": v5_all["page_bucket_cat"].fillna("unknown").astype(str),
            "first_inst_cat": v4_all["first_inst_oa_id"].fillna("none").astype(str),
            "country_cat": v4_all["first_country_code"].fillna("none").astype(str),
        }
    )
    return X, names, cat_df


def _select_compact_columns(
    X_ref: np.ndarray,
    names: list[str],
    *,
    max_cols: int = 140,
    corr_threshold: float = 0.96,
) -> list[int]:
    """Select <= max_cols non-constant, low-collinearity columns (|r| < corr_threshold)."""
    stds = np.std(X_ref, axis=0)
    valid = [i for i in range(X_ref.shape[1]) if stds[i] > 1e-7]
    if not valid:
        return list(range(min(max_cols, X_ref.shape[1])))

    # Priority order: ALWAYS keep venue/year/doi/header/tfidf/subblock/multigraph-worth-gain/femb/entity-te/idlag first!
    # Push noisy intermediate mg_*_p2/p3/p4 class probs to the back so essential features are never truncated.
    def _priority(i: int) -> tuple[int, int]:
        n = names[i]
        if n.startswith("venue_is_") or n in ("year_norm", "is_non_paper_header", "is_author_missing", "vy_rel_pos") or n.startswith("doi_"):
            return (0, i)
        if n.startswith("tfidf_"):
            return (1, i)
        if n.startswith("oof_sb_") or n.startswith("oof_doikey_"):
            return (2, i)
        if n.startswith("femb_concat_") or n.startswith("femb_bge_large_f_") or n.startswith("femb_v4_refemb_"):
            return (3, i)
        if n.startswith("mg_") and (n.endswith("_worth") or n.endswith("_gain") or n.endswith("_p1") or n.endswith("_p5")):
            return (4, i)
        if n.startswith("auth_te_") or n.startswith("inst_te_") or n.startswith("idlag_"):
            return (5, i)
        if n.startswith("femb_"):
            return (6, i)
        if n.startswith("sb_") or n.startswith("v5_") or n.startswith("v4_") or n.startswith("v3_") or n.startswith("enr_"):
            return (7, i)
        if n.startswith("mg_"):
            return (9, i)
        return (8, i)

    ordered = sorted(valid, key=_priority)
    # Standardize once for fast dot-product correlation
    Z = (X_ref[:, ordered] - np.mean(X_ref[:, ordered], axis=0)) / np.maximum(stds[ordered], 1e-8)
    Z = Z / math.sqrt(float(X_ref.shape[0]))

    kept_local: list[int] = []
    kept_vecs: list[np.ndarray] = []
    for loc_idx, orig_idx in enumerate(ordered):
        if len(kept_local) >= int(max_cols):
            break
        v = Z[:, loc_idx]
        if kept_vecs:
            corrs = np.abs(np.vstack(kept_vecs) @ v)
            if float(np.max(corrs)) >= float(corr_threshold):
                continue
        kept_local.append(orig_idx)
        kept_vecs.append(v)
    return kept_local


def run_wp1_clean10f_pipeline(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute Session 20 WP1 end-to-end (0 GPU, 0 API, strictly zero-leakage)."""
    t0 = time.perf_counter()
    eff_cfg = cfg if cfg is not None else load_config()
    s20 = load_session20_settings(eff_cfg, config_path=config_path)
    set_global_determinism(s20["seed"], use_gpu=False)

    out_dir = Path(s20["artifacts_s20_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_or_build_clean_v20_frames(eff_cfg, s20)
    n_tr, n_te = len(train_df), len(test_df)
    n_all = n_tr + n_te
    y_train_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_tr = train_df["id"].to_numpy(dtype=np.int64)
    ids_te = test_df["id"].to_numpy(dtype=np.int64)
    ids_all = np.concatenate([ids_tr, ids_te])
    ge_idx = np.flatnonzero(ids_tr >= int(s20["id_threshold"])).astype(np.int64)

    venues_tr = train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    venues_te = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    venues_all = np.concatenate([venues_tr, venues_te])
    years_all = np.concatenate([train_df["year"].to_numpy(dtype=np.int64), test_df["year"].to_numpy(dtype=np.int64)])

    # Load aligned external parquets (100% offline cache)
    enr = pd.read_parquet(s20["external_enrichment_path"])
    enr_all = pd.concat([_align_ext(train_df, enr, "train"), _align_ext(test_df, enr, "test")], ignore_index=True)
    v3 = pd.read_parquet(s20["deep_enrichment_v3_path"])
    v3_all = pd.concat([_align_ext(train_df, v3, "train"), _align_ext(test_df, v3, "test")], ignore_index=True)
    v4 = pd.read_parquet(s20["deep_enrichment_v4_path"])
    v4_all = pd.concat([_align_ext(train_df, v4, "train"), _align_ext(test_df, v4, "test")], ignore_index=True)
    v5 = pd.read_parquet(s20["deep_enrichment_v5_path"])
    v5_all = pd.concat([_align_ext(train_df, v5, "train"), _align_ext(test_df, v5, "test")], ignore_index=True)

    # Reuse DM v8 entity resolution & co-citation/bib-coupling context (0 API calls)
    s15_cfg = load_session15_dm_settings(eff_cfg)
    dm8_ctx = build_dm_v8_context(train_df, test_df, s15_cfg)
    author_entities: list[list[str]] = dm8_ctx["author_entities"]
    joint_bib_cocit_tfidf = dm8_ctx["joint_bib_cocit_tfidf"]
    inst_entities = [normalize_str_sequence(x, dedup=True, lower=False) for x in v4_all["institution_oa_ids_json"].tolist()]

    # Build SINGLE-SPLIT 10-Fold CV + Layer-2 True Author-Group 5-Fold CV
    cv_cfg = s20["cv_s20"]
    splits_10f = build_clean_10fold_splits(
        train_df,
        n_splits=int(cv_cfg.get("n_splits_l1", 10)),
        seed=s20["seed"],
        id_threshold=int(s20["id_threshold"]),
        w_lt713=float(cv_cfg.get("w_lt713_global", 0.50)),
    )
    splits_l2_true, l2_true_stats = build_true_author_group_splits(
        train_df,
        author_entity_lists=author_entities[:n_tr],
        n_splits=int(cv_cfg.get("n_splits_l2_true", 5)),
        seed=s20["seed"],
        w_lt713=float(cv_cfg.get("w_lt713_global", 0.50)),
        id_threshold=int(s20["id_threshold"]),
    )

    # Persist splits_10fold.npz
    sp_payload: dict[str, Any] = {
        "n_splits_10f": np.int64(len(splits_10f)),
        "n_splits_l2_true": np.int64(len(splits_l2_true)),
        "ge713_idx": ge_idx,
        "train_ids": ids_tr,
        "test_ids": ids_te,
    }
    for f, sp in enumerate(splits_10f):
        sp_payload[f"f10_tr_{f}"] = sp.train_idx
        sp_payload[f"f10_va_{f}"] = sp.val_idx
    for f, sp in enumerate(splits_l2_true):
        sp_payload[f"l2t_tr_{f}"] = sp.train_idx
        sp_payload[f"l2t_va_{f}"] = sp.val_idx
    np.savez_compressed(s20["splits_10fold_path"], **sp_payload)

    # Load all 7 frozen embeddings on disk
    frozen_embs_all = load_all_frozen_embeddings(s20, n_tr=n_tr, n_te=n_te)

    # Signal 1: DBLP Sub-Block Segmentation (100% label-free structural)
    sb_cfg = s20["dblp_subblock"]
    seg = segment_dblp_subblocks(
        train_df,
        test_df,
        enr_all,
        v5_all,
        alpha_reset_min_drop=int(sb_cfg.get("alpha_reset_min_drop", 4)),
        min_block_size_alpha_reset=int(sb_cfg.get("min_block_size_alpha_reset", 4)),
    )

    # Signal 2: 4-Layer Transductive Graph Construction (100% label-free)
    mg_cfg = s20["multilayer_graph"]
    graph_ctx = build_4layer_unlabeled_graphs(
        frozen_embs_all=frozen_embs_all,
        author_entities=author_entities,
        joint_bib_cocit_tfidf=joint_bib_cocit_tfidf,
        v4_all=v4_all,
        subblock_ids=seg["subblock_ids"],
        ids_all=ids_all,
        venues_all=venues_all,
        knn_k=int(mg_cfg.get("knn_k", 15)),
        knn_power=float(mg_cfg.get("knn_power", 2.0)),
        subblock_id_decay=float(mg_cfg.get("subblock_id_decay", 12.0)),
        layer_weights=mg_cfg.get("layer_weights_default"),
    )

    # Unlabeled core tabular + categorical metadata + symmetric TF-IDF matrices
    X_core_all, core_names, cat_df = _build_unlabeled_core_tabular(
        train_df, test_df, enr_all, v3_all, v4_all, v5_all, eff_cfg
    )
    cat_df["dblp_subblock_id"] = seg["subblock_ids"].astype(str)
    cat_df.to_parquet(out_dir / "s20_categorical_meta.parquet", index=False)
    tfidf_mats = _build_symmetric_tfidf_matrices(train_df, test_df, enr_all, v4_all, cat_df)

    # Zero-leakage label-perturbation verification on Fold 0 (exact delta == 0.0)
    f0 = splits_10f[0]
    y_pert = y_train_all.copy()
    y_pert[f0.val_idx] = 6 - y_pert[f0.val_idx]
    _, sb_va1, sb_te1, _ = compute_subblock_fold_features(
        seg, y_train_all, venues_all, f0.train_idx, f0.val_idx, n_tr,
        te_smoothing_m=float(sb_cfg.get("te_smoothing_m", 3.0)),
        inner_te_folds=int(cv_cfg.get("inner_te_folds", 5)),
        seed=s20["seed"],
    )
    _, sb_va2, sb_te2, _ = compute_subblock_fold_features(
        seg, y_pert, venues_all, f0.train_idx, f0.val_idx, n_tr,
        te_smoothing_m=float(sb_cfg.get("te_smoothing_m", 3.0)),
        inner_te_folds=int(cv_cfg.get("inner_te_folds", 5)),
        seed=s20["seed"],
    )
    sb_leak_delta = float(max(np.max(np.abs(sb_va1 - sb_va2)), np.max(np.abs(sb_te1 - sb_te2))))

    alphas_t = tuple(float(a) for a in mg_cfg.get("ppr_alphas", [0.15, 0.35, 0.60]))
    n_iters = int(mg_cfg.get("ppr_n_iters", 15))
    _, mg_va1, mg_te1, _ = compute_multigraph_fold_features(
        graph_ctx, y_train_all, f0.train_idx, f0.val_idx, n_tr,
        alphas=alphas_t, n_iters=n_iters, inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"],
    )
    _, mg_va2, mg_te2, _ = compute_multigraph_fold_features(
        graph_ctx, y_pert, f0.train_idx, f0.val_idx, n_tr,
        alphas=alphas_t, n_iters=n_iters, inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"],
    )
    mg_leak_delta = float(max(np.max(np.abs(mg_va1 - mg_va2)), np.max(np.abs(mg_te1 - mg_te2))))
    assert sb_leak_delta == 0.0, f"DBLP Sub-Block leakage detected: delta={sb_leak_delta}"
    assert mg_leak_delta == 0.0, f"Multi-Graph Diffusion leakage detected: delta={mg_leak_delta}"

    # Build fold-aligned features for BOTH 10-Fold L1 and 5-Fold L2_true
    def _build_layer_cache(splits: list[FoldSplit], layer_tag: str, kept_idx_fixed: list[int] | None = None) -> tuple[dict[str, Any], list[int], dict[str, Any]]:
        n_f = len(splits)
        raw_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        sb_va_full = np.zeros((n_tr, 26), dtype=np.float32)
        mg_va_full = None
        sb_names_ref: list[str] = []
        mg_names_ref: list[str] = []
        all_names_ref: list[str] = []

        # Also save full multi-graph + subblock fold arrays for Model 3 (multigraph_ppr_direct_s20)
        mg_sb_payload: dict[str, Any] = {"n_splits": np.int64(n_f)}

        for f_i, sp in enumerate(splits):
            sb_tr, sb_va, sb_te, sb_names = compute_subblock_fold_features(
                seg, y_train_all, venues_all, sp.train_idx, sp.val_idx, n_tr,
                te_smoothing_m=float(sb_cfg.get("te_smoothing_m", 3.0)),
                inner_te_folds=int(cv_cfg.get("inner_te_folds", 5)),
                seed=s20["seed"] + f_i,
            )
            mg_tr, mg_va, mg_te, mg_names = compute_multigraph_fold_features(
                graph_ctx, y_train_all, sp.train_idx, sp.val_idx, n_tr,
                alphas=alphas_t, n_iters=n_iters, inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"] + f_i,
            )
            fe_tr, fe_va, fe_te, fe_names = _compute_frozen_emb_oof_probes(
                frozen_embs_all, y_train_all, sp.train_idx, sp.val_idx, n_tr,
                inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"] + f_i,
            )
            id_tr, id_va, id_te, id_names = _compute_venue_aware_idlag_fold(
                ids_all, venues_all, years_all, y_train_all, sp.train_idx, sp.val_idx, n_tr,
                inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"] + f_i,
            )
            en_tr, en_va, en_te, en_names = _compute_entity_te_fold(
                author_entities, inst_entities, y_train_all, sp.train_idx, sp.val_idx, n_tr,
                inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"] + f_i,
            )
            tf_tr, tf_va, tf_te, tf_names = _compute_tfidf_oof_probes_fold(
                tfidf_mats, joint_bib_cocit_tfidf, y_train_all, sp.train_idx, sp.val_idx, n_tr,
                inner_folds=int(cv_cfg.get("inner_te_folds", 5)), seed=s20["seed"] + f_i,
            )

            if f_i == 0:
                sb_names_ref = sb_names
                mg_names_ref = mg_names
                all_names_ref = sb_names + mg_names + fe_names + tf_names + id_names + en_names + core_names
                sb_va_full = np.zeros((n_tr, len(sb_names)), dtype=np.float32)
                mg_va_full = np.zeros((n_tr, len(mg_names)), dtype=np.float32)
                mg_sb_payload["feature_names"] = np.asarray(mg_names + sb_names, dtype=object)

            sb_va_full[sp.val_idx] = sb_va
            assert mg_va_full is not None
            mg_va_full[sp.val_idx] = mg_va

            mg_sb_payload[f"X_tr_{f_i}"] = np.hstack([mg_tr, sb_tr]).astype(np.float32)
            mg_sb_payload[f"X_va_{f_i}"] = np.hstack([mg_va, sb_va]).astype(np.float32)
            mg_sb_payload[f"X_te_{f_i}"] = np.hstack([mg_te, sb_te]).astype(np.float32)

            X_tr_f = np.hstack([sb_tr, mg_tr, fe_tr, tf_tr, id_tr, en_tr, X_core_all[sp.train_idx]]).astype(np.float32)
            X_va_f = np.hstack([sb_va, mg_va, fe_va, tf_va, id_va, en_va, X_core_all[sp.val_idx]]).astype(np.float32)
            X_te_f = np.hstack([sb_te, mg_te, fe_te, tf_te, id_te, en_te, X_core_all[n_tr:]]).astype(np.float32)
            raw_folds.append((X_tr_f, X_va_f, X_te_f))

        np.savez_compressed(out_dir / f"s20_multigraph_subblock_{layer_tag}.npz", **mg_sb_payload)

        # Collinearity pruning strictly on Fold 0 training matrix (consistent across all folds & layers)
        if kept_idx_fixed is None:
            cm_cfg = s20["compact_matrix"]
            kept_idx = _select_compact_columns(
                raw_folds[0][0],
                all_names_ref,
                max_cols=int(cm_cfg.get("max_cols", 140)),
                corr_threshold=float(cm_cfg.get("collinearity_corr_threshold", 0.96)),
            )
        else:
            kept_idx = kept_idx_fixed

        kept_names = [all_names_ref[i] for i in kept_idx]
        # Verify ZERO forbidden fine-tuned encoder or LLM columns
        for fn in kept_names:
            low = fn.lower()
            assert not any(low.startswith(p) for p in ("ft_", "llm_", "s2_enc_", "enc_")), f"Forbidden col: {fn}"

        compact_payload: dict[str, Any] = {
            "n_splits": np.int64(n_f),
            "feature_names": np.asarray(kept_names, dtype=object),
        }
        for f_i, (X_tr_f, X_va_f, X_te_f) in enumerate(raw_folds):
            compact_payload[f"X_tr_{f_i}"] = X_tr_f[:, kept_idx].astype(np.float32)
            compact_payload[f"X_va_{f_i}"] = X_va_f[:, kept_idx].astype(np.float32)
            compact_payload[f"X_te_{f_i}"] = X_te_f[:, kept_idx].astype(np.float32)
        np.savez_compressed(out_dir / f"s20_compact_features_{layer_tag}.npz", **compact_payload)

        sb_auc = evaluate_standalone_subblock_auc(sb_va_full[ge_idx], y_train_all[ge_idx], venues_tr[ge_idx], sb_names_ref)
        assert mg_va_full is not None
        mg_auc = evaluate_standalone_multigraph_auc(mg_va_full[ge_idx], y_train_all[ge_idx], venues_tr[ge_idx], mg_names_ref)
        return (
            {
                "n_raw_cols": len(all_names_ref),
                "n_compact_cols": len(kept_names),
                "compact_names": kept_names,
                "subblock_standalone_auc": sb_auc,
                "multigraph_standalone_auc": mg_auc,
            },
            kept_idx,
            {"sb_names": sb_names_ref, "mg_names": mg_names_ref},
        )

    l1_info, kept_idx, _ = _build_layer_cache(splits_10f, "10f", kept_idx_fixed=None)
    l2_info, _, _ = _build_layer_cache(splits_l2_true, "l2_true", kept_idx_fixed=kept_idx)

    wall = round(time.perf_counter() - t0, 2)
    audit = {
        "session": "session20_fast",
        "zero_llm": True,
        "zero_finetuning": True,
        "n_splits_l1_clean": len(splits_10f),
        "n_splits_l2_true": len(splits_l2_true),
        "l2_true_component_stats": l2_true_stats,
        "dblp_subblock_stats": seg["stats"],
        "multilayer_graph_stats": graph_ctx["stats"],
        "leakage_checks": {
            "dblp_subblock_val_perturbation_delta": sb_leak_delta,
            "multilayer_graph_val_perturbation_delta": mg_leak_delta,
        },
        "l1_10fold_signals": {
            "n_raw_cols": l1_info["n_raw_cols"],
            "n_compact_cols": l1_info["n_compact_cols"],
            "subblock_standalone_auc": l1_info["subblock_standalone_auc"],
            "multigraph_standalone_auc": l1_info["multigraph_standalone_auc"],
        },
        "l2_true_signals": {
            "n_compact_cols": l2_info["n_compact_cols"],
            "subblock_standalone_auc": l2_info["subblock_standalone_auc"],
            "multigraph_standalone_auc": l2_info["multigraph_standalone_auc"],
        },
        "wall_seconds": wall,
    }
    (out_dir / "wp1_signals_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    _LOGGER.info("WP1 complete in %.2fs | compact_cols=%d", wall, l1_info["n_compact_cols"])
    return audit


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_wp1_clean10f_pipeline()
    print(json.dumps(res, indent=2))

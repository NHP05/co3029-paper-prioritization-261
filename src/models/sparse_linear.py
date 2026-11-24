"""Family 1: Sparse linear, calibrated linear SVC, and NB-SVM + Ridge models."""

from __future__ import annotations

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, normalize
from sklearn.svm import LinearSVC

from src.features.doi_forensics import build_doi_forensic_features
from src.features.text_mining import (
    _build_augmented_titles,
    _build_bm25_matrix,
    build_transductive_text_features,
)
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    load_session2_settings,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
    save_model_result,
)
from src.optimization.cv_splitter import (
    FoldSplit,
    build_layer1_splits,
    build_layer2_author_group_splits,
)
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def build_family1_sparse_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_artifacts: dict[str, Any],
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
) -> tuple[csr_matrix, csr_matrix]:
    """Build block-L2-normalized sparse matrix [word, char, bm25_l2, auth_l2, auth_x_venue_l2, cat_l2]."""
    n_train = len(train_df)
    all_venues = (
        pd.concat([train_df["venue"], test_df["venue"]], ignore_index=True)
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .tolist()
    )
    raw_authors = pd.concat(
        [train_df["canonical_authors"], test_df["canonical_authors"]],
        ignore_index=True,
    )
    all_authors: list[list[str]] = [
        [str(a) for a in (row if isinstance(row, (list, tuple)) else []) if str(a).strip()]
        for row in raw_authors
    ]
    all_auth_x_venue: list[list[str]] = [
        [f"{ven}__{a}" for a in auths] for ven, auths in zip(all_venues, all_authors)
    ]

    if any(len(a) > 0 for a in all_authors):
        mlb_auth = MultiLabelBinarizer(sparse_output=True)
        auth_l2 = normalize(
            mlb_auth.fit_transform(all_authors).astype(np.float32).tocsr(),
            norm="l2",
            axis=1,
        ).astype(np.float32)

        mlb_av = MultiLabelBinarizer(sparse_output=True)
        auth_x_venue_l2 = normalize(
            mlb_av.fit_transform(all_auth_x_venue).astype(np.float32).tocsr(),
            norm="l2",
            axis=1,
        ).astype(np.float32)
    else:
        auth_l2 = csr_matrix((len(all_authors), 0), dtype=np.float32)
        auth_x_venue_l2 = csr_matrix((len(all_authors), 0), dtype=np.float32)

    cat_df = pd.DataFrame(
        {
            "venue": all_venues,
            "sub_venue": pd.concat(
                [doi_train_df["sub_venue"], doi_test_df["sub_venue"]], ignore_index=True
            )
            .fillna("unknown")
            .astype(str),
            "doi_prefix": pd.concat(
                [doi_train_df["doi_prefix"], doi_test_df["doi_prefix"]], ignore_index=True
            )
            .fillna("other")
            .astype(str),
            "springer_isbn": pd.concat(
                [doi_train_df["springer_isbn"], doi_test_df["springer_isbn"]], ignore_index=True
            )
            .fillna("none")
            .astype(str),
            "auth_miss": pd.concat(
                [train_df["is_author_missing"], test_df["is_author_missing"]], ignore_index=True
            )
            .fillna(0)
            .astype(int)
            .astype(str),
        }
    )
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    cat_l2 = normalize(ohe.fit_transform(cat_df).tocsr(), norm="l2", axis=1).astype(np.float32)

    x_tr_sp = text_artifacts["X_train_sparse"].tocsr()
    x_te_sp = text_artifacts["X_test_sparse"].tocsr()

    x_tr = hstack(
        [x_tr_sp, auth_l2[:n_train], auth_x_venue_l2[:n_train], cat_l2[:n_train]],
        format="csr",
        dtype=np.float32,
    )
    x_te = hstack(
        [x_te_sp, auth_l2[n_train:], auth_x_venue_l2[n_train:], cat_l2[n_train:]],
        format="csr",
        dtype=np.float32,
    )
    x_tr.data = np.maximum(x_tr.data, 0.0)
    x_te.data = np.maximum(x_te.data, 0.0)
    return x_tr, x_te


def build_session2_sparse_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    cfg: ProjectConfig | None = None,
) -> tuple[csr_matrix, csr_matrix, dict[str, Any]]:
    """Build unified block-L2-normalized sparse matrices + metadata for Session 2."""
    eff_cfg = cfg or load_config("configs/session2.yaml")
    if doi_train_df is None or doi_test_df is None:
        doi_tr_full, doi_te_full = build_doi_forensic_features(train_df, test_df, eff_cfg)
        doi_tr = doi_train_df if doi_train_df is not None else doi_tr_full
        doi_te = doi_test_df if doi_test_df is not None else doi_te_full
    else:
        doi_tr, doi_te = doi_train_df, doi_test_df

    text_artifacts = build_transductive_text_features(train_df, test_df, eff_cfg)
    x_tr, x_te = build_family1_sparse_matrix(
        train_df=train_df,
        test_df=test_df,
        text_artifacts=text_artifacts,
        doi_train_df=doi_tr,
        doi_test_df=doi_te,
    )
    meta = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_sparse_cols": int(x_tr.shape[1]),
        "text_sparse_cols": int(text_artifacts["X_train_sparse"].shape[1]),
    }
    return x_tr, x_te, meta


def _fit_predict_ordinal_logreg(
    x_tr: csr_matrix,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_eval_list: list[csr_matrix],
    C: float,
    max_iter: int,
    seed: int,
) -> list[np.ndarray]:
    """Fit 4-threshold L2 LogisticRegression and return 5-class probabilities."""
    p_gt_list = [np.empty((x.shape[0], 4), dtype=np.float64) for x in x_eval_list]
    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin = (y_tr > th).astype(np.int64)
        if np.unique(y_bin).size < 2:
            const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
            for arr in p_gt_list:
                arr[:, col_idx] = const
            continue
        clf = LogisticRegression(C=float(C), max_iter=int(max_iter), random_state=seed + th, solver="lbfgs")
        clf.fit(x_tr, y_bin, sample_weight=w_tr)
        for idx_ev, x_ev in enumerate(x_eval_list):
            p_gt_list[idx_ev][:, col_idx] = clf.predict_proba(x_ev)[:, 1]
    return [ordinal_gt_to_probs(p_gt) for p_gt in p_gt_list]


def _fit_predict_calibrated_svc(
    x_tr: csr_matrix,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_eval_list: list[csr_matrix],
    C: float,
    cv: int,
    method: str,
    seed: int,
) -> list[np.ndarray]:
    """Fit 4-threshold Platt-calibrated LinearSVC and return 5-class probabilities."""
    p_gt_list = [np.empty((x.shape[0], 4), dtype=np.float64) for x in x_eval_list]
    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin = (y_tr > th).astype(np.int64)
        uniq, counts = np.unique(y_bin, return_counts=True)
        if len(uniq) < 2:
            const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
            for arr in p_gt_list:
                arr[:, col_idx] = const
            continue
        eff_cv = min(int(cv), int(np.min(counts)))
        base_svc = LinearSVC(C=float(C), random_state=seed + th, max_iter=5000)
        if eff_cv >= 2:
            skf_cal = StratifiedKFold(n_splits=eff_cv, shuffle=True, random_state=seed + th)
            clf = CalibratedClassifierCV(estimator=base_svc, cv=skf_cal, method=str(method))
            clf.fit(x_tr, y_bin, sample_weight=w_tr)
            for idx_ev, x_ev in enumerate(x_eval_list):
                p_gt_list[idx_ev][:, col_idx] = clf.predict_proba(x_ev)[:, 1]
        else:
            clf_fb = LogisticRegression(C=float(C), max_iter=1000, random_state=seed + th)
            clf_fb.fit(x_tr, y_bin, sample_weight=w_tr)
            for idx_ev, x_ev in enumerate(x_eval_list):
                p_gt_list[idx_ev][:, col_idx] = clf_fb.predict_proba(x_ev)[:, 1]
    return [ordinal_gt_to_probs(p_gt) for p_gt in p_gt_list]


def _fit_predict_nbsvm_binary(
    x_tr: csr_matrix,
    y_bin: np.ndarray,
    w_tr: np.ndarray,
    x_eval_list: list[csr_matrix],
    C: float,
    seed: int,
) -> list[np.ndarray]:
    """Fit weighted binary NB-SVM (log-count ratio feature scaling + LogisticRegression)."""
    if np.unique(y_bin).size < 2:
        const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
        return [np.full(x.shape[0], const, dtype=np.float64) for x in x_eval_list]

    y_f = y_bin.astype(np.float64)
    w_pos = y_f * w_tr
    w_neg = (1.0 - y_f) * w_tr
    pos_counts = np.asarray(w_pos @ x_tr, dtype=np.float64).ravel()
    neg_counts = np.asarray(w_neg @ x_tr, dtype=np.float64).ravel()

    n_feats = max(1, x_tr.shape[1])
    p_pos = (pos_counts + 1.0) / (float(pos_counts.sum()) + n_feats)
    p_neg = (neg_counts + 1.0) / (float(neg_counts.sum()) + n_feats)
    r = np.log((p_pos + 1e-12) / (p_neg + 1e-12)).astype(np.float32)

    x_tr_nb = x_tr.multiply(r).tocsr()
    clf = LogisticRegression(C=float(C), max_iter=1000, random_state=seed, solver="lbfgs")
    clf.fit(x_tr_nb, y_bin, sample_weight=w_tr)
    return [clf.predict_proba(x_ev.multiply(r).tocsr())[:, 1].astype(np.float64) for x_ev in x_eval_list]


def _fit_predict_ridge_nbsvm(
    x_tr: csr_matrix,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_eval_list: list[csr_matrix],
    nbsvm_C: float,
    ridge_alpha: float,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Fit 4-threshold NB-SVM probs, binary NB-SVM p_worth, and Ridge mu_gain."""
    p_gt_list = [np.empty((x.shape[0], 4), dtype=np.float64) for x in x_eval_list]
    p_worth_list: list[np.ndarray] = []

    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin = (y_tr > th).astype(np.int64)
        preds = _fit_predict_nbsvm_binary(x_tr, y_bin, w_tr, x_eval_list, C=nbsvm_C, seed=seed + th)
        for idx_ev, pr in enumerate(preds):
            p_gt_list[idx_ev][:, col_idx] = pr
        if th == 1:
            p_worth_list = [np.clip(pr, 0.0, 1.0) for pr in preds]

    probs_list = [ordinal_gt_to_probs(p_gt) for p_gt in p_gt_list]

    g_tr = ((y_tr - 1.0) / 4.0).astype(np.float64)
    ridge = Ridge(alpha=float(ridge_alpha), random_state=seed)
    ridge.fit(x_tr, g_tr, sample_weight=w_tr)
    mu_list = [np.clip(ridge.predict(x_ev).astype(np.float64), 0.0, 1.0) for x_ev in x_eval_list]

    return probs_list, p_worth_list, mu_list


def _apply_fold_dup_weight(
    train_idx: np.ndarray,
    train_weights: np.ndarray,
    dup_groups: np.ndarray,
    dup_weight: float,
) -> np.ndarray:
    w = np.asarray(train_weights, dtype=np.float64).copy()
    if dup_weight >= 1.0 - 1e-9:
        return w
    g_tr = dup_groups[train_idx]
    cnt = Counter(g_tr.tolist())
    mask = np.array([cnt[int(g)] >= 2 for g in g_tr], dtype=bool)
    w[mask] *= float(dup_weight)
    return w


def train_sparse_ordinal_logreg(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    splits_l1: list[FoldSplit],
    splits_l2: list[FoldSplit],
    s2: dict[str, Any],
    out_dir: Path | None = None,
    x_tr_sp: csr_matrix | None = None,
    x_te_sp: csr_matrix | None = None,
) -> ModelResult:
    """Train and evaluate sparse_ordinal_logreg across Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    if x_tr_sp is None or x_te_sp is None:
        x_tr_sp, x_te_sp, _ = build_session2_sparse_matrices(train_df, test_df, doi_train_df, None, cfg=cfg)

    hp = dict(s2.get("models", {}).get("sparse_linear", {}) or {})
    logreg_C = float(hp.get("logreg_C", 0.5))
    logreg_max_iter = int(hp.get("logreg_max_iter", 1000))
    y_all = train_df["Label"].to_numpy(dtype=np.int64)

    l1_va_p, l1_te_p, l2_va_p = [], [], []
    with resource_monitor("family1:sparse_ordinal_logreg", logger=_LOGGER) as st:
        for sp in splits_l1:
            va_p, te_p = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx], y_all[sp.train_idx], np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp], C=logreg_C, max_iter=logreg_max_iter, seed=seed,
            )
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)
        for sp in splits_l2:
            (va_p,) = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx], y_all[sp.train_idx], np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]], C=logreg_C, max_iter=logreg_max_iter, seed=seed,
            )
            l2_va_p.append(va_p)

    return save_all_oof_test_eval_helper(
        name="sparse_ordinal_logreg",
        family="sparse_linear",
        formulation="ordinal_4thresh",
        train_df=train_df,
        id_threshold=int(getattr(cfg, "id_threshold", 713)),
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={"C": logreg_C, "max_iter": logreg_max_iter, "n_sparse_cols": int(x_tr_sp.shape[1])},
        out_dir=out_dir,
    )


def train_sparse_calibrated_svc(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    splits_l1: list[FoldSplit],
    splits_l2: list[FoldSplit],
    s2: dict[str, Any],
    out_dir: Path | None = None,
    x_tr_sp: csr_matrix | None = None,
    x_te_sp: csr_matrix | None = None,
) -> ModelResult:
    """Train and evaluate sparse_calibrated_svc across Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    if x_tr_sp is None or x_te_sp is None:
        x_tr_sp, x_te_sp, _ = build_session2_sparse_matrices(train_df, test_df, doi_train_df, None, cfg=cfg)

    hp = dict(s2.get("models", {}).get("sparse_linear", {}) or {})
    svc_C = float(hp.get("svc_C", 0.35))
    svc_cv = int(hp.get("svc_cv", 3))
    svc_method = str(hp.get("svc_method", "sigmoid"))
    y_all = train_df["Label"].to_numpy(dtype=np.int64)

    l1_va_p, l1_te_p, l2_va_p = [], [], []
    with resource_monitor("family1:sparse_calibrated_svc", logger=_LOGGER) as st:
        for sp in splits_l1:
            va_p, te_p = _fit_predict_calibrated_svc(
                x_tr_sp[sp.train_idx], y_all[sp.train_idx], np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp], C=svc_C, cv=svc_cv, method=svc_method, seed=seed,
            )
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)
        for sp in splits_l2:
            (va_p,) = _fit_predict_calibrated_svc(
                x_tr_sp[sp.train_idx], y_all[sp.train_idx], np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]], C=svc_C, cv=svc_cv, method=svc_method, seed=seed,
            )
            l2_va_p.append(va_p)

    return save_all_oof_test_eval_helper(
        name="sparse_calibrated_svc",
        family="sparse_linear",
        formulation="ordinal_4thresh_platt_svc",
        train_df=train_df,
        id_threshold=int(getattr(cfg, "id_threshold", 713)),
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=int(getattr(cfg, "n_sim_trials", 1000)),
        seed=seed,
        target_eval_n=int(getattr(cfg, "target_eval_n", 298)),
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={"C": svc_C, "cv": svc_cv, "method": svc_method, "n_sparse_cols": int(x_tr_sp.shape[1])},
        out_dir=out_dir,
    )


def train_sparse_ridge_nbsvm(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    splits_l1: list[FoldSplit],
    splits_l2: list[FoldSplit],
    s2: dict[str, Any],
    out_dir: Path | None = None,
    x_tr_sp: csr_matrix | None = None,
    x_te_sp: csr_matrix | None = None,
) -> ModelResult:
    """Train and evaluate sparse_ridge_nbsvm across Layer 1 and Layer 2."""
    seed = int(getattr(cfg, "seed", 42))
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    if x_tr_sp is None or x_te_sp is None:
        x_tr_sp, x_te_sp, _ = build_session2_sparse_matrices(train_df, test_df, doi_train_df, None, cfg=cfg)

    hp = dict(s2.get("models", {}).get("sparse_linear", {}) or {})
    nbsvm_C = float(hp.get("nbsvm_C", 0.5))
    ridge_alpha = float(hp.get("ridge_alpha", 6.0))
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))

    l1_va_p, l1_te_p, l2_va_p = [], [], []
    l1_va_pw, l1_va_mu, l1_te_pw, l1_te_mu, l2_va_pw, l2_va_mu = [], [], [], [], [], []
    with resource_monitor("family1:sparse_ridge_nbsvm", logger=_LOGGER) as st:
        for sp in splits_l1:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx], y_all[sp.train_idx], np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp], nbsvm_C=nbsvm_C, ridge_alpha=ridge_alpha, seed=seed,
            )
            l1_va_p.append(probs_l[0])
            l1_te_p.append(probs_l[1])
            l1_va_pw.append(pw_l[0])
            l1_te_pw.append(pw_l[1])
            l1_va_mu.append(mu_l[0])
            l1_te_mu.append(mu_l[1])
        for sp in splits_l2:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx], y_all[sp.train_idx], np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]], nbsvm_C=nbsvm_C, ridge_alpha=ridge_alpha, seed=seed,
            )
            l2_va_p.append(probs_l[0])
            l2_va_pw.append(pw_l[0])
            l2_va_mu.append(mu_l[0])

    res = save_all_oof_test_eval_helper(
        name="sparse_ridge_nbsvm",
        family="sparse_linear",
        formulation="nbsvm_ordinal_plus_ridge_decoupled",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        l1_val_p_worth=l1_va_pw,
        l1_val_mu_gain=l1_va_mu,
        l1_test_p_worth=l1_te_pw,
        l1_test_mu_gain=l1_te_mu,
        l2_val_p_worth=l2_va_pw,
        l2_val_mu_gain=l2_va_mu,
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={"nbsvm_C": nbsvm_C, "ridge_alpha": ridge_alpha, "n_sparse_cols": int(x_tr_sp.shape[1])},
        out_dir=None,
    )
    ge713_mask = train_df["id"].to_numpy() >= id_thresh
    prob_derived_l1 = evaluate_model_predictions(
        ids_ge=train_df["id"].to_numpy()[ge713_mask],
        y_ge=y_all[ge713_mask],
        force_zero_ge=(train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1),
        probs=res.oof_probs_l1,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    res.params["prob_derived_l1_mean_298"] = float(prob_derived_l1["mean_298"])
    res.params["override_l1_mean_298"] = float(res.metrics_l1["mean_298"])
    if out_dir is not None:
        save_model_result(res, out_dir)
    return res


def run_sparse_linear_models(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    w_lt713: float | None = None,
    dup_weight: float | None = None,
    save_results: bool = True,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train and evaluate all 3 Family-1 sparse linear models across Layer 1 and Layer 2."""
    active_profile = profile or detect_hardware_profile()
    s2 = load_session2_settings(cfg)
    eff_w_lt713 = float(w_lt713 if w_lt713 is not None else s2["w_lt713"])
    eff_dup_w = float(dup_weight if dup_weight is not None else s2["dup_weight"])
    save_dir = (Path(out_dir) if out_dir is not None else Path(s2["models_dir"])) if save_results else None

    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    doi_train_df, doi_test_df = build_doi_forensic_features(train_df, test_df, cfg)
    x_tr_sp, x_te_sp, _ = build_session2_sparse_matrices(train_df, test_df, doi_train_df, doi_test_df, cfg=cfg)

    dup_groups = build_duplicate_group_ids(train_df)
    raw_l1 = build_layer1_splits(
        train_df, n_splits=int(cfg.n_splits), n_repeats=int(cfg.n_repeats),
        seed=int(cfg.seed), w_lt713=eff_w_lt713, id_threshold=int(cfg.id_threshold),
    )
    raw_l2 = build_layer2_author_group_splits(
        train_df, n_splits=int(cfg.n_splits),
        seed=int(cfg.seed), w_lt713=eff_w_lt713, id_threshold=int(cfg.id_threshold),
    )
    splits_l1 = [
        FoldSplit(sp.repeat_idx, sp.fold_idx, sp.train_idx, sp.val_idx, _apply_fold_dup_weight(sp.train_idx, sp.train_weights, dup_groups, eff_dup_w).astype(np.float32))
        for sp in raw_l1
    ]
    splits_l2 = [
        FoldSplit(sp.repeat_idx, sp.fold_idx, sp.train_idx, sp.val_idx, _apply_fold_dup_weight(sp.train_idx, sp.train_weights, dup_groups, eff_dup_w).astype(np.float32))
        for sp in raw_l2
    ]

    return [
        train_sparse_ordinal_logreg(cfg, active_profile, train_df, test_df, doi_train_df, splits_l1, splits_l2, s2, out_dir=save_dir, x_tr_sp=x_tr_sp, x_te_sp=x_te_sp),
        train_sparse_calibrated_svc(cfg, active_profile, train_df, test_df, doi_train_df, splits_l1, splits_l2, s2, out_dir=save_dir, x_tr_sp=x_tr_sp, x_te_sp=x_te_sp),
        train_sparse_ridge_nbsvm(cfg, active_profile, train_df, test_df, doi_train_df, splits_l1, splits_l2, s2, out_dir=save_dir, x_tr_sp=x_tr_sp, x_te_sp=x_te_sp),
    ]


SESSION3_SPARSE_BLOCK_NAMES: tuple[str, ...] = (
    "title_word",
    "title_char",
    "title_bm25",
    "abstract_tfidf",
    "abstract_bm25",
    "refs_tfidf",
    "topics_inst",
    "authors",
    "authors_x_venue",
    "cat_meta",
)

DEFAULT_SESSION3_BLOCK_WEIGHTS: dict[str, float] = {
    "title_word": 1.0,
    "title_char": 0.8,
    "title_bm25": 0.6,
    "abstract_tfidf": 1.0,
    "abstract_bm25": 0.6,
    "refs_tfidf": 0.7,
    "topics_inst": 0.6,
    "authors": 0.8,
    "authors_x_venue": 0.7,
    "cat_meta": 0.8,
}


def _parse_json_str_list(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "[]"}:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    return []


def _align_split_enrichment(
    df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    split_name: str,
) -> pd.DataFrame:
    n_rows = len(df)
    empty = pd.DataFrame(
        {
            "abstract": [""] * n_rows,
            "tldr": [""] * n_rows,
            "canonical_refs_json": ["[]"] * n_rows,
            "topics_json": ["[]"] * n_rows,
            "institutions_json": ["[]"] * n_rows,
            "recovered_authors_json": ["[]"] * n_rows,
            "work_type": ["unknown"] * n_rows,
            "has_abstract": np.zeros(n_rows, dtype=np.int8),
        }
    )
    if enrichment_df is None or len(enrichment_df) == 0 or n_rows == 0:
        return empty

    sub = enrichment_df
    if "split" in sub.columns:
        sub = sub[sub["split"].astype(str).str.lower() == split_name]
    if len(sub) == 0:
        return empty

    aligned = empty.copy()
    if "id" in df.columns and "id" in sub.columns:
        sub_dedup = sub.drop_duplicates(subset=["id"], keep="first").set_index("id")
        df_ids = df["id"].to_numpy()
        matched = sub_dedup.reindex(df_ids)
        for col in aligned.columns:
            if col in matched.columns:
                vals = matched[col]
                if col == "has_abstract":
                    aligned[col] = vals.fillna(0).astype(np.int8).to_numpy()
                elif col == "work_type":
                    aligned[col] = vals.fillna("unknown").astype(str).to_numpy()
                elif col.endswith("_json"):
                    aligned[col] = vals.fillna("[]").astype(str).to_numpy()
                else:
                    aligned[col] = vals.fillna("").astype(str).to_numpy()
        return aligned

    if "row_idx" in sub.columns:
        sub_idx = sub.drop_duplicates(subset=["row_idx"], keep="first").set_index("row_idx")
        matched = sub_idx.reindex(np.arange(n_rows))
        for col in aligned.columns:
            if col in matched.columns:
                vals = matched[col]
                if col == "has_abstract":
                    aligned[col] = vals.fillna(0).astype(np.int8).to_numpy()
                elif col == "work_type":
                    aligned[col] = vals.fillna("unknown").astype(str).to_numpy()
                elif col.endswith("_json"):
                    aligned[col] = vals.fillna("[]").astype(str).to_numpy()
                else:
                    aligned[col] = vals.fillna("").astype(str).to_numpy()
        return aligned

    if len(sub) == n_rows:
        sub_r = sub.reset_index(drop=True)
        for col in aligned.columns:
            if col in sub_r.columns:
                vals = sub_r[col]
                if col == "has_abstract":
                    aligned[col] = vals.fillna(0).astype(np.int8).to_numpy()
                elif col == "work_type":
                    aligned[col] = vals.fillna("unknown").astype(str).to_numpy()
                elif col.endswith("_json"):
                    aligned[col] = vals.fillna("[]").astype(str).to_numpy()
                else:
                    aligned[col] = vals.fillna("").astype(str).to_numpy()
    return aligned


def _safe_tfidf(
    texts: list[str],
    ngram_range: tuple[int, int],
    min_df: int,
    lowercase: bool,
    token_pattern: str,
    max_features: int | None = None,
    analyzer: str = "word",
) -> csr_matrix:
    n_docs = len(texts)
    if n_docs == 0 or not any(bool(t.strip()) for t in texts):
        return csr_matrix((n_docs, 0), dtype=np.float32)

    eff_min_df = min_df if n_docs >= max(10, min_df) else 1
    kwargs: dict[str, Any] = {
        "analyzer": analyzer,
        "ngram_range": ngram_range,
        "min_df": eff_min_df,
        "sublinear_tf": True,
        "lowercase": lowercase,
        "max_features": max_features,
        "dtype": np.float32,
    }
    if analyzer == "word":
        kwargs["token_pattern"] = token_pattern

    try:
        mat = TfidfVectorizer(**kwargs).fit_transform(texts)
    except ValueError:
        kwargs["min_df"] = 1
        if analyzer == "word":
            kwargs["ngram_range"] = (1, 1)
        try:
            mat = TfidfVectorizer(**kwargs).fit_transform(texts)
        except ValueError:
            return csr_matrix((n_docs, 0), dtype=np.float32)
    return normalize(mat.tocsr(), norm="l2", axis=1).astype(np.float32)


def build_weighted_sparse_blocks(
    blocks_tr: dict[str, csr_matrix],
    blocks_te: dict[str, csr_matrix],
    block_weights: dict[str, float] | None = None,
) -> tuple[csr_matrix, csr_matrix]:
    """Independently L2-normalize each sparse block, scale by block_weights, and hstack."""
    weights = DEFAULT_SESSION3_BLOCK_WEIGHTS if block_weights is None else block_weights
    n_tr = next(iter(blocks_tr.values())).shape[0] if blocks_tr else 0
    n_te = next(iter(blocks_te.values())).shape[0] if blocks_te else 0

    parts_tr: list[csr_matrix] = []
    parts_te: list[csr_matrix] = []

    for name, m_tr in blocks_tr.items():
        if name not in blocks_te:
            continue
        w = float(weights.get(name, 1.0))
        if w <= 0.0:
            continue
        m_te = blocks_te[name]
        if m_tr.shape[1] == 0 or m_te.shape[1] == 0:
            continue
        n_tr_block = normalize(m_tr.tocsr(), norm="l2", axis=1).astype(np.float32) * np.float32(w)
        n_te_block = normalize(m_te.tocsr(), norm="l2", axis=1).astype(np.float32) * np.float32(w)
        n_tr_block.data = np.maximum(n_tr_block.data, 0.0)
        n_te_block.data = np.maximum(n_te_block.data, 0.0)
        parts_tr.append(n_tr_block)
        parts_te.append(n_te_block)

    if not parts_tr:
        return csr_matrix((n_tr, 0), dtype=np.float32), csr_matrix((n_te, 0), dtype=np.float32)

    x_tr = hstack(parts_tr, format="csr", dtype=np.float32)
    x_te = hstack(parts_te, format="csr", dtype=np.float32)
    x_tr.data = np.maximum(x_tr.data, 0.0)
    x_te.data = np.maximum(x_te.data, 0.0)
    return x_tr, x_te


def build_session3_sparse_blocks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
    enrichment_df: pd.DataFrame | None,
    cfg: ProjectConfig | None = None,
) -> tuple[dict[str, csr_matrix], dict[str, csr_matrix], dict[str, Any]]:
    """Build all 10 independent L2-normalized sparse blocks for Session 3 (zero target usage)."""
    eff_cfg = cfg or load_config("configs/session3.yaml")
    if doi_train_df is None or doi_test_df is None:
        doi_tr_full, doi_te_full = build_doi_forensic_features(train_df, test_df, eff_cfg)
        doi_tr = doi_train_df if doi_train_df is not None else doi_tr_full
        doi_te = doi_test_df if doi_test_df is not None else doi_te_full
    else:
        doi_tr, doi_te = doi_train_df, doi_test_df

    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    all_df = pd.concat([train_df, test_df], ignore_index=True)
    titles = all_df["clean_title"].fillna("").astype(str).tolist()
    venues = (
        all_df["venue"]
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .tolist()
    )
    augmented_titles = _build_augmented_titles(titles, venues)

    enr_tr = _align_split_enrichment(train_df, enrichment_df, "train")
    enr_te = _align_split_enrichment(test_df, enrichment_df, "test")
    enr_all = pd.concat([enr_tr, enr_te], ignore_index=True)

    word_ngram_range = tuple(getattr(eff_cfg, "word_ngram_range", (1, 3)))
    word_min_df = int(getattr(eff_cfg, "word_min_df", 2))
    char_ngram_range = tuple(getattr(eff_cfg, "char_ngram_range", (3, 5)))
    char_min_df = int(getattr(eff_cfg, "char_min_df", 3))
    bm25_k1 = float(getattr(eff_cfg, "bm25_k1", 1.2))
    bm25_b = float(getattr(eff_cfg, "bm25_b", 0.75))

    title_word = _safe_tfidf(
        augmented_titles,
        ngram_range=word_ngram_range,
        min_df=word_min_df,
        lowercase=False,
        token_pattern=r"[A-Za-z0-9_]+",
    )
    title_char = _safe_tfidf(
        titles,
        ngram_range=char_ngram_range,
        min_df=char_min_df,
        lowercase=True,
        token_pattern=r"[^\s]+",
        analyzer="char_wb",
    )
    title_bm25_raw, _ = _build_bm25_matrix(
        titles=titles, k1=bm25_k1, b=bm25_b, min_df=word_min_df
    )
    title_bm25 = (
        normalize(title_bm25_raw, norm="l2", axis=1).astype(np.float32)
        if title_bm25_raw.shape[1] > 0
        else csr_matrix((n_total, 0), dtype=np.float32)
    )

    abs_texts = [
        f"{a} {t}".strip() if (a and t and t not in a) else (a or t)
        for a, t in zip(
            enr_all["abstract"].fillna("").astype(str).tolist(),
            enr_all["tldr"].fillna("").astype(str).tolist(),
        )
    ]
    abs_min_df = 2 if sum(1 for x in abs_texts if x) >= 20 else 1
    abstract_tfidf = _safe_tfidf(
        abs_texts,
        ngram_range=(1, 2),
        min_df=abs_min_df,
        lowercase=True,
        token_pattern=r"[A-Za-z0-9_]{2,}",
        max_features=40000,
    )
    if any(bool(x) for x in abs_texts):
        abs_bm25_raw, _ = _build_bm25_matrix(
            titles=abs_texts, k1=bm25_k1, b=bm25_b, min_df=abs_min_df
        )
        abstract_bm25 = (
            normalize(abs_bm25_raw, norm="l2", axis=1).astype(np.float32)
            if abs_bm25_raw.shape[1] > 0
            else csr_matrix((n_total, 0), dtype=np.float32)
        )
    else:
        abstract_bm25 = csr_matrix((n_total, 0), dtype=np.float32)

    refs_docs = [
        " ".join(ref.replace(" ", "_") for ref in _parse_json_str_list(v))
        for v in enr_all["canonical_refs_json"].tolist()
    ]
    refs_min_df = 2 if sum(1 for x in refs_docs if x) >= 20 else 1
    refs_tfidf = _safe_tfidf(
        refs_docs,
        ngram_range=(1, 1),
        min_df=refs_min_df,
        lowercase=False,
        token_pattern=r"[^\s]+",
        max_features=25000,
    )

    topics_inst_docs: list[str] = []
    for t_raw, i_raw in zip(
        enr_all["topics_json"].tolist(), enr_all["institutions_json"].tolist()
    ):
        toks = [f"topic_{t.lower().replace(' ', '_')}" for t in _parse_json_str_list(t_raw)]
        toks.extend(
            f"inst_{inst.lower().replace(' ', '_')}" for inst in _parse_json_str_list(i_raw)
        )
        topics_inst_docs.append(" ".join(toks))
    ti_min_df = 2 if sum(1 for x in topics_inst_docs if x) >= 20 else 1
    topics_inst = _safe_tfidf(
        topics_inst_docs,
        ngram_range=(1, 1),
        min_df=ti_min_df,
        lowercase=True,
        token_pattern=r"[^\s]+",
        max_features=15000,
    )

    raw_authors = all_df["canonical_authors"].tolist()
    rec_authors = enr_all["recovered_authors_json"].tolist()
    merged_authors: list[list[str]] = []
    for orig_row, rec_raw in zip(raw_authors, rec_authors):
        orig_list = [
            str(a).strip()
            for a in (orig_row if isinstance(orig_row, (list, tuple)) else [])
            if str(a).strip()
        ]
        rec_list = _parse_json_str_list(rec_raw)
        merged_authors.append(list(dict.fromkeys([*orig_list, *rec_list])))

    all_auth_x_venue = [
        [f"{ven}__{a}" for a in auths] for ven, auths in zip(venues, merged_authors)
    ]
    if any(len(a) > 0 for a in merged_authors):
        mlb_auth = MultiLabelBinarizer(sparse_output=True)
        authors_mat = normalize(
            mlb_auth.fit_transform(merged_authors).astype(np.float32).tocsr(),
            norm="l2",
            axis=1,
        ).astype(np.float32)

        mlb_av = MultiLabelBinarizer(sparse_output=True)
        authors_x_venue_mat = normalize(
            mlb_av.fit_transform(all_auth_x_venue).astype(np.float32).tocsr(),
            norm="l2",
            axis=1,
        ).astype(np.float32)
    else:
        authors_mat = csr_matrix((n_total, 0), dtype=np.float32)
        authors_x_venue_mat = csr_matrix((n_total, 0), dtype=np.float32)

    cat_dict: dict[str, Any] = {
        "venue": venues,
        "sub_venue": pd.concat(
            [doi_tr["sub_venue"], doi_te["sub_venue"]], ignore_index=True
        )
        .fillna("unknown")
        .astype(str),
        "doi_prefix": pd.concat(
            [doi_tr["doi_prefix"], doi_te["doi_prefix"]], ignore_index=True
        )
        .fillna("other")
        .astype(str),
        "springer_isbn": pd.concat(
            [doi_tr["springer_isbn"], doi_te["springer_isbn"]], ignore_index=True
        )
        .fillna("none")
        .astype(str),
        "auth_miss": all_df["is_author_missing"].fillna(0).astype(int).astype(str),
        "work_type": enr_all["work_type"].fillna("unknown").astype(str),
        "has_abstract": enr_all["has_abstract"].fillna(0).astype(int).astype(str),
    }
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    cat_meta = normalize(
        ohe.fit_transform(pd.DataFrame(cat_dict)).tocsr(), norm="l2", axis=1
    ).astype(np.float32)

    all_blocks: dict[str, csr_matrix] = {
        "title_word": title_word,
        "title_char": title_char,
        "title_bm25": title_bm25,
        "abstract_tfidf": abstract_tfidf,
        "abstract_bm25": abstract_bm25,
        "refs_tfidf": refs_tfidf,
        "topics_inst": topics_inst,
        "authors": authors_mat,
        "authors_x_venue": authors_x_venue_mat,
        "cat_meta": cat_meta,
    }
    blocks_tr = {name: mat[:n_train].tocsr() for name, mat in all_blocks.items()}
    blocks_te = {name: mat[n_train:].tocsr() for name, mat in all_blocks.items()}
    meta = {
        "n_train": int(n_train),
        "n_test": int(n_test),
        "block_dims": {name: int(mat.shape[1]) for name, mat in all_blocks.items()},
    }
    return blocks_tr, blocks_te, meta


def build_session3_sparse_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    cfg: ProjectConfig | None = None,
    block_weights: dict[str, float] | None = None,
) -> tuple[csr_matrix, csr_matrix, dict[str, Any]]:
    """Build weighted block-L2-normalized sparse matrices + metadata for Session 3."""
    blocks_tr, blocks_te, meta = build_session3_sparse_blocks(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        cfg=cfg,
    )
    eff_weights = dict(DEFAULT_SESSION3_BLOCK_WEIGHTS if block_weights is None else block_weights)
    x_tr, x_te = build_weighted_sparse_blocks(blocks_tr, blocks_te, eff_weights)
    meta["block_weights"] = eff_weights
    meta["n_sparse_cols"] = int(x_tr.shape[1])
    return x_tr, x_te, meta


def tune_sparse_block_weights(
    blocks_tr: dict[str, csr_matrix],
    y_all: np.ndarray,
    splits_l1: list[FoldSplit],
    ge713_mask: np.ndarray,
    ids_ge: np.ndarray,
    force_zero_ge: np.ndarray | None = None,
    candidate_weights: list[tuple[str, dict[str, float]]] | None = None,
    C: float = 0.5,
    max_iter: int = 1000,
    seed: int = 42,
    n_eval_folds: int = 5,
    n_trials: int = 200,
    target_eval_n: int = 298,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate candidate sparse block weightings on repeat-0 Layer-1 CV and return best weights."""
    if candidate_weights is None:
        candidate_weights = [
            ("uniform", {k: 1.0 for k in SESSION3_SPARSE_BLOCK_NAMES}),
            ("default_s3", dict(DEFAULT_SESSION3_BLOCK_WEIGHTS)),
            (
                "title_abstract_heavy",
                {
                    "title_word": 1.2,
                    "title_char": 0.7,
                    "title_bm25": 0.5,
                    "abstract_tfidf": 1.2,
                    "abstract_bm25": 0.8,
                    "refs_tfidf": 0.7,
                    "topics_inst": 0.5,
                    "authors": 0.7,
                    "authors_x_venue": 0.6,
                    "cat_meta": 0.7,
                },
            ),
            (
                "enriched_heavy",
                {
                    "title_word": 0.8,
                    "title_char": 0.6,
                    "title_bm25": 0.5,
                    "abstract_tfidf": 1.4,
                    "abstract_bm25": 0.9,
                    "refs_tfidf": 1.0,
                    "topics_inst": 0.8,
                    "authors": 0.7,
                    "authors_x_venue": 0.6,
                    "cat_meta": 0.7,
                },
            ),
            (
                "biblio_author_heavy",
                {
                    "title_word": 0.9,
                    "title_char": 0.7,
                    "title_bm25": 0.5,
                    "abstract_tfidf": 1.0,
                    "abstract_bm25": 0.6,
                    "refs_tfidf": 1.1,
                    "topics_inst": 0.8,
                    "authors": 1.1,
                    "authors_x_venue": 1.0,
                    "cat_meta": 0.9,
                },
            ),
        ]

    eval_splits = [sp for sp in splits_l1 if getattr(sp, "repeat_idx", 0) == 0]
    if not eval_splits:
        eval_splits = splits_l1[: int(n_eval_folds)]
    else:
        eval_splits = eval_splits[: int(n_eval_folds)]

    ge_indices = np.flatnonzero(ge713_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    n_ge = len(ge_indices)
    y_ge = np.asarray(y_all[ge_indices], dtype=np.int64)

    rows: list[dict[str, Any]] = []
    best_weights = dict(candidate_weights[0][1])
    best_key = (-1.0, float("inf"))

    for label, w_dict in candidate_weights:
        x_tr_w, _ = build_weighted_sparse_blocks(blocks_tr, blocks_tr, w_dict)
        oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
        oof_cnt = np.zeros(n_ge, dtype=np.int64)

        for sp in eval_splits:
            (va_p,) = _fit_predict_ordinal_logreg(
                x_tr_w[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_w[sp.val_idx]],
                C=C,
                max_iter=max_iter,
                seed=seed,
            )
            for local_i, global_idx in enumerate(sp.val_idx):
                ge_i = pos_in_ge.get(int(global_idx))
                if ge_i is not None:
                    oof_sum[ge_i] += va_p[local_i]
                    oof_cnt[ge_i] += 1

        covered = oof_cnt > 0
        if not np.all(covered):
            oof_sum[~covered] = 0.2
            oof_cnt[~covered] = 1
        oof_probs = oof_sum / oof_cnt[:, None]

        stats = evaluate_model_predictions(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=force_zero_ge,
            probs=oof_probs,
            n_trials=int(n_trials),
            seed=int(seed),
            use_overrides=False,
            target_eval_n=int(target_eval_n),
        )
        rows.append(
            {
                "config_name": str(label),
                "n_sparse_cols": int(x_tr_w.shape[1]),
                "mean_298": float(stats["mean_298"]),
                "p10_298": float(stats["p10_298"]),
                "binary_auc": float(stats["binary_auc"]),
                "spearman_rho": float(stats["spearman_rho"]),
                "logloss_cal": float(stats["logloss_cal"]),
                **{f"w_{k}": float(w_dict.get(k, 1.0)) for k in SESSION3_SPARSE_BLOCK_NAMES},
            }
        )
        cand_key = (float(stats["mean_298"]), -float(stats["logloss_cal"]))
        if cand_key > best_key:
            best_key = cand_key
            best_weights = dict(w_dict)

    return best_weights, pd.DataFrame(rows)


def evaluate_multifield_sparse_linear(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
    enrichment_df: pd.DataFrame | None,
    splits_l1: list[FoldSplit],
    splits_l2: list[FoldSplit],
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    s2_settings: dict[str, Any] | None = None,
    block_weights: dict[str, float] | None = None,
    tune_weights: bool = True,
    out_dir: Path | None = None,
    name_prefix: str = "s3_",
    family_name: str = "sparse_linear",
    model_names: tuple[str, str, str] | None = None,
) -> tuple[list[ModelResult], dict[str, Any]]:
    """Build multi-field Session 3 sparse matrices, optionally tune block weights, and train Family 1."""
    lr_name = model_names[0] if model_names is not None else f"{name_prefix}sparse_ordinal_logreg"
    svc_name = model_names[1] if model_names is not None else f"{name_prefix}sparse_calibrated_svc"
    nb_name = model_names[2] if model_names is not None else f"{name_prefix}sparse_ridge_nbsvm"
    active_profile = profile or detect_hardware_profile()
    s2 = s2_settings if s2_settings is not None else load_session2_settings(cfg)
    seed = int(getattr(cfg, "seed", 42))
    id_thresh = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    set_global_determinism(seed, use_gpu=active_profile.use_gpu)

    blocks_tr, blocks_te, block_meta = build_session3_sparse_blocks(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        cfg=cfg,
    )

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge713_mask = train_df["id"].to_numpy() >= id_thresh
    ids_ge = train_df["id"].to_numpy()[ge713_mask]
    fzm_ge = train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1

    hp = dict(s2.get("models", {}).get("sparse_linear", {}) or {})
    logreg_C = float(hp.get("logreg_C", 0.5))
    logreg_max_iter = int(hp.get("logreg_max_iter", 1000))
    svc_C = float(hp.get("svc_C", 0.35))
    svc_cv = int(hp.get("svc_cv", 3))
    svc_method = str(hp.get("svc_method", "sigmoid"))
    nbsvm_C = float(hp.get("nbsvm_C", 0.5))
    ridge_alpha = float(hp.get("ridge_alpha", 6.0))

    tuning_df = pd.DataFrame()
    if block_weights is not None:
        chosen_weights = dict(block_weights)
    elif tune_weights:
        chosen_weights, tuning_df = tune_sparse_block_weights(
            blocks_tr=blocks_tr,
            y_all=y_all,
            splits_l1=splits_l1,
            ge713_mask=ge713_mask,
            ids_ge=ids_ge,
            force_zero_ge=fzm_ge,
            C=logreg_C,
            max_iter=logreg_max_iter,
            seed=seed,
            n_trials=min(200, n_trials),
            target_eval_n=target_eval_n,
        )
    else:
        chosen_weights = dict(DEFAULT_SESSION3_BLOCK_WEIGHTS)

    x_tr_sp, x_te_sp = build_weighted_sparse_blocks(blocks_tr, blocks_te, chosen_weights)

    # 1) sparse_ordinal_logreg
    l1_va_p, l1_te_p, l2_va_p = [], [], []
    with resource_monitor("family1_s3:sparse_ordinal_logreg", logger=_LOGGER) as st_lr:
        for sp in splits_l1:
            va_p, te_p = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                C=logreg_C,
                max_iter=logreg_max_iter,
                seed=seed,
            )
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)
        for sp in splits_l2:
            (va_p,) = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                C=logreg_C,
                max_iter=logreg_max_iter,
                seed=seed,
            )
            l2_va_p.append(va_p)

    res_lr = save_all_oof_test_eval_helper(
        name=lr_name,
        family=family_name,
        formulation="ordinal_4thresh_multifield",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_lr["wall_seconds"]),
        peak_rss_mb=float(st_lr["rss_peak_mb"]),
        params={
            "C": logreg_C,
            "max_iter": logreg_max_iter,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "block_weights": chosen_weights,
        },
        out_dir=out_dir,
    )

    # 2) sparse_calibrated_svc
    l1_va_p, l1_te_p, l2_va_p = [], [], []
    with resource_monitor("family1_s3:sparse_calibrated_svc", logger=_LOGGER) as st_svc:
        for sp in splits_l1:
            va_p, te_p = _fit_predict_calibrated_svc(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                C=svc_C,
                cv=svc_cv,
                method=svc_method,
                seed=seed,
            )
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)
        for sp in splits_l2:
            (va_p,) = _fit_predict_calibrated_svc(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                C=svc_C,
                cv=svc_cv,
                method=svc_method,
                seed=seed,
            )
            l2_va_p.append(va_p)

    res_svc = save_all_oof_test_eval_helper(
        name=svc_name,
        family=family_name,
        formulation="ordinal_4thresh_platt_svc_multifield",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_svc["wall_seconds"]),
        peak_rss_mb=float(st_svc["rss_peak_mb"]),
        params={
            "C": svc_C,
            "cv": svc_cv,
            "method": svc_method,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "block_weights": chosen_weights,
        },
        out_dir=out_dir,
    )

    # 3) sparse_ridge_nbsvm
    l1_va_p, l1_te_p, l2_va_p = [], [], []
    l1_va_pw, l1_va_mu, l1_te_pw, l1_te_mu, l2_va_pw, l2_va_mu = [], [], [], [], [], []
    with resource_monitor("family1_s3:sparse_ridge_nbsvm", logger=_LOGGER) as st_nb:
        for sp in splits_l1:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                nbsvm_C=nbsvm_C,
                ridge_alpha=ridge_alpha,
                seed=seed,
            )
            l1_va_p.append(probs_l[0])
            l1_te_p.append(probs_l[1])
            l1_va_pw.append(pw_l[0])
            l1_te_pw.append(pw_l[1])
            l1_va_mu.append(mu_l[0])
            l1_te_mu.append(mu_l[1])
        for sp in splits_l2:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                nbsvm_C=nbsvm_C,
                ridge_alpha=ridge_alpha,
                seed=seed,
            )
            l2_va_p.append(probs_l[0])
            l2_va_pw.append(pw_l[0])
            l2_va_mu.append(mu_l[0])

    res_nb = save_all_oof_test_eval_helper(
        name=nb_name,
        family=family_name,
        formulation="nbsvm_ordinal_plus_ridge_decoupled_multifield",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        l1_val_p_worth=l1_va_pw,
        l1_val_mu_gain=l1_va_mu,
        l1_test_p_worth=l1_te_pw,
        l1_test_mu_gain=l1_te_mu,
        l2_val_p_worth=l2_va_pw,
        l2_val_mu_gain=l2_va_mu,
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_nb["wall_seconds"]),
        peak_rss_mb=float(st_nb["rss_peak_mb"]),
        params={
            "nbsvm_C": nbsvm_C,
            "ridge_alpha": ridge_alpha,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "block_weights": chosen_weights,
        },
        out_dir=out_dir,
    )

    info = {
        "block_dims": block_meta["block_dims"],
        "block_weights": chosen_weights,
        "n_sparse_cols": int(x_tr_sp.shape[1]),
        "tuning_df": tuning_df,
    }
    return [res_lr, res_svc, res_nb], info


def run_session4_sparse_v2_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Run Session 4 Family 1 multi-field sparse v2 models (119,083 cols) with tuned weights."""
    import yaml
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache

    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()

    s4_yaml = eff_cfg.project_root / "configs" / "session4.yaml"
    raw_s4: dict[str, Any] = {}
    if s4_yaml.exists():
        with s4_yaml.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if isinstance(loaded, dict):
            raw_s4 = loaded

    paths_cfg = dict(raw_s4.get("paths", {}) or {})

    def _res_path(key: str, default: str) -> Path:
        val = raw_s4.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (eff_cfg.project_root / p)

    save_dir = Path(out_dir) if out_dir is not None else _res_path("models_s4_dir", "artifacts/session4/models")
    save_dir.mkdir(parents=True, exist_ok=True)
    enr_path = _res_path("external_enrichment_path", "data/external/scholarly_enrichment.parquet")

    w_lt713 = float(raw_s4.get("w_lt713", (raw_s4.get("cv", {}) or {}).get("w_lt713", 0.75)))
    dup_weight = float(raw_s4.get("dup_weight", (raw_s4.get("cv", {}) or {}).get("dup_weight", 0.5)))

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    s1_dir = Path(getattr(eff_cfg, "artifacts_dir", eff_cfg.project_root / "artifacts" / "session1"))
    id_thresh = int(getattr(eff_cfg, "id_threshold", 713))

    if train_df is None:
        p = s1_dir / "train_clean.parquet"
        if p.exists():
            train_df = pd.read_parquet(p)
        else:
            raw_tr, _, _ = load_raw_datasets(eff_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    if test_df is None:
        p = s1_dir / "test_clean.parquet"
        if p.exists():
            test_df = pd.read_parquet(p)
        else:
            _, raw_te, _ = load_raw_datasets(eff_cfg)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    if doi_train_df is None or doi_test_df is None:
        p_dtr = s1_dir / "doi_forensics_train.parquet"
        p_dte = s1_dir / "doi_forensics_test.parquet"
        if p_dtr.exists() and p_dte.exists():
            doi_train_df = pd.read_parquet(p_dtr) if doi_train_df is None else doi_train_df
            doi_test_df = pd.read_parquet(p_dte) if doi_test_df is None else doi_test_df
        else:
            dtr, dte = build_doi_forensic_features(train_df, test_df, eff_cfg)
            doi_train_df = dtr if doi_train_df is None else doi_train_df
            doi_test_df = dte if doi_test_df is None else doi_test_df

    if enrichment_df is None:
        if not enr_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found at {enr_path}")
        enrichment_df = pd.read_parquet(enr_path)

    s2_settings = load_session2_settings(eff_cfg)
    results, _ = evaluate_multifield_sparse_linear(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        splits_l1=list(cache_l1["splits"]),
        splits_l2=list(cache_l2["splits"]),
        cfg=eff_cfg,
        profile=active_profile,
        s2_settings=s2_settings,
        tune_weights=True,
        out_dir=save_dir,
        family_name="sparse_linear_v2",
        model_names=(
            "sparse_v2_ordinal_logreg",
            "sparse_v2_calibrated_svc",
            "sparse_v2_ridge_nbsvm",
        ),
    )
    dense_results = train_session4_dense_ordinal_models(
        cfg=eff_cfg,
        profile=active_profile,
        train_df=train_df,
        cache_l1=cache_l1,
        cache_l2=cache_l2,
        out_dir=save_dir,
    )
    return [*results, *dense_results]


def _fit_predict_dense_ordinal_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_eval_list: list[np.ndarray],
    *,
    C: float,
    max_iter: int,
    seed: int,
) -> list[np.ndarray]:
    """Fit median imputer + StandardScaler + 4-threshold L2 LogisticRegression strictly on X_tr."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    X_tr_clean = np.where(np.isfinite(X_tr), X_tr, np.nan).astype(np.float64)
    imputer = SimpleImputer(strategy="median")
    X_tr_imp = imputer.fit_transform(X_tr_clean)
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_imp)

    X_eval_sc = [
        scaler.transform(
            imputer.transform(np.where(np.isfinite(X_ev), X_ev, np.nan).astype(np.float64))
        )
        for X_ev in X_eval_list
    ]

    p_gt_list = [np.empty((x.shape[0], 4), dtype=np.float64) for x in X_eval_sc]
    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin = (y_tr > th).astype(np.int64)
        if np.unique(y_bin).size < 2:
            const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
            for arr in p_gt_list:
                arr[:, col_idx] = const
            continue
        clf = LogisticRegression(
            C=float(C),
            max_iter=int(max_iter),
            random_state=int(seed) + th,
            solver="lbfgs",
        )
        clf.fit(X_tr_sc, y_bin, sample_weight=w_tr)
        for idx_ev, X_ev_s in enumerate(X_eval_sc):
            p_gt_list[idx_ev][:, col_idx] = clf.predict_proba(X_ev_s)[:, 1]
    return [ordinal_gt_to_probs(p_gt) for p_gt in p_gt_list]


def train_session4_dense_ordinal_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    train_df: pd.DataFrame | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train 3 zero-leakage dense ordinal LogisticRegression models in Family 1 (`sparse_linear_v2`)."""
    import yaml
    from src.features.nested_oof_cache import (
        build_or_load_session3_nested_oof_cache,
        get_fold_dense_matrices,
        load_session3_feature_views,
    )

    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()
    seed = int(getattr(eff_cfg, "seed", 42))
    id_thresh = int(getattr(eff_cfg, "id_threshold", 713))
    n_trials = int(getattr(eff_cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(eff_cfg, "target_eval_n", 298))
    set_global_determinism(seed, use_gpu=active_profile.use_gpu)

    s4_yaml = eff_cfg.project_root / "configs" / "session4.yaml"
    raw_s4: dict[str, Any] = {}
    if s4_yaml.exists():
        with s4_yaml.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if isinstance(loaded, dict):
            raw_s4 = loaded

    paths_cfg = dict(raw_s4.get("paths", {}) or {})

    def _res_path(key: str, default: str) -> Path:
        val = raw_s4.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (eff_cfg.project_root / p)

    save_dir = Path(out_dir) if out_dir is not None else _res_path("models_s4_dir", "artifacts/session4/models")
    save_dir.mkdir(parents=True, exist_ok=True)

    w_lt713 = float(raw_s4.get("w_lt713", (raw_s4.get("cv", {}) or {}).get("w_lt713", 0.75)))
    dup_weight = float(raw_s4.get("dup_weight", (raw_s4.get("cv", {}) or {}).get("dup_weight", 0.5)))

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    if train_df is None:
        s1_dir = Path(getattr(eff_cfg, "artifacts_dir", eff_cfg.project_root / "artifacts" / "session1"))
        p = s1_dir / "train_clean.parquet"
        if p.exists():
            train_df = pd.read_parquet(p)
        else:
            raw_tr, _, _ = load_raw_datasets(eff_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    views = load_session3_feature_views(eff_cfg)
    compact_cols = list(views["view_compact_dense"])
    meta_abs_cols = list(views["view_metadata_graph"]) + list(views["view_abstract_text"])

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    l1_folds = cache_l1["folds"]
    l2_folds = cache_l2["folds"]

    specs: list[tuple[str, list[str], float, str]] = [
        ("dense_v2_ord_compact", compact_cols, 0.015, "dense_ordinal_4thresh_compact_c0.015"),
        ("dense_v2_ord_compact_strongL2", compact_cols, 0.005, "dense_ordinal_4thresh_compact_c0.005"),
        ("dense_v2_ord_meta_abs", meta_abs_cols, 0.015, "dense_ordinal_4thresh_meta_abs_c0.015"),
    ]

    dense_results: list[ModelResult] = []
    for model_name, feat_mask, cand_C, formulation in specs:
        l1_va_idx, l1_va_p, l1_te_p = [], [], []
        l2_va_idx, l2_va_p = [], []
        n_feats_used = len(feat_mask)

        with resource_monitor(f"family1_dense:{model_name}", logger=_LOGGER) as st:
            for fold_k, fold in enumerate(l1_folds):
                tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
                va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
                w_tr = np.asarray(fold["train_weights"], dtype=np.float64)
                X_tr, X_va, X_te, used_names = get_fold_dense_matrices(
                    cache_l1, fold_k, feature_mask=feat_mask
                )
                n_feats_used = len(used_names)
                va_p, te_p = _fit_predict_dense_ordinal_fold(
                    X_tr, y_all[tr_idx], w_tr, [X_va, X_te], C=cand_C, max_iter=500, seed=seed + fold_k
                )
                l1_va_idx.append(va_idx)
                l1_va_p.append(va_p)
                l1_te_p.append(te_p)

            for fold_k, fold in enumerate(l2_folds):
                tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
                va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
                w_tr = np.asarray(fold["train_weights"], dtype=np.float64)
                X_tr, X_va, _, _ = get_fold_dense_matrices(
                    cache_l2, fold_k, feature_mask=feat_mask
                )
                (va_p,) = _fit_predict_dense_ordinal_fold(
                    X_tr, y_all[tr_idx], w_tr, [X_va], C=cand_C, max_iter=500, seed=seed + 500 + fold_k
                )
                l2_va_idx.append(va_idx)
                l2_va_p.append(va_p)

        res = save_all_oof_test_eval_helper(
            name=model_name,
            family="sparse_linear_v2",
            formulation=formulation,
            train_df=train_df,
            id_threshold=id_thresh,
            l1_val_idx=l1_va_idx,
            l1_val_probs=l1_va_p,
            l1_test_probs=l1_te_p,
            l2_val_idx=l2_va_idx,
            l2_val_probs=l2_va_p,
            use_overrides=False,
            n_trials=n_trials,
            seed=seed,
            target_eval_n=target_eval_n,
            wall_seconds=float(st["wall_seconds"]),
            peak_rss_mb=float(st["rss_peak_mb"]),
            params={
                "C": float(cand_C),
                "max_iter": 500,
                "n_features": int(n_feats_used),
                "imputer": "median",
                "scaler": "StandardScaler",
            },
            out_dir=save_dir,
        )
        dense_results.append(res)

    return dense_results


def _build_nonneg_citation_bin_block(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame,
    cfg: ProjectConfig,
) -> tuple[csr_matrix, csr_matrix]:
    """Build non-negative L2-normalized sparse block from within-venue citation features + is_author_missing."""
    from src.features.citation_graph import _resolve_enrichment_splits, compute_within_venue_citation_features

    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)
    wv_tr, wv_te = compute_within_venue_citation_features(train_df, test_df, enr_tr, enr_te, cfg=cfg)

    def _featurize(df: pd.DataFrame, wv: pd.DataFrame) -> csr_matrix:
        cols: list[np.ndarray] = []
        for cont_col in ("cit_pctl_in_vy", "cit_infl_pctl_in_vy", "cited_ai_ml_ratio"):
            vals = np.clip(np.nan_to_num(wv[cont_col].to_numpy(dtype=np.float32), nan=0.0), 0.0, 1.0)
            cols.append(vals)
            cols.append((vals <= 1e-6).astype(np.float32))
            for b in range(5):
                lo = b * 0.2
                hi = (b + 1) * 0.2
                if b < 4:
                    in_bin = ((vals >= lo) & (vals < hi)).astype(np.float32)
                else:
                    in_bin = ((vals >= lo) & (vals <= 1.0 + 1e-6)).astype(np.float32)
                cols.append(in_bin)

        for flag_vals in (
            wv["cit_is_top10pct_in_vy"].to_numpy(dtype=np.float32),
            wv["cit_is_zero_and_old"].to_numpy(dtype=np.float32),
            df["is_author_missing"].fillna(0).to_numpy(dtype=np.float32),
        ):
            pos = (flag_vals > 0.5).astype(np.float32)
            neg = (flag_vals <= 0.5).astype(np.float32)
            cols.append(pos)
            cols.append(neg)

        dense = np.column_stack(cols).astype(np.float32)
        dense = np.maximum(dense, 0.0)
        return normalize(csr_matrix(dense, dtype=np.float32), norm="l2", axis=1).astype(np.float32)

    return _featurize(train_df, wv_tr), _featurize(test_df, wv_te)


def run_session6_sparse_v3_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session6.yaml",
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 6 Family 1 sparse v3 models (`sparse_v3_ordinal_logreg`, `sparse_v3_ridge_nbsvm`)."""
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.features.stage2_stack_features import load_session6_settings

    eff_cfg = cfg or load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s6 = load_session6_settings(eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(s6["models_s6_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    enr_path = Path(s6["external_enrichment_path"])

    seed = int(s6["seed"])
    id_thresh = int(s6["id_threshold"])
    w_lt713 = float(s6["w_lt713"])
    dup_weight = float(s6["dup_weight"])
    n_trials = int(s6["n_sim_trials"])
    target_eval_n = int(s6["target_eval_n"])
    set_global_determinism(seed, use_gpu=active_profile.use_gpu)

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    s1_dir = Path(s6["artifacts_dir"])
    if train_df is None:
        p = s1_dir / "train_clean.parquet"
        if p.exists():
            train_df = pd.read_parquet(p)
        else:
            raw_tr, _, _ = load_raw_datasets(eff_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    if test_df is None:
        p = s1_dir / "test_clean.parquet"
        if p.exists():
            test_df = pd.read_parquet(p)
        else:
            _, raw_te, _ = load_raw_datasets(eff_cfg)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    if doi_train_df is None or doi_test_df is None:
        p_dtr = s1_dir / "doi_forensics_train.parquet"
        p_dte = s1_dir / "doi_forensics_test.parquet"
        if p_dtr.exists() and p_dte.exists():
            doi_train_df = pd.read_parquet(p_dtr) if doi_train_df is None else doi_train_df
            doi_test_df = pd.read_parquet(p_dte) if doi_test_df is None else doi_test_df
        else:
            dtr, dte = build_doi_forensic_features(train_df, test_df, eff_cfg)
            doi_train_df = dtr if doi_train_df is None else doi_train_df
            doi_test_df = dte if doi_test_df is None else doi_test_df

    if enrichment_df is None:
        if not enr_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found at {enr_path}")
        enrichment_df = pd.read_parquet(enr_path)

    sp_cfg = dict(s6.get("models_s6", {}).get("sparse_v3", {}) or {})
    logreg_C_grid = [float(c) for c in sp_cfg.get("logreg_C_grid", [0.15, 0.35, 0.50, 1.0])]
    logreg_max_iter = int(sp_cfg.get("logreg_max_iter", 1200))
    nbsvm_C_grid = [float(c) for c in sp_cfg.get("nbsvm_C_grid", [0.25, 0.50, 1.0])]
    ridge_alpha_grid = [float(a) for a in sp_cfg.get("ridge_alpha_grid", [3.0, 6.0, 12.0])]
    cit_bin_w = float(sp_cfg.get("citation_bin_weight", 0.65))
    fw = dict(sp_cfg.get("field_weights", {}) or {})

    block_weights = {
        "title_word": float(fw.get("title", 1.0)),
        "title_char": 0.8 * float(fw.get("title", 1.0)),
        "title_bm25": 0.6 * float(fw.get("title", 1.0)),
        "abstract_tfidf": float(fw.get("abstract", 0.85)),
        "abstract_bm25": 0.6 * float(fw.get("tldr", 0.85)),
        "refs_tfidf": float(fw.get("keywords", 0.75)),
        "topics_inst": float(fw.get("keywords", 0.75)),
        "authors": float(fw.get("authors", 0.50)),
        "authors_x_venue": float(fw.get("authors", 0.50)),
        "cat_meta": float(fw.get("venue", 0.60)),
        "cit_bins": float(fw.get("cit_bins", cit_bin_w)),
    }

    blocks_tr, blocks_te, _ = build_session3_sparse_blocks(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        cfg=eff_cfg,
    )
    cit_tr, cit_te = _build_nonneg_citation_bin_block(train_df, test_df, enrichment_df, eff_cfg)
    blocks_tr["cit_bins"] = cit_tr
    blocks_te["cit_bins"] = cit_te
    x_tr_sp, x_te_sp = build_weighted_sparse_blocks(blocks_tr, blocks_te, block_weights)

    splits_l1 = list(cache_l1["splits"])
    splits_l2 = list(cache_l2["splits"])
    rep0_splits = [sp for sp in splits_l1 if int(getattr(sp, "repeat_idx", 0)) == 0]
    if not rep0_splits:
        rep0_splits = splits_l1[:5]

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge713_mask = ids_all >= id_thresh
    ge_indices = np.flatnonzero(ge713_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    ids_ge = ids_all[ge_indices]
    y_ge = y_all[ge_indices]
    fzm_ge = (
        train_df["is_non_paper_header"].to_numpy()[ge_indices] == 1
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ge_indices), dtype=bool)
    )

    # 1) Tune & train sparse_v3_ordinal_logreg
    best_lr_C = logreg_C_grid[0]
    best_lr_key = (-1.0, float("inf"))
    with resource_monitor("session6:sparse_v3_ordinal_logreg", logger=_LOGGER) as st_lr:
        for cand_C in logreg_C_grid:
            oof_sum = np.zeros((len(ge_indices), 5), dtype=np.float64)
            oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)
            for sp in rep0_splits:
                (va_p,) = _fit_predict_ordinal_logreg(
                    x_tr_sp[sp.train_idx],
                    y_all[sp.train_idx],
                    np.asarray(sp.train_weights, dtype=np.float64),
                    [x_tr_sp[sp.val_idx]],
                    C=cand_C,
                    max_iter=logreg_max_iter,
                    seed=seed,
                )
                for loc_i, g_i in enumerate(sp.val_idx):
                    p_i = pos_in_ge.get(int(g_i))
                    if p_i is not None:
                        oof_sum[p_i] += va_p[loc_i]
                        oof_cnt[p_i] += 1
            oof_p = oof_sum / np.maximum(oof_cnt, 1)[:, None]
            m_cand = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=oof_p,
                n_trials=min(200, n_trials),
                seed=seed,
                use_overrides=False,
                target_eval_n=target_eval_n,
            )
            key = (float(m_cand["mean_298"]), -float(m_cand["logloss_cal"]))
            if key > best_lr_key:
                best_lr_key = key
                best_lr_C = float(cand_C)

        l1_va_p, l1_te_p, l2_va_p = [], [], []
        for sp in splits_l1:
            va_p, te_p = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                C=best_lr_C,
                max_iter=logreg_max_iter,
                seed=seed,
            )
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)
        for sp in splits_l2:
            (va_p,) = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                C=best_lr_C,
                max_iter=logreg_max_iter,
                seed=seed,
            )
            l2_va_p.append(va_p)

    res_lr = save_all_oof_test_eval_helper(
        name="sparse_v3_ordinal_logreg",
        family="sparse_linear_v3",
        formulation="ordinal_4thresh_multifield_citbins",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_lr["wall_seconds"]),
        peak_rss_mb=float(st_lr["rss_peak_mb"]),
        params={
            "C": best_lr_C,
            "C_grid": logreg_C_grid,
            "max_iter": logreg_max_iter,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "cit_bins_cols": int(cit_tr.shape[1]),
            "block_weights": block_weights,
        },
        out_dir=save_dir,
    )

    # 2) Tune & train sparse_v3_ridge_nbsvm
    best_nb_C = nbsvm_C_grid[0]
    best_ridge_a = ridge_alpha_grid[0]
    best_nb_key = (-1.0, float("inf"))
    with resource_monitor("session6:sparse_v3_ridge_nbsvm", logger=_LOGGER) as st_nb:
        for cand_C in nbsvm_C_grid:
            for cand_a in ridge_alpha_grid:
                oof_p_sum = np.zeros((len(ge_indices), 5), dtype=np.float64)
                oof_pw_sum = np.zeros(len(ge_indices), dtype=np.float64)
                oof_mu_sum = np.zeros(len(ge_indices), dtype=np.float64)
                oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)
                for sp in rep0_splits:
                    probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                        x_tr_sp[sp.train_idx],
                        y_all[sp.train_idx],
                        np.asarray(sp.train_weights, dtype=np.float64),
                        [x_tr_sp[sp.val_idx]],
                        nbsvm_C=cand_C,
                        ridge_alpha=cand_a,
                        seed=seed,
                    )
                    for loc_i, g_i in enumerate(sp.val_idx):
                        p_i = pos_in_ge.get(int(g_i))
                        if p_i is not None:
                            oof_p_sum[p_i] += probs_l[0][loc_i]
                            oof_pw_sum[p_i] += pw_l[0][loc_i]
                            oof_mu_sum[p_i] += mu_l[0][loc_i]
                            oof_cnt[p_i] += 1
                cnt_s = np.maximum(oof_cnt, 1)
                m_cand = evaluate_model_predictions(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    force_zero_ge=fzm_ge,
                    probs=oof_p_sum / cnt_s[:, None],
                    p_worth=oof_pw_sum / cnt_s,
                    mu_gain=oof_mu_sum / cnt_s,
                    n_trials=min(200, n_trials),
                    seed=seed,
                    use_overrides=True,
                    target_eval_n=target_eval_n,
                )
                key = (float(m_cand["mean_298"]), -float(m_cand["logloss_cal"]))
                if key > best_nb_key:
                    best_nb_key = key
                    best_nb_C = float(cand_C)
                    best_ridge_a = float(cand_a)

        l1_va_p, l1_te_p, l2_va_p = [], [], []
        l1_va_pw, l1_va_mu, l1_te_pw, l1_te_mu, l2_va_pw, l2_va_mu = [], [], [], [], [], []
        for sp in splits_l1:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                nbsvm_C=best_nb_C,
                ridge_alpha=best_ridge_a,
                seed=seed,
            )
            l1_va_p.append(probs_l[0])
            l1_te_p.append(probs_l[1])
            l1_va_pw.append(pw_l[0])
            l1_te_pw.append(pw_l[1])
            l1_va_mu.append(mu_l[0])
            l1_te_mu.append(mu_l[1])
        for sp in splits_l2:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                nbsvm_C=best_nb_C,
                ridge_alpha=best_ridge_a,
                seed=seed,
            )
            l2_va_p.append(probs_l[0])
            l2_va_pw.append(pw_l[0])
            l2_va_mu.append(mu_l[0])

    res_nb = save_all_oof_test_eval_helper(
        name="sparse_v3_ridge_nbsvm",
        family="sparse_linear_v3",
        formulation="nbsvm_ordinal_plus_ridge_decoupled_multifield_citbins",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        l1_val_p_worth=l1_va_pw,
        l1_val_mu_gain=l1_va_mu,
        l1_test_p_worth=l1_te_pw,
        l1_test_mu_gain=l1_te_mu,
        l2_val_p_worth=l2_va_pw,
        l2_val_mu_gain=l2_va_mu,
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_nb["wall_seconds"]),
        peak_rss_mb=float(st_nb["rss_peak_mb"]),
        params={
            "nbsvm_C": best_nb_C,
            "ridge_alpha": best_ridge_a,
            "nbsvm_C_grid": nbsvm_C_grid,
            "ridge_alpha_grid": ridge_alpha_grid,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "cit_bins_cols": int(cit_tr.shape[1]),
            "block_weights": block_weights,
        },
        out_dir=save_dir,
    )

    return [res_lr, res_nb]


def _build_deep_v3_sparse_blocks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    deep_v3_df: pd.DataFrame,
    cfg: ProjectConfig,
) -> tuple[dict[str, csr_matrix], dict[str, csr_matrix]]:
    """Build 4 unlabeled L2-normalized TF-IDF blocks from Deep Scholarly v3 text fields."""
    from src.features.citation_graph import _resolve_enrichment_splits

    v3_tr, v3_te = _resolve_enrichment_splits(train_df, test_df, deep_v3_df, cfg)
    n_train = len(train_df)
    v3_all = pd.concat([v3_tr, v3_te], ignore_index=True)

    specs: tuple[tuple[str, str, int, int], ...] = (
        ("author_career_topics", "author_career_topics_summary", 2, 15000),
        ("cited_venues", "cited_venues_top5", 2, 15000),
        ("citing_venues", "citing_venues_top5", 2, 15000),
        ("oa_intro", "oa_intro_snippet", 2, 30000),
    )
    blocks_tr: dict[str, csr_matrix] = {}
    blocks_te: dict[str, csr_matrix] = {}
    for block_key, col_name, min_df, max_feats in specs:
        texts = (
            v3_all[col_name].fillna("").astype(str).tolist()
            if col_name in v3_all.columns
            else [""] * len(v3_all)
        )
        eff_min_df = min_df if sum(1 for t in texts if t.strip()) >= 20 else 1
        mat = _safe_tfidf(
            texts,
            ngram_range=(1, 2),
            min_df=eff_min_df,
            lowercase=True,
            token_pattern=r"[A-Za-z0-9_]{2,}",
            max_features=max_feats,
        )
        blocks_tr[block_key] = mat[:n_train].tocsr()
        blocks_te[block_key] = mat[n_train:].tocsr()
    return blocks_tr, blocks_te


def _strip_dup_overlap_from_foldsplits(
    splits: list[FoldSplit],
    dup_groups: np.ndarray,
) -> list[FoldSplit]:
    """Filter out any train_idx rows sharing a duplicate group with val_idx."""
    out: list[FoldSplit] = []
    for sp in splits:
        tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
        va_idx = np.asarray(sp.val_idx, dtype=np.int64)
        tr_w = np.asarray(sp.train_weights, dtype=np.float32)
        val_dups = set(dup_groups[va_idx].tolist())
        keep_mask = np.array([int(dup_groups[r]) not in val_dups for r in tr_idx.tolist()], dtype=bool)
        out.append(
            FoldSplit(
                repeat_idx=sp.repeat_idx,
                fold_idx=sp.fold_idx,
                train_idx=tr_idx[keep_mask],
                val_idx=va_idx,
                train_weights=tr_w[keep_mask],
            )
        )
    return out


def run_session8_sparse_v4_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    force_rebuild: bool = False,
    config_path: str | Path = "configs/session8.yaml",
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Train Session 8 sparse v4 models (`sparse_v4_ordinal_logreg`, `sparse_v4_ridge_nbsvm`)."""
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.features.stage2_full2494_bridge import load_session8_settings

    del force_rebuild  # Sparse v4 builds cleanly in seconds from cached parquets.
    eff_cfg = cfg or load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s8 = load_session8_settings(eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(s8["models_s8_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    enr_path = Path(s8["external_enrichment_path"])
    v3_path = Path(s8["deep_enrichment_v3_path"])

    seed = int(s8["seed"])
    id_thresh = int(s8["id_threshold"])
    w_lt713 = float(s8["w_lt713"])
    dup_weight = float(s8["dup_weight"])
    n_trials = int(s8["n_sim_trials"])
    target_eval_n = int(s8["target_eval_n"])
    set_global_determinism(seed, use_gpu=active_profile.use_gpu)

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    s1_dir = Path(s8["artifacts_dir"])
    if train_df is None:
        p = s1_dir / "train_clean.parquet"
        if p.exists():
            train_df = pd.read_parquet(p)
        else:
            raw_tr, _, _ = load_raw_datasets(eff_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    if test_df is None:
        p = s1_dir / "test_clean.parquet"
        if p.exists():
            test_df = pd.read_parquet(p)
        else:
            _, raw_te, _ = load_raw_datasets(eff_cfg)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    if doi_train_df is None or doi_test_df is None:
        p_dtr = s1_dir / "doi_forensics_train.parquet"
        p_dte = s1_dir / "doi_forensics_test.parquet"
        if p_dtr.exists() and p_dte.exists():
            doi_train_df = pd.read_parquet(p_dtr) if doi_train_df is None else doi_train_df
            doi_test_df = pd.read_parquet(p_dte) if doi_test_df is None else doi_test_df
        else:
            dtr, dte = build_doi_forensic_features(train_df, test_df, eff_cfg)
            doi_train_df = dtr if doi_train_df is None else doi_train_df
            doi_test_df = dte if doi_test_df is None else doi_test_df

    if enrichment_df is None:
        if not enr_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found at {enr_path}")
        enrichment_df = pd.read_parquet(enr_path)

    if deep_v3_df is None:
        if not v3_path.exists():
            raise FileNotFoundError(f"Deep scholarly v3 parquet not found at {v3_path}")
        deep_v3_df = pd.read_parquet(v3_path)

    sp_cfg = dict(s8.get("models_s8", {}).get("sparse_v4", {}) or {})
    logreg_C_grid = [float(c) for c in sp_cfg.get("logreg_C_grid", [0.15, 0.35, 0.50, 1.0])]
    logreg_max_iter = int(sp_cfg.get("logreg_max_iter", 1200))
    nbsvm_C_grid = [float(c) for c in sp_cfg.get("nbsvm_C_grid", [0.25, 0.50, 1.0])]
    ridge_alpha_grid = [float(a) for a in sp_cfg.get("ridge_alpha_grid", [3.0, 6.0, 12.0])]
    cit_bin_w = float(sp_cfg.get("citation_bin_weight", 0.60))
    fw = dict(sp_cfg.get("field_weights", {}) or {})

    block_weights = {
        "title_word": float(fw.get("title", 1.0)),
        "title_char": 0.8 * float(fw.get("title", 1.0)),
        "title_bm25": 0.6 * float(fw.get("title", 1.0)),
        "abstract_tfidf": float(fw.get("abstract", 0.85)),
        "abstract_bm25": 0.6 * float(fw.get("tldr", 0.85)),
        "refs_tfidf": float(fw.get("keywords", 0.75)),
        "topics_inst": float(fw.get("keywords", 0.75)),
        "authors": float(fw.get("authors", 0.50)),
        "authors_x_venue": float(fw.get("authors", 0.50)),
        "cat_meta": float(fw.get("venue", 0.60)),
        "cit_bins": float(fw.get("cit_bins", cit_bin_w)),
        "author_career_topics": float(fw.get("author_career_topics", 0.75)),
        "cited_venues": float(fw.get("cited_venues", 0.65)),
        "citing_venues": float(fw.get("citing_venues", 0.65)),
        "oa_intro": float(fw.get("oa_intro", 0.60)),
    }

    blocks_tr, blocks_te, _ = build_session3_sparse_blocks(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        cfg=eff_cfg,
    )
    cit_tr, cit_te = _build_nonneg_citation_bin_block(train_df, test_df, enrichment_df, eff_cfg)
    blocks_tr["cit_bins"] = cit_tr
    blocks_te["cit_bins"] = cit_te

    v3_tr_blocks, v3_te_blocks = _build_deep_v3_sparse_blocks(train_df, test_df, deep_v3_df, eff_cfg)
    blocks_tr.update(v3_tr_blocks)
    blocks_te.update(v3_te_blocks)
    v3_added_cols = int(sum(m.shape[1] for m in v3_tr_blocks.values()))

    x_tr_sp, x_te_sp = build_weighted_sparse_blocks(blocks_tr, blocks_te, block_weights)

    dup_groups = build_duplicate_group_ids(train_df)
    splits_l1 = _strip_dup_overlap_from_foldsplits(list(cache_l1["splits"]), dup_groups)
    splits_l2 = _strip_dup_overlap_from_foldsplits(list(cache_l2["splits"]), dup_groups)
    rep0_splits = [sp for sp in splits_l1 if int(getattr(sp, "repeat_idx", 0)) == 0]
    if not rep0_splits:
        rep0_splits = splits_l1[:5]

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    ge713_mask = ids_all >= id_thresh
    ge_indices = np.flatnonzero(ge713_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    ids_ge = ids_all[ge_indices]
    y_ge = y_all[ge_indices]
    fzm_ge = (
        train_df["is_non_paper_header"].to_numpy()[ge_indices] == 1
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ge_indices), dtype=bool)
    )

    # 1) Tune & train sparse_v4_ordinal_logreg
    best_lr_C = logreg_C_grid[0]
    best_lr_key = (-1.0, float("inf"))
    with resource_monitor("session8:sparse_v4_ordinal_logreg", logger=_LOGGER) as st_lr:
        for cand_C in logreg_C_grid:
            oof_sum = np.zeros((len(ge_indices), 5), dtype=np.float64)
            oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)
            for sp in rep0_splits:
                (va_p,) = _fit_predict_ordinal_logreg(
                    x_tr_sp[sp.train_idx],
                    y_all[sp.train_idx],
                    np.asarray(sp.train_weights, dtype=np.float64),
                    [x_tr_sp[sp.val_idx]],
                    C=cand_C,
                    max_iter=logreg_max_iter,
                    seed=seed,
                )
                for loc_i, g_i in enumerate(sp.val_idx):
                    p_i = pos_in_ge.get(int(g_i))
                    if p_i is not None:
                        oof_sum[p_i] += va_p[loc_i]
                        oof_cnt[p_i] += 1
            oof_p = oof_sum / np.maximum(oof_cnt, 1)[:, None]
            m_cand = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=oof_p,
                n_trials=min(200, n_trials),
                seed=seed,
                use_overrides=False,
                target_eval_n=target_eval_n,
            )
            key = (float(m_cand["mean_298"]), -float(m_cand["logloss_cal"]))
            if key > best_lr_key:
                best_lr_key = key
                best_lr_C = float(cand_C)

        l1_va_p, l1_te_p, l2_va_p = [], [], []
        for sp in splits_l1:
            va_p, te_p = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                C=best_lr_C,
                max_iter=logreg_max_iter,
                seed=seed,
            )
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)
        for sp in splits_l2:
            (va_p,) = _fit_predict_ordinal_logreg(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                C=best_lr_C,
                max_iter=logreg_max_iter,
                seed=seed,
            )
            l2_va_p.append(va_p)

    res_lr = save_all_oof_test_eval_helper(
        name="sparse_v4_ordinal_logreg",
        family="sparse_linear_v4",
        formulation="ordinal_4thresh_multifield_citbins_deepv3",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_lr["wall_seconds"]),
        peak_rss_mb=float(st_lr["rss_peak_mb"]),
        params={
            "C": best_lr_C,
            "C_grid": logreg_C_grid,
            "max_iter": logreg_max_iter,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "cit_bins_cols": int(cit_tr.shape[1]),
            "deep_v3_tfidf_cols": v3_added_cols,
            "block_weights": block_weights,
        },
        out_dir=save_dir,
    )

    # 2) Tune & train sparse_v4_ridge_nbsvm
    best_nb_C = nbsvm_C_grid[0]
    best_ridge_a = ridge_alpha_grid[0]
    best_nb_key = (-1.0, float("inf"))
    with resource_monitor("session8:sparse_v4_ridge_nbsvm", logger=_LOGGER) as st_nb:
        for cand_C in nbsvm_C_grid:
            for cand_a in ridge_alpha_grid:
                oof_p_sum = np.zeros((len(ge_indices), 5), dtype=np.float64)
                oof_pw_sum = np.zeros(len(ge_indices), dtype=np.float64)
                oof_mu_sum = np.zeros(len(ge_indices), dtype=np.float64)
                oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)
                for sp in rep0_splits:
                    probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                        x_tr_sp[sp.train_idx],
                        y_all[sp.train_idx],
                        np.asarray(sp.train_weights, dtype=np.float64),
                        [x_tr_sp[sp.val_idx]],
                        nbsvm_C=cand_C,
                        ridge_alpha=cand_a,
                        seed=seed,
                    )
                    for loc_i, g_i in enumerate(sp.val_idx):
                        p_i = pos_in_ge.get(int(g_i))
                        if p_i is not None:
                            oof_p_sum[p_i] += probs_l[0][loc_i]
                            oof_pw_sum[p_i] += pw_l[0][loc_i]
                            oof_mu_sum[p_i] += mu_l[0][loc_i]
                            oof_cnt[p_i] += 1
                cnt_s = np.maximum(oof_cnt, 1)
                m_cand = evaluate_model_predictions(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    force_zero_ge=fzm_ge,
                    probs=oof_p_sum / cnt_s[:, None],
                    p_worth=oof_pw_sum / cnt_s,
                    mu_gain=oof_mu_sum / cnt_s,
                    n_trials=min(200, n_trials),
                    seed=seed,
                    use_overrides=True,
                    target_eval_n=target_eval_n,
                )
                key = (float(m_cand["mean_298"]), -float(m_cand["logloss_cal"]))
                if key > best_nb_key:
                    best_nb_key = key
                    best_nb_C = float(cand_C)
                    best_ridge_a = float(cand_a)

        l1_va_p, l1_te_p, l2_va_p = [], [], []
        l1_va_pw, l1_va_mu, l1_te_pw, l1_te_mu, l2_va_pw, l2_va_mu = [], [], [], [], [], []
        for sp in splits_l1:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx], x_te_sp],
                nbsvm_C=best_nb_C,
                ridge_alpha=best_ridge_a,
                seed=seed,
            )
            l1_va_p.append(probs_l[0])
            l1_te_p.append(probs_l[1])
            l1_va_pw.append(pw_l[0])
            l1_te_pw.append(pw_l[1])
            l1_va_mu.append(mu_l[0])
            l1_te_mu.append(mu_l[1])
        for sp in splits_l2:
            probs_l, pw_l, mu_l = _fit_predict_ridge_nbsvm(
                x_tr_sp[sp.train_idx],
                y_all[sp.train_idx],
                np.asarray(sp.train_weights, dtype=np.float64),
                [x_tr_sp[sp.val_idx]],
                nbsvm_C=best_nb_C,
                ridge_alpha=best_ridge_a,
                seed=seed,
            )
            l2_va_p.append(probs_l[0])
            l2_va_pw.append(pw_l[0])
            l2_va_mu.append(mu_l[0])

    res_nb = save_all_oof_test_eval_helper(
        name="sparse_v4_ridge_nbsvm",
        family="sparse_linear_v4",
        formulation="nbsvm_ordinal_plus_ridge_decoupled_multifield_citbins_deepv3",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[sp.val_idx for sp in splits_l1],
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=[sp.val_idx for sp in splits_l2],
        l2_val_probs=l2_va_p,
        l1_val_p_worth=l1_va_pw,
        l1_val_mu_gain=l1_va_mu,
        l1_test_p_worth=l1_te_pw,
        l1_test_mu_gain=l1_te_mu,
        l2_val_p_worth=l2_va_pw,
        l2_val_mu_gain=l2_va_mu,
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st_nb["wall_seconds"]),
        peak_rss_mb=float(st_nb["rss_peak_mb"]),
        params={
            "nbsvm_C": best_nb_C,
            "ridge_alpha": best_ridge_a,
            "nbsvm_C_grid": nbsvm_C_grid,
            "ridge_alpha_grid": ridge_alpha_grid,
            "n_sparse_cols": int(x_tr_sp.shape[1]),
            "cit_bins_cols": int(cit_tr.shape[1]),
            "deep_v3_tfidf_cols": v3_added_cols,
            "block_weights": block_weights,
        },
        out_dir=save_dir,
    )

    return [res_lr, res_nb]

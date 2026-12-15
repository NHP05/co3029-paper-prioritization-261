"""Leak-free out-of-fold text similarity, k-NN, and sparse linear meta-features."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, normalize

if TYPE_CHECKING:
    from src.optimization.cv_splitter import FoldSplit
    from src.utils.config import ProjectConfig


def _build_unified_sparse_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_artifacts: dict[str, Any],
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
) -> tuple[csr_matrix, csr_matrix]:
    """Build X_uni = [X_sparse, author_multihot, onehot(venue, sub_venue, doi_prefix)]."""
    n_train = len(train_df)
    from src.utils.io_cleaner import normalize_str_sequence

    all_authors = [
        normalize_str_sequence(row, dedup=True, lower=False)
        for row in pd.concat(
            [train_df["canonical_authors"], test_df["canonical_authors"]],
            ignore_index=True,
        )
    ]
    has_any_author = any(len(a) > 0 for a in all_authors)
    if has_any_author:
        mlb = MultiLabelBinarizer(sparse_output=True)
        auth_all = mlb.fit_transform(all_authors).astype(np.float32).tocsr()
        auth_all = normalize(auth_all, norm="l2", axis=1).astype(np.float32)
    else:
        auth_all = csr_matrix((len(all_authors), 0), dtype=np.float32)

    cat_df = pd.DataFrame(
        {
            "venue": pd.concat(
                [train_df["venue"], test_df["venue"]], ignore_index=True
            )
            .fillna("unknown")
            .astype(str),
            "sub_venue": pd.concat(
                [doi_train_df["sub_venue"], doi_test_df["sub_venue"]],
                ignore_index=True,
            )
            .fillna("unknown")
            .astype(str),
            "doi_prefix": pd.concat(
                [doi_train_df["doi_prefix"], doi_test_df["doi_prefix"]],
                ignore_index=True,
            )
            .fillna("other")
            .astype(str),
        }
    )
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    cat_all = ohe.fit_transform(cat_df).tocsr()
    cat_all = normalize(cat_all, norm="l2", axis=1).astype(np.float32)

    x_tr_sp = text_artifacts["X_train_sparse"].tocsr()
    x_te_sp = text_artifacts["X_test_sparse"].tocsr()

    x_uni_tr = hstack([x_tr_sp, auth_all[:n_train], cat_all[:n_train]], format="csr")
    x_uni_te = hstack([x_te_sp, auth_all[n_train:], cat_all[n_train:]], format="csr")
    x_uni_tr = x_uni_tr.astype(np.float32)
    x_uni_te = x_uni_te.astype(np.float32)
    x_uni_tr.data = np.maximum(x_uni_tr.data, 0.0)
    x_uni_te.data = np.maximum(x_uni_te.data, 0.0)
    return x_uni_tr, x_uni_te


def _weighted_l2_centroid(
    x_mat: csr_matrix, mask: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Compute L2-normalized weighted centroid vector for rows matching mask."""
    n_feats = x_mat.shape[1]
    if not np.any(mask):
        return np.zeros(n_feats, dtype=np.float32)
    w_sub = weights[mask].astype(np.float64)
    if float(w_sub.sum()) <= 0.0:
        w_sub = np.ones_like(w_sub)
    centroid = np.asarray(w_sub @ x_mat[mask], dtype=np.float64).ravel()
    norm = float(np.linalg.norm(centroid))
    if norm <= 1e-12:
        return np.zeros(n_feats, dtype=np.float32)
    return (centroid / norm).astype(np.float32)


def _safe_fit_predict_logreg(
    x_tr: csr_matrix,
    y_bin: np.ndarray,
    weights: np.ndarray,
    x_eval_list: list[csr_matrix],
    c_val: float,
    seed: int,
) -> list[np.ndarray]:
    """Fit weighted binary LogisticRegression with single-class fallback."""
    if np.unique(y_bin).size < 2:
        const = float(np.average(y_bin.astype(np.float64), weights=weights))
        return [np.full(x.shape[0], const, dtype=np.float32) for x in x_eval_list]
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
    clf.fit(x_tr, y_bin, sample_weight=weights)
    return [clf.predict_proba(x)[:, 1].astype(np.float32) for x in x_eval_list]


def _safe_fit_predict_cnb(
    x_tr: csr_matrix,
    y_bin: np.ndarray,
    weights: np.ndarray,
    x_eval_list: list[csr_matrix],
    alpha: float = 0.5,
) -> list[np.ndarray]:
    """Fit weighted ComplementNB with single-class fallback."""
    if np.unique(y_bin).size < 2:
        const = float(np.average(y_bin.astype(np.float64), weights=weights))
        return [np.full(x.shape[0], const, dtype=np.float32) for x in x_eval_list]
    clf = ComplementNB(alpha=alpha)
    clf.fit(x_tr, y_bin, sample_weight=weights)
    return [clf.predict_proba(x)[:, 1].astype(np.float32) for x in x_eval_list]


def _fit_predict_nbsvm(
    x_tr: csr_matrix,
    y_bin: np.ndarray,
    weights: np.ndarray,
    x_eval_list: list[csr_matrix],
    c_val: float,
    seed: int,
) -> list[np.ndarray]:
    """Fit NB-SVM (log-count-ratio scaled features + LogisticRegression)."""
    if np.unique(y_bin).size < 2:
        const = float(np.average(y_bin.astype(np.float64), weights=weights))
        return [np.full(x.shape[0], const, dtype=np.float32) for x in x_eval_list]

    y_f = y_bin.astype(np.float64)
    w_pos = (y_f * weights).astype(np.float64)
    w_neg = ((1.0 - y_f) * weights).astype(np.float64)
    pos_counts = np.asarray(w_pos @ x_tr, dtype=np.float64).ravel()
    neg_counts = np.asarray(w_neg @ x_tr, dtype=np.float64).ravel()

    n_feats = max(1, x_tr.shape[1])
    p_pos = (pos_counts + 1.0) / (float(pos_counts.sum()) + n_feats)
    p_neg = (neg_counts + 1.0) / (float(neg_counts.sum()) + n_feats)
    r = np.log((p_pos + 1e-12) / (p_neg + 1e-12)).astype(np.float32)

    x_tr_nb = x_tr.multiply(r).tocsr()
    x_eval_nb = [x.multiply(r).tocsr() for x in x_eval_list]
    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
    clf.fit(x_tr_nb, y_bin, sample_weight=weights)
    return [clf.predict_proba(x)[:, 1].astype(np.float32) for x in x_eval_nb]


def _predict_fold(
    x_l2_tr: csr_matrix,
    x_uni_tr: csr_matrix,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    venues_tr: np.ndarray,
    eval_inputs: list[tuple[csr_matrix, csr_matrix, np.ndarray]],
    knn_ks: list[int],
    seed: int,
) -> tuple[list[np.ndarray], list[str]]:
    """Fit all meta-models on a single fold's training set and predict eval sets."""
    g_tr = ((y_tr - 1.0) / 4.0).astype(np.float64)
    worth_tr = (y_tr > 1).astype(np.int32)
    high_tr = (y_tr >= 4).astype(np.int32)

    mask_l5 = y_tr == 5
    mask_l45 = y_tr >= 4
    mask_l1 = y_tr == 1

    c_glob_l5 = _weighted_l2_centroid(x_l2_tr, mask_l5, w_tr)
    c_glob_l45 = _weighted_l2_centroid(x_l2_tr, mask_l45, w_tr)
    c_glob_l1 = _weighted_l2_centroid(x_l2_tr, mask_l1, w_tr)

    # Precompute per-venue centroids (fallback to global if < 3 examples).
    venue_centroids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in np.unique(venues_tr):
        v_mask = venues_tr == v
        c_v_l5 = (
            _weighted_l2_centroid(x_l2_tr, v_mask & mask_l5, w_tr)
            if int(np.sum(v_mask & mask_l5)) >= 3
            else c_glob_l5
        )
        c_v_l45 = (
            _weighted_l2_centroid(x_l2_tr, v_mask & mask_l45, w_tr)
            if int(np.sum(v_mask & mask_l45)) >= 3
            else c_glob_l45
        )
        c_v_l1 = (
            _weighted_l2_centroid(x_l2_tr, v_mask & mask_l1, w_tr)
            if int(np.sum(v_mask & mask_l1)) >= 3
            else c_glob_l1
        )
        venue_centroids[str(v)] = (c_v_l5, c_v_l45, c_v_l1)

    x_uni_evals = [item[1] for item in eval_inputs]

    # 3. Sparse linear meta-models on X_uni
    ridge = Ridge(alpha=10.0, random_state=seed)
    ridge.fit(x_uni_tr, g_tr, sample_weight=w_tr)
    ridge_preds = [ridge.predict(x).astype(np.float32) for x in x_uni_evals]

    logreg_worth_preds = _safe_fit_predict_logreg(
        x_uni_tr, worth_tr, w_tr, x_uni_evals, c_val=0.5, seed=seed
    )

    ord_preds_per_thresh: list[list[np.ndarray]] = []
    for k_thresh in (1, 2, 3, 4):
        y_ord = (y_tr > k_thresh).astype(np.int32)
        ord_preds_per_thresh.append(
            _safe_fit_predict_logreg(
                x_uni_tr, y_ord, w_tr, x_uni_evals, c_val=0.5, seed=seed
            )
        )

    cnb_worth_preds = _safe_fit_predict_cnb(
        x_uni_tr, worth_tr, w_tr, x_uni_evals, alpha=0.5
    )

    nbsvm_worth_preds = _fit_predict_nbsvm(
        x_uni_tr, worth_tr, w_tr, x_uni_evals, c_val=0.5, seed=seed
    )
    nbsvm_high_preds = _fit_predict_nbsvm(
        x_uni_tr, high_tr, w_tr, x_uni_evals, c_val=0.5, seed=seed
    )

    prior_g = float(np.average(g_tr, weights=w_tr))
    prior_w = float(np.average(worth_tr.astype(np.float64), weights=w_tr))

    col_names: list[str] = [
        "oof_cos_global_L5",
        "oof_cos_global_L45",
        "oof_cos_global_L1",
        "oof_cos_global_L5_minus_L1",
        "oof_cos_global_L45_minus_L1",
        "oof_cos_venue_L5",
        "oof_cos_venue_L45",
        "oof_cos_venue_L1",
        "oof_cos_venue_L5_minus_L1",
        "oof_cos_venue_L45_minus_L1",
    ]
    for k in knn_ks:
        col_names.extend([f"oof_knn_gain_k{k}", f"oof_knn_worth_k{k}"])
    col_names.extend(
        [
            "oof_lin_ridge_gain",
            "oof_lin_logreg_worth",
            "oof_lin_ord_gt1",
            "oof_lin_ord_gt2",
            "oof_lin_ord_gt3",
            "oof_lin_ord_gt4",
            "oof_lin_ord_mu",
            "oof_lin_cnb_worth",
            "oof_lin_nbsvm_worth",
            "oof_lin_nbsvm_high",
        ]
    )

    outputs: list[np.ndarray] = []
    n_tr = x_l2_tr.shape[0]
    g_tr_f32 = g_tr.astype(np.float32)
    worth_tr_f32 = worth_tr.astype(np.float32)

    for eval_idx, (x_l2_ev, _x_uni_ev, venues_ev) in enumerate(eval_inputs):
        n_ev = x_l2_ev.shape[0]
        feats: list[np.ndarray] = []

        # 1. Cosine similarities to global & venue centroids
        cos_g_l5 = np.asarray(x_l2_ev @ c_glob_l5, dtype=np.float32).ravel()
        cos_g_l45 = np.asarray(x_l2_ev @ c_glob_l45, dtype=np.float32).ravel()
        cos_g_l1 = np.asarray(x_l2_ev @ c_glob_l1, dtype=np.float32).ravel()
        feats.extend(
            [
                cos_g_l5,
                cos_g_l45,
                cos_g_l1,
                cos_g_l5 - cos_g_l1,
                cos_g_l45 - cos_g_l1,
            ]
        )

        cos_v_l5 = cos_g_l5.copy()
        cos_v_l45 = cos_g_l45.copy()
        cos_v_l1 = cos_g_l1.copy()
        for v in np.unique(venues_ev):
            v_str = str(v)
            if v_str not in venue_centroids:
                continue
            ev_mask = venues_ev == v
            c_v_l5, c_v_l45, c_v_l1 = venue_centroids[v_str]
            x_sub = x_l2_ev[ev_mask]
            cos_v_l5[ev_mask] = np.asarray(x_sub @ c_v_l5, dtype=np.float32).ravel()
            cos_v_l45[ev_mask] = np.asarray(x_sub @ c_v_l45, dtype=np.float32).ravel()
            cos_v_l1[ev_mask] = np.asarray(x_sub @ c_v_l1, dtype=np.float32).ravel()
        feats.extend(
            [
                cos_v_l5,
                cos_v_l45,
                cos_v_l1,
                cos_v_l5 - cos_v_l1,
                cos_v_l45 - cos_v_l1,
            ]
        )

        # 2. Weighted Cosine k-NN
        sim_mat = (x_l2_ev @ x_l2_tr.T).toarray().astype(np.float32)
        for k in knn_ks:
            k_eff = min(k, n_tr)
            if k_eff == n_tr:
                top_idx = np.broadcast_to(
                    np.arange(n_tr, dtype=np.int64), (n_ev, n_tr)
                )
            else:
                top_idx = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[:, :k_eff]
            top_sims = np.take_along_axis(sim_mat, top_idx, axis=1)
            k_weights = np.maximum(top_sims, 0.0) * w_tr[top_idx]
            w_sum = k_weights.sum(axis=1)
            safe_denom = np.maximum(w_sum, 1e-12)
            knn_g = np.where(
                w_sum > 1e-12,
                (k_weights * g_tr_f32[top_idx]).sum(axis=1) / safe_denom,
                prior_g,
            ).astype(np.float32)
            knn_w = np.where(
                w_sum > 1e-12,
                (k_weights * worth_tr_f32[top_idx]).sum(axis=1) / safe_denom,
                prior_w,
            ).astype(np.float32)
            feats.extend([knn_g, knn_w])

        # 3. Linear meta-model predictions
        ord_stack = np.column_stack(
            [ord_preds_per_thresh[t][eval_idx] for t in range(4)]
        ).astype(np.float32)
        ord_stack = np.minimum.accumulate(ord_stack, axis=1)
        ord_mu = (0.25 * ord_stack.sum(axis=1)).astype(np.float32)

        feats.extend(
            [
                ridge_preds[eval_idx],
                logreg_worth_preds[eval_idx],
                ord_stack[:, 0],
                ord_stack[:, 1],
                ord_stack[:, 2],
                ord_stack[:, 3],
                ord_mu,
                cnb_worth_preds[eval_idx],
                nbsvm_worth_preds[eval_idx],
                nbsvm_high_preds[eval_idx],
            ]
        )
        outputs.append(np.column_stack(feats).astype(np.float32))

    return outputs, col_names


def build_oof_text_meta_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_artifacts: dict[str, Any],
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    splits: list[FoldSplit],
    lt713_splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly leak-free OOF text similarity, k-NN, and linear meta features."""
    seed = int(getattr(cfg, "seed", 42))
    knn_ks = [int(k) for k in getattr(cfg, "knn_ks", [1, 3, 5, 10])]

    x_uni_tr, x_uni_te = _build_unified_sparse_matrix(
        train_df=train_df,
        test_df=test_df,
        text_artifacts=text_artifacts,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
    )
    x_l2_tr = text_artifacts["X_train_tfidf_l2"].tocsr()
    x_l2_te = text_artifacts["X_test_tfidf_l2"].tocsr()

    y_all = train_df["Label"].to_numpy(dtype=np.int32)
    venues_tr_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    venues_te_all = test_df["venue"].fillna("unknown").astype(str).to_numpy()

    n_train = len(train_df)
    n_test = len(test_df)

    oof_sum: np.ndarray | None = None
    oof_cnt = np.zeros(n_train, dtype=np.int32)
    test_sum: np.ndarray | None = None
    test_cnt = 0
    col_names: list[str] = []

    # Layer 1 (5x5 repeated CV) for id >= 713 + test set
    for sp in splits:
        tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
        va_idx = np.asarray(sp.val_idx, dtype=np.int64)
        w_tr = np.asarray(sp.train_weights, dtype=np.float64)

        preds_list, col_names = _predict_fold(
            x_l2_tr=x_l2_tr[tr_idx],
            x_uni_tr=x_uni_tr[tr_idx],
            y_tr=y_all[tr_idx],
            w_tr=w_tr,
            venues_tr=venues_tr_all[tr_idx],
            eval_inputs=[
                (x_l2_tr[va_idx], x_uni_tr[va_idx], venues_tr_all[va_idx]),
                (x_l2_te, x_uni_te, venues_te_all),
            ],
            knn_ks=knn_ks,
            seed=seed,
        )
        if oof_sum is None:
            n_feats = preds_list[0].shape[1]
            oof_sum = np.zeros((n_train, n_feats), dtype=np.float64)
            test_sum = np.zeros((n_test, n_feats), dtype=np.float64)

        oof_sum[va_idx] += preds_list[0]
        oof_cnt[va_idx] += 1
        assert test_sum is not None
        test_sum += preds_list[1]
        test_cnt += 1

    # Internal CV strictly within id < 713 (never touches id >= 713 labels)
    for tr_idx_raw, va_idx_raw in lt713_splits:
        tr_idx = np.asarray(tr_idx_raw, dtype=np.int64)
        va_idx = np.asarray(va_idx_raw, dtype=np.int64)
        w_tr = np.ones(len(tr_idx), dtype=np.float64)

        preds_list, fold_cols = _predict_fold(
            x_l2_tr=x_l2_tr[tr_idx],
            x_uni_tr=x_uni_tr[tr_idx],
            y_tr=y_all[tr_idx],
            w_tr=w_tr,
            venues_tr=venues_tr_all[tr_idx],
            eval_inputs=[(x_l2_tr[va_idx], x_uni_tr[va_idx], venues_tr_all[va_idx])],
            knn_ks=knn_ks,
            seed=seed,
        )
        if oof_sum is None:
            col_names = fold_cols
            n_feats = preds_list[0].shape[1]
            oof_sum = np.zeros((n_train, n_feats), dtype=np.float64)
            test_sum = np.zeros((n_test, n_feats), dtype=np.float64)

        oof_sum[va_idx] += preds_list[0]
        oof_cnt[va_idx] += 1

    assert oof_sum is not None and test_sum is not None
    oof_arr = (oof_sum / np.maximum(oof_cnt[:, None], 1)).astype(np.float32)
    test_arr = (test_sum / max(test_cnt, 1)).astype(np.float32)

    oof_df = pd.DataFrame(oof_arr, index=train_df.index, columns=col_names)
    test_out_df = pd.DataFrame(test_arr, index=test_df.index, columns=col_names)

    oof_df = oof_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)
    test_out_df = test_out_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)
    return oof_df, test_out_df

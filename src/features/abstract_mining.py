"""Pillar 8: Abstract, TL;DR, and topic text mining + OOF linear/k-NN probes (Session 3)."""

from __future__ import annotations

import html
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize

from src.features.citation_graph import _resolve_enrichment_splits, _safe_json_list
from src.features.oof_text_meta import (
    _fit_predict_nbsvm,
    _safe_fit_predict_logreg,
    _weighted_l2_centroid,
)
from src.features.text_mining import (
    _PERSONA_NEG_PATTERNS,
    _PERSONA_POS_PATTERNS,
    _WORD_TOKEN_RE,
    _build_bm25_matrix,
    _pad_or_fit_nmf,
    _pad_or_fit_svd,
)

if TYPE_CHECKING:
    from src.utils.config import ProjectConfig

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _clean_abstract_field(raw: Any) -> str:
    """Clean markup/whitespace from abstract or TL;DR text."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = html.unescape(str(raw))
    s = _HTML_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def _fit_tfidf_l2(
    texts: list[str],
    *,
    analyzer: str = "word",
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_features: int | None = None,
    sublinear_tf: bool = True,
    lowercase: bool = True,
) -> csr_matrix:
    """Fit an L2-normalized TfidfVectorizer safely with min_df=1 fallback."""
    n_docs = len(texts)
    if n_docs == 0 or not any(t.strip() for t in texts):
        return csr_matrix((n_docs, 0), dtype=np.float32)

    eff_min_df = min_df if n_docs >= max(10, min_df) else 1
    for df_thresh, ng in ((eff_min_df, ngram_range), (1, (1, 1) if analyzer == "word" else (2, 4))):
        vec = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ng,
            min_df=df_thresh,
            max_features=max_features,
            sublinear_tf=sublinear_tf,
            lowercase=lowercase,
            dtype=np.float32,
        )
        try:
            mat = vec.fit_transform(texts).tocsr().astype(np.float32)
            if mat.shape[1] > 0:
                return normalize(mat, norm="l2", axis=1).astype(np.float32).tocsr()
        except ValueError:
            continue
    return csr_matrix((n_docs, 0), dtype=np.float32)


def prepare_abstract_mining_context(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, csr_matrix, csr_matrix, dict[str, Any]]:
    """Build purely unsupervised Pillar 8 abstract/TL;DR/topic features and sparse blocks.

    No target labels are read or used anywhere in this function.
    """
    seed = int(getattr(cfg, "seed", 42))
    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)

    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    all_df = pd.concat([train_df, test_df], ignore_index=True)
    all_enr = pd.concat([enr_tr, enr_te], ignore_index=True)

    clean_titles = all_df["clean_title"].fillna("").astype(str).tolist()
    abstracts = [_clean_abstract_field(x) for x in all_enr["abstract"].tolist()]
    tldrs = [_clean_abstract_field(x) for x in all_enr["tldr"].tolist()]
    topics_lists = [
        _safe_json_list(raw, lower=True) for raw in all_enr["topics_json"].tolist()
    ]

    enriched_text = [
        _MULTI_SPACE_RE.sub(" ", f"{t}. {a} {tl}".strip())
        for t, a, tl in zip(clean_titles, abstracts, tldrs)
    ]
    title_tldr_text = [
        _MULTI_SPACE_RE.sub(" ", f"{t} {tl}".strip())
        for t, tl in zip(clean_titles, tldrs)
    ]
    topics_text = [" , ".join(ts) for ts in topics_lists]

    # 1. Unlabeled sparse transforms fit transductively across all rows
    abs_word = _fit_tfidf_l2(
        enriched_text,
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_features=35000,
        sublinear_tf=True,
        lowercase=True,
    )
    abs_char = _fit_tfidf_l2(
        title_tldr_text,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=25000,
        sublinear_tf=True,
        lowercase=True,
    )
    bm25_raw, bm25_vocab_size = _build_bm25_matrix(
        titles=enriched_text,
        k1=1.2,
        b=0.75,
        min_df=3,
    )
    abs_bm25 = (
        normalize(bm25_raw, norm="l2", axis=1).astype(np.float32).tocsr()
        if bm25_raw.shape[1] > 0
        else csr_matrix((n_total, 0), dtype=np.float32)
    )
    topics_mat = _fit_tfidf_l2(
        topics_text,
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=None,
        sublinear_tf=True,
        lowercase=True,
    )

    non_empty_blocks = [
        m for m in (abs_word, abs_char, abs_bm25, topics_mat) if m.shape[1] > 0
    ]
    if non_empty_blocks:
        x_abs_uni = normalize(
            hstack(non_empty_blocks, format="csr").astype(np.float32),
            norm="l2",
            axis=1,
        ).astype(np.float32).tocsr()
        x_abs_uni.data = np.maximum(x_abs_uni.data, 0.0)
    else:
        x_abs_uni = csr_matrix((n_total, 0), dtype=np.float32)

    x_abs_uni_tr = x_abs_uni[:n_train].tocsr()
    x_abs_uni_te = x_abs_uni[n_train:].tocsr()

    blocks_tr = {
        "abs_word": abs_word[:n_train].tocsr(),
        "abs_char": abs_char[:n_train].tocsr(),
        "abs_bm25": abs_bm25[:n_train].tocsr(),
        "topics": topics_mat[:n_train].tocsr(),
    }
    blocks_te = {
        "abs_word": abs_word[n_train:].tocsr(),
        "abs_char": abs_char[n_train:].tocsr(),
        "abs_bm25": abs_bm25[n_train:].tocsr(),
        "topics": topics_mat[n_train:].tocsr(),
    }

    # 2. Unlabeled dense SVD(64) on abs_word + abs_bm25, NMF(24), and lexical/persona stats
    svd_input_parts = [m for m in (abs_word, abs_bm25) if m.shape[1] > 0]
    svd_input = (
        hstack(svd_input_parts, format="csr").astype(np.float32)
        if svd_input_parts
        else csr_matrix((n_total, 0), dtype=np.float32)
    )
    svd_emb, svd_var_explained = _pad_or_fit_svd(svd_input, n_components=64, seed=seed)
    nmf_emb = _pad_or_fit_nmf(abs_word, n_components=24, seed=seed)

    stat_rows: list[dict[str, float]] = []
    for abs_s, tldr_s, enr_s in zip(abstracts, tldrs, enriched_text):
        abs_words = _WORD_TOKEN_RE.findall(abs_s)
        tldr_words = _WORD_TOKEN_RE.findall(tldr_s)
        pos_hits = sum(len(pat.findall(enr_s)) for pat in _PERSONA_POS_PATTERNS)
        neg_hits = sum(len(pat.findall(enr_s)) for pat in _PERSONA_NEG_PATTERNS)
        stat_rows.append(
            {
                "abs_char_len": float(len(abs_s)),
                "abs_word_len": float(len(abs_words)),
                "tldr_word_len": float(len(tldr_words)),
                "abs_persona_pos_hits": float(pos_hits),
                "abs_persona_neg_hits": float(neg_hits),
                "abs_persona_net_score": float(pos_hits - neg_hits),
            }
        )

    dense_parts: dict[str, np.ndarray] = {
        f"abs_svd_{i}": svd_emb[:, i].astype(np.float32) for i in range(64)
    }
    for i in range(24):
        dense_parts[f"abs_nmf_{i}"] = nmf_emb[:, i].astype(np.float32)

    dense_all_df = pd.concat(
        [
            pd.DataFrame(dense_parts, dtype=np.float32),
            pd.DataFrame(stat_rows, dtype=np.float32),
        ],
        axis=1,
    )
    dense_all_df = (
        dense_all_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)
    )
    X_abs_unlab_tr = dense_all_df.iloc[:n_train].copy()
    X_abs_unlab_te = dense_all_df.iloc[n_train:].copy()
    X_abs_unlab_tr.index = train_df.index
    X_abs_unlab_te.index = test_df.index

    word_norm_sq_tr = np.asarray(
        blocks_tr["abs_word"].multiply(blocks_tr["abs_word"]).sum(axis=1),
        dtype=np.float32,
    ).ravel()
    word_norm_sq_te = np.asarray(
        blocks_te["abs_word"].multiply(blocks_te["abs_word"]).sum(axis=1),
        dtype=np.float32,
    ).ravel()

    y_all = (
        train_df["Label"].to_numpy(dtype=np.int32)
        if "Label" in train_df.columns
        else np.zeros(n_train, dtype=np.int32)
    )
    venues_tr_all = train_df["venue"].fillna("unknown").astype(str).to_numpy()
    venues_te_all = test_df["venue"].fillna("unknown").astype(str).to_numpy()

    ctx: dict[str, Any] = {
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "y_all": y_all,
        "venues_tr_all": venues_tr_all,
        "venues_te_all": venues_te_all,
        "blocks_tr": blocks_tr,
        "blocks_te": blocks_te,
        "word_norm_sq_tr": word_norm_sq_tr,
        "word_norm_sq_te": word_norm_sq_te,
        "x_abs_uni_tr": x_abs_uni_tr,
        "x_abs_uni_te": x_abs_uni_te,
        "abs_word_vocab_size": int(abs_word.shape[1]),
        "abs_char_vocab_size": int(abs_char.shape[1]),
        "abs_bm25_vocab_size": int(bm25_vocab_size),
        "topics_vocab_size": int(topics_mat.shape[1]),
        "abs_uni_dim": int(x_abs_uni.shape[1]),
        "abs_svd_var_explained": float(svd_var_explained),
    }
    return X_abs_unlab_tr, X_abs_unlab_te, x_abs_uni_tr, x_abs_uni_te, ctx


def compute_abstract_mining_oof_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_idx_batches: list[np.ndarray],
    is_test_batch: list[bool],
    ctx: dict[str, Any],
) -> tuple[list[np.ndarray], list[str]]:
    """Compute strictly leak-free Pillar 8 abstract OOF features using ONLY fit_idx labels."""
    fit_i = np.asarray(fit_idx, dtype=np.int64)
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    if len(fit_i) > 0 and float(np.sum(w_fit)) <= 0.0:
        w_fit = np.ones(len(fit_i), dtype=np.float64)

    seed = int(ctx["seed"])
    y_all = ctx["y_all"]
    y_fit = y_all[fit_i].astype(np.int32)
    g_fit = ((y_fit - 1.0) / 4.0).astype(np.float64)
    worth_fit = (y_fit > 1).astype(np.int32)
    high_fit = (y_fit >= 4).astype(np.int32)
    worth_fit_f = worth_fit.astype(np.float64)

    if len(fit_i) > 0:
        prior_g = float(np.average(g_fit, weights=w_fit))
        prior_w = float(np.average(worth_fit_f, weights=w_fit))
    else:
        prior_g = 0.5
        prior_w = 0.5

    x_word_tr: csr_matrix = ctx["blocks_tr"]["abs_word"]
    x_word_te: csr_matrix = ctx["blocks_te"]["abs_word"]
    x_uni_tr: csr_matrix = ctx["x_abs_uni_tr"]
    x_uni_te: csr_matrix = ctx["x_abs_uni_te"]
    word_norm_sq_tr: np.ndarray = ctx["word_norm_sq_tr"]
    word_norm_sq_te: np.ndarray = ctx["word_norm_sq_te"]
    venues_tr_all: np.ndarray = ctx["venues_tr_all"]
    venues_te_all: np.ndarray = ctx["venues_te_all"]

    x_word_fit = x_word_tr[fit_i]
    x_uni_fit = x_uni_tr[fit_i]
    venues_fit = venues_tr_all[fit_i]
    n_fit = x_word_fit.shape[0]
    n_word_cols = x_word_fit.shape[1]
    n_uni_cols = x_uni_fit.shape[1]

    # 1. Global + Venue centroids on L2 abs_word
    mask_l5 = y_fit == 5
    mask_l45 = y_fit >= 4
    mask_l1 = y_fit == 1

    c_glob_l5 = _weighted_l2_centroid(x_word_fit, mask_l5, w_fit)
    c_glob_l45 = _weighted_l2_centroid(x_word_fit, mask_l45, w_fit)
    c_glob_l1 = _weighted_l2_centroid(x_word_fit, mask_l1, w_fit)

    venue_centroids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for v in np.unique(venues_fit):
        vm = venues_fit == v
        c_v_l5 = (
            _weighted_l2_centroid(x_word_fit, vm & mask_l5, w_fit)
            if int(np.sum(vm & mask_l5)) >= 3
            else c_glob_l5
        )
        c_v_l45 = (
            _weighted_l2_centroid(x_word_fit, vm & mask_l45, w_fit)
            if int(np.sum(vm & mask_l45)) >= 3
            else c_glob_l45
        )
        c_v_l1 = (
            _weighted_l2_centroid(x_word_fit, vm & mask_l1, w_fit)
            if int(np.sum(vm & mask_l1)) >= 3
            else c_glob_l1
        )
        venue_centroids[str(v)] = (c_v_l5, c_v_l45, c_v_l1)

    eval_word_list: list[csr_matrix] = []
    eval_uni_list: list[csr_matrix] = []
    eval_venues_list: list[np.ndarray] = []
    eval_norm_sq_list: list[np.ndarray] = []

    for ev_idx, is_te in zip(eval_idx_batches, is_test_batch):
        ev_arr = np.asarray(ev_idx, dtype=np.int64)
        if is_te:
            eval_word_list.append(x_word_te[ev_arr])
            eval_uni_list.append(x_uni_te[ev_arr])
            eval_venues_list.append(venues_te_all[ev_arr])
            eval_norm_sq_list.append(word_norm_sq_te[ev_arr])
        else:
            eval_word_list.append(x_word_tr[ev_arr])
            eval_uni_list.append(x_uni_tr[ev_arr])
            eval_venues_list.append(venues_tr_all[ev_arr])
            eval_norm_sq_list.append(word_norm_sq_tr[ev_arr])

    # 2. OOF Linear probes on x_abs_uni
    if n_uni_cols > 0 and n_fit > 0:
        ridge = Ridge(alpha=8.0, random_state=seed)
        ridge.fit(x_uni_fit, g_fit, sample_weight=w_fit)
        ridge_preds = [ridge.predict(x).astype(np.float32) for x in eval_uni_list]

        logreg_worth_preds = _safe_fit_predict_logreg(
            x_uni_fit, worth_fit, w_fit, eval_uni_list, c_val=0.5, seed=seed
        )
        ord_preds_per_thresh = [
            _safe_fit_predict_logreg(
                x_uni_fit,
                (y_fit > k_thresh).astype(np.int32),
                w_fit,
                eval_uni_list,
                c_val=0.5,
                seed=seed,
            )
            for k_thresh in (1, 2, 3, 4)
        ]
        nbsvm_worth_preds = _fit_predict_nbsvm(
            x_uni_fit, worth_fit, w_fit, eval_uni_list, c_val=0.5, seed=seed
        )
        nbsvm_high_preds = _fit_predict_nbsvm(
            x_uni_fit, high_fit, w_fit, eval_uni_list, c_val=0.5, seed=seed
        )
    else:
        ridge_preds = [np.full(x.shape[0], prior_g, dtype=np.float32) for x in eval_uni_list]
        logreg_worth_preds = [
            np.full(x.shape[0], prior_w, dtype=np.float32) for x in eval_uni_list
        ]
        ord_preds_per_thresh = [
            [
                np.full(
                    x.shape[0],
                    float(np.average((y_fit > k_t).astype(np.float64), weights=w_fit))
                    if n_fit > 0
                    else prior_w,
                    dtype=np.float32,
                )
                for x in eval_uni_list
            ]
            for k_t in (1, 2, 3, 4)
        ]
        nbsvm_worth_preds = [
            np.full(x.shape[0], prior_w, dtype=np.float32) for x in eval_uni_list
        ]
        nbsvm_high_preds = [
            np.full(
                x.shape[0],
                float(np.average(high_fit.astype(np.float64), weights=w_fit))
                if n_fit > 0
                else 0.25,
                dtype=np.float32,
            )
            for x in eval_uni_list
        ]

    knn_ks = (3, 7, 15)
    col_names: list[str] = [
        "oof_abs_cos_global_L5",
        "oof_abs_cos_global_L45",
        "oof_abs_cos_global_L1",
        "oof_abs_cos_global_L5_minus_L1",
        "oof_abs_cos_global_L45_minus_L1",
        "oof_abs_cos_venue_L5",
        "oof_abs_cos_venue_L45",
        "oof_abs_cos_venue_L1",
        "oof_abs_cos_venue_L5_minus_L1",
        "oof_abs_cos_venue_L45_minus_L1",
    ]
    for k in knn_ks:
        col_names.extend([f"oof_abs_knn_gain_k{k}", f"oof_abs_knn_worth_k{k}"])
    col_names.extend(
        [
            "oof_abs_ridge_gain",
            "oof_abs_logreg_worth",
            "oof_abs_ord_gt1",
            "oof_abs_ord_gt2",
            "oof_abs_ord_gt3",
            "oof_abs_ord_gt4",
            "oof_abs_ord_mu",
            "oof_abs_nbsvm_worth",
            "oof_abs_nbsvm_high",
        ]
    )

    g_fit_f32 = g_fit.astype(np.float32)
    worth_fit_f32 = worth_fit_f.astype(np.float32)
    outputs: list[np.ndarray] = []

    for b_idx, (x_w_ev, venues_ev, norm_sq_ev) in enumerate(
        zip(eval_word_list, eval_venues_list, eval_norm_sq_list)
    ):
        n_ev = x_w_ev.shape[0]
        if n_ev == 0:
            outputs.append(np.zeros((0, len(col_names)), dtype=np.float32))
            continue

        feats: list[np.ndarray] = []
        if n_word_cols > 0:
            cos_g_l5 = np.asarray(x_w_ev @ c_glob_l5, dtype=np.float32).ravel()
            cos_g_l45 = np.asarray(x_w_ev @ c_glob_l45, dtype=np.float32).ravel()
            cos_g_l1 = np.asarray(x_w_ev @ c_glob_l1, dtype=np.float32).ravel()

            cos_v_l5 = cos_g_l5.copy()
            cos_v_l45 = cos_g_l45.copy()
            cos_v_l1 = cos_g_l1.copy()
            for v in np.unique(venues_ev):
                v_str = str(v)
                if v_str not in venue_centroids:
                    continue
                ev_mask = venues_ev == v
                c_v_l5, c_v_l45, c_v_l1 = venue_centroids[v_str]
                x_sub = x_w_ev[ev_mask]
                cos_v_l5[ev_mask] = np.asarray(x_sub @ c_v_l5, dtype=np.float32).ravel()
                cos_v_l45[ev_mask] = np.asarray(x_sub @ c_v_l45, dtype=np.float32).ravel()
                cos_v_l1[ev_mask] = np.asarray(x_sub @ c_v_l1, dtype=np.float32).ravel()
        else:
            cos_g_l5 = np.zeros(n_ev, dtype=np.float32)
            cos_g_l45 = np.zeros(n_ev, dtype=np.float32)
            cos_g_l1 = np.zeros(n_ev, dtype=np.float32)
            cos_v_l5 = np.zeros(n_ev, dtype=np.float32)
            cos_v_l45 = np.zeros(n_ev, dtype=np.float32)
            cos_v_l1 = np.zeros(n_ev, dtype=np.float32)

        feats.extend(
            [
                cos_g_l5,
                cos_g_l45,
                cos_g_l1,
                cos_g_l5 - cos_g_l1,
                cos_g_l45 - cos_g_l1,
                cos_v_l5,
                cos_v_l45,
                cos_v_l1,
                cos_v_l5 - cos_v_l1,
                cos_v_l45 - cos_v_l1,
            ]
        )

        # Weighted Cosine k-NN on abs_word (cleanly fallback to fold prior when row norm is 0)
        has_norm = norm_sq_ev > 1e-12
        if n_word_cols > 0 and n_fit > 0:
            sim_mat = (x_w_ev @ x_word_fit.T).toarray().astype(np.float32)
            for k in knn_ks:
                k_eff = min(k, n_fit)
                if k_eff == n_fit:
                    top_idx = np.broadcast_to(
                        np.arange(n_fit, dtype=np.int64), (n_ev, n_fit)
                    )
                else:
                    top_idx = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[
                        :, :k_eff
                    ]
                top_sims = np.take_along_axis(sim_mat, top_idx, axis=1)
                k_weights = np.maximum(top_sims, 0.0) * w_fit[top_idx]
                w_tot = k_weights.sum(axis=1)
                valid_mask = (w_tot > 1e-12) & has_norm
                safe_denom = np.maximum(w_tot, 1e-12)
                knn_g = np.where(
                    valid_mask,
                    (k_weights * g_fit_f32[top_idx]).sum(axis=1) / safe_denom,
                    prior_g,
                ).astype(np.float32)
                knn_w = np.where(
                    valid_mask,
                    (k_weights * worth_fit_f32[top_idx]).sum(axis=1) / safe_denom,
                    prior_w,
                ).astype(np.float32)
                feats.extend([knn_g, knn_w])
        else:
            for _k in knn_ks:
                feats.extend(
                    [
                        np.full(n_ev, prior_g, dtype=np.float32),
                        np.full(n_ev, prior_w, dtype=np.float32),
                    ]
                )

        # Linear & Ordinal probes
        ord_stack = np.column_stack(
            [ord_preds_per_thresh[t][b_idx] for t in range(4)]
        ).astype(np.float32)
        ord_stack = np.minimum.accumulate(ord_stack, axis=1)
        ord_mu = (0.25 * ord_stack.sum(axis=1)).astype(np.float32)

        feats.extend(
            [
                ridge_preds[b_idx],
                logreg_worth_preds[b_idx],
                ord_stack[:, 0],
                ord_stack[:, 1],
                ord_stack[:, 2],
                ord_stack[:, 3],
                ord_mu,
                nbsvm_worth_preds[b_idx],
                nbsvm_high_preds[b_idx],
            ]
        )

        out_mat = np.column_stack(feats).astype(np.float32)
        out_mat = np.nan_to_num(out_mat, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        outputs.append(out_mat)

    return outputs, col_names

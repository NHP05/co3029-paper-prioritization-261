"""Strictly zero-leakage nested out-of-fold dense feature cache for Session 2."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedGroupKFold

from src.features.abstract_mining import (
    compute_abstract_mining_oof_block,
    prepare_abstract_mining_context,
)
from src.features.citation_graph import (
    compute_citation_graph_oof_block,
    prepare_citation_graph_context,
)
from src.features.coauthor_graph import (
    _build_bipartite_transition,
    _clean_author_list,
    _compute_fold_oof_signals,
    build_coauthor_graph_features,
)
from src.features.doi_forensics import build_doi_forensic_features
from src.features.itemset_rules import (
    _CAR_COLUMNS,
    _build_structural_item_matrix,
    _build_token_matrix,
    _mine_and_score_fold,
    build_session3_itemset_matrices,
)
from src.features.oof_text_meta import (
    _build_unified_sparse_matrix,
    _predict_fold,
    _weighted_l2_centroid,
)
from src.features.scientific_embeddings import (
    _load_session3_settings,
    compute_scientific_embeddings_oof_block,
    prepare_scientific_embeddings_context,
)
from src.features.temporal_block import _compute_fold_temporal_oof
from src.features.text_mining import build_transductive_text_features
from src.models.base import load_session2_settings
from src.optimization.cv_splitter import (
    FoldSplit,
    _UnionFind,
    _build_strata,
    _extract_canonical_authors,
    build_layer1_splits,
    build_layer2_author_group_splits,
)
from src.utils.config import ProjectConfig
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile
from src.utils.io_cleaner import (
    build_duplicate_group_ids,
    canonicalize_author,
    clean_dataframe,
    load_raw_datasets,
)

_LOGGER = logging.getLogger(__name__)
_BLK_DIST_CAP = 500.0
_COMPACT_EXCLUDE_SUBSTRS: tuple[str, ...] = (
    "_svd_",
    "_nmf_",
    "_lda_",
    "_pca_",
    "_skm_",
    "_kmeans_",
)


def _merge_recovered_authors_into_df(
    df: pd.DataFrame,
    enr_split_df: pd.DataFrame,
) -> pd.DataFrame:
    """Return a copy of df merging raw canonical_authors + enrichment recovered_authors_json."""
    out = df.copy()
    raw_lists = out["canonical_authors"].tolist()
    rec_raw = enr_split_df["recovered_authors_json"].fillna("[]").tolist()
    merged: list[list[str]] = []
    for raw_auths, rec_json in zip(raw_lists, rec_raw):
        seen: set[str] = set()
        combined: list[str] = []
        for a in _clean_author_list(raw_auths):
            if a not in seen:
                seen.add(a)
                combined.append(a)
        try:
            rec_items = json.loads(str(rec_json)) if rec_json else []
        except Exception:
            rec_items = []
        if isinstance(rec_items, list):
            for item in rec_items:
                canon = canonicalize_author(str(item))
                if canon and canon not in seen:
                    seen.add(canon)
                    combined.append(canon)
        merged.append(combined)
    out["canonical_authors"] = merged
    return out


def _compute_author_component_ids(train_df: pd.DataFrame) -> np.ndarray:
    """Compute deterministic author-endpoint + duplicate connected component IDs."""
    n_rows = len(train_df)
    uf = _UnionFind(n_rows)
    dup_groups = build_duplicate_group_ids(train_df)
    first_by_dup: dict[int, int] = {}
    for row_idx, gid in enumerate(dup_groups.tolist()):
        if gid in first_by_dup:
            uf.union(row_idx, first_by_dup[gid])
        else:
            first_by_dup[gid] = row_idx

    authors_list = _extract_canonical_authors(train_df)
    first_by_endpoint: dict[str, int] = {}
    for row_idx, auths in enumerate(authors_list):
        if not auths:
            continue
        for auth in sorted({auths[0], auths[-1]}):
            if not auth:
                continue
            if auth in first_by_endpoint:
                uf.union(row_idx, first_by_endpoint[auth])
            else:
                first_by_endpoint[auth] = row_idx

    root_to_cid: dict[int, int] = {}
    comp_ids = np.empty(n_rows, dtype=np.int64)
    for i in range(n_rows):
        root = uf.find(i)
        cid = root_to_cid.get(root)
        if cid is None:
            cid = len(root_to_cid)
            root_to_cid[root] = cid
        comp_ids[i] = cid
    return comp_ids


def _apply_dup_weight(
    train_idx: np.ndarray,
    train_weights: np.ndarray,
    dup_groups: np.ndarray,
    dup_weight: float,
) -> np.ndarray:
    """Apply duplicate pair down-weighting strictly within a training fold."""
    w = np.asarray(train_weights, dtype=np.float32).copy()
    if dup_weight >= 1.0 - 1e-9:
        return w
    g_tr = dup_groups[train_idx]
    counts = Counter(g_tr.tolist())
    dup_mask = np.array([counts[int(g)] >= 2 for g in g_tr], dtype=bool)
    w[dup_mask] *= np.float32(dup_weight)
    return w


def _compute_subvenue_cos_diff(
    x_l2_tr: csr_matrix,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    venues_tr: np.ndarray,
    subvenues_tr: np.ndarray,
    eval_inputs: list[tuple[csr_matrix, np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
    """Compute leak-free oof_cos_subvenue_L45_minus_L1 with hierarchical venue/global fallback."""
    mask_l45 = y_tr >= 4
    mask_l1 = y_tr == 1

    c_glob_l45 = _weighted_l2_centroid(x_l2_tr, mask_l45, w_tr)
    c_glob_l1 = _weighted_l2_centroid(x_l2_tr, mask_l1, w_tr)

    venue_centroids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for v in np.unique(venues_tr):
        vm = venues_tr == v
        c45 = _weighted_l2_centroid(x_l2_tr, vm & mask_l45, w_tr) if int(np.sum(vm & mask_l45)) >= 3 else c_glob_l45
        c1 = _weighted_l2_centroid(x_l2_tr, vm & mask_l1, w_tr) if int(np.sum(vm & mask_l1)) >= 3 else c_glob_l1
        venue_centroids[str(v)] = (c45, c1)

    subvenue_centroids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sv in np.unique(subvenues_tr):
        svm = subvenues_tr == sv
        # Fallback venue is majority venue for this sub_venue in tr
        v_fb = str(venues_tr[svm][0]) if np.any(svm) else ""
        fb45, fb1 = venue_centroids.get(v_fb, (c_glob_l45, c_glob_l1))
        c45 = _weighted_l2_centroid(x_l2_tr, svm & mask_l45, w_tr) if int(np.sum(svm & mask_l45)) >= 3 else fb45
        c1 = _weighted_l2_centroid(x_l2_tr, svm & mask_l1, w_tr) if int(np.sum(svm & mask_l1)) >= 3 else fb1
        subvenue_centroids[str(sv)] = (c45, c1)

    out_list: list[np.ndarray] = []
    for x_l2_ev, venues_ev, subvenues_ev in eval_inputs:
        c_g_diff = np.asarray(x_l2_ev @ (c_glob_l45 - c_glob_l1), dtype=np.float32).ravel()
        res = c_g_diff.copy()
        for v in np.unique(venues_ev):
            v_str = str(v)
            if v_str in venue_centroids:
                vm = venues_ev == v
                c45, c1 = venue_centroids[v_str]
                res[vm] = np.asarray(x_l2_ev[vm] @ (c45 - c1), dtype=np.float32).ravel()
        for sv in np.unique(subvenues_ev):
            sv_str = str(sv)
            if sv_str in subvenue_centroids:
                svm = subvenues_ev == sv
                c45, c1 = subvenue_centroids[sv_str]
                res[svm] = np.asarray(x_l2_ev[svm] @ (c45 - c1), dtype=np.float32).ravel()
        out_list.append(res.astype(np.float32))
    return out_list


def _compute_blk_nearest_l5_l1(
    train_idx: np.ndarray,
    eval_indices_list: list[list[int]],
    ids_all: np.ndarray,
    vys_all: list[tuple[str, int]],
    y_train_all: np.ndarray,
) -> list[np.ndarray]:
    """Compute nearest intra-(venue, year) ID distance to L5 and L1 papers in train_idx."""
    l5_by_vy: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    l1_by_vy: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    for p_idx in train_idx:
        pi = int(p_idx)
        lbl = int(y_train_all[pi])
        vy = vys_all[pi]
        if lbl == 5:
            l5_by_vy[vy].append(float(ids_all[pi]))
        elif lbl == 1:
            l1_by_vy[vy].append(float(ids_all[pi]))

    l5_arr = {vy: np.sort(np.asarray(vals, dtype=np.float64)) for vy, vals in l5_by_vy.items()}
    l1_arr = {vy: np.sort(np.asarray(vals, dtype=np.float64)) for vy, vals in l1_by_vy.items()}

    def _nearest_dist(arr_map: dict[tuple[str, int], np.ndarray], vy: tuple[str, int], qid: float) -> float:
        arr = arr_map.get(vy)
        if arr is None or len(arr) == 0:
            return _BLK_DIST_CAP
        pos = int(np.searchsorted(arr, qid))
        d = _BLK_DIST_CAP
        if pos < len(arr):
            d = min(d, abs(float(arr[pos]) - qid))
        if pos > 0:
            d = min(d, abs(qid - float(arr[pos - 1])))
        return float(min(d, _BLK_DIST_CAP))

    outputs: list[np.ndarray] = []
    for ev_indices in eval_indices_list:
        n_ev = len(ev_indices)
        mat = np.empty((n_ev, 3), dtype=np.float32)
        for r, idx in enumerate(ev_indices):
            vy = vys_all[idx]
            qid = float(ids_all[idx])
            d5 = _nearest_dist(l5_arr, vy, qid)
            d1 = _nearest_dist(l1_arr, vy, qid)
            mat[r, 0] = np.float32(d5)
            mat[r, 1] = np.float32(d1)
            mat[r, 2] = np.float32(d5 - d1)
        outputs.append(mat)
    return outputs


def _evaluate_supervised_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_idx_batches: list[np.ndarray],
    is_test_batch: list[bool],
    ctx: dict[str, Any],
) -> tuple[list[np.ndarray], list[str]]:
    """Fit all 4 OOF builders + 4 extra signals on fit_idx and predict each eval batch."""
    n_train = ctx["n_train"]
    x_l2_tr = ctx["x_l2_tr"]
    x_l2_te = ctx["x_l2_te"]
    x_uni_tr = ctx["x_uni_tr"]
    x_uni_te = ctx["x_uni_te"]
    y_all = ctx["y_all"]
    venues_tr_all = ctx["venues_tr_all"]
    venues_te_all = ctx["venues_te_all"]
    subvenues_tr_all = ctx["subvenues_tr_all"]
    subvenues_te_all = ctx["subvenues_te_all"]
    struct_tr = ctx["struct_tr"]
    struct_te = ctx["struct_te"]
    tok_tr = ctx["tok_tr"]
    tok_te = ctx["tok_te"]

    w_fit = np.asarray(fit_weights, dtype=np.float64)
    y_fit = y_all[fit_idx]

    # 1. oof_text_meta + subvenue cosine diff
    text_eval_inputs = []
    sv_eval_inputs = []
    car_eval_pairs = []
    global_eval_indices_batches: list[list[int]] = []

    for ev_idx, is_te in zip(eval_idx_batches, is_test_batch):
        if is_te:
            text_eval_inputs.append((x_l2_te, x_uni_te, venues_te_all))
            sv_eval_inputs.append((x_l2_te, venues_te_all, subvenues_te_all))
            car_eval_pairs.append((struct_te, tok_te))
            global_eval_indices_batches.append([n_train + int(i) for i in range(ctx["n_test"])])
        else:
            ev_i = np.asarray(ev_idx, dtype=np.int64)
            text_eval_inputs.append((x_l2_tr[ev_i], x_uni_tr[ev_i], venues_tr_all[ev_i]))
            sv_eval_inputs.append((x_l2_tr[ev_i], venues_tr_all[ev_i], subvenues_tr_all[ev_i]))
            car_eval_pairs.append((struct_tr[ev_i], tok_tr[ev_i]))
            global_eval_indices_batches.append([int(i) for i in ev_i])

    txt_preds, txt_cols = _predict_fold(
        x_l2_tr=x_l2_tr[fit_idx],
        x_uni_tr=x_uni_tr[fit_idx],
        y_tr=y_fit,
        w_tr=w_fit,
        venues_tr=venues_tr_all[fit_idx],
        eval_inputs=text_eval_inputs,
        knn_ks=ctx["knn_ks"],
        seed=ctx["seed"],
    )
    sv_cos_diffs = _compute_subvenue_cos_diff(
        x_l2_tr=x_l2_tr[fit_idx],
        y_tr=y_fit,
        w_tr=w_fit,
        venues_tr=venues_tr_all[fit_idx],
        subvenues_tr=subvenues_tr_all[fit_idx],
        eval_inputs=sv_eval_inputs,
    )

    # 2. itemset_rules
    car_preds, _, _ = _mine_and_score_fold(
        struct_tr=struct_tr[fit_idx],
        tok_tr=tok_tr[fit_idx],
        struct_names=ctx["struct_names"],
        tok_names=ctx["tok_names"],
        y_tr=y_fit,
        eval_pairs=car_eval_pairs,
        min_support=ctx["min_support"],
        min_lift=ctx["min_lift"],
        max_len=ctx["max_len"],
        top_terms=ctx["top_terms"],
    )

    # 3. coauthor_graph OOF + 4. temporal_block OOF + 3 block distance signals
    flat_eval_indices: list[int] = []
    batch_lengths: list[int] = []
    for g_batch in global_eval_indices_batches:
        batch_lengths.append(len(g_batch))
        flat_eval_indices.extend(g_batch)

    graph_flat = _compute_fold_oof_signals(
        train_idx=fit_idx,
        train_weights=w_fit,
        eval_indices=flat_eval_indices,
        y_train_all=ctx["y_all_i64"],
        venues_all=ctx["venues_all_list"],
        paper_author_indices=ctx["paper_author_indices"],
        n_authors=ctx["n_authors"],
        A_norm=ctx["A_norm"],
        adj=ctx["adj"],
        cfg=ctx["cfg"],
    ).astype(np.float32)

    temp_flat = _compute_fold_temporal_oof(
        train_idx=fit_idx,
        train_weights=w_fit,
        eval_indices=flat_eval_indices,
        ids_all=ctx["ids_all"],
        venues_all=ctx["venues_all_list"],
        vys_all=ctx["vys_all"],
        svys_all=ctx["svys_all"],
        g_train_all=ctx["g_train_all"],
        wo_train_all=ctx["wo_train_all"],
        te_m=ctx["venue_year_te_m"],
        local_nn_ks=ctx["local_nn_ks"],
    ).astype(np.float32)

    blk_dist_batches = _compute_blk_nearest_l5_l1(
        train_idx=fit_idx,
        eval_indices_list=global_eval_indices_batches,
        ids_all=ctx["ids_all"],
        vys_all=ctx["vys_all"],
        y_train_all=ctx["y_all_i64"],
    )

    ridge_col_pos = txt_cols.index("oof_lin_ridge_gain")
    logreg_col_pos = txt_cols.index("oof_lin_logreg_worth")

    col_names = (
        list(txt_cols)
        + ["oof_cos_subvenue_L45_minus_L1"]
        + list(_CAR_COLUMNS)
        + list(ctx["graph_oof_cols"])
        + list(ctx["temp_oof_cols"])
        + [
            "oof_blk_dist_to_nearest_L5",
            "oof_blk_dist_to_nearest_L1",
            "oof_blk_nearest_L5_minus_L1",
            "inter_oof_gain_x_cav",
            "inter_oof_gain_x_lics",
            "inter_oof_worth_x_auth_miss",
        ]
    )

    is_cav_all = ctx["is_cav_all"]
    is_lics_all = ctx["is_lics_all"]
    auth_miss_all = ctx["auth_miss_all"]

    outputs: list[np.ndarray] = []
    offset = 0
    for b_idx, blen in enumerate(batch_lengths):
        g_slice = graph_flat[offset : offset + blen]
        t_slice = temp_flat[offset : offset + blen]
        g_indices = np.asarray(global_eval_indices_batches[b_idx], dtype=np.int64)
        offset += blen

        ridge_g = txt_preds[b_idx][:, ridge_col_pos]
        logreg_wo = txt_preds[b_idx][:, logreg_col_pos]
        inter_oof = np.column_stack(
            [
                ridge_g * is_cav_all[g_indices],
                ridge_g * is_lics_all[g_indices],
                logreg_wo * auth_miss_all[g_indices],
            ]
        ).astype(np.float32)

        mat = np.hstack(
            [
                txt_preds[b_idx],
                sv_cos_diffs[b_idx].reshape(-1, 1),
                car_preds[b_idx],
                g_slice,
                t_slice,
                blk_dist_batches[b_idx],
                inter_oof,
            ]
        ).astype(np.float32)
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        outputs.append(mat)

    if ctx.get("include_session3", False):
        cit_batches, cit_cols = compute_citation_graph_oof_block(
            fit_idx=fit_idx,
            fit_weights=w_fit,
            eval_idx_batches=eval_idx_batches,
            is_test_batch=is_test_batch,
            ctx=ctx["cit_ctx"],
        )
        abs_batches, abs_cols = compute_abstract_mining_oof_block(
            fit_idx=fit_idx,
            fit_weights=w_fit,
            eval_idx_batches=eval_idx_batches,
            is_test_batch=is_test_batch,
            ctx=ctx["abs_ctx"],
        )
        emb_batches, emb_cols = compute_scientific_embeddings_oof_block(
            fit_idx=fit_idx,
            fit_weights=w_fit,
            eval_idx_batches=eval_idx_batches,
            is_test_batch=is_test_batch,
            ctx=ctx["emb_ctx"],
        )
        col_names = col_names + list(cit_cols) + list(abs_cols) + list(emb_cols)
        outputs = [
            np.nan_to_num(
                np.hstack([outputs[b_idx], cit_batches[b_idx], abs_batches[b_idx], emb_batches[b_idx]]).astype(
                    np.float32
                ),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).astype(np.float32)
            for b_idx in range(len(outputs))
        ]

    return outputs, col_names


def _process_one_outer_fold(
    fold_k: int,
    sp: FoldSplit,
    layer: str,
    dup_weight: float,
    ctx: dict[str, Any],
) -> dict[str, Any]:
    """Build strictly leak-free inner-OOF train matrix and outer-fit val/test matrices for fold k."""
    tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
    va_idx = np.asarray(sp.val_idx, dtype=np.int64)
    eff_tr_w = _apply_dup_weight(tr_idx, sp.train_weights, ctx["dup_groups"], dup_weight)

    inner_groups = (
        ctx["author_comp_ids"][tr_idx] if layer == "layer2" else ctx["dup_groups"][tr_idx]
    )
    inner_strata = ctx["strata"][tr_idx]
    n_inner = 5
    sgkf = StratifiedGroupKFold(
        n_splits=n_inner, shuffle=True, random_state=int(ctx["seed"]) + 1000 + fold_k
    )

    n_tr = len(tr_idx)
    x_tr_oof: np.ndarray | None = None
    oof_cols: list[str] = []

    for in_tr_pos, in_va_pos in sgkf.split(tr_idx, inner_strata, inner_groups):
        in_tr_idx = tr_idx[in_tr_pos]
        in_tr_w = eff_tr_w[in_tr_pos]
        in_va_idx = tr_idx[in_va_pos]

        batches_out, cols = _evaluate_supervised_block(
            fit_idx=in_tr_idx,
            fit_weights=in_tr_w,
            eval_idx_batches=[in_va_idx],
            is_test_batch=[False],
            ctx=ctx,
        )
        if x_tr_oof is None:
            oof_cols = cols
            x_tr_oof = np.zeros((n_tr, len(cols)), dtype=np.float32)
        x_tr_oof[in_va_pos] = batches_out[0]

    assert x_tr_oof is not None

    # Outer val & test get supervised features fit on FULL sp.train_idx
    outer_batches, outer_cols = _evaluate_supervised_block(
        fit_idx=tr_idx,
        fit_weights=eff_tr_w,
        eval_idx_batches=[va_idx, np.arange(ctx["n_test"], dtype=np.int64)],
        is_test_batch=[False, True],
        ctx=ctx,
    )
    assert outer_cols == oof_cols

    return {
        "fold_k": int(fold_k),
        "repeat_idx": int(sp.repeat_idx),
        "fold_idx": int(sp.fold_idx),
        "train_idx": tr_idx,
        "val_idx": va_idx,
        "train_weights": eff_tr_w,
        "X_tr_oof": x_tr_oof,
        "X_va_oof": outer_batches[0],
        "X_te_oof": outer_batches[1],
        "oof_cols": oof_cols,
    }


def _prepare_unlabeled_and_context(
    cfg: ProjectConfig,
    seed: int,
    include_session3: bool = False,
    profile: RuntimeProfile | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Compute all purely unlabeled features and reusable transductive structures once."""
    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)

    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    doi_train_df, doi_test_df = build_doi_forensic_features(train_df, test_df, cfg)
    num_doi_cols = [c for c in doi_train_df.columns if c not in ("doi_prefix", "springer_isbn", "sub_venue")]
    doi_num_tr = doi_train_df[num_doi_cols].astype(np.float32)
    doi_num_te = doi_test_df[num_doi_cols].astype(np.float32)

    text_artifacts = build_transductive_text_features(train_df, test_df, cfg)
    txt_dense_tr = text_artifacts["X_train_dense"].astype(np.float32)
    txt_dense_te = text_artifacts["X_test_dense"].astype(np.float32)

    enrichment_df: pd.DataFrame | None = None
    if include_session3:
        s3_settings = _load_session3_settings(cfg)
        enr_path = Path(s3_settings["external_enrichment_path"])
        if not enr_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found: {enr_path}")
        enrichment_df = pd.read_parquet(enr_path)
        enr_tr = (
            enrichment_df[enrichment_df["split"] == "train"]
            .sort_values("row_idx")
            .reset_index(drop=True)
        )
        enr_te = (
            enrichment_df[enrichment_df["split"] == "test"]
            .sort_values("row_idx")
            .reset_index(drop=True)
        )
        if not np.array_equal(
            enr_tr["id"].to_numpy(dtype=np.int64),
            train_df["id"].to_numpy(dtype=np.int64),
        ):
            raise ValueError("Enrichment train IDs do not match train_df order.")
        if not np.array_equal(
            enr_te["id"].to_numpy(dtype=np.int64),
            test_df["id"].to_numpy(dtype=np.int64),
        ):
            raise ValueError("Enrichment test IDs do not match test_df order.")
        train_df_graph = _merge_recovered_authors_into_df(train_df, enr_tr)
        test_df_graph = _merge_recovered_authors_into_df(test_df, enr_te)
    else:
        train_df_graph = train_df
        test_df_graph = test_df

    # Unlabeled coauthor graph features (38 cols) + transition/adj structures
    tr_authors = [_clean_author_list(a) for a in train_df_graph["canonical_authors"].tolist()]
    te_authors = [_clean_author_list(a) for a in test_df_graph["canonical_authors"].tolist()]
    all_authors = tr_authors + te_authors

    author_freq: Counter[str] = Counter()
    for a_list in all_authors:
        for a in a_list:
            author_freq[a] += 1
    sorted_authors = sorted(author_freq.keys())
    author_to_idx = {a: i for i, a in enumerate(sorted_authors)}
    n_authors = len(sorted_authors)
    paper_author_indices = [[author_to_idx[a] for a in a_list] for a_list in all_authors]
    A_norm = _build_bipartite_transition(paper_author_indices, n_authors)

    # Reuse coauthor_graph's deterministic topology computation with minimal 1-split call
    dummy_split = [
        FoldSplit(
            repeat_idx=0,
            fold_idx=0,
            train_idx=np.arange(min(10, n_train), dtype=np.int64),
            val_idx=np.arange(min(10, n_train), min(20, n_train), dtype=np.int64),
            train_weights=np.ones(min(10, n_train), dtype=np.float32),
        )
    ]
    graph_full_tr, graph_full_te, _ = build_coauthor_graph_features(
        train_df=train_df_graph,
        test_df=test_df_graph,
        splits=dummy_split,
        lt713_splits=[(np.array([0], dtype=np.int64), np.array([1], dtype=np.int64))],
        cfg=cfg,
    )
    graph_unlab_cols = [c for c in graph_full_tr.columns if not str(c).startswith("oof_")]
    graph_unlab_tr = graph_full_tr[graph_unlab_cols].astype(np.float32)
    graph_unlab_te = graph_full_te[graph_unlab_cols].astype(np.float32)

    # Build author-author adjacency list for BFS
    import networkx as nx

    G = nx.Graph()
    for a_list in all_authors:
        for i in range(len(a_list)):
            for j in range(i + 1, len(a_list)):
                G.add_edge(a_list[i], a_list[j])
    adj: list[list[int]] = [[] for _ in range(n_authors)]
    for u, v in G.edges():
        ui = author_to_idx[u]
        vi = author_to_idx[v]
        adj[ui].append(vi)
        adj[vi].append(ui)

    # Unlabeled temporal/block geometry (9 cols) + 3 unlabeled interactions
    ids_all = np.concatenate(
        [train_df["id"].to_numpy(dtype=np.float64), test_df["id"].to_numpy(dtype=np.float64)]
    )
    years_all = np.concatenate(
        [train_df["year"].to_numpy(dtype=np.int64), test_df["year"].to_numpy(dtype=np.int64)]
    )
    venues_all_list = (
        train_df["venue"].astype(str).str.strip().str.lower().tolist()
        + test_df["venue"].astype(str).str.strip().str.lower().tolist()
    )
    subvenues_all_list = (
        doi_train_df["sub_venue"].astype(str).str.strip().str.lower().tolist()
        + doi_test_df["sub_venue"].astype(str).str.strip().str.lower().tolist()
    )
    vys_all = [(venues_all_list[i], int(years_all[i])) for i in range(n_total)]
    svys_all = [(subvenues_all_list[i], int(years_all[i])) for i in range(n_total)]

    block_df = pd.DataFrame({"id": ids_all, "venue": venues_all_list, "year": years_all})
    grp = block_df.groupby(["venue", "year"], sort=False)["id"]
    blk_min_id = grp.transform("min").to_numpy(dtype=np.float64)
    blk_max_id = grp.transform("max").to_numpy(dtype=np.float64)
    blk_size = grp.transform("count").to_numpy(dtype=np.float32)
    blk_span = np.maximum(0.0, blk_max_id - blk_min_id)
    blk_rel_pos = (ids_all - blk_min_id) / np.maximum(1.0, blk_span)
    blk_dist_to_end = blk_max_id - ids_all
    blk_dist_to_start = ids_all - blk_min_id
    blk_is_tail_92 = (blk_rel_pos >= 0.92).astype(np.float32)
    paper_age = (2025.0 - years_all.astype(np.float64)).astype(np.float32)

    auth_miss_all = np.concatenate(
        [
            train_df["is_author_missing"].to_numpy(dtype=np.float32),
            test_df["is_author_missing"].to_numpy(dtype=np.float32),
        ]
    )
    pos_hits_all = np.concatenate(
        [
            txt_dense_tr["txt_persona_pos_hits"].to_numpy(dtype=np.float32),
            txt_dense_te["txt_persona_pos_hits"].to_numpy(dtype=np.float32),
        ]
    )
    net_score_all = np.concatenate(
        [
            txt_dense_tr["txt_persona_net_score"].to_numpy(dtype=np.float32),
            txt_dense_te["txt_persona_net_score"].to_numpy(dtype=np.float32),
        ]
    )

    temp_unlab_all = pd.DataFrame(
        {
            "paper_age": paper_age,
            "blk_min_id": blk_min_id.astype(np.float32),
            "blk_max_id": blk_max_id.astype(np.float32),
            "blk_size": blk_size,
            "blk_span": blk_span.astype(np.float32),
            "blk_rel_pos": blk_rel_pos.astype(np.float32),
            "blk_dist_to_end": blk_dist_to_end.astype(np.float32),
            "blk_dist_to_start": blk_dist_to_start.astype(np.float32),
            "blk_is_tail_92": blk_is_tail_92,
            "inter_age_x_pos_hits": (paper_age * pos_hits_all).astype(np.float32),
            "inter_age_x_net_score": (paper_age * net_score_all).astype(np.float32),
            "inter_relpos_x_auth_miss": (blk_rel_pos.astype(np.float32) * auth_miss_all).astype(np.float32),
        },
        dtype=np.float32,
    )

    unlab_tr_parts = [
        doi_num_tr.reset_index(drop=True),
        txt_dense_tr.reset_index(drop=True),
        graph_unlab_tr.reset_index(drop=True),
        temp_unlab_all.iloc[:n_train].reset_index(drop=True),
    ]
    unlab_te_parts = [
        doi_num_te.reset_index(drop=True),
        txt_dense_te.reset_index(drop=True),
        graph_unlab_te.reset_index(drop=True),
        temp_unlab_all.iloc[n_train:].reset_index(drop=True),
    ]
    s2_unlab_cols = [
        str(c) for part in unlab_tr_parts for c in part.columns
    ]

    # Context for fast supervised OOF fold computation
    x_uni_tr, x_uni_te = _build_unified_sparse_matrix(
        train_df=train_df,
        test_df=test_df,
        text_artifacts=text_artifacts,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
    )

    cit_unlab_cols: list[str] = []
    abs_unlab_cols: list[str] = []
    emb_unlab_cols: list[str] = []
    cit_ctx: dict[str, Any] | None = None
    abs_ctx: dict[str, Any] | None = None
    emb_ctx: dict[str, Any] | None = None

    if include_session3:
        assert enrichment_df is not None
        struct_tr, struct_te, struct_names, tok_tr, tok_te, tok_names = (
            build_session3_itemset_matrices(
                train_df=train_df,
                test_df=test_df,
                doi_train_df=doi_train_df,
                doi_test_df=doi_test_df,
                enrichment_df=enrichment_df,
            )
        )
        cit_unlab_tr, cit_unlab_te, _, _, cit_ctx = prepare_citation_graph_context(
            train_df=train_df,
            test_df=test_df,
            enrichment_df=enrichment_df,
            cfg=cfg,
        )
        abs_unlab_tr, abs_unlab_te, _, _, abs_ctx = prepare_abstract_mining_context(
            train_df=train_df,
            test_df=test_df,
            enrichment_df=enrichment_df,
            cfg=cfg,
        )
        emb_unlab_tr, emb_unlab_te, emb_ctx = prepare_scientific_embeddings_context(
            train_df=train_df,
            test_df=test_df,
            cfg=cfg,
            profile=profile,
            enrichment_df=enrichment_df,
        )
        cit_unlab_cols = [str(c) for c in cit_unlab_tr.columns]
        abs_unlab_cols = [str(c) for c in abs_unlab_tr.columns]
        emb_unlab_cols = [str(c) for c in emb_unlab_tr.columns]

        unlab_tr_parts.extend(
            [
                cit_unlab_tr.reset_index(drop=True),
                abs_unlab_tr.reset_index(drop=True),
                emb_unlab_tr.reset_index(drop=True),
            ]
        )
        unlab_te_parts.extend(
            [
                cit_unlab_te.reset_index(drop=True),
                abs_unlab_te.reset_index(drop=True),
                emb_unlab_te.reset_index(drop=True),
            ]
        )
    else:
        struct_tr, struct_te, struct_names = _build_structural_item_matrix(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
        )
        tok_tr, tok_te, tok_names = _build_token_matrix(train_df, test_df)

    unlab_tr_df = pd.concat(unlab_tr_parts, axis=1)
    unlab_te_df = pd.concat(unlab_te_parts, axis=1)
    unlabeled_cols = [str(c) for c in unlab_tr_df.columns]
    X_unlabeled_tr = np.nan_to_num(unlab_tr_df.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X_unlabeled_te = np.nan_to_num(unlab_te_df.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    m_vals = [int(m) for m in cfg.te_m_values]
    graph_oof_cols = [
        "oof_graph_lp_p1",
        "oof_graph_lp_p2",
        "oof_graph_lp_p3",
        "oof_graph_lp_p4",
        "oof_graph_lp_p5",
        "oof_graph_lp_gain",
        "oof_graph_lp_worth",
        "oof_graph_dist_L5_min",
        "oof_graph_dist_L5_mean",
        "oof_graph_dist_L1_min",
        "oof_graph_dist_L1_mean",
        "oof_graph_dist_diff",
    ]
    for m in m_vals:
        graph_oof_cols.extend(
            [
                f"oof_graph_te_gain_m{m}_max",
                f"oof_graph_te_gain_m{m}_mean",
                f"oof_graph_te_gain_m{m}_first",
                f"oof_graph_te_gain_m{m}_last",
                f"oof_graph_te_worth_m{m}_max",
                f"oof_graph_te_worth_m{m}_mean",
                f"oof_graph_te_worth_m{m}_first",
                f"oof_graph_te_worth_m{m}_last",
            ]
        )
    graph_oof_cols.extend(
        [
            "oof_graph_te_av_gain_m10_max",
            "oof_graph_te_av_gain_m10_mean",
            "oof_graph_te_av_worth_m10_max",
            "oof_graph_te_av_worth_m10_mean",
        ]
    )

    local_nn_ks = [int(k) for k in cfg.local_nn_ks]
    temp_oof_cols = [
        "oof_te_vy_gain",
        "oof_te_vy_worth",
        "oof_te_svy_gain",
        "oof_te_svy_worth",
    ]
    for k in local_nn_ks:
        temp_oof_cols.extend(
            [
                f"oof_loc_idnn_gain_k{k}",
                f"oof_loc_idnn_worth_k{k}",
                f"oof_loc_idnn_shrunk_gain_k{k}",
                f"oof_loc_idnn_shrunk_worth_k{k}",
            ]
        )

    y_all_i32 = train_df["Label"].to_numpy(dtype=np.int32)
    y_all_i64 = y_all_i32.astype(np.int64)
    g_train_all = (y_all_i64 - 1.0) / 4.0
    wo_train_all = (y_all_i64 > 1).astype(np.float64)

    is_cav_all = np.concatenate(
        [doi_train_df["is_cav"].to_numpy(dtype=np.float32), doi_test_df["is_cav"].to_numpy(dtype=np.float32)]
    )
    is_lics_all = np.concatenate(
        [doi_train_df["is_lics"].to_numpy(dtype=np.float32), doi_test_df["is_lics"].to_numpy(dtype=np.float32)]
    )

    ctx: dict[str, Any] = {
        "cfg": cfg,
        "seed": int(seed),
        "n_train": n_train,
        "n_test": n_test,
        "x_l2_tr": text_artifacts["X_train_tfidf_l2"].tocsr(),
        "x_l2_te": text_artifacts["X_test_tfidf_l2"].tocsr(),
        "x_uni_tr": x_uni_tr,
        "x_uni_te": x_uni_te,
        "y_all": y_all_i32,
        "y_all_i64": y_all_i64,
        "g_train_all": g_train_all,
        "wo_train_all": wo_train_all,
        "venues_tr_all": np.asarray(venues_all_list[:n_train], dtype=object),
        "venues_te_all": np.asarray(venues_all_list[n_train:], dtype=object),
        "subvenues_tr_all": np.asarray(subvenues_all_list[:n_train], dtype=object),
        "subvenues_te_all": np.asarray(subvenues_all_list[n_train:], dtype=object),
        "venues_all_list": venues_all_list,
        "vys_all": vys_all,
        "svys_all": svys_all,
        "ids_all": ids_all,
        "knn_ks": [int(k) for k in cfg.knn_ks],
        "struct_tr": struct_tr,
        "struct_te": struct_te,
        "struct_names": struct_names,
        "tok_tr": tok_tr,
        "tok_te": tok_te,
        "tok_names": tok_names,
        "min_support": float(cfg.car_min_support),
        "min_lift": float(cfg.car_min_lift),
        "max_len": int(cfg.car_max_len),
        "top_terms": int(cfg.car_top_terms),
        "paper_author_indices": paper_author_indices,
        "n_authors": n_authors,
        "A_norm": A_norm,
        "adj": adj,
        "venue_year_te_m": float(cfg.venue_year_te_m),
        "local_nn_ks": local_nn_ks,
        "graph_oof_cols": graph_oof_cols,
        "temp_oof_cols": temp_oof_cols,
        "is_cav_all": is_cav_all,
        "is_lics_all": is_lics_all,
        "auth_miss_all": auth_miss_all,
        "dup_groups": build_duplicate_group_ids(train_df),
        "author_comp_ids": _compute_author_component_ids(train_df),
        "strata": _build_strata(train_df),
        "include_session3": bool(include_session3),
        "cit_ctx": cit_ctx,
        "abs_ctx": abs_ctx,
        "emb_ctx": emb_ctx,
        "view_groups_unlabeled": {
            "s2": s2_unlab_cols,
            "cit": cit_unlab_cols,
            "abs": abs_unlab_cols,
            "emb": emb_unlab_cols,
        },
    }

    return train_df, test_df, X_unlabeled_tr, X_unlabeled_te, unlabeled_cols, ctx


def _save_cache_npz(cache: dict[str, Any], path: Path) -> None:
    """Save nested OOF cache cleanly to compressed .npz without pickle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "layer": np.array([cache["layer"]]),
        "n_folds": np.array([cache["n_folds"]], dtype=np.int64),
        "w_lt713": np.array([cache["w_lt713"]], dtype=np.float64),
        "dup_weight": np.array([cache["dup_weight"]], dtype=np.float64),
        "X_unlabeled_tr": np.asarray(cache["X_unlabeled_tr"], dtype=np.float32),
        "X_unlabeled_te": np.asarray(cache["X_unlabeled_te"], dtype=np.float32),
        "unlabeled_cols": np.array(cache["unlabeled_cols"], dtype=str),
        "oof_cols": np.array(cache["oof_cols"], dtype=str),
    }
    for k, fold in enumerate(cache["folds"]):
        payload[f"repeat_idx_{k}"] = np.array([fold["repeat_idx"]], dtype=np.int64)
        payload[f"fold_idx_{k}"] = np.array([fold["fold_idx"]], dtype=np.int64)
        payload[f"train_idx_{k}"] = np.asarray(fold["train_idx"], dtype=np.int64)
        payload[f"val_idx_{k}"] = np.asarray(fold["val_idx"], dtype=np.int64)
        payload[f"train_weights_{k}"] = np.asarray(fold["train_weights"], dtype=np.float32)
        payload[f"X_tr_oof_{k}"] = np.asarray(fold["X_tr_oof"], dtype=np.float32)
        payload[f"X_va_oof_{k}"] = np.asarray(fold["X_va_oof"], dtype=np.float32)
        payload[f"X_te_oof_{k}"] = np.asarray(fold["X_te_oof"], dtype=np.float32)
    np.savez_compressed(path, **payload)


def _load_cache_npz(path: Path) -> dict[str, Any]:
    """Load nested OOF cache from compressed .npz without pickle."""
    with np.load(path, allow_pickle=False) as zf:
        layer = str(zf["layer"][0])
        n_folds = int(zf["n_folds"][0])
        w_lt713 = float(zf["w_lt713"][0])
        dup_weight = float(zf["dup_weight"][0])
        X_unlabeled_tr = zf["X_unlabeled_tr"].astype(np.float32)
        X_unlabeled_te = zf["X_unlabeled_te"].astype(np.float32)
        unlabeled_cols = [str(c) for c in zf["unlabeled_cols"].tolist()]
        oof_cols = [str(c) for c in zf["oof_cols"].tolist()]
        folds: list[dict[str, Any]] = []
        splits: list[FoldSplit] = []
        for k in range(n_folds):
            rep = int(zf[f"repeat_idx_{k}"][0])
            fld = int(zf[f"fold_idx_{k}"][0])
            tr_idx = zf[f"train_idx_{k}"].astype(np.int64)
            va_idx = zf[f"val_idx_{k}"].astype(np.int64)
            tr_w = zf[f"train_weights_{k}"].astype(np.float32)
            folds.append(
                {
                    "fold_k": k,
                    "repeat_idx": rep,
                    "fold_idx": fld,
                    "train_idx": tr_idx,
                    "val_idx": va_idx,
                    "train_weights": tr_w,
                    "X_tr_oof": zf[f"X_tr_oof_{k}"].astype(np.float32),
                    "X_va_oof": zf[f"X_va_oof_{k}"].astype(np.float32),
                    "X_te_oof": zf[f"X_te_oof_{k}"].astype(np.float32),
                }
            )
            splits.append(
                FoldSplit(
                    repeat_idx=rep,
                    fold_idx=fld,
                    train_idx=tr_idx,
                    val_idx=va_idx,
                    train_weights=tr_w,
                )
            )
    return {
        "layer": layer,
        "n_folds": n_folds,
        "w_lt713": w_lt713,
        "dup_weight": dup_weight,
        "cache_path": str(path),
        "X_unlabeled_tr": X_unlabeled_tr,
        "X_unlabeled_te": X_unlabeled_te,
        "unlabeled_cols": unlabeled_cols,
        "oof_cols": oof_cols,
        "feature_names": unlabeled_cols + oof_cols,
        "folds": folds,
        "splits": splits,
    }


def _build_cache_from_context(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    w_lt713: float,
    dup_weight: float,
    layer: str,
    cache_path: Path,
    include_session3: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build nested OOF cache for Session 2 or Session 3 and persist to disk."""
    seed = int(getattr(cfg, "seed", 42))
    train_df, _test_df, X_unlabeled_tr, X_unlabeled_te, unlabeled_cols, ctx = (
        _prepare_unlabeled_and_context(
            cfg,
            seed=seed,
            include_session3=include_session3,
            profile=profile,
        )
    )

    if layer == "layer1":
        splits = build_layer1_splits(
            train_df,
            n_splits=int(cfg.n_splits),
            n_repeats=int(cfg.n_repeats),
            seed=seed,
            w_lt713=float(w_lt713),
            id_threshold=int(cfg.id_threshold),
        )
    else:
        splits = build_layer2_author_group_splits(
            train_df,
            n_splits=int(cfg.n_splits),
            seed=seed,
            w_lt713=float(w_lt713),
            id_threshold=int(cfg.id_threshold),
        )

    n_jobs = min(int(profile.n_jobs), 8, len(splits))
    if n_jobs > 1:
        try:
            fold_results = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_process_one_outer_fold)(k, sp, layer, float(dup_weight), ctx)
                for k, sp in enumerate(splits)
            )
        except Exception as exc:
            _LOGGER.warning("Parallel nested OOF build failed (%s); falling back sequential.", exc)
            fold_results = [
                _process_one_outer_fold(k, sp, layer, float(dup_weight), ctx)
                for k, sp in enumerate(splits)
            ]
    else:
        fold_results = [
            _process_one_outer_fold(k, sp, layer, float(dup_weight), ctx)
            for k, sp in enumerate(splits)
        ]

    fold_results.sort(key=lambda d: int(d["fold_k"]))
    oof_cols = list(fold_results[0]["oof_cols"])

    folds_clean: list[dict[str, Any]] = []
    splits_clean: list[FoldSplit] = []
    for fr in fold_results:
        folds_clean.append(
            {
                "fold_k": fr["fold_k"],
                "repeat_idx": fr["repeat_idx"],
                "fold_idx": fr["fold_idx"],
                "train_idx": fr["train_idx"],
                "val_idx": fr["val_idx"],
                "train_weights": fr["train_weights"],
                "X_tr_oof": fr["X_tr_oof"],
                "X_va_oof": fr["X_va_oof"],
                "X_te_oof": fr["X_te_oof"],
            }
        )
        splits_clean.append(
            FoldSplit(
                repeat_idx=fr["repeat_idx"],
                fold_idx=fr["fold_idx"],
                train_idx=fr["train_idx"],
                val_idx=fr["val_idx"],
                train_weights=fr["train_weights"],
            )
        )

    cache = {
        "layer": layer,
        "n_folds": len(folds_clean),
        "w_lt713": float(w_lt713),
        "dup_weight": float(dup_weight),
        "cache_path": str(cache_path),
        "X_unlabeled_tr": X_unlabeled_tr,
        "X_unlabeled_te": X_unlabeled_te,
        "unlabeled_cols": unlabeled_cols,
        "oof_cols": oof_cols,
        "feature_names": unlabeled_cols + oof_cols,
        "folds": folds_clean,
        "splits": splits_clean,
    }
    _save_cache_npz(cache, cache_path)
    return cache, ctx


def _build_session3_feature_views(
    feature_names: list[str],
    cfg: ProjectConfig,
    view_groups_unlabeled: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Partition all Session 3 dense feature columns into explicit Feature Views."""
    car_set = set(_CAR_COLUMNS)

    if view_groups_unlabeled is not None:
        s2_unlab_set = set(view_groups_unlabeled.get("s2", []))
        cit_unlab_set = set(view_groups_unlabeled.get("cit", []))
        abs_unlab_set = set(view_groups_unlabeled.get("abs", []))
        emb_unlab_set = set(view_groups_unlabeled.get("emb", []))
    else:
        s2_unlab_set = set()
        cit_unlab_set = set()
        abs_unlab_set = set()
        emb_unlab_set = set()

    view_metadata_graph: list[str] = []
    view_abstract_text: list[str] = []
    view_citations: list[str] = []
    view_embeddings_oof: list[str] = []

    for col in feature_names:
        if col in car_set or col.startswith("oof_abs_") or col in abs_unlab_set or col.startswith("abs_"):
            view_abstract_text.append(col)
        elif col.startswith("oof_cit_") or col in cit_unlab_set or col.startswith("cit_"):
            view_citations.append(col)
        elif col.startswith("oof_emb_") or col in emb_unlab_set or col.startswith("emb_"):
            view_embeddings_oof.append(col)
        elif col in s2_unlab_set or not col.startswith(("oof_cit_", "oof_abs_", "oof_emb_")):
            view_metadata_graph.append(col)
        else:
            view_metadata_graph.append(col)

    s3 = _load_session3_settings(cfg)
    root = cfg.project_root
    emb_dir = Path(s3["embeddings_dir"])
    try:
        emb_rel = emb_dir.relative_to(root).as_posix()
    except ValueError:
        emb_rel = emb_dir.as_posix()

    view_embeddings_raw = {
        "specter2": f"{emb_rel}/specter2.npz",
        "bge_large": f"{emb_rel}/bge_large.npz",
        "scibert": f"{emb_rel}/scibert.npz",
        "manifest": f"{emb_rel}/manifest.json",
    }

    view_compact_dense = [
        col
        for col in feature_names
        if not any(sub in col for sub in _COMPACT_EXCLUDE_SUBSTRS)
    ]

    return {
        "view_metadata_graph": view_metadata_graph,
        "view_abstract_text": view_abstract_text,
        "view_citations": view_citations,
        "view_embeddings_oof": view_embeddings_oof,
        "view_compact_dense": view_compact_dense,
        "view_all_dense": list(feature_names),
        "view_embeddings_raw": view_embeddings_raw,
        "counts": {
            "view_metadata_graph": len(view_metadata_graph),
            "view_abstract_text": len(view_abstract_text),
            "view_citations": len(view_citations),
            "view_embeddings_oof": len(view_embeddings_oof),
            "view_compact_dense": len(view_compact_dense),
            "view_all_dense": len(feature_names),
        },
    }


def _save_session3_feature_views(views: dict[str, Any], cfg: ProjectConfig) -> Path:
    """Persist Session 3 feature_views.json under artifacts_s3_dir."""
    s3 = _load_session3_settings(cfg)
    s3_dir = Path(s3["artifacts_s3_dir"])
    s3_dir.mkdir(parents=True, exist_ok=True)
    views_path = s3_dir / "feature_views.json"
    views_path.write_text(json.dumps(views, indent=2), encoding="utf-8")
    return views_path


def load_session3_feature_views(cfg: ProjectConfig | None = None) -> dict[str, Any]:
    """Load Session 3 feature_views.json for view-diverse modeling."""
    s3 = _load_session3_settings(cfg)
    views_path = Path(s3["artifacts_s3_dir"]) / "feature_views.json"
    if not views_path.exists():
        raise FileNotFoundError(
            f"Session 3 feature_views.json not found at {views_path}. "
            "Run build_or_load_session3_nested_oof_cache first."
        )
    return json.loads(views_path.read_text(encoding="utf-8"))


def build_or_load_nested_oof_cache(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    w_lt713: float = 0.5,
    dup_weight: float = 1.0,
    layer: str = "layer1",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load the zero-leakage nested OOF dense feature cache for layer1 or layer2."""
    if layer not in {"layer1", "layer2"}:
        raise ValueError(f"Unsupported layer '{layer}'; expected 'layer1' or 'layer2'.")

    active_profile = profile or detect_hardware_profile()
    s2 = load_session2_settings(cfg)
    cache_path = s2["artifacts_s2_dir"] / f"nested_oof_{layer}_w{w_lt713}_d{dup_weight}.npz"

    if cache_path.exists() and not force_rebuild:
        _LOGGER.info("Loading cached nested OOF features from %s", cache_path)
        return _load_cache_npz(cache_path)

    cache, _ = _build_cache_from_context(
        cfg=cfg,
        profile=active_profile,
        w_lt713=w_lt713,
        dup_weight=dup_weight,
        layer=layer,
        cache_path=cache_path,
        include_session3=False,
    )
    return cache


def build_or_load_session3_nested_oof_cache(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    w_lt713: float = 0.75,
    dup_weight: float = 0.5,
    layer: str = "layer1",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load the Session 3 9-pillar nested OOF dense cache and feature_views.json."""
    if layer not in {"layer1", "layer2"}:
        raise ValueError(f"Unsupported layer '{layer}'; expected 'layer1' or 'layer2'.")

    active_profile = profile or detect_hardware_profile()
    s3 = _load_session3_settings(cfg)
    s3_dir = Path(s3["artifacts_s3_dir"])
    cache_path = s3_dir / f"nested_oof_s3_{layer}_w{w_lt713}_d{dup_weight}.npz"
    views_path = s3_dir / "feature_views.json"

    if cache_path.exists() and not force_rebuild:
        _LOGGER.info("Loading cached Session 3 nested OOF features from %s", cache_path)
        cache = _load_cache_npz(cache_path)
        if not views_path.exists():
            views = _build_session3_feature_views(cache["feature_names"], cfg=cfg)
            _save_session3_feature_views(views, cfg=cfg)
        return cache

    cache, ctx = _build_cache_from_context(
        cfg=cfg,
        profile=active_profile,
        w_lt713=w_lt713,
        dup_weight=dup_weight,
        layer=layer,
        cache_path=cache_path,
        include_session3=True,
    )
    views = _build_session3_feature_views(
        cache["feature_names"],
        cfg=cfg,
        view_groups_unlabeled=ctx.get("view_groups_unlabeled"),
    )
    _save_session3_feature_views(views, cfg=cfg)
    return cache


def get_fold_dense_matrices(
    cache: dict[str, Any],
    fold_k: int,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return leak-free (X_tr, X_va, X_te, feature_names) for outer fold fold_k."""
    fold = cache["folds"][int(fold_k)]
    tr_idx = fold["train_idx"]
    va_idx = fold["val_idx"]

    X_tr = np.hstack([cache["X_unlabeled_tr"][tr_idx], fold["X_tr_oof"]]).astype(np.float32)
    X_va = np.hstack([cache["X_unlabeled_tr"][va_idx], fold["X_va_oof"]]).astype(np.float32)
    X_te = np.hstack([cache["X_unlabeled_te"], fold["X_te_oof"]]).astype(np.float32)
    feat_names = list(cache["feature_names"])

    if feature_mask is not None:
        if len(feature_mask) == 0:
            sel_idx = np.empty(0, dtype=np.int64)
        elif isinstance(feature_mask, (list, tuple)) and isinstance(feature_mask[0], str):
            name_to_idx = {n: i for i, n in enumerate(feat_names)}
            sel_idx = np.array([name_to_idx[n] for n in feature_mask if n in name_to_idx], dtype=np.int64)
        else:
            mask_arr = np.asarray(feature_mask)
            if mask_arr.dtype == bool:
                sel_idx = np.flatnonzero(mask_arr)
            else:
                sel_idx = mask_arr.astype(np.int64)
        X_tr = X_tr[:, sel_idx]
        X_va = X_va[:, sel_idx]
        X_te = X_te[:, sel_idx]
        feat_names = [feat_names[int(i)] for i in sel_idx]

    return X_tr, X_va, X_te, feat_names

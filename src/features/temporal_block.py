"""Temporal, block-position, local id-NN, and targeted 2nd-order interaction features.

Computes:
1. Unlabeled within-(venue, year) ID block geometry across train + test.
2. Strictly OOF smoothed target encodings for (venue, year) and (sub_venue, year).
3. Strictly OOF local id-nearest-neighbor predictors inside (venue, year) with
   per-venue empirical Bayesian shrinkage estimated via leave-one-out on train_idx
   (zero hardcoded venue weights).
4. Targeted 2nd-order interactions combining age, block position, persona scores,
   OOF linear meta-predictions, venue flags, and missing-author indicators.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.optimization.cv_splitter import FoldSplit
    from src.utils.config import ProjectConfig


def _compute_local_idnn_raw(
    query_ids: np.ndarray,
    query_vys: list[tuple[str, int]],
    tr_by_vy: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    fallback_g: dict[tuple[str, int], float],
    fallback_wo: dict[tuple[str, int], float],
    global_prior_g: float,
    global_prior_wo: float,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict local id-NN gain and worth for arbitrary query rows."""
    n_q = len(query_ids)
    pred_g = np.empty(n_q, dtype=np.float64)
    pred_wo = np.empty(n_q, dtype=np.float64)

    for i in range(n_q):
        vy = query_vys[i]
        pool = tr_by_vy.get(vy)
        if pool is None or len(pool[0]) == 0:
            pred_g[i] = fallback_g.get(vy, global_prior_g)
            pred_wo[i] = fallback_wo.get(vy, global_prior_wo)
            continue

        tr_ids, tr_g, tr_wo, tr_w = pool
        dists = np.abs(tr_ids - query_ids[i])
        m = len(tr_ids)
        if m > k:
            sel = np.argpartition(dists, kth=k - 1)[:k]
        else:
            sel = np.arange(m, dtype=np.int64)

        weights = tr_w[sel] / (dists[sel] + 1.0)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            pred_g[i] = fallback_g.get(vy, global_prior_g)
            pred_wo[i] = fallback_wo.get(vy, global_prior_wo)
        else:
            pred_g[i] = float(np.sum(weights * tr_g[sel]) / w_sum)
            pred_wo[i] = float(np.sum(weights * tr_wo[sel]) / w_sum)

    return pred_g, pred_wo


def _compute_loo_idnn_and_shrinkage(
    train_idx: np.ndarray,
    train_weights: np.ndarray,
    ids_all: np.ndarray,
    venues_all: list[str],
    vys_all: list[tuple[str, int]],
    g_train_all: np.ndarray,
    wo_train_all: np.ndarray,
    tr_by_vy: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    te_vy_g: dict[tuple[str, int], float],
    te_vy_wo: dict[tuple[str, int], float],
    global_prior_g: float,
    global_prior_wo: float,
    k: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Estimate per-venue empirical Bayesian shrinkage via LOO inside train_idx."""
    # Group train positions by (venue, year) so each sample can exclude itself cleanly
    pos_by_vy: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
    for pos, p_idx in enumerate(train_idx):
        pos_by_vy[vys_all[int(p_idx)]].append(pos)

    n_tr = len(train_idx)
    loo_g = np.empty(n_tr, dtype=np.float64)
    loo_wo = np.empty(n_tr, dtype=np.float64)
    base_g = np.empty(n_tr, dtype=np.float64)
    base_wo = np.empty(n_tr, dtype=np.float64)

    for vy, pos_list in pos_by_vy.items():
        fb_g = te_vy_g.get(vy, global_prior_g)
        fb_wo = te_vy_wo.get(vy, global_prior_wo)
        tr_ids, tr_g, tr_wo, tr_w = tr_by_vy[vy]
        m = len(tr_ids)

        if m <= 1:
            for pos in pos_list:
                loo_g[pos] = fb_g
                loo_wo[pos] = fb_wo
                base_g[pos] = fb_g
                base_wo[pos] = fb_wo
            continue

        for local_i, pos in enumerate(pos_list):
            q_id = tr_ids[local_i]
            dists = np.abs(tr_ids - q_id)
            dists[local_i] = np.inf  # Exclude self from LOO neighborhood

            eff_k = min(k, m - 1)
            if m - 1 > eff_k:
                sel = np.argpartition(dists, kth=eff_k - 1)[:eff_k]
            else:
                sel = np.array([j for j in range(m) if j != local_i], dtype=np.int64)

            weights = tr_w[sel] / (dists[sel] + 1.0)
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-12:
                loo_g[pos] = fb_g
                loo_wo[pos] = fb_wo
            else:
                loo_g[pos] = float(np.sum(weights * tr_g[sel]) / w_sum)
                loo_wo[pos] = float(np.sum(weights * tr_wo[sel]) / w_sum)
            base_g[pos] = fb_g
            base_wo[pos] = fb_wo

    y_tr_g = g_train_all[train_idx]
    y_tr_wo = wo_train_all[train_idx]
    w_tr = train_weights.astype(np.float64)

    # Fit per-venue shrinkage lambda_v = clip(cov(loo - base, y - base) / (var(loo - base) + reg), 0, 1)
    venue_pos: defaultdict[str, list[int]] = defaultdict(list)
    for pos, p_idx in enumerate(train_idx):
        venue_pos[venues_all[int(p_idx)]].append(pos)

    lambda_g: dict[str, float] = {}
    lambda_wo: dict[str, float] = {}
    for ven, plist in venue_pos.items():
        idx_arr = np.asarray(plist, dtype=np.int64)
        wv = w_tr[idx_arr]

        dg_pred = loo_g[idx_arr] - base_g[idx_arr]
        dg_true = y_tr_g[idx_arr] - base_g[idx_arr]
        num_g = float(np.sum(wv * dg_pred * dg_true))
        den_g = float(np.sum(wv * dg_pred * dg_pred))
        lambda_g[ven] = float(np.clip(num_g / (den_g + 0.5), 0.0, 1.0))

        dw_pred = loo_wo[idx_arr] - base_wo[idx_arr]
        dw_true = y_tr_wo[idx_arr] - base_wo[idx_arr]
        num_wo = float(np.sum(wv * dw_pred * dw_true))
        den_wo = float(np.sum(wv * dw_pred * dw_pred))
        lambda_wo[ven] = float(np.clip(num_wo / (den_wo + 0.5), 0.0, 1.0))

    return lambda_g, lambda_wo


def _compute_fold_temporal_oof(
    train_idx: np.ndarray,
    train_weights: np.ndarray,
    eval_indices: list[int],
    ids_all: np.ndarray,
    venues_all: list[str],
    vys_all: list[tuple[str, int]],
    svys_all: list[tuple[str, int]],
    g_train_all: np.ndarray,
    wo_train_all: np.ndarray,
    te_m: float,
    local_nn_ks: list[int],
) -> np.ndarray:
    """Compute OOF TE and local id-NN features strictly from ``train_idx``."""
    y_tr_g = g_train_all[train_idx]
    y_tr_wo = wo_train_all[train_idx]
    w_tr = train_weights.astype(np.float64)
    w_sum = float(np.sum(w_tr)) if len(w_tr) > 0 else 1.0

    global_prior_g = float(np.sum(w_tr * y_tr_g) / w_sum)
    global_prior_wo = float(np.sum(w_tr * y_tr_wo) / w_sum)

    # Smoothed TE accumulators for (venue, year) and (sub_venue, year)
    vy_w: defaultdict[tuple[str, int], float] = defaultdict(float)
    vy_g: defaultdict[tuple[str, int], float] = defaultdict(float)
    vy_wo: defaultdict[tuple[str, int], float] = defaultdict(float)

    svy_w: defaultdict[tuple[str, int], float] = defaultdict(float)
    svy_g: defaultdict[tuple[str, int], float] = defaultdict(float)
    svy_wo: defaultdict[tuple[str, int], float] = defaultdict(float)

    # Pools for local id-NN inside (venue, year)
    vy_pool_ids: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    vy_pool_g: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    vy_pool_wo: defaultdict[tuple[str, int], list[float]] = defaultdict(list)
    vy_pool_w: defaultdict[tuple[str, int], list[float]] = defaultdict(list)

    for pos, p_idx in enumerate(train_idx):
        pi = int(p_idx)
        wt = float(w_tr[pos])
        gv = float(y_tr_g[pos])
        wov = float(y_tr_wo[pos])
        vy = vys_all[pi]
        svy = svys_all[pi]

        vy_w[vy] += wt
        vy_g[vy] += wt * gv
        vy_wo[vy] += wt * wov

        svy_w[svy] += wt
        svy_g[svy] += wt * gv
        svy_wo[svy] += wt * wov

        vy_pool_ids[vy].append(float(ids_all[pi]))
        vy_pool_g[vy].append(gv)
        vy_pool_wo[vy].append(wov)
        vy_pool_w[vy].append(wt)

    all_vys = set(vys_all)
    te_vy_g = {
        vy: (vy_g[vy] + te_m * global_prior_g) / (vy_w[vy] + te_m) for vy in all_vys
    }
    te_vy_wo = {
        vy: (vy_wo[vy] + te_m * global_prior_wo) / (vy_w[vy] + te_m) for vy in all_vys
    }

    all_svys = set(svys_all)
    te_svy_g = {
        svy: (svy_g[svy] + te_m * global_prior_g) / (svy_w[svy] + te_m) for svy in all_svys
    }
    te_svy_wo = {
        svy: (svy_wo[svy] + te_m * global_prior_wo) / (svy_w[svy] + te_m) for svy in all_svys
    }

    tr_by_vy: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {
        vy: (
            np.asarray(vy_pool_ids[vy], dtype=np.float64),
            np.asarray(vy_pool_g[vy], dtype=np.float64),
            np.asarray(vy_pool_wo[vy], dtype=np.float64),
            np.asarray(vy_pool_w[vy], dtype=np.float64),
        )
        for vy in vy_pool_ids
    }

    n_ev = len(eval_indices)
    ev_ids = np.asarray([float(ids_all[i]) for i in eval_indices], dtype=np.float64)
    ev_vys = [vys_all[i] for i in eval_indices]
    ev_svys = [svys_all[i] for i in eval_indices]
    ev_vens = [venues_all[i] for i in eval_indices]

    cols_out: list[np.ndarray] = [
        np.asarray([te_vy_g.get(vy, global_prior_g) for vy in ev_vys], dtype=np.float64),
        np.asarray([te_vy_wo.get(vy, global_prior_wo) for vy in ev_vys], dtype=np.float64),
        np.asarray([te_svy_g.get(svy, global_prior_g) for svy in ev_svys], dtype=np.float64),
        np.asarray([te_svy_wo.get(svy, global_prior_wo) for svy in ev_svys], dtype=np.float64),
    ]

    base_ev_g = cols_out[0]
    base_ev_wo = cols_out[1]

    for k in local_nn_ks:
        raw_g, raw_wo = _compute_local_idnn_raw(
            query_ids=ev_ids,
            query_vys=ev_vys,
            tr_by_vy=tr_by_vy,
            fallback_g=te_vy_g,
            fallback_wo=te_vy_wo,
            global_prior_g=global_prior_g,
            global_prior_wo=global_prior_wo,
            k=k,
        )
        lambda_g, lambda_wo = _compute_loo_idnn_and_shrinkage(
            train_idx=train_idx,
            train_weights=train_weights,
            ids_all=ids_all,
            venues_all=venues_all,
            vys_all=vys_all,
            g_train_all=g_train_all,
            wo_train_all=wo_train_all,
            tr_by_vy=tr_by_vy,
            te_vy_g=te_vy_g,
            te_vy_wo=te_vy_wo,
            global_prior_g=global_prior_g,
            global_prior_wo=global_prior_wo,
            k=k,
        )
        shrunk_g = np.empty(n_ev, dtype=np.float64)
        shrunk_wo = np.empty(n_ev, dtype=np.float64)
        for i in range(n_ev):
            ven = ev_vens[i]
            lg = lambda_g.get(ven, 0.0)
            lwo = lambda_wo.get(ven, 0.0)
            shrunk_g[i] = base_ev_g[i] + lg * (raw_g[i] - base_ev_g[i])
            shrunk_wo[i] = base_ev_wo[i] + lwo * (raw_wo[i] - base_ev_wo[i])

        cols_out.extend([raw_g, raw_wo, shrunk_g, shrunk_wo])

    return np.column_stack(cols_out)


def build_temporal_block_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    text_train_df: pd.DataFrame,
    text_test_df: pd.DataFrame,
    oof_text_train_df: pd.DataFrame,
    oof_text_test_df: pd.DataFrame,
    splits: list[FoldSplit],
    lt713_splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build temporal, block-position, OOF local id-NN, and interaction features.

    Parameters
    ----------
    train_df, test_df : pd.DataFrame
        Cleaned train and test dataframes.
    doi_train_df, doi_test_df : pd.DataFrame
        Output dataframes from ``build_doi_forensic_features``.
    text_train_df, text_test_df : pd.DataFrame
        Dense text feature dataframes from ``build_transductive_text_features``.
    oof_text_train_df, oof_text_test_df : pd.DataFrame
        OOF linear/k-NN text meta features from ``build_oof_text_meta_features``.
    splits : list[FoldSplit]
        Layer-1 repeated CV splits for ``id >= id_threshold``.
    lt713_splits : list[tuple[np.ndarray, np.ndarray]]
        Internal CV splits strictly within ``id < id_threshold``.
    cfg : ProjectConfig
        Project configuration.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(temporal_train_df, temporal_test_df)`` with all columns as ``float32``
        and zero NaN/Inf.
    """
    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    ids_all = np.concatenate(
        [train_df["id"].to_numpy(dtype=np.float64), test_df["id"].to_numpy(dtype=np.float64)]
    )
    years_all = np.concatenate(
        [train_df["year"].to_numpy(dtype=np.int64), test_df["year"].to_numpy(dtype=np.int64)]
    )
    venues_all = (
        train_df["venue"].astype(str).str.strip().str.lower().tolist()
        + test_df["venue"].astype(str).str.strip().str.lower().tolist()
    )
    sub_venues_all = (
        doi_train_df["sub_venue"].astype(str).str.strip().str.lower().tolist()
        + doi_test_df["sub_venue"].astype(str).str.strip().str.lower().tolist()
    )

    vys_all = [(venues_all[i], int(years_all[i])) for i in range(n_total)]
    svys_all = [(sub_venues_all[i], int(years_all[i])) for i in range(n_total)]

    # 1. Unlabeled temporal & (venue, year) block geometry across all 3,090 rows
    block_df = pd.DataFrame({"id": ids_all, "venue": venues_all, "year": years_all})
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

    unlabeled_all = pd.DataFrame(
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
        }
    )

    # 2. Strictly OOF (venue, year) & (sub_venue, year) TE + local id-NN
    y_train_all = train_df["Label"].to_numpy(dtype=np.int64)
    g_train_all = (y_train_all - 1.0) / 4.0
    wo_train_all = (y_train_all > 1).astype(np.float64)

    te_m = float(cfg.venue_year_te_m)
    local_nn_ks = [int(k) for k in cfg.local_nn_ks]

    oof_cols = [
        "oof_te_vy_gain",
        "oof_te_vy_worth",
        "oof_te_svy_gain",
        "oof_te_svy_worth",
    ]
    for k in local_nn_ks:
        oof_cols.extend(
            [
                f"oof_loc_idnn_gain_k{k}",
                f"oof_loc_idnn_worth_k{k}",
                f"oof_loc_idnn_shrunk_gain_k{k}",
                f"oof_loc_idnn_shrunk_worth_k{k}",
            ]
        )

    n_oof_cols = len(oof_cols)
    oof_sum = np.zeros((n_train, n_oof_cols), dtype=np.float64)
    oof_cnt = np.zeros(n_train, dtype=np.float64)
    test_sum = np.zeros((n_test, n_oof_cols), dtype=np.float64)
    test_indices = list(range(n_train, n_total))

    for sp in splits:
        val_list = [int(i) for i in sp.val_idx]
        eval_indices = val_list + test_indices
        preds = _compute_fold_temporal_oof(
            train_idx=sp.train_idx,
            train_weights=sp.train_weights,
            eval_indices=eval_indices,
            ids_all=ids_all,
            venues_all=venues_all,
            vys_all=vys_all,
            svys_all=svys_all,
            g_train_all=g_train_all,
            wo_train_all=wo_train_all,
            te_m=te_m,
            local_nn_ks=local_nn_ks,
        )
        n_val = len(val_list)
        oof_sum[sp.val_idx] += preds[:n_val]
        oof_cnt[sp.val_idx] += 1.0
        test_sum += preds[n_val:]

    for tr_idx, va_idx in lt713_splits:
        w_lt = np.ones(len(tr_idx), dtype=np.float64)
        preds = _compute_fold_temporal_oof(
            train_idx=tr_idx,
            train_weights=w_lt,
            eval_indices=[int(i) for i in va_idx],
            ids_all=ids_all,
            venues_all=venues_all,
            vys_all=vys_all,
            svys_all=svys_all,
            g_train_all=g_train_all,
            wo_train_all=wo_train_all,
            te_m=te_m,
            local_nn_ks=local_nn_ks,
        )
        oof_sum[va_idx] += preds
        oof_cnt[va_idx] += 1.0

    safe_cnt = np.where(oof_cnt > 0.0, oof_cnt, 1.0)[:, None]
    oof_train_df = pd.DataFrame(
        oof_sum / safe_cnt, columns=oof_cols, index=train_df.index, dtype=np.float32
    )
    oof_test_df = pd.DataFrame(
        test_sum / max(1, len(splits)), columns=oof_cols, index=test_df.index, dtype=np.float32
    )

    unlabeled_train_df = unlabeled_all.iloc[:n_train].copy()
    unlabeled_test_df = unlabeled_all.iloc[n_train:].copy()
    unlabeled_train_df.index = train_df.index
    unlabeled_test_df.index = test_df.index

    # 3. Targeted 2nd-order interactions
    def _build_interactions(
        base_df: pd.DataFrame,
        unlab_df: pd.DataFrame,
        doi_df: pd.DataFrame,
        txt_df: pd.DataFrame,
        oof_txt_df: pd.DataFrame,
    ) -> pd.DataFrame:
        age = unlab_df["paper_age"].to_numpy(dtype=np.float32)
        rel_pos = unlab_df["blk_rel_pos"].to_numpy(dtype=np.float32)
        pos_hits = txt_df["txt_persona_pos_hits"].to_numpy(dtype=np.float32)
        net_score = txt_df["txt_persona_net_score"].to_numpy(dtype=np.float32)
        ridge_g = oof_txt_df["oof_lin_ridge_gain"].to_numpy(dtype=np.float32)
        logreg_wo = oof_txt_df["oof_lin_logreg_worth"].to_numpy(dtype=np.float32)
        is_cav = doi_df["is_cav"].to_numpy(dtype=np.float32)
        is_lics = doi_df["is_lics"].to_numpy(dtype=np.float32)
        auth_miss = base_df["is_author_missing"].to_numpy(dtype=np.float32)

        return pd.DataFrame(
            {
                "inter_age_x_pos_hits": (age * pos_hits).astype(np.float32),
                "inter_age_x_net_score": (age * net_score).astype(np.float32),
                "inter_oof_gain_x_cav": (ridge_g * is_cav).astype(np.float32),
                "inter_oof_gain_x_lics": (ridge_g * is_lics).astype(np.float32),
                "inter_oof_worth_x_auth_miss": (logreg_wo * auth_miss).astype(np.float32),
                "inter_relpos_x_auth_miss": (rel_pos * auth_miss).astype(np.float32),
            },
            index=base_df.index,
            dtype=np.float32,
        )

    inter_train_df = _build_interactions(
        train_df, unlabeled_train_df, doi_train_df, text_train_df, oof_text_train_df
    )
    inter_test_df = _build_interactions(
        test_df, unlabeled_test_df, doi_test_df, text_test_df, oof_text_test_df
    )

    temporal_train_df = pd.concat([unlabeled_train_df, oof_train_df, inter_train_df], axis=1)
    temporal_test_df = pd.concat([unlabeled_test_df, oof_test_df, inter_test_df], axis=1)

    for df_part in (temporal_train_df, temporal_test_df):
        for col in df_part.columns:
            arr = df_part[col].to_numpy(dtype=np.float32)
            df_part[col] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return temporal_train_df, temporal_test_df

"""Co-authorship transductive graph topology and strictly OOF supervised graph signals.

Builds an unlabeled weighted co-authorship graph across train + test papers
(excluding empty author strings) and computes:
1. Paper-level author structural indicators & frequency statistics.
2. Unlabeled author graph topology (PageRank, degree centrality, weighted degree,
   k-core number, connected component size, Louvain community size).
3. Strictly out-of-fold (OOF) supervised signals per CV fold:
   - Bipartite Paper-Author damped label propagation (6 iterations, alpha=0.6)
   - Multi-source BFS shortest-path distances to L5 and L1 anchor authors
   - Empirical-Bayes smoothed author & author-x-venue target encodings
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import bmat, csr_matrix, diags

from src.utils.io_cleaner import canonicalize_author, parse_authors_column

if TYPE_CHECKING:
    from src.optimization.cv_splitter import FoldSplit
    from src.utils.config import ProjectConfig

_UNREACHABLE_DIST = 99.0


def _clean_author_list(raw: Any) -> list[str]:
    """Return non-empty canonical author strings preserving order."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            s = item.strip()
            if s and s not in seen:
                seen.add(s)
                out.append(s)
    return out


def merge_recovered_authors_series(df: pd.DataFrame, enr_split: pd.DataFrame) -> pd.Series:
    """Combine raw canonical authors and enrichment-recovered authors without mutating is_author_missing_raw."""
    if len(df) == 0:
        return pd.Series([], index=df.index, dtype=object)

    if len(enr_split) != len(df):
        if "id" in df.columns and "id" in enr_split.columns and enr_split["id"].is_unique:
            enr_aligned = enr_split.set_index("id", drop=False).loc[df["id"].to_numpy()].reset_index(drop=True)
        else:
            raise ValueError(f"Length mismatch between df ({len(df)}) and enr_split ({len(enr_split)}).")
    else:
        if "row_idx" in enr_split.columns:
            enr_aligned = enr_split.sort_values("row_idx").reset_index(drop=True)
        else:
            enr_aligned = enr_split.reset_index(drop=True)

    if "canonical_authors" in df.columns:
        raw_lists = [_clean_author_list(a) for a in df["canonical_authors"].tolist()]
    elif "authors" in df.columns:
        raw_lists = [parse_authors_column(a) for a in df["authors"].tolist()]
    else:
        raw_lists = [[] for _ in range(len(df))]

    rec_col = enr_aligned["recovered_authors_json"].tolist() if "recovered_authors_json" in enr_aligned.columns else ["[]" for _ in range(len(df))]

    merged: list[list[str]] = []
    for raw_auths, rec_raw in zip(raw_lists, rec_col):
        rec_items: list[str] = []
        if isinstance(rec_raw, (list, tuple)):
            rec_items = [str(x) for x in rec_raw if x]
        elif rec_raw is not None and not (isinstance(rec_raw, float) and np.isnan(rec_raw)):
            s = str(rec_raw).strip()
            if s and s != "[]":
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, list):
                        rec_items = [str(x) for x in parsed if x]
                except json.JSONDecodeError:
                    rec_items = []

        combined: list[str] = []
        seen: set[str] = set()
        for a in raw_auths:
            c = canonicalize_author(a) or a.strip()
            if c and c not in seen:
                seen.add(c)
                combined.append(c)
        for a in rec_items:
            c = canonicalize_author(a) or a.strip()
            if c and c not in seen:
                seen.add(c)
                combined.append(c)
        merged.append(combined)

    return pd.Series(merged, index=df.index, dtype=object)


def _agg_author_values(
    authors: list[str],
    lookup: dict[str, float],
    default: float = 0.0,
) -> tuple[float, float, float, float, float]:
    """Return (max, mean, min, first, last) across a paper's authors."""
    if not authors:
        return (default, default, default, default, default)
    vals = [float(lookup.get(a, default)) for a in authors]
    return (
        max(vals),
        float(sum(vals) / len(vals)),
        min(vals),
        vals[0],
        vals[-1],
    )


def _multi_source_bfs(
    adj: list[list[int]],
    sources: list[int],
    n_nodes: int,
    cap: float = _UNREACHABLE_DIST,
) -> np.ndarray:
    """Fast array-based multi-source BFS over unweighted author adjacency."""
    dist = np.full(n_nodes, cap, dtype=np.float32)
    if not sources or n_nodes == 0:
        return dist
    q: deque[int] = deque()
    for s in sources:
        if dist[s] > 0.0:
            dist[s] = 0.0
            q.append(s)
    while q:
        u = q.popleft()
        nd = dist[u] + 1.0
        for v in adj[u]:
            if dist[v] > nd:
                dist[v] = nd
                q.append(v)
    return dist


def _build_bipartite_transition(
    paper_author_indices: list[list[int]],
    n_authors: int,
) -> csr_matrix:
    """Build row-normalized symmetric bipartite Paper <-> Author transition matrix."""
    n_papers = len(paper_author_indices)
    total_nodes = n_papers + n_authors
    if n_authors == 0:
        return csr_matrix((total_nodes, total_nodes), dtype=np.float64)

    rows: list[int] = []
    cols: list[int] = []
    for p_idx, a_list in enumerate(paper_author_indices):
        for a_idx in a_list:
            rows.append(p_idx)
            cols.append(a_idx)
    data = np.ones(len(rows), dtype=np.float64)
    B = csr_matrix((data, (rows, cols)), shape=(n_papers, n_authors), dtype=np.float64)

    M = bmat([[None, B], [B.T, None]], format="csr", dtype=np.float64)
    row_sums = np.asarray(M.sum(axis=1)).ravel()
    inv_deg = np.zeros_like(row_sums)
    nz = row_sums > 0.0
    inv_deg[nz] = 1.0 / row_sums[nz]
    # Keep isolated (e.g. missing-author) nodes row-stochastic via self-loop = 1.0
    self_loop = (~nz).astype(np.float64)
    return (diags(inv_deg) @ M + diags(self_loop)).tocsr()


def _compute_fold_oof_signals(
    train_idx: np.ndarray,
    train_weights: np.ndarray,
    eval_indices: list[int],
    y_train_all: np.ndarray,
    venues_all: list[str],
    paper_author_indices: list[list[int]],
    n_authors: int,
    A_norm: csr_matrix,
    adj: list[list[int]],
    cfg: ProjectConfig,
) -> np.ndarray:
    """Compute OOF supervised graph signals strictly from ``train_idx`` for ``eval_indices``."""
    n_papers = len(paper_author_indices)
    total_nodes = n_papers + n_authors

    y_tr = y_train_all[train_idx].astype(np.int64)
    w_tr = train_weights.astype(np.float64)
    w_sum = float(np.sum(w_tr)) if len(w_tr) > 0 else 1.0

    # 7-column label matrix: [p1..p5, gain, worth]
    y_obs = np.zeros((len(train_idx), 7), dtype=np.float64)
    for c in range(1, 6):
        y_obs[:, c - 1] = (y_tr == c).astype(np.float64)
    y_obs[:, 5] = (y_tr - 1.0) / 4.0
    y_obs[:, 6] = (y_tr > 1).astype(np.float64)

    global_prior = np.average(y_obs, axis=0, weights=w_tr) if len(train_idx) > 0 else np.zeros(7, dtype=np.float64)
    prior_gain = float(global_prior[5])
    prior_worth = float(global_prior[6])

    # (a) Bipartite Paper <-> Author Label Propagation
    y_prior = np.tile(global_prior, (total_nodes, 1))
    y_prior[train_idx] = y_obs
    y_hat = y_prior.copy()
    alpha = float(cfg.lp_alpha)
    for _ in range(int(cfg.lp_iters)):
        y_hat = alpha * (A_norm @ y_hat) + (1.0 - alpha) * y_prior
        y_hat[train_idx] = y_obs

    # (b) Multi-source BFS distances to L5 and L1 anchor authors
    l5_cnt: Counter[int] = Counter()
    l1_cnt: Counter[int] = Counter()
    tot_cnt: Counter[int] = Counter()
    for pos, p_idx in enumerate(train_idx):
        label = int(y_tr[pos])
        for a_idx in paper_author_indices[int(p_idx)]:
            tot_cnt[a_idx] += 1
            if label == 5:
                l5_cnt[a_idx] += 1
            elif label == 1:
                l1_cnt[a_idx] += 1

    l5_anchors = [a for a, cnt in l5_cnt.items() if cnt >= int(cfg.anchor_l5_min)]
    l1_anchors = [
        a
        for a, cnt in l1_cnt.items()
        if cnt >= int(cfg.anchor_l1_min) and (cnt / max(1, tot_cnt[a])) > float(cfg.anchor_l1_rate)
    ]
    dist_l5 = _multi_source_bfs(adj, l5_anchors, n_authors, cap=_UNREACHABLE_DIST)
    dist_l1 = _multi_source_bfs(adj, l1_anchors, n_authors, cap=_UNREACHABLE_DIST)

    # (c) Empirical-Bayes smoothed Author and Author x Venue Target Encoding
    venue_w_sum: defaultdict[str, float] = defaultdict(float)
    venue_g_sum: defaultdict[str, float] = defaultdict(float)
    venue_wo_sum: defaultdict[str, float] = defaultdict(float)

    auth_w: defaultdict[int, float] = defaultdict(float)
    auth_g: defaultdict[int, float] = defaultdict(float)
    auth_wo: defaultdict[int, float] = defaultdict(float)

    av_w: defaultdict[tuple[int, str], float] = defaultdict(float)
    av_g: defaultdict[tuple[int, str], float] = defaultdict(float)
    av_wo: defaultdict[tuple[int, str], float] = defaultdict(float)

    for pos, p_idx in enumerate(train_idx):
        pi = int(p_idx)
        wt = float(w_tr[pos])
        gv = float(y_obs[pos, 5])
        wv = float(y_obs[pos, 6])
        ven = venues_all[pi]

        venue_w_sum[ven] += wt
        venue_g_sum[ven] += wt * gv
        venue_wo_sum[ven] += wt * wv

        for a_idx in paper_author_indices[pi]:
            auth_w[a_idx] += wt
            auth_g[a_idx] += wt * gv
            auth_wo[a_idx] += wt * wv

            key = (a_idx, ven)
            av_w[key] += wt
            av_g[key] += wt * gv
            av_wo[key] += wt * wv

    venue_prior_gain = {
        v: (venue_g_sum[v] / venue_w_sum[v]) if venue_w_sum[v] > 0.0 else prior_gain
        for v in set(venues_all)
    }
    venue_prior_worth = {
        v: (venue_wo_sum[v] / venue_w_sum[v]) if venue_w_sum[v] > 0.0 else prior_worth
        for v in set(venues_all)
    }

    m_vals = [int(m) for m in cfg.te_m_values]
    # 7 LP cols + 5 BFS dist cols + 8 * len(m_vals) global author TE cols + 4 author x venue TE cols
    n_cols = 7 + 5 + 8 * len(m_vals) + 4
    out = np.zeros((len(eval_indices), n_cols), dtype=np.float64)

    for row_i, p_idx in enumerate(eval_indices):
        col = 0
        # LP features: p1..p5, gain, worth
        out[row_i, col : col + 7] = y_hat[p_idx, :]
        col += 7

        a_list = paper_author_indices[p_idx]
        if not a_list:
            out[row_i, col] = _UNREACHABLE_DIST
            out[row_i, col + 1] = _UNREACHABLE_DIST
            out[row_i, col + 2] = _UNREACHABLE_DIST
            out[row_i, col + 3] = _UNREACHABLE_DIST
            out[row_i, col + 4] = 0.0
        else:
            d5 = [float(dist_l5[a]) for a in a_list]
            d1 = [float(dist_l1[a]) for a in a_list]
            d5_min = min(d5)
            d1_min = min(d1)
            out[row_i, col] = d5_min
            out[row_i, col + 1] = sum(d5) / len(d5)
            out[row_i, col + 2] = d1_min
            out[row_i, col + 3] = sum(d1) / len(d1)
            out[row_i, col + 4] = d1_min - d5_min
        col += 5

        for m in m_vals:
            m_f = float(m)
            if not a_list:
                g_vals = [prior_gain]
                wo_vals = [prior_worth]
            else:
                g_vals = [(auth_g[a] + m_f * prior_gain) / (auth_w[a] + m_f) for a in a_list]
                wo_vals = [(auth_wo[a] + m_f * prior_worth) / (auth_w[a] + m_f) for a in a_list]
            out[row_i, col : col + 4] = [
                max(g_vals),
                sum(g_vals) / len(g_vals),
                g_vals[0],
                g_vals[-1],
            ]
            col += 4
            out[row_i, col : col + 4] = [
                max(wo_vals),
                sum(wo_vals) / len(wo_vals),
                wo_vals[0],
                wo_vals[-1],
            ]
            col += 4

        ven = venues_all[p_idx]
        pv_g = venue_prior_gain.get(ven, prior_gain)
        pv_wo = venue_prior_worth.get(ven, prior_worth)
        if not a_list:
            av_g_vals = [pv_g]
            av_wo_vals = [pv_wo]
        else:
            av_g_vals = [(av_g[(a, ven)] + 10.0 * pv_g) / (av_w[(a, ven)] + 10.0) for a in a_list]
            av_wo_vals = [(av_wo[(a, ven)] + 10.0 * pv_wo) / (av_w[(a, ven)] + 10.0) for a in a_list]
        out[row_i, col] = max(av_g_vals)
        out[row_i, col + 1] = sum(av_g_vals) / len(av_g_vals)
        out[row_i, col + 2] = max(av_wo_vals)
        out[row_i, col + 3] = sum(av_wo_vals) / len(av_wo_vals)
        col += 4

    return out


def build_coauthor_graph_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    splits: list[FoldSplit],
    lt713_splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build transductive co-authorship topology and strictly OOF graph features.

    Parameters
    ----------
    train_df : pd.DataFrame
        Cleaned training dataframe (must contain ``canonical_authors`` and ``Label``).
    test_df : pd.DataFrame
        Cleaned test dataframe (must contain ``canonical_authors``).
    splits : list[FoldSplit]
        Layer-1 repeated stratified group CV splits for ``id >= id_threshold``.
    lt713_splits : list[tuple[np.ndarray, np.ndarray]]
        Internal CV splits strictly within ``id < id_threshold``.
    cfg : ProjectConfig
        Project configuration.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict]
        ``(graph_train_df, graph_test_df, metadata)`` with all columns as
        ``float32`` and zero NaN/Inf.
    """
    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    tr_authors = [_clean_author_list(a) for a in train_df["canonical_authors"].tolist()]
    te_authors = [_clean_author_list(a) for a in test_df["canonical_authors"].tolist()]
    all_authors = tr_authors + te_authors

    # Build author vocabulary (strictly non-empty strings)
    author_freq: Counter[str] = Counter()
    for a_list in all_authors:
        for a in a_list:
            author_freq[a] += 1

    sorted_authors = sorted(author_freq.keys())
    author_to_idx = {a: i for i, a in enumerate(sorted_authors)}
    n_authors = len(sorted_authors)
    paper_author_indices = [[author_to_idx[a] for a in a_list] for a_list in all_authors]

    # Build weighted co-authorship graph over all train+test papers
    G = nx.Graph()
    for a in sorted_authors:
        G.add_node(a)
    for a_list in all_authors:
        for i in range(len(a_list)):
            u = a_list[i]
            for j in range(i + 1, len(a_list)):
                v = a_list[j]
                if G.has_edge(u, v):
                    G[u][v]["weight"] += 1.0
                else:
                    G.add_edge(u, v, weight=1.0)
    G.remove_edges_from(nx.selfloop_edges(G))

    # Topology metrics on author nodes
    if G.number_of_nodes() > 0:
        pagerank_map = nx.pagerank(G, weight="weight")
        deg_cent_map = nx.degree_centrality(G)
        wdeg_map = {n: float(d) for n, d in G.degree(weight="weight")}
        core_map = {n: float(c) for n, c in nx.core_number(G).items()}

        comp_size_map: dict[str, float] = {}
        comps = list(nx.connected_components(G))
        for comp in comps:
            sz = float(len(comp))
            for node in comp:
                comp_size_map[node] = sz

        try:
            raw_comms = list(nx.community.louvain_communities(G, weight="weight", seed=int(cfg.seed)))
        except Exception:
            raw_comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
        raw_comms.sort(key=lambda c: (-len(c), min(c)))
        comm_size_map: dict[str, float] = {}
        for comm in raw_comms:
            csz = float(len(comm))
            for node in comm:
                comm_size_map[node] = csz
    else:
        pagerank_map = {}
        deg_cent_map = {}
        wdeg_map = {}
        core_map = {}
        comp_size_map = {}
        comps = []
        raw_comms = []
        comm_size_map = {}

    # Unlabeled structural + topology paper-level features
    combined_is_missing = np.concatenate(
        [
            train_df["is_author_missing"].to_numpy(dtype=np.float32),
            test_df["is_author_missing"].to_numpy(dtype=np.float32),
        ]
    )
    combined_all_caps = np.concatenate(
        [
            train_df["is_all_caps_authors"].to_numpy(dtype=np.float32),
            test_df["is_all_caps_authors"].to_numpy(dtype=np.float32),
        ]
    )
    combined_lead_comma = np.concatenate(
        [
            train_df["has_leading_comma_author"].to_numpy(dtype=np.float32),
            test_df["has_leading_comma_author"].to_numpy(dtype=np.float32),
        ]
    )

    freq_lookup = {a: float(c) for a, c in author_freq.items()}
    topo_maps = [
        ("pagerank", pagerank_map),
        ("deg_cent", deg_cent_map),
        ("wdeg", wdeg_map),
        ("core", core_map),
        ("comp_size", comp_size_map),
        ("comm_size", comm_size_map),
    ]

    unlabeled_rows: list[dict[str, float]] = []
    for idx in range(n_total):
        a_list = all_authors[idx]
        rec: dict[str, float] = {
            "auth_is_missing": float(combined_is_missing[idx]),
            "auth_n_authors": float(len(a_list)),
            "auth_is_all_caps": float(combined_all_caps[idx]),
            "auth_has_leading_comma": float(combined_lead_comma[idx]),
        }
        if not a_list:
            rec["auth_first_freq"] = 0.0
            rec["auth_last_freq"] = 0.0
            rec["auth_max_freq"] = 0.0
            rec["auth_mean_freq"] = 0.0
        else:
            fvals = [freq_lookup[a] for a in a_list]
            rec["auth_first_freq"] = fvals[0]
            rec["auth_last_freq"] = fvals[-1]
            rec["auth_max_freq"] = max(fvals)
            rec["auth_mean_freq"] = float(sum(fvals) / len(fvals))

        for tname, tmap in topo_maps:
            mx, mn_v, mi, fi, la = _agg_author_values(a_list, tmap, default=0.0)
            rec[f"graph_{tname}_max"] = mx
            rec[f"graph_{tname}_mean"] = mn_v
            rec[f"graph_{tname}_min"] = mi
            rec[f"graph_{tname}_first"] = fi
            rec[f"graph_{tname}_last"] = la
        unlabeled_rows.append(rec)

    unlabeled_df = pd.DataFrame(unlabeled_rows, dtype=np.float32)

    # Precompute bipartite transition matrix and integer adjacency for fast OOF folds
    A_norm = _build_bipartite_transition(paper_author_indices, n_authors)
    adj: list[list[int]] = [[] for _ in range(n_authors)]
    for u, v in G.edges():
        ui = author_to_idx[u]
        vi = author_to_idx[v]
        adj[ui].append(vi)
        adj[vi].append(ui)

    y_train_all = train_df["Label"].to_numpy(dtype=np.int64)
    venues_all = (
        train_df["venue"].astype(str).str.strip().str.lower().tolist()
        + test_df["venue"].astype(str).str.strip().str.lower().tolist()
    )

    m_vals = [int(m) for m in cfg.te_m_values]
    oof_cols = [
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
        oof_cols.extend(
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
    oof_cols.extend(
        [
            "oof_graph_te_av_gain_m10_max",
            "oof_graph_te_av_gain_m10_mean",
            "oof_graph_te_av_worth_m10_max",
            "oof_graph_te_av_worth_m10_mean",
        ]
    )

    n_oof_cols = len(oof_cols)
    oof_sum = np.zeros((n_train, n_oof_cols), dtype=np.float64)
    oof_cnt = np.zeros(n_train, dtype=np.float64)
    test_sum = np.zeros((n_test, n_oof_cols), dtype=np.float64)
    test_paper_indices = list(range(n_train, n_total))

    # Layer-1 repeated CV splits for id >= id_threshold and test_df
    for sp in splits:
        val_list = [int(i) for i in sp.val_idx]
        eval_indices = val_list + test_paper_indices
        preds = _compute_fold_oof_signals(
            train_idx=sp.train_idx,
            train_weights=sp.train_weights,
            eval_indices=eval_indices,
            y_train_all=y_train_all,
            venues_all=venues_all,
            paper_author_indices=paper_author_indices,
            n_authors=n_authors,
            A_norm=A_norm,
            adj=adj,
            cfg=cfg,
        )
        n_val = len(val_list)
        oof_sum[sp.val_idx] += preds[:n_val]
        oof_cnt[sp.val_idx] += 1.0
        test_sum += preds[n_val:]

    # Internal CV strictly inside id < id_threshold (never touches id >= 713 labels)
    for tr_idx, va_idx in lt713_splits:
        w_lt = np.ones(len(tr_idx), dtype=np.float64)
        preds = _compute_fold_oof_signals(
            train_idx=tr_idx,
            train_weights=w_lt,
            eval_indices=[int(i) for i in va_idx],
            y_train_all=y_train_all,
            venues_all=venues_all,
            paper_author_indices=paper_author_indices,
            n_authors=n_authors,
            A_norm=A_norm,
            adj=adj,
            cfg=cfg,
        )
        oof_sum[va_idx] += preds
        oof_cnt[va_idx] += 1.0

    safe_cnt = np.where(oof_cnt > 0.0, oof_cnt, 1.0)[:, None]
    oof_train_arr = oof_sum / safe_cnt
    oof_test_arr = test_sum / max(1, len(splits))

    oof_train_df = pd.DataFrame(oof_train_arr, columns=oof_cols, index=train_df.index, dtype=np.float32)
    oof_test_df = pd.DataFrame(oof_test_arr, columns=oof_cols, index=test_df.index, dtype=np.float32)

    unlabeled_train_df = unlabeled_df.iloc[:n_train].copy()
    unlabeled_test_df = unlabeled_df.iloc[n_train:].copy()
    unlabeled_train_df.index = train_df.index
    unlabeled_test_df.index = test_df.index

    graph_train_df = pd.concat([unlabeled_train_df, oof_train_df], axis=1)
    graph_test_df = pd.concat([unlabeled_test_df, oof_test_df], axis=1)

    for df_part in (graph_train_df, graph_test_df):
        for col in df_part.columns:
            arr = df_part[col].to_numpy(dtype=np.float32)
            df_part[col] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    largest_comp = max((len(c) for c in comps), default=0)
    isolated_authors = sum(1 for _, deg in G.degree() if deg == 0)
    metadata: dict[str, Any] = {
        "n_authors": int(n_authors),
        "n_edges": int(G.number_of_edges()),
        "n_components": int(len(comps)),
        "largest_component_size": int(largest_comp),
        "n_communities": int(len(raw_comms)),
        "n_isolated_authors": int(isolated_authors),
        "n_missing_author_papers_train": int((train_df["is_author_missing"] == 1).sum()),
        "n_missing_author_papers_test": int((test_df["is_author_missing"] == 1).sum()),
        "n_features": int(graph_train_df.shape[1]),
    }
    return graph_train_df, graph_test_df, metadata

"""Session 20 WP1: 4-Layer Transductive Multi-Graph Diffusion (Zero-Leakage).

Builds a 3,090 x 3,090 sparse symmetric normalized adjacency graph across 4 unlabeled layers:
  1. `emb_knn`: Top-15 Cosine kNN over frozen embeddings on disk (BGE-Large, SPECTER2, E5-Large, v4 RefEmb)
  2. `coauthor`: Entity-resolved author co-authorship graph (`OA:A...` -> `S2:` -> fixed `canonical_authors`)
  3. `cit`: Co-Citation + Bibliographic Coupling TF-IDF cosine graph
  4. `lab_subblock`: Institution (`institution_oa_id`) + same `dblp_subblock_id` local proximity graph

Runs Personalized PageRank / Harmonic Label Propagation (`alpha in {0.15, 0.35, 0.60}`)
propagating `[p_L1..p_L5, worth, gain]` strictly from `fit_idx` (with 5-fold inner-OOF for
`fit_idx` rows so train/val distributions match and validation label perturbation gives delta == 0.0).
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

from src.utils.io_cleaner import normalize_str_sequence

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _sym_norm_adj(mat: csr_matrix) -> csr_matrix:
    """Symmetrize, zero diagonal, and compute D^{-1/2} A D^{-1/2}."""
    a = mat.tocsr().astype(np.float32)
    a = 0.5 * (a + a.T)
    a.setdiag(0.0)
    a.eliminate_zeros()
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    d_inv = diags(inv_sqrt)
    return (d_inv @ a @ d_inv).tocsr().astype(np.float32)


def _topk_cosine_knn_graph(X: np.ndarray, k: int = 15, power: float = 2.0) -> csr_matrix:
    """Build sparse Top-k positive cosine similarity graph for N x D embeddings."""
    Xn = normalize(np.asarray(X, dtype=np.float32), norm="l2", axis=1)
    n = Xn.shape[0]
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -1.0)
    k_eff = min(int(k), n - 1)
    idx_part = np.argpartition(sim, -k_eff, axis=1)[:, -k_eff:]
    rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
    cols = idx_part.ravel().astype(np.int32)
    vals = sim[rows, cols]
    mask = vals > 0.0
    rows, cols, vals = rows[mask], cols[mask], np.power(vals[mask], float(power)).astype(np.float32)
    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)


def _bipartite_idf_graph(entity_lists: list[list[str]], n_nodes: int, max_group_size: int = 120) -> csr_matrix:
    """Project Paper <-> Entity bipartite graph into IDF-weighted Paper x Paper adjacency."""
    ent_to_rows: dict[str, list[int]] = defaultdict(list)
    for r_idx, ents in enumerate(entity_lists):
        for e in set(ents):
            if e:
                ent_to_rows[e].append(r_idx)

    rows_l: list[int] = []
    cols_l: list[int] = []
    vals_l: list[float] = []
    for ent, rlist in ent_to_rows.items():
        deg = len(rlist)
        if deg < 2 or deg > max_group_size:
            continue
        w = 1.0 / math.log1p(float(deg))
        for i_pos in range(deg):
            ri = rlist[i_pos]
            for j_pos in range(i_pos + 1, deg):
                rj = rlist[j_pos]
                rows_l.append(ri)
                cols_l.append(rj)
                vals_l.append(w)
                rows_l.append(rj)
                cols_l.append(ri)
                vals_l.append(w)
    if not rows_l:
        return csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    return csr_matrix((np.asarray(vals_l, dtype=np.float32), (rows_l, cols_l)), shape=(n_nodes, n_nodes), dtype=np.float32)


def build_4layer_unlabeled_graphs(
    frozen_embs_all: dict[str, np.ndarray],
    author_entities: list[list[str]],
    joint_bib_cocit_tfidf: csr_matrix,
    v4_all: pd.DataFrame,
    subblock_ids: np.ndarray,
    ids_all: np.ndarray,
    venues_all: np.ndarray,
    *,
    knn_k: int = 15,
    knn_power: float = 2.0,
    subblock_id_decay: float = 12.0,
    layer_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Construct 4 symmetric normalized 3,090 x 3,090 unlabeled graphs + combined graph."""
    n_all = len(ids_all)
    lw = layer_weights or {"emb_knn": 0.40, "coauthor": 0.20, "cit": 0.25, "lab_subblock": 0.15}

    # Layer 1: Multi-Embedding Top-15 Cosine kNN (average across core frozen views)
    knn_keys = [k for k in ("bge_large_f", "specter2_f", "e5_large_f", "v4_refemb") if k in frozen_embs_all]
    if not knn_keys:
        knn_keys = list(frozen_embs_all.keys())
    A_emb = csr_matrix((n_all, n_all), dtype=np.float32)
    for ek in knn_keys:
        A_emb = A_emb + _topk_cosine_knn_graph(frozen_embs_all[ek], k=knn_k, power=knn_power)
    S_emb = _sym_norm_adj(A_emb)

    # Layer 2: Co-Authorship (`author_oa_id` -> `S2` -> `canonical_authors`)
    A_auth = _bipartite_idf_graph(author_entities, n_nodes=n_all, max_group_size=80)
    S_auth = _sym_norm_adj(A_auth)

    # Layer 3: Co-Citation + Bibliographic Coupling Top-20 cosine similarity graph
    sim_cit = (joint_bib_cocit_tfidf @ joint_bib_cocit_tfidf.T).tocsr()
    sim_cit.setdiag(0.0)
    sim_cit.eliminate_zeros()
    # Keep top-25 per row to stay ultra-fast & crisp
    c_rows, c_cols, c_vals = [], [], []
    indptr, indices, data = sim_cit.indptr, sim_cit.indices, sim_cit.data
    for r in range(n_all):
        st, en = indptr[r], indptr[r + 1]
        if en <= st:
            continue
        r_idx = indices[st:en]
        r_dat = data[st:en]
        if len(r_dat) > 25:
            top = np.argpartition(r_dat, -25)[-25:]
            r_idx = r_idx[top]
            r_dat = r_dat[top]
        c_rows.extend([r] * len(r_idx))
        c_cols.extend(r_idx.tolist())
        c_vals.extend(r_dat.tolist())
    A_cit = csr_matrix((np.asarray(c_vals, dtype=np.float32), (c_rows, c_cols)), shape=(n_all, n_all), dtype=np.float32)
    S_cit = _sym_norm_adj(A_cit)

    # Layer 4: Institution/Lab + same DBLP sub-block local proximity
    inst_lists = [normalize_str_sequence(x, dedup=True, lower=False) for x in v4_all["institution_oa_ids_json"].tolist()]
    A_inst = _bipartite_idf_graph(inst_lists, n_nodes=n_all, max_group_size=150)

    sb_map: dict[str, list[int]] = defaultdict(list)
    for i, sb in enumerate(subblock_ids.tolist()):
        sb_map[str(sb)].append(i)
    sb_rows, sb_cols, sb_vals = [], [], []
    for sb, rlist in sb_map.items():
        if len(rlist) < 2:
            continue
        # On LICS (alphabetical order), connect uniform weak within subblock; elsewhere add ID-proximity decay
        for i_pos in range(len(rlist)):
            ri = rlist[i_pos]
            is_lics = str(venues_all[ri]).lower() == "lics"
            for j_pos in range(i_pos + 1, len(rlist)):
                rj = rlist[j_pos]
                if is_lics:
                    w = 0.25 / math.log1p(float(len(rlist)))
                else:
                    dist = abs(int(ids_all[ri]) - int(ids_all[rj]))
                    w = (0.35 + 0.65 * math.exp(-float(dist) / float(subblock_id_decay))) / math.log1p(float(len(rlist)))
                sb_rows.append(ri)
                sb_cols.append(rj)
                sb_vals.append(w)
                sb_rows.append(rj)
                sb_cols.append(ri)
                sb_vals.append(w)
    A_sb = csr_matrix((np.asarray(sb_vals, dtype=np.float32), (sb_rows, sb_cols)), shape=(n_all, n_all), dtype=np.float32)
    S_lab_sb = _sym_norm_adj(0.45 * _sym_norm_adj(A_inst) + 0.55 * _sym_norm_adj(A_sb))

    # Combined weighted graph
    S_comb = _sym_norm_adj(
        float(lw["emb_knn"]) * S_emb
        + float(lw["coauthor"]) * S_auth
        + float(lw["cit"]) * S_cit
        + float(lw["lab_subblock"]) * S_lab_sb
    )

    graphs = {
        "comb": S_comb,
        "emb_knn": S_emb,
        "coauthor": S_auth,
        "cit": S_cit,
        "lab_subblock": S_lab_sb,
    }
    stats = {
        k: {
            "nnz": int(g.nnz),
            "mean_deg": round(float(g.nnz / max(1, n_all)), 2),
            "isolated_nodes": int(np.sum(np.asarray(g.sum(axis=1)).ravel() <= 1e-12)),
        }
        for k, g in graphs.items()
    }
    return {"graphs": graphs, "stats": stats, "layer_weights": lw}


def _run_ppr_propagation(
    S: csr_matrix,
    seed_idx: np.ndarray,
    y_seed: np.ndarray,
    alphas: tuple[float, ...] = (0.15, 0.35, 0.60),
    n_iters: int = 15,
    exclude_self_from_seed: bool = False,
) -> np.ndarray:
    """Propagate [p1..p5, worth, gain] via Personalized PageRank with mass normalization.

    Returns array of shape `(N, len(alphas) * 7)` where each `(alpha)` block contains
    mass-normalized `[p1..p5, worth, gain]` falling back to the seed prior when unreached.
    """
    n = S.shape[0]
    y_seed = np.asarray(y_seed, dtype=np.int64)
    Y0 = np.zeros((n, 8), dtype=np.float32)  # [p1..p5, worth, gain, mass=1]
    oh = np.eye(5, dtype=np.float32)[np.clip(y_seed - 1, 0, 4)]
    worth = (y_seed > 1).astype(np.float32)[:, None]
    gain = _GAINS[np.clip(y_seed - 1, 0, 4)].astype(np.float32)[:, None]
    Y0[seed_idx, :5] = oh
    Y0[seed_idx, 5:6] = worth
    Y0[seed_idx, 6:7] = gain
    Y0[seed_idx, 7:8] = 1.0

    # Prior fallback computed strictly from seed_idx
    prior = np.zeros(7, dtype=np.float32)
    if len(y_seed) > 0:
        prior[:5] = np.mean(oh, axis=0)
        prior[5] = float(np.mean(worth))
        prior[6] = float(np.mean(gain))
    else:
        prior[:5] = 0.2
        prior[5] = 0.6
        prior[6] = 0.35

    blocks: list[np.ndarray] = []
    # First-step pure neighbor push `S @ Y0` avoids self-echo on seed nodes when needed
    SY0 = S @ Y0
    for alpha in alphas:
        a = float(alpha)
        F = SY0.copy()
        for _ in range(int(n_iters) - 1):
            F = (1.0 - a) * (S @ F) + a * SY0
        mass = F[:, 7:8]
        # Empirical-Bayes shrinkage with prior pseudo-mass = 0.05
        out = (F[:, :7] + 0.05 * prior[None, :]) / (mass + 0.05)
        # Re-normalize class probabilities
        p5 = np.clip(out[:, :5], 1e-6, 1.0)
        p5 = p5 / np.sum(p5, axis=1, keepdims=True)
        out[:, :5] = p5
        blocks.append(out.astype(np.float32))
    return np.hstack(blocks)


def compute_multigraph_fold_features(
    graph_ctx: dict[str, Any],
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_train_total: int,
    *,
    alphas: tuple[float, ...] = (0.15, 0.35, 0.60),
    n_iters: int = 15,
    inner_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute strictly leak-free 4-layer + combined PPR features for (fit_idx, val_idx, test).

    Uses 5-fold inner-OOF propagation for `fit_idx` rows so train and val distributions
    match identically and validation label perturbation gives exact delta == 0.0.
    """
    graphs: dict[str, csr_matrix] = graph_ctx["graphs"]
    n_all = graphs["comb"].shape[0]
    test_idx = np.arange(n_train_total, n_all, dtype=np.int64)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    y_fit = np.asarray(y_train_all[fit_idx], dtype=np.int64)

    # Layer specs: full 3 alphas on `comb`; 2 alphas (0.15, 0.50->0.35) on each individual layer for compactness & speed
    layer_specs: list[tuple[str, tuple[float, ...]]] = [
        ("comb", tuple(alphas)),
        ("emb_knn", (float(alphas[0]), float(alphas[-1]))),
        ("coauthor", (float(alphas[1]),)),
        ("cit", (float(alphas[1]),)),
        ("lab_subblock", (float(alphas[1]),)),
    ]

    feat_names: list[str] = []
    for lname, alps in layer_specs:
        for a in alps:
            a_tag = f"a{int(round(a * 100)):02d}"
            for col in ("p1", "p2", "p3", "p4", "p5", "worth", "gain"):
                feat_names.append(f"mg_{lname}_{a_tag}_{col}")

    d_tot = len(feat_names)
    X_fit = np.zeros((len(fit_idx), d_tot), dtype=np.float32)

    # 5-fold inner-OOF propagation for fit_idx
    min_cls = int(np.min(np.bincount(y_fit)[1:])) if len(y_fit) else 2
    skf = StratifiedKFold(n_splits=min(inner_folds, max(2, min_cls)), shuffle=True, random_state=seed)
    for itr, iva in skf.split(fit_idx, y_fit):
        seed_in = fit_idx[itr]
        q_in = fit_idx[iva]
        y_in = y_train_all[seed_in]
        col_ptr = 0
        for lname, alps in layer_specs:
            prop = _run_ppr_propagation(graphs[lname], seed_in, y_in, alphas=alps, n_iters=n_iters)
            w_c = prop.shape[1]
            X_fit[iva, col_ptr : col_ptr + w_c] = prop[q_in]
            col_ptr += w_c

    # Full fit_idx propagation for val_idx and test_idx
    X_val = np.zeros((len(val_idx), d_tot), dtype=np.float32)
    X_test = np.zeros((len(test_idx), d_tot), dtype=np.float32)
    col_ptr = 0
    for lname, alps in layer_specs:
        prop = _run_ppr_propagation(graphs[lname], fit_idx, y_fit, alphas=alps, n_iters=n_iters)
        w_c = prop.shape[1]
        X_val[:, col_ptr : col_ptr + w_c] = prop[val_idx]
        X_test[:, col_ptr : col_ptr + w_c] = prop[test_idx]
        col_ptr += w_c

    return X_fit, X_val, X_test, feat_names


def evaluate_standalone_multigraph_auc(
    oof_mg_ge: np.ndarray,
    y_ge: np.ndarray,
    venues_ge: np.ndarray,
    feat_names: list[str],
) -> dict[str, Any]:
    """Evaluate standalone 10-fold OOF AUC of combined & individual graph diffusion layers."""
    y_bin = (y_ge > 1).astype(int)
    out: dict[str, Any] = {}
    layer_cols = {
        "comb_a35": "mg_comb_a35_worth",
        "comb_avg": [c for c in feat_names if c.startswith("mg_comb_") and c.endswith("_worth")],
        "emb_knn": [c for c in feat_names if c.startswith("mg_emb_knn_") and c.endswith("_worth")],
        "coauthor": "mg_coauthor_a35_worth",
        "cit": "mg_cit_a35_worth",
        "lab_subblock": "mg_lab_subblock_a35_worth",
    }
    for key, spec in layer_cols.items():
        if isinstance(spec, list):
            idxs = [feat_names.index(c) for c in spec if c in feat_names]
            score = np.mean(oof_mg_ge[:, idxs], axis=1)
        else:
            score = oof_mg_ge[:, feat_names.index(spec)]
        res: dict[str, float] = {"ALL": round(float(roc_auc_score(y_bin, score)), 5)}
        for v in ("cav", "kr", "lics", "lpnmr"):
            m = venues_ge == v
            res[v] = round(float(roc_auc_score(y_bin[m], score[m])), 5) if (np.sum(m) > 5 and len(np.unique(y_bin[m])) == 2) else 0.0
        out[key] = res
    return out

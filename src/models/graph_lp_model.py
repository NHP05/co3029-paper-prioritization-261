"""Family 7: Multi-relational harmonic label propagation over all 3,090 papers."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csr_matrix, diags
from sklearn.preprocessing import normalize

from src.features.text_mining import build_transductive_text_features
from src.models.base import (
    ModelResult,
    load_session2_settings,
    save_all_oof_test_eval_helper,
)
from src.optimization.cv_splitter import (
    FoldSplit,
    build_layer1_splits,
    build_layer2_author_group_splits,
)
from src.utils.hardware_runtime import RuntimeProfile, resource_monitor
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets, parse_authors_column

_LOGGER = logging.getLogger(__name__)


def _row_norm(mat: csr_matrix) -> csr_matrix:
    """Row-normalize a CSR matrix; zero rows remain zero."""
    mat_f = mat.astype(np.float64).tocsr()
    row_sums = np.asarray(mat_f.sum(axis=1)).ravel()
    inv = np.where(row_sums > 1e-12, 1.0 / np.maximum(row_sums, 1e-12), 0.0)
    return (diags(inv) @ mat_f).tocsr()


def _extract_author_lists(df: pd.DataFrame) -> list[list[str]]:
    """Extract deduplicated non-empty canonical author lists for each paper."""
    if "canonical_authors" in df.columns:
        out: list[list[str]] = []
        for raw in df["canonical_authors"].tolist():
            if isinstance(raw, (list, tuple, np.ndarray)):
                seen: set[str] = set()
                cleaned: list[str] = []
                for item in raw:
                    s = str(item).strip()
                    if s and s not in seen:
                        seen.add(s)
                        cleaned.append(s)
                out.append(cleaned)
            elif isinstance(raw, str) and raw.strip():
                out.append(parse_authors_column(raw))
            else:
                out.append([])
        return out
    if "canonical_authors_str" in df.columns:
        out = []
        for raw in df["canonical_authors_str"].fillna("").astype(str).tolist():
            parts = [p.strip() for p in raw.split("|") if p.strip()]
            out.append(list(dict.fromkeys(parts)))
        return out
    if "authors" in df.columns:
        return [parse_authors_column(val) for val in df["authors"].tolist()]
    return [[] for _ in range(len(df))]


def _build_coauthor_adjacency(all_df: pd.DataFrame) -> csr_matrix:
    """Build Paper-Author-Paper co-authorship weighted adjacency (excluding empty authors)."""
    n_papers = len(all_df)
    author_lists = _extract_author_lists(all_df)

    author_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for p_idx, auths in enumerate(author_lists):
        for auth in auths:
            if not auth:
                continue
            a_idx = author_to_idx.get(auth)
            if a_idx is None:
                a_idx = len(author_to_idx)
                author_to_idx[auth] = a_idx
            rows.append(p_idx)
            cols.append(a_idx)

    if not rows:
        return csr_matrix((n_papers, n_papers), dtype=np.float64)

    data = np.ones(len(rows), dtype=np.float64)
    H = csr_matrix((data, (rows, cols)), shape=(n_papers, len(author_to_idx)), dtype=np.float64)
    adj = (H @ H.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    return _row_norm(adj)


def _build_tfidf_knn_adjacency(X_tfidf_l2: csr_matrix, knn_k: int = 10) -> csr_matrix:
    """Build Top-k Cosine similarity k-NN graph over L2-normalized TF-IDF (zero self-loops)."""
    n_papers = X_tfidf_l2.shape[0]
    if n_papers <= 1 or X_tfidf_l2.shape[1] == 0:
        return csr_matrix((n_papers, n_papers), dtype=np.float64)

    X_norm = normalize(X_tfidf_l2.astype(np.float32), norm="l2", axis=1)
    sim = (X_norm @ X_norm.T).toarray().astype(np.float64)
    np.fill_diagonal(sim, -1.0)

    k_eff = min(int(knn_k), n_papers - 1)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for i in range(n_papers):
        row_sim = sim[i]
        cand = np.argpartition(row_sim, -k_eff)[-k_eff:]
        cand = cand[np.lexsort((cand, -row_sim[cand]))]
        for j in cand:
            w = float(row_sim[j])
            if w > 0.0:
                rows.append(i)
                cols.append(int(j))
                vals.append(w)

    if not rows:
        return csr_matrix((n_papers, n_papers), dtype=np.float64)
    adj = csr_matrix((vals, (rows, cols)), shape=(n_papers, n_papers), dtype=np.float64)
    return _row_norm(adj)


def _build_block_proximity_adjacency(all_df: pd.DataFrame, block_k: int = 10) -> csr_matrix:
    """Build intra-(venue, year) top-k closest ID proximity graph."""
    n_papers = len(all_df)
    ids = all_df["id"].to_numpy(dtype=np.int64)
    venues = all_df["venue"].fillna("").astype(str).str.strip().str.lower().tolist()
    years = all_df["year"].to_numpy(dtype=np.int64)

    groups: defaultdict[tuple[str, int], list[int]] = defaultdict(list)
    for idx in range(n_papers):
        groups[(venues[idx], int(years[idx]))].append(idx)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for member_indices in groups.values():
        m = len(member_indices)
        if m <= 1:
            continue
        k_eff = min(int(block_k), m - 1)
        m_idx = np.asarray(member_indices, dtype=np.int64)
        m_ids = ids[m_idx]

        for pos, i in enumerate(m_idx):
            dists = np.abs(m_ids - m_ids[pos]).astype(np.float64)
            dists[pos] = np.inf
            order = np.lexsort((m_idx, m_ids, dists))[:k_eff]
            for nb_pos in order:
                j = int(m_idx[nb_pos])
                if j == int(i):
                    continue
                w = 1.0 / (float(dists[nb_pos]) + 1.0)
                rows.append(int(i))
                cols.append(j)
                vals.append(w)

    if not rows:
        return csr_matrix((n_papers, n_papers), dtype=np.float64)
    adj = csr_matrix((vals, (rows, cols)), shape=(n_papers, n_papers), dtype=np.float64)
    return _row_norm(adj)


def build_multirel_transition_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train_tfidf_l2: csr_matrix,
    X_test_tfidf_l2: csr_matrix,
    *,
    w_coauthor: float = 0.35,
    w_tfidf: float = 0.45,
    w_block: float = 0.20,
    knn_k: int = 10,
    block_k: int = 10,
) -> csr_matrix:
    """Build strictly row-stochastic multi-relational transition matrix over train + test."""
    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    X_tfidf_all = sparse.vstack([X_train_tfidf_l2, X_test_tfidf_l2], format="csr")

    A_coauthor = _build_coauthor_adjacency(all_df)
    A_tfidf = _build_tfidf_knn_adjacency(X_tfidf_all, knn_k=knn_k)
    A_block = _build_block_proximity_adjacency(all_df, block_k=block_k)

    A_comb = (
        float(w_coauthor) * A_coauthor
        + float(w_tfidf) * A_tfidf
        + float(w_block) * A_block
    ).tocsr()

    row_sums = np.asarray(A_comb.sum(axis=1)).ravel()
    isolated = (row_sums <= 1e-12).astype(np.float64)
    if np.any(isolated > 0.0):
        A_comb = (A_comb + diags(isolated)).tocsr()

    return _row_norm(A_comb)


def _resolve_session1_artifacts(
    cfg: Any,
    train_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    X_train_tfidf_l2: csr_matrix | None,
    X_test_tfidf_l2: csr_matrix | None,
) -> tuple[pd.DataFrame, pd.DataFrame, csr_matrix, csr_matrix]:
    """Load clean DataFrames and L2-normalized TF-IDF matrices from cache or Session 1."""
    s1_candidates = [
        Path(getattr(cfg, "artifacts_dir", cfg.project_root / "artifacts" / "session1")),
        cfg.project_root / "artifacts" / "session1",
    ]
    s1_dir = next((p for p in s1_candidates if (p / "train_clean.parquet").exists()), None)

    if train_df is None or test_df is None:
        if s1_dir is not None and (s1_dir / "test_clean.parquet").exists():
            train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
            test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
        else:
            raw_tr, raw_te, _ = load_raw_datasets(cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=cfg.id_threshold)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=cfg.id_threshold)

    if X_train_tfidf_l2 is None or X_test_tfidf_l2 is None:
        if (
            s1_dir is not None
            and (s1_dir / "X_train_sparse.npz").exists()
            and (s1_dir / "X_test_sparse.npz").exists()
            and (s1_dir / "metadata.json").exists()
        ):
            meta = json.loads((s1_dir / "metadata.json").read_text(encoding="utf-8"))
            tm = meta.get("text_mining", {})
            tfidf_cols = int(tm.get("word_tfidf_vocab_size", 0)) + int(
                tm.get("char_tfidf_vocab_size", 0)
            )
            x_tr_sp = sparse.load_npz(s1_dir / "X_train_sparse.npz").tocsr()
            x_te_sp = sparse.load_npz(s1_dir / "X_test_sparse.npz").tocsr()
            if tfidf_cols > 0 and tfidf_cols <= x_tr_sp.shape[1]:
                X_train_tfidf_l2 = normalize(x_tr_sp[:, :tfidf_cols], norm="l2", axis=1).astype(
                    np.float32
                )
                X_test_tfidf_l2 = normalize(x_te_sp[:, :tfidf_cols], norm="l2", axis=1).astype(
                    np.float32
                )
            else:
                text_arts = build_transductive_text_features(train_df, test_df, cfg)
                X_train_tfidf_l2 = text_arts["X_train_tfidf_l2"]
                X_test_tfidf_l2 = text_arts["X_test_tfidf_l2"]
        else:
            text_arts = build_transductive_text_features(train_df, test_df, cfg)
            X_train_tfidf_l2 = text_arts["X_train_tfidf_l2"]
            X_test_tfidf_l2 = text_arts["X_test_tfidf_l2"]

    return train_df, test_df, X_train_tfidf_l2, X_test_tfidf_l2


def _folds_from_cache_or_splits(
    cache: dict[str, Any] | None,
    splits: list[FoldSplit] | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Normalize fold descriptors from either nested OOF cache or FoldSplit list."""
    if cache is not None and "folds" in cache:
        return [
            (
                np.asarray(f["train_idx"], dtype=np.int64),
                np.asarray(f["val_idx"], dtype=np.int64),
                np.asarray(f["train_weights"], dtype=np.float32),
            )
            for f in cache["folds"]
        ]
    if splits is not None:
        return [
            (
                np.asarray(sp.train_idx, dtype=np.int64),
                np.asarray(sp.val_idx, dtype=np.int64),
                np.asarray(sp.train_weights, dtype=np.float32),
            )
            for sp in splits
        ]
    raise ValueError("Either cache or splits must be provided.")


def _propagate_fold_list(
    A: csr_matrix,
    fold_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    n_train: int,
    n_test: int,
    *,
    alpha: float,
    n_iters: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run harmonic label propagation inside every fold without outer val leakage."""
    n_total = n_train + n_test
    val_idx_list: list[np.ndarray] = []
    val_probs_list: list[np.ndarray] = []
    test_probs_list: list[np.ndarray] = []

    for tr_idx, va_idx, train_weights in fold_tuples:
        y_tr = y_all[tr_idx]
        w_tr = np.asarray(train_weights, dtype=np.float64)
        w_safe = np.where(w_tr > 0.0, w_tr, 0.0)
        if np.sum(w_safe) <= 0.0:
            w_safe = np.ones_like(w_tr, dtype=np.float64)

        y_onehot = np.zeros((len(tr_idx), 5), dtype=np.float64)
        for cls in range(1, 6):
            y_onehot[:, cls - 1] = (y_tr == cls).astype(np.float64)

        prior = np.average(y_onehot, axis=0, weights=w_safe)
        prior = np.clip(prior, 1e-6, None)
        prior /= np.sum(prior)

        w_clamp = np.clip(w_safe, 0.0, 1.0)[:, None]
        y_obs = w_clamp * y_onehot + (1.0 - w_clamp) * prior[None, :]

        Y_prior = np.tile(prior, (n_total, 1))
        Y_prior[tr_idx] = y_obs
        Y = Y_prior.copy()

        for _ in range(int(n_iters)):
            Y = float(alpha) * (A @ Y) + (1.0 - float(alpha)) * Y_prior
            Y[tr_idx] = y_obs

        va_probs = np.clip(Y[va_idx], 1e-6, None)
        va_probs /= np.sum(va_probs, axis=1, keepdims=True)
        te_probs = np.clip(Y[n_train:], 1e-6, None)
        te_probs /= np.sum(te_probs, axis=1, keepdims=True)

        val_idx_list.append(va_idx)
        val_probs_list.append(va_probs)
        test_probs_list.append(te_probs)

    return val_idx_list, val_probs_list, test_probs_list


def run_multirel_graph_lp(
    cfg: Any,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    splits_l1: list[FoldSplit] | None = None,
    splits_l2: list[FoldSplit] | None = None,
    X_train_tfidf_l2: csr_matrix | None = None,
    X_test_tfidf_l2: csr_matrix | None = None,
    alpha: float | None = None,
    n_iters: int | None = None,
    w_coauthor: float | None = None,
    w_tfidf: float | None = None,
    w_block: float | None = None,
    knn_k: int | None = None,
    block_k: int | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "multirel_graph_lp",
) -> ModelResult:
    """Train and evaluate Multi-Relational Graph Label Propagation (Layer 1 & Layer 2)."""
    del profile
    s2 = load_session2_settings(cfg)
    lp_cfg = dict(s2["models"].get("graph_lp", {}) or {})
    eff_alpha = float(lp_cfg.get("alpha", 0.70) if alpha is None else alpha)
    eff_iters = int(lp_cfg.get("n_iters", 15) if n_iters is None else n_iters)
    eff_wc = float(lp_cfg.get("w_coauthor", 0.35) if w_coauthor is None else w_coauthor)
    eff_wt = float(lp_cfg.get("w_tfidf", 0.45) if w_tfidf is None else w_tfidf)
    eff_wb = float(lp_cfg.get("w_block", 0.20) if w_block is None else w_block)
    eff_knn = int(lp_cfg.get("top_k_tfidf", 10) if knn_k is None else knn_k)
    eff_blk = int(lp_cfg.get("top_k_block", 10) if block_k is None else block_k)

    eff_seed = int(getattr(cfg, "seed", 42))
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    w_lt713 = float(getattr(cfg, "w_lt713", 0.5))
    save_dir = (out_dir or s2["models_dir"]) if save else None

    with resource_monitor(f"train:{name}", logger=_LOGGER) as st:
        train_df_clean, test_df_clean, X_tr_tfidf, X_te_tfidf = _resolve_session1_artifacts(
            cfg, train_df, test_df, X_train_tfidf_l2, X_test_tfidf_l2
        )

        if cache_l1 is None and splits_l1 is None:
            splits_l1 = build_layer1_splits(
                train_df_clean,
                n_splits=int(getattr(cfg, "n_splits", 5)),
                n_repeats=int(getattr(cfg, "n_repeats", 5)),
                seed=eff_seed,
                w_lt713=w_lt713,
                id_threshold=id_threshold,
            )
        if cache_l2 is None and splits_l2 is None:
            splits_l2 = build_layer2_author_group_splits(
                train_df_clean,
                n_splits=int(getattr(cfg, "n_splits", 5)),
                seed=eff_seed,
                w_lt713=w_lt713,
                id_threshold=id_threshold,
            )

        folds_l1 = _folds_from_cache_or_splits(cache_l1, splits_l1)
        folds_l2 = _folds_from_cache_or_splits(cache_l2, splits_l2)

        A = build_multirel_transition_matrix(
            train_df_clean,
            test_df_clean,
            X_tr_tfidf,
            X_te_tfidf,
            w_coauthor=eff_wc,
            w_tfidf=eff_wt,
            w_block=eff_wb,
            knn_k=eff_knn,
            block_k=eff_blk,
        )

        y_all = train_df_clean["Label"].to_numpy(dtype=np.int64)
        n_train = len(train_df_clean)
        n_test = len(test_df_clean)

        l1_va_idx, l1_va_probs, l1_te_probs = _propagate_fold_list(
            A, folds_l1, y_all, n_train, n_test, alpha=eff_alpha, n_iters=eff_iters
        )
        l2_va_idx, l2_va_probs, _ = _propagate_fold_list(
            A, folds_l2, y_all, n_train, n_test, alpha=eff_alpha, n_iters=eff_iters
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="graph_lp",
        formulation="multi_relational_harmonic_lp",
        train_df=train_df_clean,
        id_threshold=id_threshold,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "alpha": eff_alpha,
            "n_iters": eff_iters,
            "w_coauthor": eff_wc,
            "w_tfidf": eff_wt,
            "w_block": eff_wb,
            "knn_k": eff_knn,
            "block_k": eff_blk,
            "nnz_edges": int(A.nnz),
        },
        out_dir=save_dir,
    )


def train_graph_lp_model(
    cfg: Any,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    save: bool = True,
) -> list[ModelResult]:
    """Train Family 7 standalone model (multirel_graph_lp)."""
    return [
        run_multirel_graph_lp(
            cfg,
            profile=profile,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            train_df=train_df,
            test_df=test_df,
            out_dir=out_dir,
            save=save,
        )
    ]


def _load_session4_settings(cfg: Any, config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Session 4 YAML settings (falling back to configs/session4.yaml)."""
    rel_or_abs = config_path or "configs/session4.yaml"
    s4 = load_session2_settings(cfg, config_path=rel_or_abs)
    raw = s4.get("raw", {}) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})
    root = Path(s4["project_root"])

    def _res_path(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    s4["models_s4_dir"] = _res_path("models_s4_dir", "artifacts/session4/models")
    s4["artifacts_s4_dir"] = _res_path("artifacts_s4_dir", "artifacts/session4")
    s4["embeddings_dir"] = _res_path("embeddings_dir", "artifacts/session3/embeddings")
    s4["external_enrichment_path"] = _res_path(
        "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
    )
    return s4


def _build_cosine_knn_from_dense(embeddings: np.ndarray, top_k: int = 15) -> csr_matrix:
    """Build Top-k cosine k-NN graph over globally centered, L2-normalized embeddings."""
    n_papers = embeddings.shape[0]
    if n_papers <= 1 or embeddings.shape[1] == 0:
        return csr_matrix((n_papers, n_papers), dtype=np.float64)

    emb_c = embeddings.astype(np.float64) - np.mean(embeddings.astype(np.float64), axis=0, keepdims=True)
    emb_norm = normalize(emb_c, norm="l2", axis=1)
    sim = emb_norm @ emb_norm.T
    np.fill_diagonal(sim, -1.0)

    k_eff = min(int(top_k), n_papers - 1)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i in range(n_papers):
        row_sim = sim[i]
        cand = np.argpartition(row_sim, -k_eff)[-k_eff:]
        cand = cand[np.lexsort((cand, -row_sim[cand]))]
        for j in cand:
            w = float(row_sim[j])
            if w > 0.0:
                rows.append(i)
                cols.append(int(j))
                vals.append(w)

    if not rows:
        return csr_matrix((n_papers, n_papers), dtype=np.float64)
    return _row_norm(csr_matrix((vals, (rows, cols)), shape=(n_papers, n_papers), dtype=np.float64))


def _build_direct_citation_adj(direct_neighbors: list[tuple[int, ...]], n_total: int) -> csr_matrix:
    """Build row-normalized undirected direct-citation adjacency matrix."""
    rows: list[int] = []
    cols: list[int] = []
    for u, nbrs in enumerate(direct_neighbors):
        for v in nbrs:
            if v != u:
                rows.append(u)
                cols.append(int(v))
    if not rows:
        return csr_matrix((n_total, n_total), dtype=np.float64)
    vals = np.ones(len(rows), dtype=np.float64)
    return _row_norm(csr_matrix((vals, (rows, cols)), shape=(n_total, n_total), dtype=np.float64))


def _build_shared_institution_adj(insts_all: list[list[str]], n_total: int) -> csr_matrix:
    """Build Paper-Institution-Paper shared institution adjacency (row-normalized)."""
    inst_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for p_idx, insts in enumerate(insts_all):
        for ins in insts:
            s = str(ins).strip().lower()
            if not s:
                continue
            i_idx = inst_to_idx.get(s)
            if i_idx is None:
                i_idx = len(inst_to_idx)
                inst_to_idx[s] = i_idx
            rows.append(p_idx)
            cols.append(i_idx)
    if not rows:
        return csr_matrix((n_total, n_total), dtype=np.float64)
    H = csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_total, len(inst_to_idx)), dtype=np.float64)
    adj = (H @ H.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    return _row_norm(adj)


def build_4layer_transition_components(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    specter2_embeddings: np.ndarray,
    cfg: Any,
    *,
    bib_k: int = 15,
    specter_k: int = 15,
    block_k: int = 10,
) -> dict[str, csr_matrix]:
    """Build the 4 strictly unsupervised graph layers (A_cite, A_specter, A_coauth, A_block)."""
    from src.features.citation_graph import _resolve_enrichment_splits, prepare_citation_graph_context
    from src.features.nested_oof_cache import _merge_recovered_authors_into_df

    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)
    _, _, x_refs_tr, x_refs_te, cit_ctx = prepare_citation_graph_context(
        train_df=train_df,
        test_df=test_df,
        enrichment_df=pd.concat([enr_tr, enr_te], axis=0, ignore_index=True),
        cfg=cfg,
    )

    n_total = len(train_df) + len(test_df)
    x_refs_all = sparse.vstack([x_refs_tr, x_refs_te], format="csr")
    A_bib = _build_tfidf_knn_adjacency(x_refs_all, knn_k=bib_k)
    A_dir = _build_direct_citation_adj(cit_ctx["direct_neighbors"], n_total)
    A_cite = _row_norm((0.6 * A_bib + 0.4 * A_dir).tocsr())

    A_specter = _build_cosine_knn_from_dense(specter2_embeddings, top_k=specter_k)

    tr_rec = _merge_recovered_authors_into_df(train_df, enr_tr)
    te_rec = _merge_recovered_authors_into_df(test_df, enr_te)
    all_rec_df = pd.concat([tr_rec, te_rec], axis=0, ignore_index=True)
    A_rec_coauth = _build_coauthor_adjacency(all_rec_df)
    A_inst = _build_shared_institution_adj(cit_ctx["insts_all"], n_total)
    A_coauth = _row_norm((0.75 * A_rec_coauth + 0.25 * A_inst).tocsr())

    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    A_block = _build_block_proximity_adjacency(all_df, block_k=block_k)

    return {
        "A_cite": A_cite,
        "A_specter": A_specter,
        "A_coauth": A_coauth,
        "A_block": A_block,
    }


def _combine_4layer_transition(
    layers: dict[str, csr_matrix],
    w_cite: float,
    w_specter: float,
    w_coauth: float,
    w_block: float,
) -> csr_matrix:
    """Combine 4 row-normalized transition layers into a strictly row-stochastic matrix."""
    A_comb = (
        float(w_cite) * layers["A_cite"]
        + float(w_specter) * layers["A_specter"]
        + float(w_coauth) * layers["A_coauth"]
        + float(w_block) * layers["A_block"]
    ).tocsr()
    row_sums = np.asarray(A_comb.sum(axis=1)).ravel()
    isolated = (row_sums <= 1e-12).astype(np.float64)
    if np.any(isolated > 0.0):
        A_comb = (A_comb + diags(isolated)).tocsr()
    return _row_norm(A_comb)


def run_graph_lp_v2_4layer(
    cfg: Any,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    specter2_embeddings: np.ndarray | None = None,
    n_iters: int = 15,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "graph_lp_v2_4layer",
) -> ModelResult:
    """Train and tune 4-layer semi-supervised Graph LP v2 strictly on Repeat-0 OOF id>=713."""
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.models.base import evaluate_model_predictions

    s4 = _load_session4_settings(cfg)
    eff_seed = int(getattr(cfg, "seed", 42))
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    w_lt713 = float(s4.get("w_lt713", getattr(cfg, "w_lt713", 0.75)))
    dup_weight = float(s4.get("dup_weight", 0.5))
    save_dir = (Path(out_dir) if out_dir is not None else Path(s4["models_s4_dir"])) if save else None

    with resource_monitor(f"train:{name}", logger=_LOGGER) as st:
        if train_df is None or test_df is None:
            train_df_clean, test_df_clean, _, _ = _resolve_session1_artifacts(
                cfg, train_df, test_df, None, None
            )
        else:
            train_df_clean, test_df_clean = train_df, test_df

        if cache_l1 is None:
            cache_l1 = build_or_load_session3_nested_oof_cache(
                cfg, profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
            )
        if cache_l2 is None:
            cache_l2 = build_or_load_session3_nested_oof_cache(
                cfg, profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
            )

        if enrichment_df is None:
            enr_path = Path(s4["external_enrichment_path"])
            if not enr_path.exists():
                raise FileNotFoundError(f"Scholarly enrichment parquet not found: {enr_path}")
            enrichment_df = pd.read_parquet(enr_path)

        if specter2_embeddings is None:
            sp_path = Path(s4["embeddings_dir"]) / "specter2.npz"
            if not sp_path.exists():
                raise FileNotFoundError(f"Cached specter2 embeddings not found: {sp_path}")
            with np.load(sp_path, allow_pickle=False) as zf:
                specter2_embeddings = np.vstack([zf["X_train"], zf["X_test"]]).astype(np.float32)

        layers = build_4layer_transition_components(
            train_df=train_df_clean,
            test_df=test_df_clean,
            enrichment_df=enrichment_df,
            specter2_embeddings=specter2_embeddings,
            cfg=cfg,
            bib_k=15,
            specter_k=15,
            block_k=10,
        )

        folds_l1 = _folds_from_cache_or_splits(cache_l1, None)
        folds_l2 = _folds_from_cache_or_splits(cache_l2, None)
        rep0_indices = [
            k for k, f in enumerate(cache_l1["folds"]) if int(f.get("repeat_idx", k // 5)) == 0
        ]
        if not rep0_indices:
            rep0_indices = list(range(min(5, len(folds_l1))))
        folds_rep0 = [folds_l1[k] for k in rep0_indices]

        y_all = train_df_clean["Label"].to_numpy(dtype=np.int64)
        ids_all = train_df_clean["id"].to_numpy(dtype=np.int64)
        ge713_mask = ids_all >= id_threshold
        ids_ge = ids_all[ge713_mask]
        y_ge = y_all[ge713_mask]
        fzm_ge = (
            (train_df_clean["is_non_paper_header"].to_numpy()[ge713_mask] == 1)
            if "is_non_paper_header" in train_df_clean.columns
            else np.zeros(len(ids_ge), dtype=bool)
        )
        n_train = len(train_df_clean)
        n_test = len(test_df_clean)

        weight_grid: list[tuple[float, float, float, float]] = [
            (0.35, 0.35, 0.20, 0.10),
            (0.30, 0.40, 0.20, 0.10),
            (0.25, 0.45, 0.20, 0.10),
            (0.40, 0.30, 0.20, 0.10),
            (0.25, 0.35, 0.25, 0.15),
            (0.30, 0.30, 0.25, 0.15),
            (0.20, 0.40, 0.25, 0.15),
            (0.35, 0.35, 0.15, 0.15),
            (0.40, 0.35, 0.15, 0.10),
            (0.20, 0.50, 0.20, 0.10),
            (0.30, 0.35, 0.20, 0.15),
            (0.25, 0.25, 0.35, 0.15),
        ]
        alpha_grid = (0.55, 0.65, 0.75)

        best_score = (-1.0, -999.0)
        best_cfg = (weight_grid[0], 0.65)
        for wc, ws, wca, wb in weight_grid:
            A_cand = _combine_4layer_transition(layers, wc, ws, wca, wb)
            for cand_alpha in alpha_grid:
                r0_va_idx, r0_va_probs, _ = _propagate_fold_list(
                    A_cand, folds_rep0, y_all, n_train, n_test, alpha=cand_alpha, n_iters=n_iters
                )
                oof_p = np.zeros((n_train, 5), dtype=np.float64)
                cnt = np.zeros(n_train, dtype=np.int64)
                for va_i, pr_i in zip(r0_va_idx, r0_va_probs):
                    oof_p[va_i] += pr_i
                    cnt[va_i] += 1
                oof_ge = oof_p[ge713_mask] / np.maximum(1, cnt[ge713_mask])[:, None]
                oof_ge = np.clip(oof_ge, 1e-6, None)
                oof_ge /= np.sum(oof_ge, axis=1, keepdims=True)
                m_r0 = evaluate_model_predictions(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    force_zero_ge=fzm_ge,
                    probs=oof_ge,
                    n_trials=200,
                    seed=eff_seed,
                    use_overrides=False,
                    target_eval_n=target_eval_n,
                )
                cand_score = (float(m_r0["mean_298"]), -float(m_r0["logloss_cal"]))
                if cand_score > best_score:
                    best_score = cand_score
                    best_cfg = ((wc, ws, wca, wb), cand_alpha)

        (best_wc, best_ws, best_wca, best_wb), best_alpha = best_cfg
        A_best = _combine_4layer_transition(layers, best_wc, best_ws, best_wca, best_wb)

        l1_va_idx, l1_va_probs, l1_te_probs = _propagate_fold_list(
            A_best, folds_l1, y_all, n_train, n_test, alpha=best_alpha, n_iters=n_iters
        )
        l2_va_idx, l2_va_probs, _ = _propagate_fold_list(
            A_best, folds_l2, y_all, n_train, n_test, alpha=best_alpha, n_iters=n_iters
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="graph_lp_v2",
        formulation="4layer_pure_semisupervised_lp",
        train_df=train_df_clean,
        id_threshold=id_threshold,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "alpha": float(best_alpha),
            "n_iters": int(n_iters),
            "w_cite": float(best_wc),
            "w_specter": float(best_ws),
            "w_coauth": float(best_wca),
            "w_block": float(best_wb),
            "rep0_tuned_mean_298": float(best_score[0]),
            "nnz_edges": int(A_best.nnz),
        },
        out_dir=save_dir,
    )


def run_session4_graph_lp_v2_model(
    cfg: Any,
    profile: RuntimeProfile | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    specter2_embeddings: np.ndarray | None = None,
    out_dir: Path | None = None,
    save: bool = True,
) -> list[ModelResult]:
    """Train Session 4 Family 7 model (graph_lp_v2_4layer) and save to artifacts/session4/models."""
    return [
        run_graph_lp_v2_4layer(
            cfg,
            profile=profile,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            train_df=train_df,
            test_df=test_df,
            enrichment_df=enrichment_df,
            specter2_embeddings=specter2_embeddings,
            out_dir=out_dir,
            save=save,
        )
    ]

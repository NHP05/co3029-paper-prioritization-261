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


def _build_coauthor_adj_from_series(author_lists: list[list[str]], n_total: int) -> csr_matrix:
    """Build Paper-Author-Paper co-authorship adjacency from merged recovered author lists."""
    author_to_idx: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for p_idx, auths in enumerate(author_lists):
        seen: set[str] = set()
        for auth in auths:
            s = str(auth).strip()
            if not s or s in seen:
                continue
            seen.add(s)
            a_idx = author_to_idx.get(s)
            if a_idx is None:
                a_idx = len(author_to_idx)
                author_to_idx[s] = a_idx
            rows.append(p_idx)
            cols.append(a_idx)

    if not rows:
        return csr_matrix((n_total, n_total), dtype=np.float64)

    H = csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_total, len(author_to_idx)),
        dtype=np.float64,
    )
    adj = (H @ H.T).tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    return _row_norm(adj)


def build_5layer_transition_components(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    dual_view_embeddings: list[np.ndarray],
    cfg: Any,
    *,
    top_k_semantic: int = 12,
    top_k_topics: int = 10,
    top_k_block: int = 10,
    bib_k: int = 15,
) -> dict[str, csr_matrix]:
    """Build the 5 strictly unsupervised graph layers for Session 6 Graph LP v3."""
    from src.features.citation_graph import (
        _build_token_list_tfidf,
        _resolve_enrichment_splits,
        prepare_citation_graph_context,
    )
    from src.features.coauthor_graph import merge_recovered_authors_series

    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)
    _, _, x_refs_tr, x_refs_te, cit_ctx = prepare_citation_graph_context(
        train_df=train_df,
        test_df=test_df,
        enrichment_df=pd.concat([enr_tr, enr_te], axis=0, ignore_index=True),
        cfg=cfg,
    )
    n_total = len(train_df) + len(test_df)

    # (1) Recovered-author coauthorship
    rec_tr = merge_recovered_authors_series(train_df, enr_tr).tolist()
    rec_te = merge_recovered_authors_series(test_df, enr_te).tolist()
    A_coauthor = _build_coauthor_adj_from_series(rec_tr + rec_te, n_total)

    # (2) Dual-View semantic k-NN (center & L2-norm each view, concatenate, top-k cosine k-NN)
    centered_parts: list[np.ndarray] = []
    for emb in dual_view_embeddings:
        emb_f = emb.astype(np.float64)
        emb_c = emb_f - np.mean(emb_f, axis=0, keepdims=True)
        centered_parts.append(normalize(emb_c, norm="l2", axis=1))
    if centered_parts:
        sem_comb = normalize(np.hstack(centered_parts), norm="l2", axis=1)
        A_semantic_knn = _build_cosine_knn_from_dense(sem_comb, top_k=top_k_semantic)
    else:
        A_semantic_knn = csr_matrix((n_total, n_total), dtype=np.float64)

    # (3) Direct + bibliographic-coupling citation graph
    x_refs_all = sparse.vstack([x_refs_tr, x_refs_te], format="csr")
    A_bib = _build_tfidf_knn_adjacency(x_refs_all, knn_k=bib_k)
    A_dir = _build_direct_citation_adj(cit_ctx["direct_neighbors"], n_total)
    A_citation = _row_norm((0.6 * A_bib + 0.4 * A_dir).tocsr())

    # (4) Shared institution + topics graph
    A_inst = _build_shared_institution_adj(cit_ctx["insts_all"], n_total)
    x_topics = _build_token_list_tfidf(cit_ctx["topics_all"], min_df=2)
    A_topics = _build_tfidf_knn_adjacency(x_topics, knn_k=top_k_topics)
    A_institution_topics = _row_norm((0.5 * A_inst + 0.5 * A_topics).tocsr())

    # (5) Block-proximity graph
    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    A_block = _build_block_proximity_adjacency(all_df, block_k=top_k_block)

    return {
        "A_coauthor": A_coauthor,
        "A_semantic_knn": A_semantic_knn,
        "A_citation": A_citation,
        "A_institution_topics": A_institution_topics,
        "A_block": A_block,
    }


def _combine_5layer_transition(
    layers: dict[str, csr_matrix],
    weights: dict[str, float],
) -> csr_matrix:
    """Combine 5 row-normalized transition layers into a strictly row-stochastic matrix."""
    A_comb = (
        float(weights["w_coauthor"]) * layers["A_coauthor"]
        + float(weights["w_semantic_knn"]) * layers["A_semantic_knn"]
        + float(weights["w_citation"]) * layers["A_citation"]
        + float(weights["w_institution_topics"]) * layers["A_institution_topics"]
        + float(weights["w_block"]) * layers["A_block"]
    ).tocsr()
    row_sums = np.asarray(A_comb.sum(axis=1)).ravel()
    isolated = (row_sums <= 1e-12).astype(np.float64)
    if np.any(isolated > 0.0):
        A_comb = (A_comb + diags(isolated)).tocsr()
    return _row_norm(A_comb)


def _propagate_fold_list_v3(
    A: csr_matrix,
    fold_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_all: np.ndarray,
    n_train: int,
    n_test: int,
    *,
    alpha: float,
    n_iters: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Run harmonic label propagation clamping ONLY tr_idx labels (val_idx and test clamped to 0)."""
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

        # Strictly clamp ONLY tr_idx; val_idx and test nodes remain 0
        Y_prior = np.zeros((n_total, 5), dtype=np.float64)
        Y_prior[tr_idx] = y_obs
        Y = Y_prior.copy()

        for _ in range(int(n_iters)):
            Y = float(alpha) * (A @ Y) + (1.0 - float(alpha)) * Y_prior
            Y[tr_idx] = y_obs

        def _normalize_unlabeled(mat: np.ndarray) -> np.ndarray:
            row_s = np.sum(mat, axis=1, keepdims=True)
            filled = np.where(row_s > 1e-12, mat, prior[None, :])
            clipped = np.clip(filled, 1e-6, None)
            return clipped / np.sum(clipped, axis=1, keepdims=True)

        val_idx_list.append(va_idx)
        val_probs_list.append(_normalize_unlabeled(Y[va_idx]))
        test_probs_list.append(_normalize_unlabeled(Y[n_train:]))

    return val_idx_list, val_probs_list, test_probs_list


def run_session6_graph_lp_v3_model(
    cfg: Any = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session6.yaml",
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "graph_lp_v3_5layer",
) -> ModelResult:
    """Train Session 6 5-layer semi-supervised Graph LP v3 and save `graph_lp_v3_5layer`."""
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.features.stage2_stack_features import load_session6_settings
    from src.utils.config import load_config
    from src.utils.hardware_runtime import detect_hardware_profile

    eff_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s6 = load_session6_settings(eff_cfg, config_path=config_path)

    eff_seed = int(s6["seed"])
    id_threshold = int(s6["id_threshold"])
    n_trials = int(s6["n_sim_trials"])
    target_eval_n = int(s6["target_eval_n"])
    w_lt713 = float(s6["w_lt713"])
    dup_weight = float(s6["dup_weight"])
    save_dir = (Path(out_dir) if out_dir is not None else Path(s6["models_s6_dir"])) if save else None

    lp_cfg = dict(s6.get("models_s6", {}).get("graph_lp_v3", {}) or {})
    weights = {
        "w_coauthor": float(lp_cfg.get("w_coauthor", 0.22)),
        "w_semantic_knn": float(lp_cfg.get("w_semantic_knn", 0.35)),
        "w_citation": float(lp_cfg.get("w_citation", 0.20)),
        "w_institution_topics": float(lp_cfg.get("w_institution_topics", 0.13)),
        "w_block": float(lp_cfg.get("w_block", 0.10)),
    }
    top_k_semantic = int(lp_cfg.get("top_k_semantic", 12))
    top_k_block = int(lp_cfg.get("top_k_block", 10))
    top_k_topics = int(lp_cfg.get("top_k_topics", 10))
    alpha = float(lp_cfg.get("alpha", 0.65))
    n_iters = int(lp_cfg.get("n_iters", 15))

    with resource_monitor(f"session6:{name}", logger=_LOGGER) as st:
        s1_dir = Path(s6["artifacts_dir"])
        if train_df is None or test_df is None:
            p_tr = s1_dir / "train_clean.parquet"
            p_te = s1_dir / "test_clean.parquet"
            if p_tr.exists() and p_te.exists():
                train_df_clean = pd.read_parquet(p_tr) if train_df is None else train_df
                test_df_clean = pd.read_parquet(p_te) if test_df is None else test_df
            else:
                raw_tr, raw_te, _ = load_raw_datasets(eff_cfg)
                train_df_clean = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold) if train_df is None else train_df
                test_df_clean = clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold) if test_df is None else test_df
        else:
            train_df_clean, test_df_clean = train_df, test_df

        if cache_l1 is None:
            cache_l1 = build_or_load_session3_nested_oof_cache(
                eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
            )
        if cache_l2 is None:
            cache_l2 = build_or_load_session3_nested_oof_cache(
                eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
            )

        if enrichment_df is None:
            enr_path = Path(s6["external_enrichment_path"])
            if not enr_path.exists():
                raise FileNotFoundError(f"Scholarly enrichment parquet not found: {enr_path}")
            enrichment_df = pd.read_parquet(enr_path)

        # Load Dual-View embeddings from Session 5 cache
        raw_cfg = s6.get("raw", {}) or {}
        root = Path(s6["project_root"])
        emb_rel = raw_cfg.get("embeddings_s5_dir", (raw_cfg.get("paths", {}) or {}).get("embeddings_s5_dir", "artifacts/session5/embeddings"))
        emb_dir = Path(str(emb_rel))
        if not emb_dir.is_absolute():
            emb_dir = root / emb_dir

        dv_cfg = dict(s6.get("dual_view_embeddings", {}) or {})
        dv_encoders = list((dv_cfg.get("encoders") or {"specter2": "", "bge_large": "", "e5_large_v2": ""}).keys())
        dv_views = list(dv_cfg.get("views") or ["view_t", "view_f"])

        tr_ids = train_df_clean["id"].to_numpy(dtype=np.int64)
        te_ids = test_df_clean["id"].to_numpy(dtype=np.int64)
        dv_embeddings: list[np.ndarray] = []
        for enc_name in dv_encoders:
            for view in dv_views:
                npz_p = emb_dir / f"{enc_name}__{view}.npz"
                if not npz_p.exists():
                    raise FileNotFoundError(f"Missing Session 5 dual-view cache: {npz_p}")
                with np.load(npz_p, allow_pickle=False) as zf:
                    if not (np.array_equal(zf["train_ids"], tr_ids) and np.array_equal(zf["test_ids"], te_ids)):
                        raise ValueError(f"ID alignment mismatch in {npz_p}")
                    dv_embeddings.append(np.vstack([zf["X_train"], zf["X_test"]]).astype(np.float32))

        layers = build_5layer_transition_components(
            train_df=train_df_clean,
            test_df=test_df_clean,
            enrichment_df=enrichment_df,
            dual_view_embeddings=dv_embeddings,
            cfg=eff_cfg,
            top_k_semantic=top_k_semantic,
            top_k_topics=top_k_topics,
            top_k_block=top_k_block,
        )
        A_comb = _combine_5layer_transition(layers, weights)

        folds_l1 = _folds_from_cache_or_splits(cache_l1, None)
        folds_l2 = _folds_from_cache_or_splits(cache_l2, None)
        y_all = train_df_clean["Label"].to_numpy(dtype=np.int64)
        n_train = len(train_df_clean)
        n_test = len(test_df_clean)

        l1_va_idx, l1_va_probs, l1_te_probs = _propagate_fold_list_v3(
            A_comb, folds_l1, y_all, n_train, n_test, alpha=alpha, n_iters=n_iters
        )
        l2_va_idx, l2_va_probs, _ = _propagate_fold_list_v3(
            A_comb, folds_l2, y_all, n_train, n_test, alpha=alpha, n_iters=n_iters
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="graph_lp_v3",
        formulation="5layer_semisupervised_strict_clamp_lp",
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
            **weights,
            "top_k_semantic": top_k_semantic,
            "top_k_topics": top_k_topics,
            "top_k_block": top_k_block,
            "alpha": alpha,
            "n_iters": n_iters,
            "nnz_edges": int(A_comb.nnz),
        },
        out_dir=save_dir,
    )


def _build_text_tfidf_knn_layer(
    texts: list[str],
    knn_k: int,
    *,
    min_df: int = 2,
    max_features: int = 20000,
) -> csr_matrix:
    """Build Top-k TF-IDF cosine k-NN adjacency from unlabeled text strings."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    n_papers = len(texts)
    if n_papers <= 1 or not any(bool(str(t).strip()) for t in texts):
        return csr_matrix((n_papers, n_papers), dtype=np.float64)

    eff_min_df = min_df if sum(1 for t in texts if str(t).strip()) >= max(10, min_df) else 1
    try:
        mat = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=eff_min_df,
            lowercase=True,
            sublinear_tf=True,
            token_pattern=r"[A-Za-z0-9_]{2,}",
            max_features=max_features,
            dtype=np.float32,
        ).fit_transform(texts)
    except ValueError:
        try:
            mat = TfidfVectorizer(
                ngram_range=(1, 1),
                min_df=1,
                lowercase=True,
                sublinear_tf=True,
                token_pattern=r"[^\s]+",
                max_features=max_features,
                dtype=np.float32,
            ).fit_transform(texts)
        except ValueError:
            return csr_matrix((n_papers, n_papers), dtype=np.float64)

    return _build_tfidf_knn_adjacency(mat.tocsr(), knn_k=knn_k)


def _merge_v3_recovered_authors(
    df: pd.DataFrame,
    enr_split: pd.DataFrame,
    v3_split: pd.DataFrame,
) -> list[list[str]]:
    """Merge raw canonical_authors, enrichment recovered_authors_json, and deep_v3 author_display_names_json."""
    from src.features.coauthor_graph import merge_recovered_authors_series
    from src.utils.io_cleaner import canonicalize_author

    base_lists = merge_recovered_authors_series(df, enr_split).tolist()
    if "author_display_names_json" not in v3_split.columns:
        return base_lists

    disp_raw = v3_split["author_display_names_json"].fillna("[]").tolist()
    merged: list[list[str]] = []
    for base, dj in zip(base_lists, disp_raw):
        seen = {str(a).strip() for a in base if str(a).strip()}
        cur = [str(a).strip() for a in base if str(a).strip()]
        try:
            items = json.loads(str(dj)) if dj else []
        except Exception:
            items = []
        if isinstance(items, list):
            for name in items:
                ca = canonicalize_author(str(name))
                if ca and ca not in seen:
                    seen.add(ca)
                    cur.append(ca)
        merged.append(cur)
    return merged


def _strip_dup_overlap_folds(
    fold_tuples: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    dup_groups: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Remove any train_idx rows sharing a duplicate group with val_idx (strict 0% dup overlap)."""
    cleaned: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx, tr_w in fold_tuples:
        val_dups = set(dup_groups[va_idx].tolist())
        keep_mask = np.array([int(dup_groups[r]) not in val_dups for r in tr_idx.tolist()], dtype=bool)
        cleaned.append((tr_idx[keep_mask], va_idx, tr_w[keep_mask]))
    return cleaned


def build_6layer_transition_components(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    deep_v3_df: pd.DataFrame | None,
    semantic_embeddings: list[np.ndarray],
    cfg: Any,
    *,
    top_k_semantic: int = 12,
    top_k_topics: int = 10,
    top_k_venues: int = 10,
    top_k_block: int = 10,
    bib_k: int = 15,
) -> dict[str, csr_matrix]:
    """Build the 6 strictly unlabeled graph layers for Session 8 Graph LP v4."""
    from src.features.citation_graph import _resolve_enrichment_splits, prepare_citation_graph_context

    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)
    v3_tr, v3_te = _resolve_enrichment_splits(train_df, test_df, deep_v3_df, cfg)
    _, _, x_refs_tr, x_refs_te, cit_ctx = prepare_citation_graph_context(
        train_df=train_df,
        test_df=test_df,
        enrichment_df=pd.concat([enr_tr, enr_te], axis=0, ignore_index=True),
        cfg=cfg,
    )
    n_total = len(train_df) + len(test_df)
    v3_all = pd.concat([v3_tr, v3_te], axis=0, ignore_index=True)

    # (1) Recovered coauthor graph (raw + scholarly_enrichment + deep_scholarly_v3 display names)
    auth_tr = _merge_v3_recovered_authors(train_df, enr_tr, v3_tr)
    auth_te = _merge_v3_recovered_authors(test_df, enr_te, v3_te)
    A_coauthor = _build_coauthor_adj_from_series(auth_tr + auth_te, n_total)

    # (2) Author career topic similarity (100% unlabeled TF-IDF cosine top-k)
    career_texts = (
        v3_all["author_career_topics_summary"].fillna("").astype(str).tolist()
        if "author_career_topics_summary" in v3_all.columns
        else [""] * n_total
    )
    A_author_career_topics = _build_text_tfidf_knn_layer(career_texts, knn_k=top_k_topics)

    # (3) Citing + cited venue + citing topics similarity (100% unlabeled TF-IDF cosine top-k)
    cited_v = (
        v3_all["cited_venues_top5"].fillna("").astype(str).tolist()
        if "cited_venues_top5" in v3_all.columns
        else [""] * n_total
    )
    citing_v = (
        v3_all["citing_venues_top5"].fillna("").astype(str).tolist()
        if "citing_venues_top5" in v3_all.columns
        else [""] * n_total
    )
    citing_t = (
        v3_all["citing_topics_top5"].fillna("").astype(str).tolist()
        if "citing_topics_top5" in v3_all.columns
        else [""] * n_total
    )
    venue_combo_texts = [f"{a} {b} {c}".strip() for a, b, c in zip(cited_v, citing_v, citing_t)]
    A_citing_cited_venues = _build_text_tfidf_knn_layer(venue_combo_texts, knn_k=top_k_venues)

    # (4) Semantic kNN v3 (mean cosine over bge_large__view_f + e5_large_v2__view_f)
    centered_parts: list[np.ndarray] = []
    for emb in semantic_embeddings:
        emb_f = emb.astype(np.float64)
        emb_c = emb_f - np.mean(emb_f, axis=0, keepdims=True)
        centered_parts.append(normalize(emb_c, norm="l2", axis=1))
    if centered_parts:
        sem_comb = normalize(np.hstack(centered_parts), norm="l2", axis=1)
        A_semantic_knn = _build_cosine_knn_from_dense(sem_comb, top_k=top_k_semantic)
    else:
        A_semantic_knn = csr_matrix((n_total, n_total), dtype=np.float64)

    # (5) Direct citation + bibliographic coupling (canonical refs from scholarly_enrichment)
    x_refs_all = sparse.vstack([x_refs_tr, x_refs_te], format="csr")
    A_bib = _build_tfidf_knn_adjacency(x_refs_all, knn_k=bib_k)
    A_dir = _build_direct_citation_adj(cit_ctx["direct_neighbors"], n_total)
    A_direct_citation = _row_norm((0.6 * A_bib + 0.4 * A_dir).tocsr())

    # (6) Within-(venue, year) block proximity
    all_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    A_block = _build_block_proximity_adjacency(all_df, block_k=top_k_block)

    return {
        "A_coauthor": A_coauthor,
        "A_author_career_topics": A_author_career_topics,
        "A_citing_cited_venues": A_citing_cited_venues,
        "A_semantic_knn": A_semantic_knn,
        "A_direct_citation": A_direct_citation,
        "A_block": A_block,
    }


def _combine_6layer_transition(
    layers: dict[str, csr_matrix],
    weights: dict[str, float],
) -> csr_matrix:
    """Combine 6 row-normalized transition layers into a strictly row-stochastic matrix."""
    A_comb = (
        float(weights["w_coauthor"]) * layers["A_coauthor"]
        + float(weights["w_author_career_topics"]) * layers["A_author_career_topics"]
        + float(weights["w_citing_cited_venues"]) * layers["A_citing_cited_venues"]
        + float(weights["w_semantic_knn"]) * layers["A_semantic_knn"]
        + float(weights["w_direct_citation"]) * layers["A_direct_citation"]
        + float(weights["w_block"]) * layers["A_block"]
    ).tocsr()
    row_sums = np.asarray(A_comb.sum(axis=1)).ravel()
    isolated = (row_sums <= 1e-12).astype(np.float64)
    if np.any(isolated > 0.0):
        A_comb = (A_comb + diags(isolated)).tocsr()
    return _row_norm(A_comb)


def run_session8_graph_lp_v4_model(
    cfg: Any = None,
    profile: RuntimeProfile | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    force_rebuild: bool = False,
    config_path: str | Path = "configs/session8.yaml",
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "graph_lp_v4_6layer",
) -> ModelResult:
    """Train Session 8 6-layer transductive Graph LP v4 (`graph_lp_v4_6layer`)."""
    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.features.stage2_full2494_bridge import load_session8_settings
    from src.utils.config import load_config
    from src.utils.hardware_runtime import detect_hardware_profile
    from src.utils.io_cleaner import build_duplicate_group_ids

    del force_rebuild  # Graph LP v4 runs quickly from cached embeddings/parquets.
    eff_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s8 = load_session8_settings(eff_cfg, config_path=config_path)

    eff_seed = int(s8["seed"])
    id_threshold = int(s8["id_threshold"])
    n_trials = int(s8["n_sim_trials"])
    target_eval_n = int(s8["target_eval_n"])
    w_lt713 = float(s8["w_lt713"])
    dup_weight = float(s8["dup_weight"])
    save_dir = (Path(out_dir) if out_dir is not None else Path(s8["models_s8_dir"])) if save else None

    lp_cfg = dict(s8.get("models_s8", {}).get("graph_lp_v4", {}) or {})
    weights = {
        "w_coauthor": float(lp_cfg.get("w_coauthor", 0.20)),
        "w_author_career_topics": float(lp_cfg.get("w_author_career_topics", 0.16)),
        "w_citing_cited_venues": float(lp_cfg.get("w_citing_cited_venues", 0.16)),
        "w_semantic_knn": float(lp_cfg.get("w_semantic_knn", 0.24)),
        "w_direct_citation": float(lp_cfg.get("w_direct_citation", 0.14)),
        "w_block": float(lp_cfg.get("w_block", 0.10)),
    }
    top_k_semantic = int(lp_cfg.get("top_k_semantic", 12))
    top_k_topics = int(lp_cfg.get("top_k_topics", 10))
    top_k_venues = int(lp_cfg.get("top_k_venues", 10))
    top_k_block = int(lp_cfg.get("top_k_block", 10))
    alpha = float(lp_cfg.get("alpha", 0.65))
    n_iters = int(lp_cfg.get("n_iters", 15))

    with resource_monitor(f"session8:{name}", logger=_LOGGER) as st:
        s1_dir = Path(s8["artifacts_dir"])
        if train_df is None or test_df is None:
            p_tr = s1_dir / "train_clean.parquet"
            p_te = s1_dir / "test_clean.parquet"
            if p_tr.exists() and p_te.exists():
                train_df_clean = pd.read_parquet(p_tr) if train_df is None else train_df
                test_df_clean = pd.read_parquet(p_te) if test_df is None else test_df
            else:
                raw_tr, raw_te, _ = load_raw_datasets(eff_cfg)
                train_df_clean = (
                    clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)
                    if train_df is None
                    else train_df
                )
                test_df_clean = (
                    clean_dataframe(raw_te, is_train=False, id_threshold=id_threshold)
                    if test_df is None
                    else test_df
                )
        else:
            train_df_clean, test_df_clean = train_df, test_df

        if cache_l1 is None:
            cache_l1 = build_or_load_session3_nested_oof_cache(
                eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
            )
        if cache_l2 is None:
            cache_l2 = build_or_load_session3_nested_oof_cache(
                eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
            )

        if enrichment_df is None:
            enr_path = Path(s8["external_enrichment_path"])
            if not enr_path.exists():
                raise FileNotFoundError(f"Scholarly enrichment parquet not found: {enr_path}")
            enrichment_df = pd.read_parquet(enr_path)

        if deep_v3_df is None:
            v3_path = Path(s8["deep_enrichment_v3_path"])
            if not v3_path.exists():
                raise FileNotFoundError(f"Deep scholarly v3 parquet not found: {v3_path}")
            deep_v3_df = pd.read_parquet(v3_path)

        raw_cfg = s8.get("raw", {}) or {}
        root = Path(s8["project_root"])
        emb_rel = raw_cfg.get(
            "embeddings_s5_dir",
            (raw_cfg.get("paths", {}) or {}).get("embeddings_s5_dir", "artifacts/session5/embeddings"),
        )
        emb_dir = Path(str(emb_rel))
        if not emb_dir.is_absolute():
            emb_dir = root / emb_dir

        tr_ids = train_df_clean["id"].to_numpy(dtype=np.int64)
        te_ids = test_df_clean["id"].to_numpy(dtype=np.int64)
        semantic_embs: list[np.ndarray] = []
        for enc_key in ("bge_large__view_f", "e5_large_v2__view_f"):
            npz_p = emb_dir / f"{enc_key}.npz"
            if not npz_p.exists():
                raise FileNotFoundError(f"Missing Session 5 dual-view cache: {npz_p}")
            with np.load(npz_p, allow_pickle=False) as zf:
                if not (np.array_equal(zf["train_ids"], tr_ids) and np.array_equal(zf["test_ids"], te_ids)):
                    raise ValueError(f"ID alignment mismatch in {npz_p}")
                semantic_embs.append(np.vstack([zf["X_train"], zf["X_test"]]).astype(np.float32))

        layers = build_6layer_transition_components(
            train_df=train_df_clean,
            test_df=test_df_clean,
            enrichment_df=enrichment_df,
            deep_v3_df=deep_v3_df,
            semantic_embeddings=semantic_embs,
            cfg=eff_cfg,
            top_k_semantic=top_k_semantic,
            top_k_topics=top_k_topics,
            top_k_venues=top_k_venues,
            top_k_block=top_k_block,
        )
        A_comb = _combine_6layer_transition(layers, weights)

        dup_groups = build_duplicate_group_ids(train_df_clean)
        folds_l1 = _strip_dup_overlap_folds(_folds_from_cache_or_splits(cache_l1, None), dup_groups)
        folds_l2 = _strip_dup_overlap_folds(_folds_from_cache_or_splits(cache_l2, None), dup_groups)

        y_all = train_df_clean["Label"].to_numpy(dtype=np.int64)
        n_train = len(train_df_clean)
        n_test = len(test_df_clean)

        l1_va_idx, l1_va_probs, l1_te_probs = _propagate_fold_list_v3(
            A_comb, folds_l1, y_all, n_train, n_test, alpha=alpha, n_iters=n_iters
        )
        l2_va_idx, l2_va_probs, _ = _propagate_fold_list_v3(
            A_comb, folds_l2, y_all, n_train, n_test, alpha=alpha, n_iters=n_iters
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="graph_lp_v4",
        formulation="6layer_unlabeled_strict_clamp_lp",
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
            **weights,
            "top_k_semantic": top_k_semantic,
            "top_k_topics": top_k_topics,
            "top_k_venues": top_k_venues,
            "top_k_block": top_k_block,
            "alpha": alpha,
            "n_iters": n_iters,
            "nnz_edges": int(A_comb.nnz),
        },
        out_dir=save_dir,
    )

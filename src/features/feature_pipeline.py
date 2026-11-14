"""Unified Zero-Leakage Multi-Fold Feature Pipeline (`build_all_folds`).

Orchestrates per-fold feature extraction strictly inside `Train_Fold_k = (folds != k)`:
  1. Frozen sequential neural embeddings (`NeuralEmbedder`, 8 views, keyed by `id`)
  2. Multi-prototype, Top-K MaxSim, k-NN kernel, OOF probes, TF-IDF/SVD (`PrototypeAndTextMiner`)
  3. Cross-encoder Top-5 Pos / Top-5 Hard-Neg reranker & 8-fold Test parity (`CrossEncoderReranker`)
  4. Time-decayed co-author graph, DBLP blocks, EB stats, citations (`GraphAuthorMiner`)
  5. Pillar 1 (vMF + Bipartite Co-Clustering) & Pillar 2 (EFIM Emerging Patterns) (`PatternClusterMiner`)

Guarantees:
- Zero pre-CV fitting across train+test rows.
- Identical `feature_names` and `feature_groups` across `X_train_fold`, `X_val_fold`,
  `X_test_fold_k`, and across all folds `k = 0..K-1`.
- Optional SHA256-fingerprinted feature matrix caching under `<cache_dir>/features/`.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features._utils import (
    get_authors_missing_mask,
    get_frontmatter_mask,
    get_group_ids,
    get_target_domain_mask,
    sanitize_matrix,
)
from src.features.cross_encoder_reranker import CrossEncoderReranker
from src.features.graph_author_miner import GraphAuthorMiner
from src.features.neural_embedder import DEFAULT_MODEL_KEYS, NeuralEmbedder
from src.features.pattern_cluster_miner import PatternClusterMiner
from src.features.prototype_and_text_miner import PrototypeAndTextMiner, compute_fused_embedding


@dataclass
class FoldDataset:
    """Self-contained zero-leakage train/val/test tensors and metadata for a single fold `k`."""

    fold: int
    feature_names: List[str]
    feature_groups: Dict[str, List[int]]
    X_train_fold: np.ndarray
    X_val_fold: np.ndarray
    X_test_fold_k: np.ndarray
    y_train_fold: np.ndarray
    y_val_fold: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    train_meta: pd.DataFrame
    val_meta: pd.DataFrame
    test_meta: pd.DataFrame

    @property
    def X_train(self) -> np.ndarray:
        return self.X_train_fold

    @property
    def X_val(self) -> np.ndarray:
        return self.X_val_fold

    @property
    def X_test(self) -> np.ndarray:
        return self.X_test_fold_k

    @property
    def y_train(self) -> np.ndarray:
        return self.y_train_fold

    @property
    def y_val(self) -> np.ndarray:
        return self.y_val_fold


def resolve_features_cache_dir(cache_dir: str | Path) -> Path:
    """Normalizes `cache_dir` to `<root>/features`."""
    p = Path(cache_dir)
    if p.name == "features":
        return p
    return p / "features"


def _build_meta_frame(
    df: pd.DataFrame,
    group_ids: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Builds compact metadata DataFrame aligned 1:1 with feature matrix rows."""
    n = len(df)
    fm = get_frontmatter_mask(df)
    am = get_authors_missing_mask(df)
    tg = get_target_domain_mask(df)
    gids = group_ids if group_ids is not None else get_group_ids(df)

    meta_dict: Dict[str, Any] = {
        "id": pd.to_numeric(df["id"], errors="raise").to_numpy(dtype=np.int64),
        "venue": df["venue"].astype(str).to_numpy() if "venue" in df.columns else np.array(["unknown"] * n),
        "year": pd.to_numeric(df["year"], errors="coerce").fillna(2020).to_numpy(dtype=np.int64)
        if "year" in df.columns
        else np.full(n, 2020, dtype=np.int64),
        "is_target_domain": tg.astype(bool),
        "is_frontmatter": fm.astype(bool),
        "authors_missing": am.astype(bool),
        "paper_role": df["paper_role"].astype(str).to_numpy()
        if "paper_role" in df.columns
        else np.array(["THEORY_ALGO"] * n),
        "group_id": np.asarray(gids, dtype=np.int64),
    }
    if "title" in df.columns:
        meta_dict["title"] = df["title"].astype(str).to_numpy()
    if "Label" in df.columns:
        meta_dict["Label"] = pd.to_numeric(df["Label"], errors="coerce").fillna(1).to_numpy(dtype=np.int64)
    return pd.DataFrame(meta_dict)


def _align_folds_to_train(
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aligns fold assignments and group IDs strictly by paper `id` lookup."""
    train_ids = pd.to_numeric(train_df["id"], errors="raise").to_numpy(dtype=np.int64)
    f_ids = pd.to_numeric(folds_df["id"], errors="raise").to_numpy(dtype=np.int64)
    f_vals = pd.to_numeric(folds_df["fold"], errors="raise").to_numpy(dtype=np.int64)

    fold_map = dict(zip(f_ids.tolist(), f_vals.tolist()))
    missing = [int(pid) for pid in train_ids.tolist() if int(pid) not in fold_map]
    if missing:
        raise KeyError(f"`folds_df` missing {len(missing)} train IDs (sample: {missing[:5]})")

    fold_arr = np.array([fold_map[int(pid)] for pid in train_ids.tolist()], dtype=np.int64)
    group_ids = get_group_ids(train_df, folds_df=folds_df)
    return fold_arr, group_ids


def _append_group_block(
    all_names: List[str],
    all_groups: Dict[str, List[int]],
    block_names: Sequence[str],
    sub_group_map: Optional[Dict[str, List[int]]] = None,
    default_group: Optional[str] = None,
) -> None:
    """Appends block feature names and offsets subgroup index lists cleanly."""
    offset = len(all_names)
    all_names.extend(block_names)
    if sub_group_map:
        for grp_name, idxs in sub_group_map.items():
            all_groups.setdefault(grp_name, []).extend(offset + int(i) for i in idxs)
    elif default_group is not None:
        all_groups.setdefault(default_group, []).extend(offset + i for i in range(len(block_names)))


def _categorize_graph_and_pattern_groups(
    all_names: List[str],
    all_groups: Dict[str, List[int]],
    graph_names: Sequence[str],
    pattern_names: Sequence[str],
) -> None:
    """Registers disjoint semantic group indices for graph/metadata and pattern/cluster columns."""
    g_offset = len(all_names)
    all_names.extend(graph_names)
    for local_i, col in enumerate(graph_names):
        g_idx = g_offset + local_i
        if col.startswith(("author_", "coauthor_", "ppr_")):
            all_groups.setdefault("author_graph", []).append(g_idx)
        elif col.startswith(("dblp_", "venue_", "subvenue_")):
            all_groups.setdefault("dblp_venue", []).append(g_idx)
        else:
            all_groups.setdefault("metadata_citation", []).append(g_idx)

    p_offset = len(all_names)
    all_names.extend(pattern_names)
    for local_i, col in enumerate(pattern_names):
        g_idx = p_offset + local_i
        if col.startswith("cluster_"):
            all_groups.setdefault("vmf_bipartite", []).append(g_idx)
        else:
            all_groups.setdefault("emerging_patterns", []).append(g_idx)


def _compute_pipeline_fingerprint(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_arr: np.ndarray,
    group_ids: np.ndarray,
    model_keys: Sequence[str],
    include_reranker: bool,
    seed: int,
    train_embs: Dict[str, np.ndarray],
    test_embs: Dict[str, np.ndarray],
    rerank_cache_path: Path,
) -> str:
    """Computes tamper/mutation-sensitive SHA256 fingerprint for feature matrix caching."""
    h = hashlib.sha256()
    h.update(f"schema=v3_hierarchical_probes|keys={list(model_keys)}|rerank={include_reranker}|seed={seed}".encode("utf-8"))

    # Hash essential train/test row & label content so ANY mutation invalidates cache
    for prefix, df in (("tr", train_df), ("te", test_df)):
        cols = [
            c
            for c in (
                "id",
                "title",
                "venue",
                "year",
                "authors",
                "doi",
                "paper_role",
                "is_frontmatter",
                "is_target_domain",
                "abstract_or_tldr",
                "cites_within_0y",
                "cites_within_1y",
                "cites_within_2y",
                "Label",
            )
            if c in df.columns
        ]
        sub = df[cols].copy()
        for c in cols:
            h.update(f"{prefix}:{c}:".encode("utf-8"))
            h.update("|".join(str(x) for x in sub[c].tolist()).encode("utf-8", errors="replace"))

    h.update(np.asarray(fold_arr, dtype=np.int64).tobytes())
    h.update(np.asarray(group_ids, dtype=np.int64).tobytes())

    for mk in sorted(model_keys):
        tr_e = train_embs[mk]
        te_e = test_embs[mk]
        h.update(f"{mk}:{tr_e.shape}:{te_e.shape}".encode("utf-8"))
        # Hash lightweight deterministic sketch + full norm sum to detect modified in-memory arrays
        h.update(np.asarray(tr_e[: min(8, len(tr_e))], dtype=np.float32).tobytes())
        h.update(np.asarray(te_e[: min(8, len(te_e))], dtype=np.float32).tobytes())
        h.update(f"{float(np.sum(tr_e)):.6f}:{float(np.sum(te_e)):.6f}".encode("utf-8"))

    if include_reranker and rerank_cache_path.exists():
        st = rerank_cache_path.stat()
        h.update(f"ce:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))

    return h.hexdigest()


class FeaturePipeline:
    """Orchestrates strictly leak-free 8-fold feature construction and caching."""

    def __init__(
        self,
        cache_dir: str | Path = "artifacts",
        model_keys: Optional[Sequence[str]] = None,
        include_reranker: bool = True,
        svd_dim: int = 64,
        n_vmf_clusters: int = 24,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.features_dir = resolve_features_cache_dir(self.cache_dir)
        self.model_keys = list(model_keys) if model_keys is not None else list(DEFAULT_MODEL_KEYS)
        self.include_reranker = bool(include_reranker)
        self.svd_dim = int(svd_dim)
        self.n_vmf_clusters = int(n_vmf_clusters)
        self.seed = int(seed)
        self.device = device

    @staticmethod
    def _maybe_attach_enrichment(
        df: pd.DataFrame,
        enrichment_cache_path: Optional[str | Path],
    ) -> pd.DataFrame:
        if enrichment_cache_path is None or "abstract_or_tldr" in df.columns:
            return df
        from src.data.scholarly_enrichment import ScholarlyEnrichment

        enricher = ScholarlyEnrichment(parquet_path=str(enrichment_cache_path))
        return enricher.enrich(df, allow_network=False)

    def _try_load_cached_folds(
        self,
        expected_fp: str,
        unique_folds: Sequence[int],
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        fold_arr: np.ndarray,
        group_ids: np.ndarray,
    ) -> Optional[List[FoldDataset]]:
        meta_path = self.features_dir / "features_meta.json"
        if not meta_path.exists():
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            return None

        if meta.get("fingerprint") != expected_fp:
            return None
        if meta.get("folds") != [int(k) for k in unique_folds]:
            return None

        feature_names = list(meta["feature_names"])
        feature_groups = {str(g): [int(i) for i in idxs] for g, idxs in meta["feature_groups"].items()}

        train_meta_full = _build_meta_frame(train_df, group_ids=group_ids)
        test_meta = _build_meta_frame(test_df)
        train_ids_all = train_meta_full["id"].to_numpy(dtype=np.int64)
        test_ids = test_meta["id"].to_numpy(dtype=np.int64)
        y_col = "Label" if "Label" in train_df.columns else "label"
        labels_all = pd.to_numeric(train_df[y_col], errors="raise").to_numpy(dtype=np.int64)

        out: List[FoldDataset] = []
        for k in unique_folds:
            npz_path = self.features_dir / f"fold_{int(k)}.npz"
            if not npz_path.exists():
                return None
            with np.load(npz_path, allow_pickle=False) as zf:
                tr_idx = np.where(fold_arr != k)[0].astype(np.int64)
                va_idx = np.where(fold_arr == k)[0].astype(np.int64)
                x_tr = sanitize_matrix(zf["X_train_fold"])
                x_va = sanitize_matrix(zf["X_val_fold"])
                x_te = sanitize_matrix(zf["X_test_fold_k"])

            if x_tr.shape != (len(tr_idx), len(feature_names)):
                return None
            if x_va.shape != (len(va_idx), len(feature_names)):
                return None
            if x_te.shape != (len(test_df), len(feature_names)):
                return None

            out.append(
                FoldDataset(
                    fold=int(k),
                    feature_names=feature_names,
                    feature_groups=feature_groups,
                    X_train_fold=x_tr,
                    X_val_fold=x_va,
                    X_test_fold_k=x_te,
                    y_train_fold=labels_all[tr_idx],
                    y_val_fold=labels_all[va_idx],
                    train_idx=tr_idx,
                    val_idx=va_idx,
                    train_ids=train_ids_all[tr_idx],
                    val_ids=train_ids_all[va_idx],
                    test_ids=test_ids,
                    train_meta=train_meta_full.iloc[tr_idx].reset_index(drop=True),
                    val_meta=train_meta_full.iloc[va_idx].reset_index(drop=True),
                    test_meta=test_meta.copy(),
                )
            )
        return out

    def _save_cached_folds(
        self,
        fingerprint: str,
        datasets: Sequence[FoldDataset],
    ) -> None:
        if not datasets:
            return
        self.features_dir.mkdir(parents=True, exist_ok=True)
        for fd in datasets:
            npz_path = self.features_dir / f"fold_{int(fd.fold)}.npz"
            tmp_npz = self.features_dir / f"fold_{int(fd.fold)}.tmp.npz"
            np.savez(
                tmp_npz,
                X_train_fold=fd.X_train_fold,
                X_val_fold=fd.X_val_fold,
                X_test_fold_k=fd.X_test_fold_k,
            )
            os.replace(tmp_npz, npz_path)

        meta = {
            "fingerprint": fingerprint,
            "folds": [int(fd.fold) for fd in datasets],
            "n_features": int(len(datasets[0].feature_names)),
            "feature_names": datasets[0].feature_names,
            "feature_groups": datasets[0].feature_groups,
        }
        meta_path = self.features_dir / "features_meta.json"
        tmp_meta = self.features_dir / "features_meta.json.tmp"
        with open(tmp_meta, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        os.replace(tmp_meta, meta_path)

    @staticmethod
    def bag_test_features(folds: Sequence[FoldDataset]) -> np.ndarray:
        """Averages `X_test_fold_k` across all folds cleanly into one bagged Test matrix."""
        if not folds:
            return np.zeros((0, 0), dtype=np.float32)
        mats = [fd.X_test_fold_k for fd in folds]
        return sanitize_matrix(np.mean(np.stack(mats, axis=0), axis=0))

    def build_all_folds(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        folds_df: pd.DataFrame,
        cpu_replay: bool = False,
        use_feature_cache: bool = True,
        force_recompute_features: bool = False,
        enrichment_cache_path: Optional[str | Path] = None,
        precomputed_embeddings: Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = None,
    ) -> List[FoldDataset]:
        """Builds strictly leak-free per-fold train/val/test feature datasets across all folds."""
        tr_df = self._maybe_attach_enrichment(train_df.reset_index(drop=True), enrichment_cache_path)
        te_df = self._maybe_attach_enrichment(test_df.reset_index(drop=True), enrichment_cache_path)

        fold_arr, group_ids = _align_folds_to_train(tr_df, folds_df)
        unique_folds = sorted(np.unique(fold_arr).tolist())
        y_col = "Label" if "Label" in tr_df.columns else "label"
        labels_all = pd.to_numeric(tr_df[y_col], errors="raise").to_numpy(dtype=np.int64)

        # 1. Load or extract per-row frozen embeddings (no cross-row statistics)
        if precomputed_embeddings is not None:
            train_embs, test_embs = precomputed_embeddings
            active_keys = sorted(train_embs.keys())
        else:
            embedder = NeuralEmbedder(
                cache_dir=self.cache_dir,
                model_keys=self.model_keys,
                device=self.device,
            )
            train_embs, test_embs = embedder.extract_all(tr_df, te_df, cpu_replay=cpu_replay)
            active_keys = list(self.model_keys)

        reranker = CrossEncoderReranker(cache_dir=self.cache_dir, device=self.device)
        fp = _compute_pipeline_fingerprint(
            train_df=tr_df,
            test_df=te_df,
            fold_arr=fold_arr,
            group_ids=group_ids,
            model_keys=active_keys,
            include_reranker=self.include_reranker,
            seed=self.seed,
            train_embs=train_embs,
            test_embs=test_embs,
            rerank_cache_path=reranker.pair_cache_path,
        )

        if use_feature_cache and not force_recompute_features:
            cached = self._try_load_cached_folds(
                expected_fp=fp,
                unique_folds=unique_folds,
                train_df=tr_df,
                test_df=te_df,
                fold_arr=fold_arr,
                group_ids=group_ids,
            )
            if cached is not None:
                return cached

        train_fused, _ = compute_fused_embedding(train_embs)
        test_fused, _ = compute_fused_embedding(test_embs)

        # 2. Cross-encoder per-fold anchor selection & deduplicated scoring / replay
        ce_per_fold: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if self.include_reranker:
            ce_per_fold = reranker.compute_all_folds(
                train_df=tr_df,
                test_df=te_df,
                folds_df=folds_df,
                train_fused_emb=train_fused,
                test_fused_emb=test_fused,
                cpu_replay=cpu_replay,
            )

        train_meta_full = _build_meta_frame(tr_df, group_ids=group_ids)
        test_meta = _build_meta_frame(te_df)
        train_ids_all = train_meta_full["id"].to_numpy(dtype=np.int64)
        test_ids = test_meta["id"].to_numpy(dtype=np.int64)

        canonical_names: Optional[List[str]] = None
        canonical_groups: Optional[Dict[str, List[int]]] = None
        datasets: List[FoldDataset] = []

        # 3. Fit all stateful feature miners strictly inside Train_Fold_k = (fold != k)
        for k in unique_folds:
            tr_idx = np.where(fold_arr != k)[0].astype(np.int64)
            va_idx = np.where(fold_arr == k)[0].astype(np.int64)

            tr_sub_df = tr_df.iloc[tr_idx].reset_index(drop=True)
            va_sub_df = tr_df.iloc[va_idx].reset_index(drop=True)
            tr_gids = group_ids[tr_idx]

            tr_sub_embs = {mk: train_embs[mk][tr_idx] for mk in active_keys}
            va_sub_embs = {mk: train_embs[mk][va_idx] for mk in active_keys}
            tr_sub_fused = train_fused[tr_idx]
            va_sub_fused = train_fused[va_idx]

            # 3A. Prototypes, MaxSim, k-NN density, OOF embedding/TF-IDF probes, SVD(64)
            proto_miner = PrototypeAndTextMiner(svd_dim=self.svd_dim, seed=self.seed + int(k))
            proto_miner.fit(tr_sub_df, train_embeddings=tr_sub_embs, group_ids=tr_gids)
            x_tr_proto = proto_miner.transform_train_oof()
            x_va_proto = proto_miner.transform(va_sub_df, va_sub_embs)
            x_te_proto = proto_miner.transform(te_df, test_embs)
            proto_names, proto_subgroups = proto_miner.feature_names_and_groups()

            # 3B. Graph, Co-Author Propagation, DBLP Block, EB Rates, Metadata & Year Citations
            graph_miner = GraphAuthorMiner()
            graph_miner.fit(tr_sub_df, group_ids=tr_gids)
            x_tr_graph = graph_miner.transform_train_oof()
            x_va_graph = graph_miner.transform(va_sub_df)
            x_te_graph = graph_miner.transform(te_df)
            graph_names = graph_miner.feature_names

            # 3C. Pillar 1 (vMF + Bipartite Spectral) & Pillar 2 (EFIM Emerging Patterns)
            pat_miner = PatternClusterMiner(n_vmf_clusters=self.n_vmf_clusters, seed=self.seed + int(k))
            pat_miner.fit(tr_sub_df, train_emb=tr_sub_fused, group_ids=tr_gids)
            x_tr_pat = pat_miner.transform_train_oof()
            x_va_pat = pat_miner.transform(va_sub_df, va_sub_fused)
            x_te_pat = pat_miner.transform(te_df, test_fused)
            pat_names = pat_miner.feature_names()

            # 3D. Assemble fold feature schema & verify exact fold invariance
            fold_names: List[str] = []
            fold_groups: Dict[str, List[int]] = {}
            _append_group_block(fold_names, fold_groups, proto_names, sub_group_map=proto_subgroups)

            tr_blocks = [x_tr_proto]
            va_blocks = [x_va_proto]
            te_blocks = [x_te_proto]

            if self.include_reranker:
                x_tr_ce, x_va_ce, x_te_ce = ce_per_fold[int(k)]
                _append_group_block(fold_names, fold_groups, reranker.feature_names, default_group="cross_encoder")
                tr_blocks.append(x_tr_ce)
                va_blocks.append(x_va_ce)
                te_blocks.append(x_te_ce)

            _categorize_graph_and_pattern_groups(fold_names, fold_groups, graph_names, pat_names)
            tr_blocks.extend([x_tr_graph, x_tr_pat])
            va_blocks.extend([x_va_graph, x_va_pat])
            te_blocks.extend([x_te_graph, x_te_pat])

            x_tr_full = sanitize_matrix(np.hstack(tr_blocks))
            x_va_full = sanitize_matrix(np.hstack(va_blocks))
            x_te_full = sanitize_matrix(np.hstack(te_blocks))

            if canonical_names is None:
                canonical_names = fold_names
                canonical_groups = fold_groups
            elif fold_names != canonical_names:
                raise RuntimeError(
                    f"Feature schema mismatch on fold {k}: {len(fold_names)} != {len(canonical_names)}"
                )

            assert (
                x_tr_full.shape[1] == x_va_full.shape[1] == x_te_full.shape[1] == len(canonical_names)
            ), f"Dimension mismatch on fold {k}"

            datasets.append(
                FoldDataset(
                    fold=int(k),
                    feature_names=list(canonical_names),
                    feature_groups={g: list(idxs) for g, idxs in canonical_groups.items()},
                    X_train_fold=x_tr_full,
                    X_val_fold=x_va_full,
                    X_test_fold_k=x_te_full,
                    y_train_fold=labels_all[tr_idx],
                    y_val_fold=labels_all[va_idx],
                    train_idx=tr_idx,
                    val_idx=va_idx,
                    train_ids=train_ids_all[tr_idx],
                    val_ids=train_ids_all[va_idx],
                    test_ids=test_ids,
                    train_meta=train_meta_full.iloc[tr_idx].reset_index(drop=True),
                    val_meta=train_meta_full.iloc[va_idx].reset_index(drop=True),
                    test_meta=test_meta.copy(),
                )
            )

        if use_feature_cache:
            self._save_cached_folds(fp, datasets)

        return datasets


def build_all_folds(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    cache_dir: str | Path = "artifacts",
    cpu_replay: bool = False,
    use_feature_cache: bool = True,
    force_recompute_features: bool = False,
    include_reranker: bool = True,
    seed: int = 42,
    model_keys: Optional[Sequence[str]] = None,
    enrichment_cache_path: Optional[str | Path] = None,
    precomputed_embeddings: Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]] = None,
) -> List[FoldDataset]:
    """Top-level public entrypoint building all zero-leakage `FoldDataset` objects."""
    pipeline = FeaturePipeline(
        cache_dir=cache_dir,
        model_keys=model_keys,
        include_reranker=include_reranker,
        seed=seed,
    )
    return pipeline.build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cpu_replay=cpu_replay,
        use_feature_cache=use_feature_cache,
        force_recompute_features=force_recompute_features,
        enrichment_cache_path=enrichment_cache_path,
        precomputed_embeddings=precomputed_embeddings,
    )

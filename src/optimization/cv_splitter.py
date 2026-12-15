"""Cross-validation splitters for distribution-shifted and author-grouped evaluation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.io_cleaner import (
    build_duplicate_group_ids,
    normalize_str_sequence,
    parse_authors_column,
)

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class FoldSplit:
    """Single cross-validation split with sample weights."""

    repeat_idx: int
    fold_idx: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_weights: np.ndarray


class _UnionFind:
    """Disjoint-set structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _extract_canonical_authors(
    df: pd.DataFrame,
    *,
    use_true_author_fix: bool = True,
) -> list[list[str]]:
    """Extract per-row canonical author lists from cleaned or raw DataFrame.

    When ``use_true_author_fix=True`` (default), uses ``normalize_str_sequence`` so
    PyArrow Parquet ``np.ndarray`` cells are never wiped out to ``[]``. Pass
    ``use_true_author_fix=False`` only to reproduce pre-Session-15 legacy L2 audits.
    """
    if "canonical_authors" in df.columns:
        out: list[list[str]] = []
        for item in df["canonical_authors"].tolist():
            if use_true_author_fix:
                if isinstance(item, str) and item.strip() and not item.strip().startswith("["):
                    out.append(parse_authors_column(item))
                else:
                    out.append(normalize_str_sequence(item, dedup=True, lower=False))
            else:
                if isinstance(item, list):
                    out.append([str(a) for a in item if str(a).strip()])
                elif isinstance(item, str) and item.strip():
                    out.append(parse_authors_column(item))
                else:
                    out.append([])
        return out
    if "authors" in df.columns:
        return [parse_authors_column(val) for val in df["authors"].tolist()]
    return [[] for _ in range(len(df))]


def _build_strata(df: pd.DataFrame) -> np.ndarray:
    """Construct venue + Label stratification keys."""
    venue = df["venue"].fillna("unknown").astype(str)
    label = df["Label"].astype(int).astype(str)
    return (venue + "_" + label).to_numpy()


def build_layer1_splits(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 5,
    seed: int = 42,
    w_lt713: float = 0.5,
    id_threshold: int = 713,
) -> list[FoldSplit]:
    """Build Layer 1 repeated StratifiedGroupKFold splits on id >= id_threshold.

    All rows with ``id < id_threshold`` are prepended to every fold's training set
    with sample weight ``w_lt713``, while ``id >= id_threshold`` training rows receive
    weight ``1.0``. Duplicate papers (matching normalized title or valid DOI) are
    grouped together via ``build_duplicate_group_ids``.
    """
    ids = train_df["id"].to_numpy()
    ge713_mask = ids >= id_threshold
    ge713_idx = np.flatnonzero(ge713_mask).astype(np.int64)
    lt713_idx = np.flatnonzero(~ge713_mask).astype(np.int64)

    dup_groups = build_duplicate_group_ids(train_df)
    strata = _build_strata(train_df)

    ge713_groups = dup_groups[ge713_idx]
    ge713_strata = strata[ge713_idx]

    splits: list[FoldSplit] = []
    for repeat_idx in range(n_repeats):
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=seed + repeat_idx
        )
        for fold_idx, (tr_rel, va_rel) in enumerate(
            sgkf.split(ge713_idx, ge713_strata, ge713_groups)
        ):
            tr_ge = ge713_idx[tr_rel]
            va_ge = ge713_idx[va_rel]
            train_idx = np.concatenate([lt713_idx, tr_ge]).astype(np.int64)
            val_idx = va_ge.astype(np.int64)
            train_weights = np.concatenate(
                [
                    np.full(len(lt713_idx), float(w_lt713), dtype=np.float32),
                    np.ones(len(tr_ge), dtype=np.float32),
                ]
            )
            splits.append(
                FoldSplit(
                    repeat_idx=repeat_idx,
                    fold_idx=fold_idx,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    train_weights=train_weights,
                )
            )
    return splits


def build_layer2_author_group_splits(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    w_lt713: float = 0.5,
    id_threshold: int = 713,
    *,
    use_true_author_fix: bool = True,
) -> list[FoldSplit]:
    """Build Layer 2 author-component grouped splits with 0% first/last author overlap.

    Connects papers across all ``train_df`` rows that share any canonical first or
    last author or share a duplicate group ID (missing-author papers remain singletons
    unless duplicates). Validation uses ``id >= id_threshold``, and ``id < id_threshold``
    rows are prepended to ``train_idx`` ONLY when their component does not appear in
    ``val_idx``.
    """
    n_rows = len(train_df)
    uf = _UnionFind(n_rows)

    dup_groups = build_duplicate_group_ids(train_df)
    first_by_dup: dict[int, int] = {}
    for row_idx, gid in enumerate(dup_groups.tolist()):
        if gid in first_by_dup:
            uf.union(row_idx, first_by_dup[gid])
        else:
            first_by_dup[gid] = row_idx

    authors_list = _extract_canonical_authors(train_df, use_true_author_fix=use_true_author_fix)
    first_by_endpoint_author: dict[str, int] = {}
    for row_idx, auths in enumerate(authors_list):
        if not auths:
            continue
        endpoints = sorted({auths[0], auths[-1]})
        for auth in endpoints:
            if not auth:
                continue
            if auth in first_by_endpoint_author:
                uf.union(row_idx, first_by_endpoint_author[auth])
            else:
                first_by_endpoint_author[auth] = row_idx

    # Canonicalize component IDs by minimum row index order so group labels
    # are 100% deterministic across processes regardless of PYTHONHASHSEED.
    root_to_cid: dict[int, int] = {}
    comp_ids = np.empty(n_rows, dtype=np.int64)
    for i in range(n_rows):
        root = uf.find(i)
        cid = root_to_cid.get(root)
        if cid is None:
            cid = len(root_to_cid)
            root_to_cid[root] = cid
        comp_ids[i] = cid

    ids = train_df["id"].to_numpy()
    ge713_mask = ids >= id_threshold
    ge713_idx = np.flatnonzero(ge713_mask).astype(np.int64)
    lt713_idx = np.flatnonzero(~ge713_mask).astype(np.int64)

    ge713_comps = comp_ids[ge713_idx]
    _, comp_counts = np.unique(ge713_comps, return_counts=True)
    max_comp_size = int(np.max(comp_counts)) if len(comp_counts) > 0 else 0
    max_comp_frac = float(max_comp_size / max(1, len(ge713_idx)))
    if max_comp_frac > 0.30:
        _LOGGER.warning(
            "Layer 2 largest author component covers %d / %d ge713 rows (%.1f%% > 30%%); "
            "n_components=%d.",
            max_comp_size,
            len(ge713_idx),
            100.0 * max_comp_frac,
            len(comp_counts),
        )
    else:
        _LOGGER.info(
            "Layer 2 author components on ge713: n=%d, max_size=%d (%.1f%%).",
            len(comp_counts),
            max_comp_size,
            100.0 * max_comp_frac,
        )

    strata = _build_strata(train_df)
    ge713_strata = strata[ge713_idx]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits: list[FoldSplit] = []
    for fold_idx, (tr_rel, va_rel) in enumerate(
        sgkf.split(ge713_idx, ge713_strata, ge713_comps)
    ):
        tr_ge = ge713_idx[tr_rel]
        va_ge = ge713_idx[va_rel]

        val_comp_set = set(comp_ids[va_ge].tolist())
        lt713_keep_mask = np.array(
            [comp_ids[idx] not in val_comp_set for idx in lt713_idx], dtype=bool
        )
        lt713_keep = lt713_idx[lt713_keep_mask]

        train_idx = np.concatenate([lt713_keep, tr_ge]).astype(np.int64)
        val_idx = va_ge.astype(np.int64)
        train_weights = np.concatenate(
            [
                np.full(len(lt713_keep), float(w_lt713), dtype=np.float32),
                np.ones(len(tr_ge), dtype=np.float32),
            ]
        )
        splits.append(
            FoldSplit(
                repeat_idx=0,
                fold_idx=fold_idx,
                train_idx=train_idx,
                val_idx=val_idx,
                train_weights=train_weights,
            )
        )
    return splits


def build_lt713_internal_splits(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    id_threshold: int = 713,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build internal StratifiedGroupKFold splits strictly inside id < id_threshold."""
    ids = train_df["id"].to_numpy()
    lt713_idx = np.flatnonzero(ids < id_threshold).astype(np.int64)
    if len(lt713_idx) < n_splits:
        raise ValueError(
            f"Need at least n_splits={n_splits} rows with id < {id_threshold}, got {len(lt713_idx)}."
        )

    dup_groups = build_duplicate_group_ids(train_df)[lt713_idx]
    strata = _build_strata(train_df)[lt713_idx]

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [
        (lt713_idx[tr_rel].astype(np.int64), lt713_idx[va_rel].astype(np.int64))
        for tr_rel, va_rel in sgkf.split(lt713_idx, strata, dup_groups)
    ]


def build_true_author_group_splits(
    train_df: pd.DataFrame,
    author_entity_lists: list[list[str]] | None = None,
    *,
    n_splits: int = 5,
    seed: int = 42,
    w_lt713: float = 0.5,
    id_threshold: int = 713,
    endpoints_only: bool = False,
) -> tuple[list[FoldSplit], dict[str, int | float]]:
    """Build true entity-resolved author-component grouped splits (0% entity overlap).

    Uses ``author_entity_lists`` (e.g. ``OA:A...`` / ``S2:...`` / fixed ``canonical_authors``)
    when provided, falling back to fixed ``_extract_canonical_authors(train_df, use_true_author_fix=True)``.
    Links papers sharing any author entity (or first/last when ``endpoints_only=True``)
    plus duplicate groups, returning ``(splits, component_stats)``.
    """
    n_rows = len(train_df)
    uf = _UnionFind(n_rows)

    dup_groups = build_duplicate_group_ids(train_df)
    first_by_dup: dict[int, int] = {}
    for row_idx, gid in enumerate(dup_groups.tolist()):
        if gid in first_by_dup:
            uf.union(row_idx, first_by_dup[gid])
        else:
            first_by_dup[gid] = row_idx

    if author_entity_lists is not None:
        if len(author_entity_lists) != n_rows:
            raise ValueError(
                f"author_entity_lists length ({len(author_entity_lists)}) != len(train_df) ({n_rows})."
            )
        ent_lists = [normalize_str_sequence(a, dedup=True, lower=False) for a in author_entity_lists]
    else:
        ent_lists = _extract_canonical_authors(train_df, use_true_author_fix=True)

    first_by_entity: dict[str, int] = {}
    for row_idx, ents in enumerate(ent_lists):
        if not ents:
            continue
        keys = sorted({ents[0], ents[-1]}) if endpoints_only else sorted(set(ents))
        for ent in keys:
            if not ent:
                continue
            if ent in first_by_entity:
                uf.union(row_idx, first_by_entity[ent])
            else:
                first_by_entity[ent] = row_idx

    root_to_cid: dict[int, int] = {}
    comp_ids = np.empty(n_rows, dtype=np.int64)
    for i in range(n_rows):
        root = uf.find(i)
        cid = root_to_cid.get(root)
        if cid is None:
            cid = len(root_to_cid)
            root_to_cid[root] = cid
        comp_ids[i] = cid

    ids = train_df["id"].to_numpy()
    ge713_mask = ids >= id_threshold
    ge713_idx = np.flatnonzero(ge713_mask).astype(np.int64)
    lt713_idx = np.flatnonzero(~ge713_mask).astype(np.int64)

    ge713_comps = comp_ids[ge713_idx]
    _, comp_counts = np.unique(ge713_comps, return_counts=True)
    max_comp_size = int(np.max(comp_counts)) if len(comp_counts) > 0 else 0
    max_comp_frac = float(max_comp_size / max(1, len(ge713_idx)))
    n_non_singleton = int(np.sum(comp_counts > 1))
    rows_in_non_singleton = int(np.sum(comp_counts[comp_counts > 1]))

    stats: dict[str, int | float] = {
        "n_ge713_rows": int(len(ge713_idx)),
        "n_components_ge713": int(len(comp_counts)),
        "max_component_size_ge713": max_comp_size,
        "max_component_frac_ge713": round(max_comp_frac, 6),
        "n_multi_paper_components_ge713": n_non_singleton,
        "rows_in_multi_paper_components_ge713": rows_in_non_singleton,
        "endpoints_only": int(bool(endpoints_only)),
    }

    strata = _build_strata(train_df)
    ge713_strata = strata[ge713_idx]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits: list[FoldSplit] = []
    for fold_idx, (tr_rel, va_rel) in enumerate(
        sgkf.split(ge713_idx, ge713_strata, ge713_comps)
    ):
        tr_ge = ge713_idx[tr_rel]
        va_ge = ge713_idx[va_rel]
        val_comp_set = set(comp_ids[va_ge].tolist())
        lt713_keep = lt713_idx[
            np.array([comp_ids[idx] not in val_comp_set for idx in lt713_idx], dtype=bool)
        ]
        if float(w_lt713) <= 0.0:
            train_idx = tr_ge.astype(np.int64)
            train_weights = np.ones(len(tr_ge), dtype=np.float32)
        else:
            train_idx = np.concatenate([lt713_keep, tr_ge]).astype(np.int64)
            train_weights = np.concatenate(
                [
                    np.full(len(lt713_keep), float(w_lt713), dtype=np.float32),
                    np.ones(len(tr_ge), dtype=np.float32),
                ]
            )
        splits.append(
            FoldSplit(
                repeat_idx=0,
                fold_idx=fold_idx,
                train_idx=train_idx,
                val_idx=va_ge.astype(np.int64),
                train_weights=train_weights,
            )
        )
    return splits, stats

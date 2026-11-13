"""Deterministic 8-Fold StratifiedGroupKFold splitter preventing near-duplicate & DOI leakage."""

from __future__ import annotations

from difflib import SequenceMatcher
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.preprocessor import Preprocessor, normalize_doi, normalize_title, safe_str
from src.utils.logger import get_logger

logger = get_logger(__name__)


class _UnionFind:
    """Disjoint-set data structure for deterministic connected components."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


class TargetDomainSplitter:
    """Creates deterministic 8-fold StratifiedGroupKFold splits across training samples."""

    def __init__(
        self,
        n_splits: int = 8,
        random_state: int = 42,
        title_sim_threshold: float = 0.85,
    ) -> None:
        self.n_splits = int(n_splits)
        self.random_state = int(random_state)
        self.title_sim_threshold = float(title_sim_threshold)

    def build_groups(self, df: pd.DataFrame) -> np.ndarray:
        """Builds connected-component ``group_id`` across duplicate DOIs and near-duplicate titles (>= 0.85).

        Placeholder URLs (non-``10.`` URLs colliding across dissimilar titles) are excluded
        from DOI grouping so unrelated papers are not artificially merged.
        """
        n = len(df)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        uf = _UnionFind(n)
        ids = df["id"].to_numpy(dtype=np.int64)

        # 1. Non-placeholder duplicate DOIs
        if "doi" in df.columns:
            if "is_placeholder_doi" in df.columns:
                placeholder_mask = df["is_placeholder_doi"].astype(bool).to_numpy()
            else:
                placeholder_mask = Preprocessor.detect_placeholder_dois(df).to_numpy()

            doi_buckets: Dict[str, List[int]] = {}
            dois = df["doi"].apply(normalize_doi).tolist()
            for idx, (d, is_ph) in enumerate(zip(dois, placeholder_mask)):
                if d and not bool(is_ph):
                    doi_buckets.setdefault(d, []).append(idx)
            for members in doi_buckets.values():
                if len(members) > 1:
                    first = members[0]
                    for other in members[1:]:
                        uf.union(first, other)

        # 2. Near-duplicate normalized titles (SequenceMatcher >= 0.85)
        # Uses lossless multiset character-overlap upper bound so all pairs are screened in O(N) vectorized ops.
        if "title" in df.columns:
            norm_titles = [normalize_title(t) for t in df["title"].tolist()]
            lengths = np.asarray([len(t) for t in norm_titles], dtype=np.int32)
            tau = self.title_sim_threshold

            valid_mask = lengths >= 10
            if int(valid_mask.sum()) >= 2:
                all_chars = sorted(set("".join(t for t, v in zip(norm_titles, valid_mask) if v)))
                char_to_col = {ch: c_idx for c_idx, ch in enumerate(all_chars)}
                hist = np.zeros((n, max(1, len(char_to_col))), dtype=np.int16)
                for idx, t in enumerate(norm_titles):
                    if lengths[idx] >= 10:
                        row_h = hist[idx]
                        for ch in t:
                            row_h[char_to_col[ch]] += 1

                for i in range(n - 1):
                    li = int(lengths[i])
                    if li < 10:
                        continue
                    l_rest = lengths[i + 1:]
                    h_rest = hist[i + 1:]
                    overlap = np.minimum(hist[i], h_rest).sum(axis=1)
                    denom = li + l_rest
                    upper = np.where(denom > 0, (2.0 * overlap) / denom, 0.0)
                    cand_js = np.flatnonzero((l_rest >= 10) & (upper >= tau - 1e-9)) + (i + 1)
                    if len(cand_js) == 0:
                        continue
                    ti = norm_titles[i]
                    for j_np in cand_js:
                        j = int(j_np)
                        if uf.find(i) == uf.find(j):
                            continue
                        tj = norm_titles[j]
                        if max(SequenceMatcher(None, ti, tj).ratio(), SequenceMatcher(None, tj, ti).ratio()) >= tau:
                            uf.union(i, j)

        # Assign canonical deterministic group_id = minimum paper id in component
        comp_min_id: Dict[int, int] = {}
        roots = [uf.find(i) for i in range(n)]
        for i, root in enumerate(roots):
            pid = int(ids[i])
            if root not in comp_min_id or pid < comp_min_id[root]:
                comp_min_id[root] = pid

        group_ids = np.asarray([comp_min_id[r] for r in roots], dtype=np.int64)
        return group_ids

    def build_stratify_labels(self, df: pd.DataFrame, group_ids: np.ndarray) -> np.ndarray:
        """Builds stratification keys ``(is_target_domain, venue_group, Label)`` with rare-stratum fallback."""
        is_target = (
            df["is_target_domain"].astype(bool).astype(int)
            if "is_target_domain" in df.columns
            else (df["id"].astype("int64") >= 713).astype(int)
        )
        venues = (
            df["venue"].apply(lambda x: safe_str(x).lower() or "unknown")
            if "venue" in df.columns
            else pd.Series("unknown", index=df.index)
        )
        labels = (
            df["Label"].astype(int).astype(str)
            if "Label" in df.columns
            else pd.Series("0", index=df.index)
        )

        primary = (is_target.astype(str) + "_" + venues + "_" + labels).to_numpy()
        # Check unique group count per stratum; merge rare strata if needed
        stratum_groups: Dict[str, set[int]] = {}
        for sk, gid in zip(primary, group_ids):
            stratum_groups.setdefault(sk, set()).add(int(gid))

        if all(len(gs) >= self.n_splits for gs in stratum_groups.values()):
            return primary

        fallback = (is_target.astype(str) + "_" + venues).to_numpy()
        out = np.where(
            np.asarray([len(stratum_groups[sk]) < self.n_splits for sk in primary]),
            fallback,
            primary,
        )
        # Final guard for very small synthetic tests
        out_groups: Dict[str, set[int]] = {}
        for sk, gid in zip(out, group_ids):
            out_groups.setdefault(sk, set()).add(int(gid))
        if any(len(gs) < self.n_splits for gs in out_groups.values()):
            return labels.to_numpy()
        return out

    def assign_folds(
        self,
        df: pd.DataFrame,
        save_path: Optional[str] = "artifacts/folds_8.parquet",
    ) -> pd.DataFrame:
        """Assigns deterministic 8-fold StratifiedGroupKFold IDs and persists ``folds_8.parquet``."""
        work_df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
        group_ids = self.build_groups(work_df)
        strat_keys = self.build_stratify_labels(work_df, group_ids)

        sgkf = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        folds = np.full(len(work_df), -1, dtype=np.int64)
        for fold_idx, (_, val_idx) in enumerate(sgkf.split(work_df, strat_keys, groups=group_ids)):
            folds[val_idx] = fold_idx

        is_target = (
            work_df["is_target_domain"].astype(bool)
            if "is_target_domain" in work_df.columns
            else (work_df["id"].astype("int64") >= 713).astype(bool)
        )
        labels = (
            work_df["Label"].astype("int64")
            if "Label" in work_df.columns
            else pd.Series(-1, index=work_df.index, dtype="int64")
        )

        folds_df = pd.DataFrame({
            "id": work_df["id"].astype("int64"),
            "fold": folds,
            "group_id": group_ids,
            "is_target_domain": is_target,
            "Label": labels,
        }).sort_values("id", kind="mergesort").reset_index(drop=True)

        if save_path:
            parent = os.path.dirname(save_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            folds_df.to_parquet(save_path, index=False)
            logger.info(
                f"Persisted {self.n_splits}-fold StratifiedGroupKFold ({len(folds_df)} rows, "
                f"{folds_df['group_id'].nunique()} groups) to {save_path}"
            )
        return folds_df

    def load_or_create_folds(
        self,
        df: pd.DataFrame,
        save_path: str = "artifacts/folds_8.parquet",
        force_rebuild: bool = False,
    ) -> pd.DataFrame:
        """Loads persisted ``folds_8.parquet`` if valid for ``df``, else creates and saves it."""
        required_cols = {"id", "fold", "group_id", "is_target_domain", "Label"}
        if not force_rebuild and os.path.exists(save_path):
            try:
                folds_df = pd.read_parquet(save_path)
                if (
                    len(folds_df) == len(df)
                    and required_cols.issubset(folds_df.columns)
                    and set(folds_df["id"].astype("int64")) == set(df["id"].astype("int64"))
                    and folds_df["fold"].nunique() == self.n_splits
                ):
                    return folds_df.sort_values("id", kind="mergesort").reset_index(drop=True)
            except Exception as e:
                logger.warning(f"Could not reuse folds at {save_path}: {e}")
        return self.assign_folds(df, save_path=save_path)

    def split(
        self,
        df: pd.DataFrame,
        folds_df: Optional[pd.DataFrame] = None,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates list of ``(train_idx, val_idx)`` positional index arrays matching ``df`` order."""
        if folds_df is None:
            folds_df = self.assign_folds(df, save_path=None)

        fold_map = dict(zip(folds_df["id"].astype("int64"), folds_df["fold"].astype("int64")))
        df_folds = np.asarray([fold_map[int(pid)] for pid in df["id"].astype("int64")], dtype=np.int64)

        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for k in range(self.n_splits):
            val_idx = np.flatnonzero(df_folds == k)
            train_idx = np.flatnonzero(df_folds != k)
            splits.append((train_idx, val_idx))

        logger.info(f"Generated {len(splits)}-fold StratifiedGroupKFold splits for {len(df)} samples.")
        return splits

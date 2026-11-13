"""Official competition metric and 298-scale-aligned WCRC metric implementation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


class CompetitionMetric:
    """Calculates official WCRC competition metrics: Relevance Q, Coverage R, and Harmonic Score."""

    @staticmethod
    def exact_weights(n_selected: int) -> np.ndarray:
        """Returns exact competition DCG weights ``w_r = 1 / log2(r + 1)`` for ranks ``1..n_selected``."""
        if n_selected <= 0:
            return np.empty(0, dtype=np.float64)
        ranks = np.arange(1, n_selected + 1, dtype=np.float64)
        return 1.0 / np.log2(ranks + 1.0)

    @staticmethod
    def scale_aligned_weights(n_selected: int, n_total: int) -> np.ndarray:
        """Returns 298-scale-aligned DCG weights ``w_r^(298) = 1 / log2(2 + (r - 1) * 297 / (N - 1))``.

        Properties:
            - At r = 1: w_1^(298) = 1 / log2(2) = 1.0 for any N.
            - At N = 298: w_r^(298) = 1 / log2(r + 1) identically.
        """
        if n_selected <= 0:
            return np.empty(0, dtype=np.float64)
        if n_total <= 1:
            return np.ones(n_selected, dtype=np.float64)
        ranks = np.arange(1, n_selected + 1, dtype=np.float64)
        denom_arg = 2.0 + (ranks - 1.0) * 297.0 / float(n_total - 1)
        return 1.0 / np.log2(denom_arg)

    @classmethod
    def dcg_weights(
        cls,
        n_selected: int,
        n_total: Optional[int] = None,
        scale_aligned_298: bool = False,
    ) -> np.ndarray:
        """Returns either exact competition weights or 298-scale-aligned weights."""
        if scale_aligned_298:
            universe_n = n_selected if n_total is None else int(n_total)
            return cls.scale_aligned_weights(n_selected=n_selected, n_total=universe_n)
        return cls.exact_weights(n_selected=n_selected)

    @staticmethod
    def sort_selected_indices(
        priorities: np.ndarray | pd.Series | Sequence[float],
        ids: Optional[Sequence[Any] | np.ndarray | pd.Series] = None,
    ) -> np.ndarray:
        """Returns indices of active items (priority > 0) sorted by ``(-score, str(id))``.

        Matches the competition specification: descending priority with deterministic
        tie-breaking by ascending string representation of paper ID.
        """
        prio_arr = np.asarray(priorities, dtype=np.float64)
        if not np.all(np.isfinite(prio_arr)):
            raise ValueError("priorities must contain only finite numeric values.")

        n_items = len(prio_arr)
        if ids is not None:
            if len(ids) != n_items:
                raise ValueError(f"ids length ({len(ids)}) does not match priorities length ({n_items}).")
            id_strs = [str(x) for x in ids]
        else:
            id_strs = [str(i) for i in range(n_items)]

        selected_idx = np.flatnonzero(prio_arr > 0.0)
        if len(selected_idx) == 0:
            return np.empty(0, dtype=np.int64)

        ordered = sorted(
            selected_idx.tolist(),
            key=lambda idx: (-float(prio_arr[idx]), id_strs[idx]),
        )
        return np.asarray(ordered, dtype=np.int64)

    @classmethod
    def compute_metrics(
        cls,
        priorities: np.ndarray | pd.Series | Sequence[float],
        labels: np.ndarray | pd.Series | Sequence[float],
        ids: Optional[Sequence[Any] | np.ndarray | pd.Series] = None,
        scale_aligned_298: bool = False,
    ) -> Dict[str, float]:
        """Calculates Q, R, and Harmonic Score according to competition specifications.

        Args:
            priorities: Nonnegative priority values assigned to papers (0.0 excludes paper).
            labels: Ground truth ratings in {1, 2, 3, 4, 5}.
            ids: Optional paper IDs for exact ascending ``str(id)`` tie-breaking.
            scale_aligned_298: If True, evaluates Q with ``w_r^(298)`` scale-aligned weights.

        Returns:
            Dictionary with keys ``'Q'``, ``'R'``, ``'Score'``, ``'recommended_count'``, ``'zero_rate'``.
        """
        prio_arr = np.asarray(priorities, dtype=np.float64)
        label_arr = np.asarray(labels, dtype=np.float64)
        if len(prio_arr) != len(label_arr):
            raise ValueError(f"priorities ({len(prio_arr)}) and labels ({len(label_arr)}) length mismatch.")
        if not np.all(np.isfinite(prio_arr)):
            raise ValueError("priorities must contain only finite numeric values.")

        n_total = len(label_arr)
        if n_total == 0:
            return {"Q": 0.0, "R": 0.0, "Score": 0.0, "recommended_count": 0.0, "zero_rate": 1.0}

        n_pos = int(np.sum(label_arr >= 2.0))
        sort_idx = cls.sort_selected_indices(prio_arr, ids=ids)
        n_selected = len(sort_idx)
        zero_rate = float((n_total - n_selected) / n_total)

        if n_selected == 0 or n_pos == 0:
            return {
                "Q": 0.0,
                "R": 0.0,
                "Score": 0.0,
                "recommended_count": float(n_selected),
                "zero_rate": zero_rate,
            }

        sorted_labels = label_arr[sort_idx]
        discount_weights = cls.dcg_weights(
            n_selected=n_selected,
            n_total=n_total,
            scale_aligned_298=scale_aligned_298,
        )
        relevance_gains = (sorted_labels - 1.0) / 4.0

        q_val = float(np.sum(discount_weights * relevance_gains) / np.sum(discount_weights))
        r_val = float(np.sum(sorted_labels >= 2.0) / n_pos)
        score = float(2.0 * q_val * r_val / (q_val + r_val)) if (q_val + r_val) > 0.0 else 0.0

        return {
            "Q": q_val,
            "R": r_val,
            "Score": score,
            "recommended_count": float(n_selected),
            "zero_rate": zero_rate,
        }

    @classmethod
    def compute_scale_aligned_metrics(
        cls,
        priorities: np.ndarray | pd.Series | Sequence[float],
        labels: np.ndarray | pd.Series | Sequence[float],
        ids: Optional[Sequence[Any] | np.ndarray | pd.Series] = None,
    ) -> Dict[str, float]:
        """Convenience wrapper computing 298-scale-aligned WCRC metrics."""
        return cls.compute_metrics(priorities=priorities, labels=labels, ids=ids, scale_aligned_298=True)

    @staticmethod
    def check_tie_breaking(
        priorities: np.ndarray | pd.Series | Sequence[float],
        min_separation: float = 1e-4,
    ) -> Tuple[bool, int, float]:
        """Checks if all positive priorities have unique values and minimum separation.

        Args:
            priorities: Array of priority scores.
            min_separation: Required minimum distance between consecutive positive scores.

        Returns:
            Tuple of ``(is_valid, num_duplicates, min_observed_delta)``.
        """
        arr = np.asarray(priorities, dtype=np.float64)
        pos = arr[arr > 0.0]
        if len(pos) <= 1:
            return True, 0, 1.0

        sorted_pos = np.sort(pos)
        deltas = np.diff(sorted_pos)
        min_delta = float(np.min(deltas)) if len(deltas) > 0 else 1.0
        num_duplicates = int(np.sum(deltas < 1e-12))
        is_valid = (num_duplicates == 0) and (min_delta >= min_separation)
        return is_valid, num_duplicates, min_delta

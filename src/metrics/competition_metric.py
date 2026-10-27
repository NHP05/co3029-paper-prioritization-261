"""Official competition metric implementation for CO3029 Paper Prioritization."""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


class CompetitionMetric:
    """Calculates official competition metrics: Relevance Q, Coverage R, and Harmonic Score."""

    @staticmethod
    def compute_metrics(
        priorities: np.ndarray | pd.Series,
        labels: np.ndarray | pd.Series,
    ) -> Dict[str, float]:
        """Calculates Q, R, and Harmonic Score according to competition specifications.

        Args:
            priorities: Continuous priority values assigned to papers.
            labels: Ground truth ratings in {1, 2, 3, 4, 5}.

        Returns:
            Dictionary with keys 'Q', 'R', 'Score', 'recommended_count', 'zero_rate'.
        """
        priorities = np.asarray(priorities, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)

        n_total = len(labels)
        n_pos = np.sum(labels >= 2)
        if n_pos == 0:
            return {"Q": 0.0, "R": 0.0, "Score": 0.0, "recommended_count": 0.0, "zero_rate": 1.0}

        # Selected set S: papers with priority > 0
        selected_mask = priorities > 0.0
        n_selected = int(np.sum(selected_mask))

        if n_selected == 0:
            return {"Q": 0.0, "R": 0.0, "Score": 0.0, "recommended_count": 0.0, "zero_rate": 1.0}

        sel_priorities = priorities[selected_mask]
        sel_labels = labels[selected_mask]

        # Sort descending by priority
        sort_idx = np.argsort(-sel_priorities)
        sorted_labels = sel_labels[sort_idx]

        # Ranks: 1 to n_selected
        ranks = np.arange(1, n_selected + 1)
        discount_weights = 1.0 / np.log2(ranks + 1.0)
        relevance_gains = (sorted_labels - 1.0) / 4.0

        # Relevance Q
        Q = float(np.sum(discount_weights * relevance_gains) / np.sum(discount_weights))

        # Coverage R
        R = float(np.sum(sorted_labels >= 2) / n_pos)

        # Harmonic Score
        if (Q + R) > 0.0:
            score = float(2.0 * Q * R / (Q + R))
        else:
            score = 0.0

        zero_rate = float((n_total - n_selected) / n_total)

        return {
            "Q": Q,
            "R": R,
            "Score": score,
            "recommended_count": float(n_selected),
            "zero_rate": zero_rate,
        }

    @staticmethod
    def check_tie_breaking(priorities: np.ndarray | pd.Series, min_separation: float = 1e-4) -> Tuple[bool, int, float]:
        """Checks if all positive priorities have unique values and minimum separation.

        Args:
            priorities: Array of priority scores.
            min_separation: Required minimum distance between consecutive positive scores.

        Returns:
            Tuple of (is_valid, num_duplicates, min_observed_delta).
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

"""Monte Carlo 298-sample Stratified Hypergeometric Leaderboard Evaluator (MC-298)."""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.utils.logger import get_logger
from src.metrics.competition_metric import CompetitionMetric

logger = get_logger(__name__)


class MC298Evaluator:
    """Evaluates ranking models across 1,000 stratified 298-paper hypergeometric draws."""

    def __init__(self, n_splits: int = 1000, sample_size: int = 298, random_state: int = 42) -> None:
        self.n_splits = int(n_splits)
        self.sample_size = int(sample_size)
        self.random_state = int(random_state)

    def _build_stratify_key(self, df_target: pd.DataFrame) -> Optional[np.ndarray]:
        """Builds venue+Label stratification key, gracefully handling small synthetic fixtures."""
        labels = df_target["Label"].astype(int).astype(str)
        if "venue" in df_target.columns:
            venues = df_target["venue"].astype(str).str.strip().str.lower()
            vl = (venues + "_" + labels).to_numpy()
            if pd.Series(vl).value_counts().min() >= 2:
                return vl
        if pd.Series(labels.to_numpy()).value_counts().min() >= 2:
            return labels.to_numpy()
        return None

    def evaluate(
        self,
        df_target: pd.DataFrame,
        priorities: np.ndarray | pd.Series,
        ids: Optional[np.ndarray | pd.Series] = None,
    ) -> Dict[str, float]:
        """Runs 1,000-run stratified 298-paper hypergeometric evaluation on Target-1781.

        Args:
            df_target: Target-domain DataFrame containing ``venue``, ``Label``, and ``id``.
            priorities: Predicted priorities aligned with ``df_target`` rows.
            ids: Optional paper IDs aligned with ``df_target`` (defaults to ``df_target['id']``).

        Returns:
            Dictionary containing ``mean``, ``median``, ``std``, ``p10``, ``p25``, ``p90``,
            ``prob_ge_070``, and backward-compatible ``mc_*`` aliases.
        """
        n_total = len(df_target)
        if n_total < self.sample_size:
            raise ValueError(f"Target dataset size {n_total} is smaller than sample size {self.sample_size}")

        prio_arr = np.asarray(priorities, dtype=np.float64)
        if len(prio_arr) != n_total:
            raise ValueError(f"priorities length ({len(prio_arr)}) does not match df_target ({n_total}).")

        labels = df_target["Label"].to_numpy(dtype=np.float64)
        if ids is not None:
            id_arr = np.asarray(ids)
        elif "id" in df_target.columns:
            id_arr = df_target["id"].to_numpy()
        else:
            id_arr = np.arange(n_total)

        strat_key = self._build_stratify_key(df_target)
        scores: list[float] = []
        q_vals: list[float] = []
        r_vals: list[float] = []

        if strat_key is not None:
            sss = StratifiedShuffleSplit(
                n_splits=self.n_splits,
                train_size=self.sample_size,
                random_state=self.random_state,
            )
            draw_iter = (idx for idx, _ in sss.split(df_target, strat_key))
        else:
            rng = np.random.default_rng(self.random_state)
            draw_iter = (rng.choice(n_total, size=self.sample_size, replace=False) for _ in range(self.n_splits))

        for sample_idx in draw_iter:
            m = CompetitionMetric.compute_metrics(
                prio_arr[sample_idx],
                labels[sample_idx],
                ids=id_arr[sample_idx],
            )
            scores.append(m["Score"])
            q_vals.append(m["Q"])
            r_vals.append(m["R"])

        scores_arr = np.asarray(scores, dtype=np.float64)
        q_arr = np.asarray(q_vals, dtype=np.float64)
        r_arr = np.asarray(r_vals, dtype=np.float64)

        mean_score = float(np.mean(scores_arr))
        median_score = float(np.median(scores_arr))
        std_score = float(np.std(scores_arr))
        p10_score = float(np.percentile(scores_arr, 10))
        p25_score = float(np.percentile(scores_arr, 25))
        p90_score = float(np.percentile(scores_arr, 90))
        min_score = float(np.min(scores_arr))
        max_score = float(np.max(scores_arr))
        prob_ge_070 = float(np.mean(scores_arr >= 0.70))
        mean_q = float(np.mean(q_arr))
        mean_r = float(np.mean(r_arr))

        results: Dict[str, float] = {
            "mean": mean_score,
            "median": median_score,
            "std": std_score,
            "p10": p10_score,
            "p25": p25_score,
            "p90": p90_score,
            "prob_ge_070": prob_ge_070,
            "min": min_score,
            "max": max_score,
            "mean_q": mean_q,
            "mean_r": mean_r,
            "n_iterations": float(self.n_splits),
            # Legacy-compatible keys
            "mc_mean_score": mean_score,
            "mc_median_score": median_score,
            "mc_std_score": std_score,
            "mc_p10_score": p10_score,
            "mc_p25_score": p25_score,
            "mc_p90_score": p90_score,
            "mc_prob_ge_070": prob_ge_070,
            "mc_min_score": min_score,
            "mc_max_score": max_score,
            "mc_mean_q": mean_q,
            "mc_mean_r": mean_r,
        }

        logger.info(
            f"MC-298 ({self.n_splits} runs): Mean={mean_score:.5f} +/- {std_score:.5f}, "
            f"Median={median_score:.5f}, P10={p10_score:.5f}, P25={p25_score:.5f}, "
            f"P90={p90_score:.5f}, P(>=0.70)={prob_ge_070:.3f}"
        )
        return results

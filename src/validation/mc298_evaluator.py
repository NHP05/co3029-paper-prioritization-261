"""Monte Carlo 298-sample Stratified Leaderboard Evaluator (MC-298)."""

from __future__ import annotations
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.utils.logger import get_logger
from src.metrics.competition_metric import CompetitionMetric

logger = get_logger(__name__)


class MC298Evaluator:
    """Evaluates ranking models across 500-1000 Monte Carlo 298-sample partitions."""

    def __init__(self, n_splits: int = 500, sample_size: int = 298, random_state: int = 42) -> None:
        self.n_splits = n_splits
        self.sample_size = sample_size
        self.random_state = random_state

    def evaluate(
        self,
        df_target: pd.DataFrame,
        priorities: np.ndarray,
    ) -> Dict[str, float]:
        """Runs Monte Carlo evaluation on Target-1781 dataset.

        Args:
            df_target: DataFrame containing target papers (id >= 713) with columns 'venue', 'Label'.
            priorities: Priority predictions matching df_target length.

        Returns:
            Dictionary containing summary statistics across all MC iterations.
        """
        N = len(df_target)
        if N < self.sample_size:
            raise ValueError(f"Target dataset size {N} is smaller than sample size {self.sample_size}")

        venues = df_target["venue"].astype(str)
        labels = df_target["Label"].values.astype(float)
        stratify_key = venues + "_" + df_target["Label"].astype(str)

        sss = StratifiedShuffleSplit(
            n_splits=self.n_splits,
            train_size=self.sample_size,
            random_state=self.random_state,
        )

        scores = []
        q_vals = []
        r_vals = []

        for sample_idx, _ in sss.split(df_target, stratify_key):
            sub_priorities = priorities[sample_idx]
            sub_labels = labels[sample_idx]

            m = CompetitionMetric.compute_metrics(sub_priorities, sub_labels)
            scores.append(m["Score"])
            q_vals.append(m["Q"])
            r_vals.append(m["R"])

        scores_arr = np.array(scores)
        q_arr = np.array(q_vals)
        r_arr = np.array(r_vals)

        results = {
            "mc_mean_score": float(np.mean(scores_arr)),
            "mc_std_score": float(np.std(scores_arr)),
            "mc_median_score": float(np.median(scores_arr)),
            "mc_p10_score": float(np.percentile(scores_arr, 10)),
            "mc_p90_score": float(np.percentile(scores_arr, 90)),
            "mc_min_score": float(np.min(scores_arr)),
            "mc_max_score": float(np.max(scores_arr)),
            "mc_mean_q": float(np.mean(q_arr)),
            "mc_mean_r": float(np.mean(r_arr)),
            "n_iterations": float(self.n_splits),
        }

        logger.info(f"MC-298 ({self.n_splits} runs): Mean={results['mc_mean_score']:.5f} +/- {results['mc_std_score']:.5f}, "
                    f"P90={results['mc_p90_score']:.5f}, Q={results['mc_mean_q']:.4f}, R={results['mc_mean_r']:.4f}")
        return results

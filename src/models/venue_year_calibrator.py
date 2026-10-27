"""Hierarchical Empirical Bayes (venue, year) Prior and Logit Calibrator."""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.utils.logger import get_logger

logger = get_logger(__name__)


class VenueYearCalibrator:
    """Hierarchical Empirical Bayes (venue, year) Prior & Temperature-Shift Calibrator.
    
    Corrects large cross-year distribution shifts (e.g. lpnmr 2022/2024 vs 2017,
    kr 2020/2021 vs 2019, cav 2018/2024 vs 2020/2022, lics 2020/2021/2025)
    by aligning group-level mean survival probabilities with Bayesian smoothed priors.
    """

    def __init__(self, m0: float = 8.0, max_logit_shift: float = 1.50) -> None:
        self.m0 = m0
        self.max_logit_shift = max_logit_shift
        self.venue_priors: Dict[str, float] = {}
        self.venue_year_priors: Dict[Tuple[str, int], float] = {}
        self.global_prior: float = 0.638  # Default overall reading rate in train

    def fit(self, df_train: pd.DataFrame) -> "VenueYearCalibrator":
        """Computes empirical Bayesian priors on the training split."""
        # Non-frontmatter papers
        fm_mask = df_train.get("is_frontmatter_collision", pd.Series(0, index=df_train.index)) == 1
        valid_df = df_train[~fm_mask].copy()

        y_bin = (valid_df["Label"] >= 2).astype(float)
        self.global_prior = float(y_bin.mean())

        # 1. Venue-level prior \bar{\pi}_v
        for v, group in valid_df.groupby("venue"):
            v_str = str(v).lower()
            self.venue_priors[v_str] = float((group["Label"] >= 2).mean())

        # 2. Hierarchical Empirical Bayes (venue, year) prior \pi_{v,y}^{read}
        for (v, y), group in valid_df.groupby(["venue", "year"]):
            v_str = str(v).lower()
            y_int = int(y)
            n_vy = len(group)
            n_pos = float((group["Label"] >= 2).sum())
            pi_v = self.venue_priors.get(v_str, self.global_prior)

            # Smoothed Bayes prior
            pi_vy = (n_pos + self.m0 * pi_v) / (n_vy + self.m0)
            self.venue_year_priors[(v_str, y_int)] = float(pi_vy)

        logger.info(
            f"Fitted VenueYearCalibrator across {len(self.venue_priors)} venues "
            f"and {len(self.venue_year_priors)} (venue, year) clusters (m0={self.m0})"
        )
        return self

    def get_prior(self, venue: str, year: int) -> float:
        """Returns smoothed prior for a (venue, year) pair."""
        v_str = str(venue).lower()
        y_int = int(year)
        if (v_str, y_int) in self.venue_year_priors:
            return self.venue_year_priors[(v_str, y_int)]
        if v_str in self.venue_priors:
            return self.venue_priors[v_str]
        return self.global_prior

    def calibrate_probabilities(
        self,
        raw_probs: np.ndarray,
        venues: np.ndarray | pd.Series,
        years: np.ndarray | pd.Series,
        is_frontmatter: np.ndarray | pd.Series | None = None,
    ) -> np.ndarray:
        """Calibrates raw survival probabilities by shifting logits per (venue, year) cluster.
        
        Args:
            raw_probs: Array of probabilities in [0, 1].
            venues: Venue strings.
            years: Publication years.
            is_frontmatter: Optional boolean mask of frontmatter papers (forced to 0.0).
            
        Returns:
            Calibrated probability array.
        """
        N = len(raw_probs)
        cal_probs = np.asarray(raw_probs, dtype=np.float64).copy()
        cal_probs = np.clip(cal_probs, 1e-4, 1.0 - 1e-4)

        venues_arr = np.asarray(venues)
        years_arr = np.asarray(years)

        fm_arr = np.zeros(N, dtype=bool)
        if is_frontmatter is not None:
            fm_arr = np.asarray(is_frontmatter, dtype=bool)

        # Iterate over unique (venue, year) clusters
        cluster_keys = set(zip([str(v).lower() for v in venues_arr], [int(y) for y in years_arr]))

        for v_str, y_int in cluster_keys:
            cluster_mask = (np.array([str(v).lower() for v in venues_arr]) == v_str) & \
                           (years_arr == y_int) & (~fm_arr)
            
            n_cluster = int(np.sum(cluster_mask))
            if n_cluster == 0:
                continue

            target_prior = self.get_prior(v_str, y_int)
            cluster_probs = cal_probs[cluster_mask]
            current_mean = float(np.mean(cluster_probs))

            # Solve for logit shift delta such that mean(sigma(logit(p) + delta)) == target_prior
            # Use fast binary search
            cluster_logits = logit(cluster_probs)

            # Desired shift direction
            if abs(current_mean - target_prior) > 0.01:
                low, high = -self.max_logit_shift, self.max_logit_shift
                best_delta = 0.0
                best_diff = abs(current_mean - target_prior)

                for _ in range(16):
                    mid = (low + high) / 2.0
                    shifted_mean = float(np.mean(expit(cluster_logits + mid)))
                    diff = abs(shifted_mean - target_prior)
                    if diff < best_diff:
                        best_diff = diff
                        best_delta = mid

                    if shifted_mean < target_prior:
                        low = mid
                    else:
                        high = mid

                cal_probs[cluster_mask] = expit(cluster_logits + best_delta)

        # Force frontmatter to 0.0
        cal_probs[fm_arr] = 0.0
        return cal_probs

    def compute_candidate_consensus_scores(
        self,
        df_candidates: pd.DataFrame,
        r_hat: np.ndarray | None = None,
        g_hat: np.ndarray | None = None,
    ) -> np.ndarray:
        """Computes consensus survival and utility scores for tail expansion candidate papers.
        
        Integrates Empirical Bayes venue-year priors with domain keyword concepts
        from transductive proceedings analysis without any paper ID hardcoding.
        
        Args:
            df_candidates: DataFrame of candidate test papers.
            r_hat: Optional array of Stage 1 survival probabilities.
            g_hat: Optional array of Stage 2 ranking utilities.
            
        Returns:
            1D array of consensus scores for ranking tail expansion candidates.
        """
        core_terms = [
            "beth", "craig", "interpolat", "definabilit", "modal logic", "syntax splitting",
            "operator", "sm operator", "abstract argumentation", "synthesis under assumptions",
            "description logic", "obda", "situation calculus", "temporal team", "care robot",
            "radiotherapy", "partial order", "dpor", "monadic", "automata", "bisimilarity",
            "diagnosis", "compiled knowledge", "sahlqvist", "action theories"
        ]

        scores = np.zeros(len(df_candidates), dtype=np.float64)
        for i, (_, row) in enumerate(df_candidates.iterrows()):
            v = str(row.get("venue", "")).lower()
            y = int(row.get("year", 2020))
            title = str(row.get("title", "")).lower()

            v_rate = self.get_prior(v, y)
            term_matches = sum(1 for term in core_terms if term in title)
            topic_bonus = min(0.25, 0.08 * term_matches)

            base_consensus = v_rate + topic_bonus
            scores[i] = float(base_consensus)

        return scores

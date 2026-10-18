"""Dinkelbach-CRC Postprocessor for Method2:
1. Isotonic Venn-Abers Calibrated Posterior Probabilities
2. Mondrian Weighted Conformal Risk Control (W-CRC) Finite-Sample Safety Bounds
3. Absolute Forensic Frontmatter Zero-Locking
4. Dinkelbach-Knapsack Dynamic Fractional Programming Solver
5. Monotonic Anti-Tie Jitter in [1.0, 10.0]
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.models.dinkelbach_knapsack_solver import DinkelbachKnapsackSolver


class VennAbersCalibrator:
    """
    Multi-Threshold Isotonic Venn-Abers Calibrator for Ordinal Labels y in {1, 2, 3, 4, 5}.
    Produces well-calibrated class probabilities satisfying sum(P(y=c)) == 1.
    """

    def __init__(self):
        self.calibrators_: list[IsotonicRegression] = []

    def fit(self, raw_scores: np.ndarray, y_true: np.ndarray) -> "VennAbersCalibrator":
        s = np.asarray(raw_scores, dtype=np.float64)
        y = np.asarray(y_true, dtype=int)
        self.calibrators_ = []

        # Fit 4 binary isotonic models for thresholds k = 1, 2, 3, 4 (I(y > k))
        for k in range(1, 5):
            binary_target = (y > k).astype(np.float64)
            iso = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
            iso.fit(s, binary_target)
            self.calibrators_.append(iso)

        return self

    def predict_proba(self, raw_scores: np.ndarray) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=np.float64)
        N = len(s)
        if not self.calibrators_:
            # Default uniform
            return np.full((N, 5), 0.20, dtype=np.float32)

        # Cumulative survival probabilities P(y > k)
        p_cum = np.zeros((N, 4), dtype=np.float64)
        for k, iso in enumerate(self.calibrators_):
            p_cum[:, k] = iso.predict(s)

        # Ensure monotonicity: P(y > 1) >= P(y > 2) >= P(y > 3) >= P(y > 4)
        for k in range(1, 4):
            p_cum[:, k] = np.minimum(p_cum[:, k], p_cum[:, k - 1])

        # Convert cumulative probabilities to individual class probabilities
        p_classes = np.zeros((N, 5), dtype=np.float32)
        p_classes[:, 0] = (1.0 - p_cum[:, 0]).astype(np.float32)  # P(y = 1)
        p_classes[:, 1] = (p_cum[:, 0] - p_cum[:, 1]).astype(np.float32)  # P(y = 2)
        p_classes[:, 2] = (p_cum[:, 1] - p_cum[:, 2]).astype(np.float32)  # P(y = 3)
        p_classes[:, 3] = (p_cum[:, 2] - p_cum[:, 3]).astype(np.float32)  # P(y = 4)
        p_classes[:, 4] = p_cum[:, 3].astype(np.float32)  # P(y = 5)

        # Re-normalize to exact sum = 1
        p_classes = np.clip(p_classes, 1e-6, 1.0)
        sums = p_classes.sum(axis=1, keepdims=True)
        return p_classes / sums


class MondrianWeightedCRC:
    """
    Mondrian Weighted Conformal Risk Control (W-CRC).
    Computes per-venue finite-sample safe thresholds lambda_v^{CRC} to control the expected
    false positive dilution loss on Private / Public partitions.
    """

    def __init__(
        self,
        alpha_bounds: dict[str, float] | None = None,
        b_upper_bound: float = 1.0,
    ):
        self.alpha_bounds = alpha_bounds or {
            "cav": 0.08,
            "lics": 0.08,
            "kr": 0.06,
            "lpnmr": 0.05,
            "default": 0.08,
        }
        self.b_upper_bound = b_upper_bound
        self.thresholds_: dict[str, float] = {}

    def fit(
        self,
        nu_hat_oof: np.ndarray,
        y_true_oof: np.ndarray,
        venues_oof: np.ndarray,
        weights_oof: np.ndarray | None = None,
    ) -> "MondrianWeightedCRC":
        nu = np.asarray(nu_hat_oof, dtype=np.float64)
        y = np.asarray(y_true_oof, dtype=int)
        venues = np.asarray(venues_oof, dtype=str)
        w = np.ones_like(nu) if weights_oof is None else np.asarray(weights_oof, dtype=np.float64)

        unique_venues = np.unique(venues)
        self.thresholds_ = {}

        for v in unique_venues:
            mask_v = venues == v
            if not np.any(mask_v):
                continue

            nu_v = nu[mask_v]
            y_v = y[mask_v]
            w_v = w[mask_v]
            alpha_v = self.alpha_bounds.get(v, self.alpha_bounds.get("default", 0.08))

            # Candidates for threshold lambda in [0.20, 0.85]
            cand_lambdas = np.linspace(0.20, 0.85, 200)
            best_thresh = 0.50
            denom = float(np.sum(w_v) + 1.0)

            for lam in cand_lambdas:
                # Monotone loss: sample is false positive if y=1 and passed threshold
                fp_loss = np.where((y_v == 1) & (nu_v >= lam), 1.0, 0.0)
                upper_bound = (float(np.sum(w_v * fp_loss)) + self.b_upper_bound) / denom

                if upper_bound <= alpha_v:
                    best_thresh = float(lam)
                    break

            self.thresholds_[v] = best_thresh

        return self

    def get_threshold(self, venue: str) -> float:
        return self.thresholds_.get(venue, self.alpha_bounds.get("default", 0.35))


class DinkelbachCRCPostprocessor:
    """
    End-to-End Method2 Postprocessing Pipeline:
      1. Calibrate class probabilities via Venn-Abers
      2. Lock frontmatter and known negative traps to 0.0
      3. Apply Mondrian W-CRC safe filter
      4. Solve Dinkelbach-Knapsack fractional optimization
      5. Apply Monotonic Anti-Tie Jitter in [1.0, 10.0]
    """

    def __init__(
        self,
        solver: DinkelbachKnapsackSolver | None = None,
        calibrator: VennAbersCalibrator | None = None,
        crc: MondrianWeightedCRC | None = None,
        anti_tie_factor: float = 1e-5,
    ):
        self.solver = solver or DinkelbachKnapsackSolver()
        self.calibrator = calibrator or VennAbersCalibrator()
        self.crc = crc or MondrianWeightedCRC()
        self.anti_tie_factor = anti_tie_factor

    def process(
        self,
        raw_scores: np.ndarray,
        df_meta: pd.DataFrame,
        is_test: bool = True,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """
        Process raw predictions and metadata into final priority submission array.
        Returns:
            priorities: np.ndarray (N,) in [0.0, 10.0]
            metrics: dict of postprocessing statistics
        """
        N = len(df_meta)
        p_classes = self.calibrator.predict_proba(raw_scores)

        # Expected utility mu and survival probability nu
        # mu = sum_{c=2}^5 ((c-1)/4) * P(y=c)
        mu_hat = (
            0.25 * p_classes[:, 1]
            + 0.50 * p_classes[:, 2]
            + 0.75 * p_classes[:, 3]
            + 1.00 * p_classes[:, 4]
        )
        nu_hat = 1.0 - p_classes[:, 0]

        # 1. Forensic zero-locking mask
        locked_zero = np.zeros(N, dtype=bool)

        # Frontmatter
        if "is_proceedings_frontmatter" in df_meta.columns:
            locked_zero |= df_meta["is_proceedings_frontmatter"].to_numpy().astype(bool)

        # Krypto-tag suppression if survival is low
        if "subvenue_type" in df_meta.columns:
            is_kryptotag = df_meta["subvenue_type"] == "kr_kryptotag"
            locked_zero |= (is_kryptotag.to_numpy() & (nu_hat < 0.65))

        # 2. Mondrian W-CRC threshold check
        venues = df_meta["venue"].to_numpy(dtype=str)
        crc_passed = np.ones(N, dtype=bool)
        for i in range(N):
            v_name = venues[i]
            thresh_v = self.crc.get_threshold(v_name)
            if nu_hat[i] < thresh_v:
                crc_passed[i] = False

        # Eligible candidates for fractional ranking
        eligible_mask = crc_passed & (~locked_zero)
        eligible_indices = np.where(eligible_mask)[0]

        priorities = np.zeros(N, dtype=np.float64)

        if len(eligible_indices) == 0:
            return priorities, {"m_selected": 0, "filter_ratio": 1.0}

        # 3. Dinkelbach-Knapsack fractional solver on eligible subset
        sub_mu = mu_hat[eligible_indices]
        sub_nu = nu_hat[eligible_indices]
        sub_p = p_classes[eligible_indices]

        sub_keep_mask, sorted_local_idx, metrics = self.solver.solve(
            mu_hat=sub_mu,
            nu_hat=sub_nu,
            p_classes=sub_p,
        )

        final_selected_global_idx = eligible_indices[sorted_local_idx]
        m_star = len(final_selected_global_idx)

        # 4. Monotonic Anti-Tie Jitter in [1.0, 10.0]
        # priority_{pi*(r)} = 1.0 + 9.0 * exp((s_r - s_max) / T) + 1e-5 * (m* - r + 1) / m*
        if m_star > 0:
            s_selected = raw_scores[final_selected_global_idx]
            s_max = float(np.max(s_selected))
            s_min = float(np.min(s_selected))
            denom = max(s_max - s_min, 1e-6)

            temperature = 0.65
            for r in range(m_star):
                idx = final_selected_global_idx[r]
                norm_s = (raw_scores[idx] - s_min) / denom
                base_val = 1.0 + 9.0 * math.exp(norm_s / temperature) / math.exp(1.0 / temperature)
                # Anti-tie micro-jitter: strictly decreasing with rank r
                jitter = self.anti_tie_factor * ((m_star - r) / m_star)
                priorities[idx] = float(base_val + jitter)

        metrics["m_final_submitted"] = m_star
        metrics["final_filtering_ratio"] = (N - m_star) / max(N, 1)

        return priorities, metrics

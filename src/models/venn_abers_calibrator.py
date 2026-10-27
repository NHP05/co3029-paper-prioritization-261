"""Regularized Platt and Temperature-Shift Calibration with Brier Guard."""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from src.utils.logger import get_logger

logger = get_logger(__name__)


class VennAbersCalibrator:
    """Venue-conditioned regularized probability calibrator with Brier Guard."""

    def __init__(self, l2_reg: float = 0.1, brier_guard: bool = True) -> None:
        self.l2_reg = l2_reg
        self.brier_guard = brier_guard
        # Maps venue -> (a_scale, b_shift)
        self.venue_params: Dict[str, Tuple[float, float]] = {}

    @staticmethod
    def compute_brier_score(probs: np.ndarray, targets: np.ndarray) -> float:
        """Calculates Brier score (mean squared error of probability predictions)."""
        return float(np.mean((probs - targets) ** 2))

    def fit(self, probs: np.ndarray, targets: np.ndarray, venues: np.ndarray) -> "VennAbersCalibrator":
        """Fits regularized Platt / Temperature-shift parameters per venue."""
        probs = np.clip(probs, 1e-5, 1.0 - 1e-5)
        raw_brier = self.compute_brier_score(probs, targets)

        unique_venues = np.unique(venues)
        for v in unique_venues:
            mask = venues == v
            v_probs = probs[mask]
            v_targets = targets[mask]

            if len(v_probs) < 10 or len(np.unique(v_targets)) < 2:
                # Not enough data for venue-specific calibration, use neutral (1.0, 0.0)
                self.venue_params[str(v)] = (1.0, 0.0)
                continue

            v_logits = logit(v_probs)
            v_prior = np.mean(v_targets)

            # Objective: Cross-entropy + L2 reg towards (a=1, b=0) + prior matching penalty
            def loss_func(params: np.ndarray) -> float:
                a, b = params
                cal_p = expit(a * v_logits + b)
                bce = -np.mean(v_targets * np.log(cal_p + 1e-12) + (1.0 - v_targets) * np.log(1.0 - cal_p + 1e-12))
                reg = self.l2_reg * ((a - 1.0) ** 2 + b ** 2)
                prior_pen = 2.0 * (np.mean(cal_p) - v_prior) ** 2
                return bce + reg + prior_pen

            res = minimize(loss_func, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.5, 2.0), (-2.0, 2.0)])
            a_opt, b_opt = res.x

            # Test Brier Guard on this venue
            v_cal = expit(a_opt * v_logits + b_opt)
            v_raw_brier = self.compute_brier_score(v_probs, v_targets)
            v_cal_brier = self.compute_brier_score(v_cal, v_targets)

            if self.brier_guard and (v_cal_brier > v_raw_brier):
                logger.info(f"Brier Guard triggered for venue {v}: raw={v_raw_brier:.5f} < cal={v_cal_brier:.5f}. Reverting to identity.")
                self.venue_params[str(v)] = (1.0, 0.0)
            else:
                self.venue_params[str(v)] = (float(a_opt), float(b_opt))

        logger.info(f"Fitted calibrator across {len(self.venue_params)} venues.")
        return self

    def calibrate(self, probs: np.ndarray, venues: np.ndarray) -> np.ndarray:
        """Applies fitted calibration parameters per venue."""
        probs = np.clip(probs, 1e-5, 1.0 - 1e-5)
        cal_probs = probs.copy()
        v_logits = logit(probs)

        for i, (p, v) in enumerate(zip(probs, venues)):
            a, b = self.venue_params.get(str(v), (1.0, 0.0))
            cal_probs[i] = expit(a * v_logits[i] + b)

        return cal_probs

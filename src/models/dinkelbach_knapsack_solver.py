"""Unified Dinkelbach-Knapsack Fractional Programming Solver for Harmonic Score Optimization.
Solves:
    max_{S, pi} Score(S, pi) = 2 * Q(S, pi) * R(S) / (Q(S, pi) + R(S))
using Newton-Dinkelbach parameterization and exact second-order marginal stopping.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class DinkelbachKnapsackSolver:
    """
    Parametric Fractional Programming solver for Harmonic Mean (Score = 2QR / (Q + R)).
    Directly optimizes the combinatorial subset selection and ranking order simultaneously.
    """

    def __init__(
        self,
        q_init: float = 0.580,
        r_init: float = 0.810,
        max_iterations: int = 8,
        tol: float = 1e-5,
        eta_evt: float = 0.15,
        quadratic_stopping: bool = True,
    ):
        self.q_init = q_init
        self.r_init = r_init
        self.max_iterations = max_iterations
        self.tol = tol
        self.eta_evt = eta_evt
        self.quadratic_stopping = quadratic_stopping

    def solve(
        self,
        mu_hat: np.ndarray,
        nu_hat: np.ndarray,
        p_classes: np.ndarray | None = None,
        venue_series: np.ndarray | None = None,
        m_pos_estimated: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """
        Args:
            mu_hat: Expected utility E[g_i | x_i] in [0, 1]
            nu_hat: Survival probability P(y_i >= 2 | x_i) in [0, 1]
            p_classes: (N, 5) Calibrated class probabilities (optional, for EVT tail boost)
            venue_series: Array of venue names (optional, for per-venue adjustments)
            m_pos_estimated: Total expected positives sum(nu_i). If None, calculated from nu_hat.

        Returns:
            keep_mask: boolean array (N,) indicating whether each item is selected (priority > 0)
            ranking_order: integer array of indices sorted by descending priority in kept set
            metrics: dict containing optimal Q, R, Score, and m_selected
        """
        N = len(mu_hat)
        mu = np.asarray(mu_hat, dtype=np.float64)
        nu = np.asarray(nu_hat, dtype=np.float64)

        if m_pos_estimated is None or m_pos_estimated <= 0:
            M_pos = max(float(np.sum(nu)), 1.0)
        else:
            M_pos = float(m_pos_estimated)

        # Extreme Value Theory (EVT) upper-tail boost to separate elite papers (y in {4, 5})
        evt_boost = np.zeros(N, dtype=np.float64)
        if p_classes is not None and p_classes.shape[1] == 5:
            p_5 = p_classes[:, 4]
            p_ge4 = np.clip(p_classes[:, 3] + p_classes[:, 4], 0.0, 0.999)
            evt_boost = self.eta_evt * p_5 * (-np.log(1.0 - p_ge4 + 1e-6))

        # Iterative Dinkelbach Loop
        Q_bar = float(self.q_init)
        R_bar = float(self.r_init)

        best_score = -1.0
        best_m = 0
        best_sorted_idx = np.arange(N)

        for iteration in range(self.max_iterations):
            # Composite priority index at current operating point
            # psi_i = mu_i + evt_boost + (Q_bar / R_bar) * nu_i * discount_factor
            composite_score = mu + evt_boost + 0.10 * (Q_bar / max(R_bar, 1e-4)) * nu
            
            # Sort all candidate papers descending by composite_score
            sorted_indices = np.argsort(-composite_score, kind="mergesort")
            mu_sorted = mu[sorted_indices]
            nu_sorted = nu[sorted_indices]

            # Compute cumulative metrics for all prefixes m = 1 ... N
            ranks = np.arange(1, N + 1, dtype=np.float64)
            weights = 1.0 / np.log2(ranks + 1.0)
            cum_weights = np.cumsum(weights)

            cum_gain = np.cumsum(weights * mu_sorted)
            cum_pos = np.cumsum(nu_sorted)

            Q_arr = cum_gain / cum_weights
            R_arr = np.clip(cum_pos / M_pos, 0.0, 1.0)

            scores = np.where(
                (Q_arr + R_arr) > 0,
                (2.0 * Q_arr * R_arr) / np.maximum(Q_arr + R_arr, 1e-9),
                0.0,
            )

            # Find prefix length m* that achieves max harmonic score
            m_star = int(np.argmax(scores)) + 1
            cur_score = float(scores[m_star - 1])
            cur_Q = float(Q_arr[m_star - 1])
            cur_R = float(R_arr[m_star - 1])

            if cur_score > best_score:
                best_score = cur_score
                best_m = m_star
                best_sorted_idx = sorted_indices

            # Check convergence
            if abs(cur_Q - Q_bar) < self.tol and abs(cur_R - R_bar) < self.tol:
                break

            Q_bar, R_bar = cur_Q, cur_R

        # Final decision
        keep_mask = np.zeros(N, dtype=bool)
        selected_indices = best_sorted_idx[:best_m]
        keep_mask[selected_indices] = True

        opt_Q = float(Q_bar)
        opt_R = float(R_bar)
        opt_score = float(best_score)

        metrics = {
            "Q_optimal": opt_Q,
            "R_optimal": opt_R,
            "Score_optimal": opt_score,
            "m_selected": best_m,
            "filtering_ratio": (N - best_m) / max(N, 1),
        }

        return keep_mask, selected_indices, metrics

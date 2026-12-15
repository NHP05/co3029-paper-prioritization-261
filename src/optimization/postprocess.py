"""Bayes-optimal priority post-processing (Theorems 1, 2, and 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold

from src.optimization.metrics import exact_competition_metric, simulate_kaggle_298_splits

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_GAMMA_GRID = (0.05, 0.15, 0.30, 0.50, 0.75, 1.0, 1.5, 2.5, 4.0)


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply logit temperature scaling to calibrated/uncalibrated 5-class probabilities."""
    p_clip = np.clip(probs, 1e-12, 1.0)
    if abs(temperature - 1.0) < 1e-9:
        return p_clip / np.sum(p_clip, axis=1, keepdims=True)
    logits = np.log(p_clip) / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def _apply_temperature_and_bias(
    probs: np.ndarray,
    temperature: float = 1.0,
    class_bias: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Apply temperature scaling plus optional zero-sum class bias in logit space."""
    p_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    if class_bias is None:
        return _apply_temperature(p_clip, float(temperature))
    b = np.asarray(list(class_bias), dtype=np.float64)
    if b.shape != (5,):
        raise ValueError(f"Expected class_bias shape (5,), got {b.shape}.")
    b_c = b - float(np.mean(b))
    logits = (np.log(p_clip) / float(temperature)) + b_c[None, :]
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def fit_vector_calibration(
    oof_probs_ge713: np.ndarray,
    y_true_ge713: np.ndarray,
    bias_l2: float = 0.005,
) -> tuple[float, np.ndarray]:
    """Fit scalar temperature T and zero-sum 5-class bias b minimizing regularized NLL."""
    probs = np.clip(np.asarray(oof_probs_ge713, dtype=np.float64), 1e-12, 1.0)
    probs /= np.sum(probs, axis=1, keepdims=True)
    y_idx = np.asarray(y_true_ge713, dtype=np.int64) - 1
    if probs.ndim != 2 or probs.shape[1] != 5:
        raise ValueError(f"Expected probs shape (N, 5), got {probs.shape}.")
    if len(y_idx) != probs.shape[0] or len(y_idx) == 0:
        raise ValueError("oof_probs_ge713 and y_true_ge713 must be non-empty and aligned.")
    if np.any((y_idx < 0) | (y_idx > 4)):
        raise ValueError("y_true_ge713 labels must be in {1, 2, 3, 4, 5}.")
    l2_reg = float(bias_l2)
    if l2_reg < 0.0:
        raise ValueError(f"bias_l2 must be >= 0, got {l2_reg}.")

    log_p = np.log(probs)
    n_rows = float(len(y_idx))
    y_onehot = np.zeros_like(probs, dtype=np.float64)
    y_onehot[np.arange(len(y_idx)), y_idx] = 1.0

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        inv_t = float(params[0])
        b = np.asarray(params[1:6], dtype=np.float64)
        b_c = b - float(np.mean(b))
        logits = inv_t * log_p + b_c[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        p_hat = exp_l / np.sum(exp_l, axis=1, keepdims=True)

        chosen = np.clip(p_hat[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
        nll = float(-np.mean(np.log(chosen)))
        reg = l2_reg * float(np.sum(b_c ** 2))

        diff = p_hat - y_onehot
        grad_inv_t = float(np.sum(diff * log_p) / n_rows)
        grad_b = (np.sum(diff, axis=0) / n_rows) + (2.0 * l2_reg * b_c)
        grad_b = grad_b - float(np.mean(grad_b))
        grad = np.empty(6, dtype=np.float64)
        grad[0] = grad_inv_t
        grad[1:6] = grad_b
        return nll + reg, grad

    x0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bounds = [(0.25, 4.0)] + [(-2.0, 2.0)] * 5
    res = minimize(_obj, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds)
    inv_t_opt = float(np.clip(res.x[0], 0.25, 4.0))
    b_opt = np.asarray(res.x[1:6], dtype=np.float64)
    b_opt = b_opt - float(np.mean(b_opt))
    return float(1.0 / inv_t_opt), b_opt


def _apply_temperature_and_venue_bias(
    probs: np.ndarray,
    temperature: float = 1.0,
    class_bias: np.ndarray | Sequence[float] | None = None,
    venues: Sequence[str] | np.ndarray | None = None,
    venue_worth_bias: dict[str, float] | None = None,
) -> np.ndarray:
    """Apply temperature scaling, global 5-class bias, and optional per-venue P(y>1) logit bias."""
    p_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    logits = np.log(p_clip) / float(temperature)
    if class_bias is not None:
        b = np.asarray(list(class_bias), dtype=np.float64)
        if b.shape != (5,):
            raise ValueError(f"Expected class_bias shape (5,), got {b.shape}.")
        logits = logits + (b - float(np.mean(b)))[None, :]
    if venues is not None and venue_worth_bias:
        v_arr = np.asarray([str(v).strip().lower() for v in venues], dtype=object)
        if len(v_arr) != logits.shape[0]:
            raise ValueError("venues length must match probs rows.")
        for v_key, dv in venue_worth_bias.items():
            if abs(float(dv)) > 1e-12:
                m = v_arr == str(v_key).strip().lower()
                if np.any(m):
                    logits[m, 1:] += float(dv)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / np.sum(exp_l, axis=1, keepdims=True)


def fit_vector_venue_calibration(
    oof_probs_ge713: np.ndarray,
    y_true_ge713: np.ndarray,
    venues_ge713: Sequence[str] | np.ndarray,
    *,
    bias_l2: float = 0.005,
    venue_l2: float = 0.20,
    venue_order: Sequence[str] = ("cav", "kr", "lics", "lpnmr"),
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Fit scalar T, zero-sum 5-class bias b, and L2-regularized per-venue worth logit offsets d_v."""
    probs = np.clip(np.asarray(oof_probs_ge713, dtype=np.float64), 1e-12, 1.0)
    probs /= np.sum(probs, axis=1, keepdims=True)
    y_idx = np.asarray(y_true_ge713, dtype=np.int64) - 1
    v_arr = np.asarray([str(v).strip().lower() for v in venues_ge713], dtype=object)
    v_list = [str(v).strip().lower() for v in venue_order]
    n_v = len(v_list)
    v_masks = [v_arr == vk for vk in v_list]

    log_p = np.log(probs)
    n_rows = float(len(y_idx))
    y_onehot = np.zeros_like(probs, dtype=np.float64)
    y_onehot[np.arange(len(y_idx)), y_idx] = 1.0
    l2_b = float(bias_l2)
    l2_v = float(venue_l2)

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        inv_t = float(params[0])
        b = np.asarray(params[1:6], dtype=np.float64)
        b_c = b - float(np.mean(b))
        d_v = np.asarray(params[6 : 6 + n_v], dtype=np.float64)

        logits = inv_t * log_p + b_c[None, :]
        for j, m in enumerate(v_masks):
            if np.any(m):
                logits[m, 1:] += d_v[j]
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        p_hat = exp_l / np.sum(exp_l, axis=1, keepdims=True)

        chosen = np.clip(p_hat[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
        nll = float(-np.mean(np.log(chosen)))
        reg = l2_b * float(np.sum(b_c ** 2)) + l2_v * float(np.sum(d_v ** 2))

        diff = p_hat - y_onehot
        grad = np.zeros(6 + n_v, dtype=np.float64)
        grad[0] = float(np.sum(diff * log_p) / n_rows)
        gb = (np.sum(diff, axis=0) / n_rows) + (2.0 * l2_b * b_c)
        grad[1:6] = gb - float(np.mean(gb))
        for j, m in enumerate(v_masks):
            g_vj = float(np.sum(diff[m, 1:]) / n_rows) if np.any(m) else 0.0
            grad[6 + j] = g_vj + 2.0 * l2_v * d_v[j]
        return nll + reg, grad

    x0 = np.zeros(6 + n_v, dtype=np.float64)
    x0[0] = 1.0
    bounds = [(0.25, 4.0)] + [(-2.0, 2.0)] * 5 + [(-0.75, 0.75)] * n_v
    res = minimize(_obj, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds)
    inv_t_opt = float(np.clip(res.x[0], 0.25, 4.0))
    b_opt = np.asarray(res.x[1:6], dtype=np.float64)
    b_opt = b_opt - float(np.mean(b_opt))
    dv_map = {vk: float(res.x[6 + j]) for j, vk in enumerate(v_list)}
    return float(1.0 / inv_t_opt), b_opt, dv_map


class OptimalPriorityPostProcessor:
    """Metric-optimal selector and ranker for the reading-priority harmonic mean.

    Implements:
    - Temperature calibration on OOF probabilities (`fit_temperature`).
    - Theorem 1: Ranking any selected subset in descending expected gain ``mu``.
    - Theorem 2: Grid search over linear utility ``U = mu + gamma * p`` followed by
      exact vectorized 1-flip Coordinate Ascent refinement.
    - Theorem 3: Split-size scaling ``scale = min(1.0, target_eval_n / N)`` for
      expected rank positions when predicting on ``N != target_eval_n`` rows.
    """

    def __init__(
        self,
        target_eval_n: int = 298,
        decoupled: bool = True,
        q_weight_kappa: float = 1.0,
        gamma_scale: float = 1.0,
        use_theorem2_selection: bool | None = None,
        selection_gamma: float = 0.0,
    ) -> None:
        self.target_eval_n = int(target_eval_n)
        self.decoupled = bool(decoupled)
        self.use_theorem2_selection: bool = (
            self.decoupled if use_theorem2_selection is None else bool(use_theorem2_selection)
        )
        self.q_weight_kappa = float(q_weight_kappa)
        self.gamma_scale = float(gamma_scale)
        self.selection_gamma = float(selection_gamma)
        if self.q_weight_kappa <= 0.0:
            raise ValueError(f"q_weight_kappa must be > 0, got {self.q_weight_kappa}.")
        if self.gamma_scale <= 0.0:
            raise ValueError(f"gamma_scale must be > 0, got {self.gamma_scale}.")
        if self.selection_gamma < 0.0:
            raise ValueError(f"selection_gamma must be >= 0, got {self.selection_gamma}.")
        self.temperature_: float = 1.0
        self.temperature_probs_: float = 1.0
        self.class_bias_: np.ndarray = np.zeros(5, dtype=np.float64)
        self.has_vector_calibration_: bool = False
        self.platt_a_p_: float = 1.0
        self.platt_b_p_: float = 0.0
        self.affine_a_mu_: float = 1.0
        self.affine_b_mu_: float = 0.0
        self.has_p_calibration_: bool = False
        self.has_mu_calibration_: bool = False

    def _score_from_qr(self, q: Any, r: Any) -> np.ndarray:
        """Compute (optionally risk-averse) harmonic objective from Q and R."""
        q_arr = np.asarray(q, dtype=np.float64)
        r_arr = np.asarray(r, dtype=np.float64)
        if abs(self.q_weight_kappa - 1.0) < 1e-12 and abs(self.gamma_scale - 1.0) < 1e-12:
            denom = q_arr + r_arr
            return np.where(
                denom > 0.0,
                (2.0 * q_arr * r_arr) / np.maximum(denom, 1e-15),
                0.0,
            )
        q_eff = np.power(np.maximum(q_arr, 1e-12), self.q_weight_kappa)
        r_eff = np.maximum(r_arr, 0.0) * self.gamma_scale
        return np.where(
            (q_arr > 0.0) & (r_arr > 0.0),
            (2.0 * q_eff * r_eff) / np.maximum(q_eff + r_eff, 1e-15),
            0.0,
        )

    def fit_temperature(
        self,
        oof_probs_ge713: np.ndarray,
        y_true_ge713: np.ndarray,
    ) -> "OptimalPriorityPostProcessor":
        """Fit scalar temperature minimizing multinomial NLL on OOF probabilities."""
        probs = np.clip(np.asarray(oof_probs_ge713, dtype=np.float64), 1e-12, 1.0)
        y_idx = np.asarray(y_true_ge713, dtype=np.int64) - 1
        if probs.ndim != 2 or probs.shape[1] != 5:
            raise ValueError(f"Expected probs shape (N, 5), got {probs.shape}.")
        if np.any((y_idx < 0) | (y_idx > 4)):
            raise ValueError("y_true_ge713 labels must be in {1, 2, 3, 4, 5}.")

        log_p = np.log(probs)
        row_idx = np.arange(len(y_idx))

        def _nll(temp: float) -> float:
            scaled = log_p / temp
            scaled -= np.max(scaled, axis=1, keepdims=True)
            exp_s = np.exp(scaled)
            p_t = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            chosen = np.clip(p_t[row_idx, y_idx], 1e-12, 1.0)
            return float(-np.mean(np.log(chosen)))

        res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
        self.temperature_ = float(res.x)
        self.temperature_probs_ = self.temperature_
        self.class_bias_ = np.zeros(5, dtype=np.float64)
        self.has_vector_calibration_ = False
        return self

    def fit_vector_calibration(
        self,
        oof_probs_ge713: np.ndarray,
        y_true_ge713: np.ndarray,
        bias_l2: float = 0.005,
    ) -> "OptimalPriorityPostProcessor":
        """Fit joint scalar temperature and zero-sum 5-class logit bias on OOF probabilities."""
        t_opt, b_opt = fit_vector_calibration(oof_probs_ge713, y_true_ge713, bias_l2=bias_l2)
        self.temperature_ = float(t_opt)
        self.temperature_probs_ = float(t_opt)
        self.class_bias_ = np.asarray(b_opt, dtype=np.float64)
        self.has_vector_calibration_ = True
        return self

    def calibrate_probs(self, probs: np.ndarray) -> np.ndarray:
        """Apply fitted temperature (and zero-sum class bias when fitted) to raw probabilities."""
        bias = self.class_bias_ if self.has_vector_calibration_ else None
        return _apply_temperature_and_bias(probs, float(self.temperature_), bias)

    def fit_calibration(
        self,
        oof_probs_ge713: np.ndarray,
        y_true_ge713: np.ndarray,
        p_worth_override: np.ndarray | None = None,
        mu_gain_override: np.ndarray | None = None,
    ) -> "OptimalPriorityPostProcessor":
        """Fit 5-class temperature plus optional Platt scaling for p_worth and affine scaling for mu_gain."""
        self.fit_temperature(oof_probs_ge713, y_true_ge713)
        self.temperature_probs_ = self.temperature_

        y_arr = np.asarray(y_true_ge713, dtype=np.int64)
        n_rows = len(y_arr)

        if p_worth_override is not None:
            p_ovr = np.clip(np.asarray(p_worth_override, dtype=np.float64), 1e-6, 1.0 - 1e-6)
            if p_ovr.shape != (n_rows,):
                raise ValueError(
                    f"p_worth_override shape {p_ovr.shape} does not match y_true length {n_rows}."
                )
            y_worth = (y_arr > 1).astype(np.float64)
            z = logit(p_ovr)

            def _platt_obj(params: np.ndarray) -> tuple[float, np.ndarray]:
                a, b = float(params[0]), float(params[1])
                s = a * z + b
                loss = float(np.mean(np.logaddexp(0.0, s) - y_worth * s))
                reg = 1e-3 * ((a - 1.0) ** 2 + b ** 2)
                p_hat = expit(s)
                diff = p_hat - y_worth
                grad_a = float(np.mean(diff * z)) + 2e-3 * (a - 1.0)
                grad_b = float(np.mean(diff)) + 2e-3 * b
                return loss + reg, np.array([grad_a, grad_b], dtype=np.float64)

            res_p = minimize(
                _platt_obj,
                x0=np.array([1.0, 0.0], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.15, 6.0), (-3.0, 3.0)],
            )
            self.platt_a_p_ = float(res_p.x[0])
            self.platt_b_p_ = float(res_p.x[1])
            self.has_p_calibration_ = True
        else:
            self.platt_a_p_ = 1.0
            self.platt_b_p_ = 0.0
            self.has_p_calibration_ = False

        if mu_gain_override is not None:
            mu_ovr = np.clip(np.asarray(mu_gain_override, dtype=np.float64), 0.0, 1.0)
            if mu_ovr.shape != (n_rows,):
                raise ValueError(
                    f"mu_gain_override shape {mu_ovr.shape} does not match y_true length {n_rows}."
                )
            g_true = (y_arr.astype(np.float64) - 1.0) / 4.0

            def _affine_obj(params: np.ndarray) -> float:
                a, b = float(params[0]), float(params[1])
                mu_cal = np.clip(a * mu_ovr + b, 0.0, 1.0)
                mse = float(np.mean((mu_cal - g_true) ** 2))
                reg = 1e-3 * ((a - 1.0) ** 2 + b ** 2)
                return mse + reg

            res_mu = minimize(
                _affine_obj,
                x0=np.array([1.0, 0.0], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.25, 3.0), (-0.5, 0.5)],
            )
            self.affine_a_mu_ = float(res_mu.x[0])
            self.affine_b_mu_ = float(res_mu.x[1])
            self.has_mu_calibration_ = True
        else:
            self.affine_a_mu_ = 1.0
            self.affine_b_mu_ = 0.0
            self.has_mu_calibration_ = False

        return self

    def calibrate_p_worth(self, p_worth_override: np.ndarray) -> np.ndarray:
        """Apply fitted Platt scaling, or logit-temperature fallback if only temperature is fitted."""
        p_clip = np.clip(np.asarray(p_worth_override, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.has_p_calibration_:
            return np.asarray(
                expit(self.platt_a_p_ * logit(p_clip) + self.platt_b_p_),
                dtype=np.float64,
            )
        temp = max(float(self.temperature_), 1e-6)
        return np.asarray(expit(logit(p_clip) / temp), dtype=np.float64)

    def calibrate_mu_gain(self, mu_gain_override: np.ndarray) -> np.ndarray:
        """Apply fitted positive-slope affine scaling (or clip to [0, 1] if unfitted)."""
        mu_ovr = np.clip(np.asarray(mu_gain_override, dtype=np.float64), 0.0, 1.0)
        if self.has_mu_calibration_:
            return np.clip(self.affine_a_mu_ * mu_ovr + self.affine_b_mu_, 0.0, 1.0)
        return mu_ovr

    def _expected_score(
        self,
        sel: np.ndarray,
        mu_sorted: np.ndarray,
        p_sorted: np.ndarray,
        w_all: np.ndarray,
        w_cumsum: np.ndarray,
        total_p: float,
    ) -> float:
        """Compute expected harmonic mean score for boolean mask ``sel`` in mu-desc order."""
        m = int(np.sum(sel))
        if m == 0 or total_p <= 0.0:
            return 0.0
        sum_p = float(np.sum(p_sorted[sel]))
        if sum_p <= 0.0:
            return 0.0
        q_hat = float(np.dot(w_all[:m], mu_sorted[sel]) / w_cumsum[m - 1])
        r_hat = sum_p / total_p
        return float(self._score_from_qr(q_hat, r_hat))

    def _coordinate_ascent_refine(
        self,
        sel: np.ndarray,
        mu_sorted: np.ndarray,
        p_sorted: np.ndarray,
        w_all: np.ndarray,
        w_cumsum: np.ndarray,
        total_p: float,
        max_steps: int = 32,
    ) -> np.ndarray:
        """Exact vectorized 1-flip Coordinate Ascent over all M eligible items."""
        m_items = len(sel)
        best_sel = sel.copy()
        best_score = self._expected_score(
            best_sel, mu_sorted, p_sorted, w_all, w_cumsum, total_p
        )

        for _ in range(max_steps):
            sel_idx = np.flatnonzero(best_sel)
            unsel_idx = np.flatnonzero(~best_sel)
            m = len(sel_idx)
            if m == 0:
                break

            mu_s = mu_sorted[sel_idx]
            p_s = p_sorted[sel_idx]
            base_num = float(np.dot(w_all[:m], mu_s))
            base_p = float(np.sum(p_s))

            cand_best_score = best_score
            cand_flip_idx = -1

            # 1) Evaluate all 1-item removals vectorized (only if m > 1)
            if m > 1:
                d_rem = w_cumsum[m - 2]
                # Weight delta for items shifting left from t to t-1: w_all[t] - w_all[t-1]
                shift_w_rem = np.empty(m, dtype=np.float64)
                shift_w_rem[0] = 0.0
                shift_w_rem[1:] = (w_all[1:m] - w_all[: m - 1]) * mu_s[1:]
                # suffix_rem[k] = sum_{t=k+1}^{m-1} (w_all[t] - w_all[t-1]) * mu_s[t]
                rev_cum = np.cumsum(shift_w_rem[::-1])[::-1]
                suffix_rem = np.empty(m, dtype=np.float64)
                suffix_rem[:-1] = rev_cum[1:]
                suffix_rem[-1] = 0.0

                new_num_rem = base_num - w_all[:m] * mu_s - suffix_rem
                q_rem = new_num_rem / d_rem
                r_rem = (base_p - p_s) / total_p
                scores_rem = self._score_from_qr(q_rem, r_rem)
                top_rem_pos = int(np.argmax(scores_rem))
                if scores_rem[top_rem_pos] > cand_best_score + 1e-12:
                    cand_best_score = float(scores_rem[top_rem_pos])
                    cand_flip_idx = int(sel_idx[top_rem_pos])

            # 2) Evaluate all 1-item additions vectorized (only if m < m_items)
            if len(unsel_idx) > 0:
                d_add = w_cumsum[m]
                # For selected rank t, shifting right from t to t+1 changes weight by w[t] - w[t+1]
                shift_w_add = (w_all[:m] - w_all[1 : m + 1]) * mu_s
                # suffix_add[k] = sum_{t=k}^{m-1} (w[t] - w[t+1]) * mu_s[t], for k in 0..m
                suffix_add = np.zeros(m + 1, dtype=np.float64)
                suffix_add[:m] = np.cumsum(shift_w_add[::-1])[::-1]

                # Prefix count of selected items before each index in 0..m_items-1
                prefix_sel = np.cumsum(best_sel, dtype=np.int64) - best_sel.astype(np.int64)
                ins_k = prefix_sel[unsel_idx]

                new_num_add = base_num + w_all[ins_k] * mu_sorted[unsel_idx] - suffix_add[ins_k]
                q_add = new_num_add / d_add
                r_add = (base_p + p_sorted[unsel_idx]) / total_p
                scores_add = self._score_from_qr(q_add, r_add)
                top_add_pos = int(np.argmax(scores_add))
                if scores_add[top_add_pos] > cand_best_score + 1e-12:
                    cand_best_score = float(scores_add[top_add_pos])
                    cand_flip_idx = int(unsel_idx[top_add_pos])

            if cand_flip_idx < 0:
                break
            best_sel[cand_flip_idx] = not best_sel[cand_flip_idx]
            best_score = cand_best_score

        return best_sel

    def transform(
        self,
        probs: np.ndarray,
        p_worth_override: np.ndarray | None = None,
        mu_gain_override: np.ndarray | None = None,
        force_zero_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Select optimal subset and map descending ``mu`` to ``{0.0} U [0.01, 10.0]``."""
        probs_arr = np.asarray(probs, dtype=np.float64)
        if probs_arr.ndim != 2 or probs_arr.shape[1] != 5:
            raise ValueError(f"Expected probs shape (N, 5), got {probs_arr.shape}.")
        n_items = probs_arr.shape[0]
        if n_items == 0:
            return np.zeros(0, dtype=np.float64)

        probs_cal = self.calibrate_probs(probs_arr)
        mu = probs_cal @ _GAINS
        p = np.clip(1.0 - probs_cal[:, 0], 0.0, 1.0)

        if self.decoupled:
            if p_worth_override is not None:
                p = self.calibrate_p_worth(p_worth_override)
            if mu_gain_override is not None:
                mu = self.calibrate_mu_gain(mu_gain_override)

        eligible = np.ones(n_items, dtype=bool)
        if force_zero_mask is not None:
            eligible &= ~np.asarray(force_zero_mask, dtype=bool)

        mu[~eligible] = 0.0
        p[~eligible] = 0.0

        total_p = float(np.sum(p[eligible]))
        elig_idx = np.flatnonzero(eligible)
        if len(elig_idx) == 0 or total_p <= 0.0:
            return np.zeros(n_items, dtype=np.float64)

        # Theorem 1: Sort eligible items descending by mu (tie-break descending p, then index)
        order_in_elig = np.lexsort((elig_idx, -p[elig_idx], -mu[elig_idx]))
        elig_sorted = elig_idx[order_in_elig]
        mu_s = mu[elig_sorted]
        p_s = p[elig_sorted]
        m_elig = len(elig_sorted)

        # Theorem 3: Expected rank scaling from N items to target_eval_n
        scale = min(1.0, float(self.target_eval_n) / float(n_items))
        eff_ranks = 1.0 + np.arange(m_elig + 1, dtype=np.float64) * scale
        w_all = 1.0 / np.log2(eff_ranks + 1.0)
        w_cumsum = np.cumsum(w_all)

        if self.use_theorem2_selection:
            # Initialize from exact mu-prefix optimum (gamma = 0.0) so Theorem 2 never underperforms mu-prefix
            q_k0 = np.cumsum(w_all[:m_elig] * mu_s) / np.maximum(w_cumsum[:m_elig], 1e-15)
            r_k0 = np.cumsum(p_s) / total_p
            score_k0 = self._score_from_qr(q_k0, r_k0)
            best_k0 = int(np.argmax(score_k0))
            best_score = float(score_k0[best_k0])
            best_sel = np.zeros(m_elig, dtype=bool)
            best_sel[: best_k0 + 1] = True

            # Theorem 2: Grid search over gamma with prefix thresholds in U = mu + gamma * p
            n_cutoffs = min(m_elig, 80)
            cutoff_counts = np.unique(
                np.round(np.linspace(1, m_elig, num=n_cutoffs)).astype(np.int64)
            )

            for gamma in _GAMMA_GRID:
                u_vals = mu_s + (gamma * self.gamma_scale) * p_s
                u_order = np.argsort(-u_vals, kind="mergesort")
                for k in cutoff_counts:
                    sel = np.zeros(m_elig, dtype=bool)
                    sel[u_order[:k]] = True
                    sc = self._expected_score(sel, mu_s, p_s, w_all, w_cumsum, total_p)
                    if sc > best_score:
                        best_score = sc
                        best_sel = sel

            # Exact 1-flip Coordinate Ascent refinement
            best_sel = self._coordinate_ascent_refine(
                best_sel, mu_s, p_s, w_all, w_cumsum, total_p
            )
        elif self.selection_gamma > 1e-12:
            # Linear Gamma Selection (NO free Coordinate Ascent): select exact best prefix
            # ordered by U = mu + selection_gamma * p, while ALWAYS ranking kept items by mu (Theorem 1).
            u_vals = mu_s + (self.selection_gamma * self.gamma_scale) * p_s
            u_order = np.lexsort((np.arange(m_elig), -p_s, -mu_s, -u_vals))
            entry = np.empty(m_elig, dtype=np.int64)
            entry[u_order] = np.arange(m_elig, dtype=np.int64)

            best_score = -1.0
            best_k_cnt = 1
            chunk = 128
            for start_k in range(1, m_elig + 1, chunk):
                ks = np.arange(start_k, min(m_elig + 1, start_k + chunk), dtype=np.int64)
                mask = entry[None, :] < ks[:, None]
                pos = np.maximum(np.cumsum(mask, axis=1) - 1, 0)
                w_mat = np.where(mask, w_all[pos], 0.0)
                q_ks = (w_mat @ mu_s) / np.maximum(w_cumsum[ks - 1], 1e-15)
                r_ks = (mask.astype(np.float64) @ p_s) / total_p
                sc_ks = self._score_from_qr(q_ks, r_ks)
                loc_best = int(np.argmax(sc_ks))
                if float(sc_ks[loc_best]) > best_score:
                    best_score = float(sc_ks[loc_best])
                    best_k_cnt = int(ks[loc_best])
            best_sel = entry < best_k_cnt
        else:
            # Pure mu-prefix Hedge Mode: evaluate all exact prefix cutoffs k=1..m_elig in O(m_elig)
            q_k = np.cumsum(w_all[:m_elig] * mu_s) / np.maximum(w_cumsum[:m_elig], 1e-15)
            r_k = np.cumsum(p_s) / total_p
            score_k = self._score_from_qr(q_k, r_k)
            best_k = int(np.argmax(score_k))
            best_sel = np.zeros(m_elig, dtype=bool)
            best_sel[: best_k + 1] = True

        priorities = np.zeros(n_items, dtype=np.float64)
        chosen_global = elig_sorted[best_sel]
        if len(chosen_global) == 0:
            return priorities

        chosen_mu = mu[chosen_global]
        mu_min = float(np.min(chosen_mu))
        mu_max = float(np.max(chosen_mu))
        if mu_max > mu_min + 1e-12:
            scaled = 0.01 + 9.99 * (chosen_mu - mu_min) / (mu_max - mu_min)
        else:
            scaled = np.full(len(chosen_global), 5.0, dtype=np.float64)

        priorities[chosen_global] = np.clip(scaled, 0.01, 10.0)
        return priorities


def fit_risk_averse_cutoff(
    ids_ge: Any,
    y_ge: Any,
    oof_probs_raw: np.ndarray,
    p_worth_override: np.ndarray | None = None,
    mu_gain_override: np.ndarray | None = None,
    force_zero_mask: np.ndarray | None = None,
    decoupled: bool = True,
    target_eval_n: int = 298,
    kappa_grid: Sequence[float] = (0.85, 0.95, 1.0, 1.05, 1.12, 1.20, 1.30),
    gamma_scale_grid: Sequence[float] = (0.80, 0.90, 1.0, 1.10, 1.20),
    n_meta_folds: int = 5,
    n_trials: int = 200,
    seed: int = 42,
    already_calibrated: bool = False,
) -> dict[str, Any]:
    """Select (q_weight_kappa, gamma_scale) via Nested Meta-CV on 298-split exact metric.

    Calibrates OOF probabilities and optional overrides inside ``n_meta_folds`` stratified folds
    (unless ``already_calibrated=True``) and evaluates each ``(kappa, gamma_scale)`` pair via
    ``simulate_kaggle_298_splits``. A non-default pair ``!= (1.0, 1.0)`` is accepted ONLY if it
    strictly improves ``mean_298`` without reducing ``p10_298``; otherwise falls back to ``(1.0, 1.0)``.
    """
    ids_arr = np.asarray(list(ids_ge))
    y_arr = np.asarray(y_ge, dtype=np.int64)
    probs_arr = np.clip(np.asarray(oof_probs_raw, dtype=np.float64), 1e-12, 1.0)
    probs_arr /= np.sum(probs_arr, axis=1, keepdims=True)
    n_rows = len(ids_arr)
    if probs_arr.ndim != 2 or probs_arr.shape != (n_rows, 5) or len(y_arr) != n_rows:
        raise ValueError("ids_ge, y_ge, and oof_probs_raw must be aligned with shape (N, 5).")

    fzm_arr = (
        None if force_zero_mask is None else np.asarray(force_zero_mask, dtype=bool)
    )
    p_ovr_arr = (
        None
        if p_worth_override is None
        else np.clip(np.asarray(p_worth_override, dtype=np.float64), 0.0, 1.0)
    )
    mu_ovr_arr = (
        None
        if mu_gain_override is None
        else np.clip(np.asarray(mu_gain_override, dtype=np.float64), 0.0, 1.0)
    )

    if already_calibrated:
        cal_probs = probs_arr
        cal_p = p_ovr_arr
        cal_mu = mu_ovr_arr
    else:
        skf = StratifiedKFold(n_splits=int(n_meta_folds), shuffle=True, random_state=int(seed))
        cal_probs = np.zeros_like(probs_arr)
        cal_p = np.zeros(n_rows, dtype=np.float64) if p_ovr_arr is not None else None
        cal_mu = np.zeros(n_rows, dtype=np.float64) if mu_ovr_arr is not None else None
        for tr_idx, va_idx in skf.split(np.zeros(n_rows), y_arr):
            post_f = OptimalPriorityPostProcessor(
                target_eval_n=target_eval_n, decoupled=bool(decoupled)
            )
            post_f.fit_calibration(
                probs_arr[tr_idx],
                y_arr[tr_idx],
                p_worth_override=None if p_ovr_arr is None else p_ovr_arr[tr_idx],
                mu_gain_override=None if mu_ovr_arr is None else mu_ovr_arr[tr_idx],
            )
            cal_probs[va_idx] = _apply_temperature(probs_arr[va_idx], post_f.temperature_)
            if cal_p is not None and p_ovr_arr is not None:
                cal_p[va_idx] = post_f.calibrate_p_worth(p_ovr_arr[va_idx])
            if cal_mu is not None and mu_ovr_arr is not None:
                cal_mu[va_idx] = post_f.calibrate_mu_gain(mu_ovr_arr[va_idx])

    def _eval_pair(kappa: float, g_scale: float) -> dict[str, float]:
        post_eval = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n,
            decoupled=bool(decoupled),
            q_weight_kappa=float(kappa),
            gamma_scale=float(g_scale),
        )
        post_eval.temperature_ = 1.0
        post_eval.temperature_probs_ = 1.0
        return simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=cal_probs,
            postprocessor=post_eval,
            force_zero_mask=fzm_arr,
            n_trials=int(n_trials),
            seed=int(seed),
            p_worth_override=cal_p if decoupled else None,
            mu_gain_override=cal_mu if decoupled else None,
        )

    base_stats = _eval_pair(1.0, 1.0)
    kappas = tuple(dict.fromkeys(float(k) for k in kappa_grid)) or (1.0,)
    gammas = tuple(dict.fromkeys(float(g) for g in gamma_scale_grid)) or (1.0,)

    candidates: list[dict[str, Any]] = []
    best_kappa = 1.0
    best_gamma = 1.0
    best_stats = dict(base_stats)
    accepted = False

    for k_val in kappas:
        for g_val in gammas:
            is_default = abs(k_val - 1.0) < 1e-9 and abs(g_val - 1.0) < 1e-9
            sim = dict(base_stats) if is_default else _eval_pair(k_val, g_val)
            candidates.append({"q_weight_kappa": k_val, "gamma_scale": g_val, **sim})
            if is_default:
                continue
            improves_mean = sim["mean_298"] > best_stats["mean_298"] + 1e-9
            preserves_p10 = sim["p10_298"] >= base_stats["p10_298"] - 1e-12
            beats_base = sim["mean_298"] > base_stats["mean_298"] + 1e-9
            if beats_base and preserves_p10 and (
                improves_mean
                or (
                    abs(sim["mean_298"] - best_stats["mean_298"]) <= 1e-9
                    and sim["p10_298"] > best_stats["p10_298"]
                )
            ):
                best_kappa = k_val
                best_gamma = g_val
                best_stats = sim
                accepted = True

    return {
        "q_weight_kappa": float(best_kappa),
        "gamma_scale": float(best_gamma),
        "accepted": bool(accepted),
        "baseline_stats": dict(base_stats),
        "best_stats": dict(best_stats),
        "candidates": candidates,
    }


def compute_temperature_sensitivity_curve(
    ids: Any,
    y_true: Any,
    oof_probs: np.ndarray,
    force_zero_mask: np.ndarray | None = None,
    temps: Sequence[float] = (0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0),
    n_trials: int = 200,
    seed: int = 42,
    p_worth_override: np.ndarray | None = None,
    mu_gain_override: np.ndarray | None = None,
    target_eval_n: int = 298,
    decoupled: bool = True,
) -> pd.DataFrame:
    """Evaluate OOF NLL, Brier worth score, and 298-split metrics across temperatures."""
    probs_arr = np.clip(np.asarray(oof_probs, dtype=np.float64), 1e-12, 1.0)
    probs_arr /= np.sum(probs_arr, axis=1, keepdims=True)
    y_arr = np.asarray(y_true, dtype=np.int64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] != 5:
        raise ValueError(f"Expected oof_probs shape (N, 5), got {probs_arr.shape}.")
    if len(y_arr) != probs_arr.shape[0]:
        raise ValueError("ids/y_true length must match oof_probs rows.")

    y_idx = y_arr - 1
    y_worth = (y_arr > 1).astype(np.float64)
    row_idx = np.arange(len(y_arr))

    rows: list[dict[str, float]] = []
    for temp in temps:
        t_val = float(temp)
        if t_val <= 0.0:
            raise ValueError(f"Temperature must be > 0, got {t_val}.")

        probs_cal = _apply_temperature(probs_arr, t_val)
        chosen = np.clip(probs_cal[row_idx, y_idx], 1e-12, 1.0)
        nll = float(-np.mean(np.log(chosen)))
        p_worth_cal = np.clip(1.0 - probs_cal[:, 0], 0.0, 1.0)
        brier_worth = float(np.mean((p_worth_cal - y_worth) ** 2))

        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=decoupled
        )
        post.temperature_ = t_val
        post.temperature_probs_ = t_val
        sim = simulate_kaggle_298_splits(
            ids=ids,
            y_true=y_arr,
            oof_probs=probs_arr,
            postprocessor=post,
            force_zero_mask=force_zero_mask,
            n_trials=n_trials,
            seed=seed,
            p_worth_override=p_worth_override,
            mu_gain_override=mu_gain_override,
        )
        rows.append(
            {
                "temperature": t_val,
                "logloss": nll,
                "brier_worth": brier_worth,
                **sim,
            }
        )

    return pd.DataFrame(rows)


def compute_cutoff_tradeoff_curve(
    ids: Any,
    y_true: Any,
    probs_cal: np.ndarray,
    force_zero_mask: np.ndarray | None = None,
    kept_fracs: Sequence[float] = (
        0.35,
        0.40,
        0.45,
        0.50,
        0.53,
        0.56,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.90,
        1.00,
    ),
    p_worth_override: np.ndarray | None = None,
    mu_gain_override: np.ndarray | None = None,
    target_eval_n: int = 298,
) -> pd.DataFrame:
    """Evaluate Q, R, and Score across target kept-fraction cutoffs on calibrated predictions."""
    ids_arr = np.asarray(list(ids))
    y_arr = np.asarray(y_true, dtype=np.float64)
    probs_arr = np.clip(np.asarray(probs_cal, dtype=np.float64), 1e-12, 1.0)
    probs_arr /= np.sum(probs_arr, axis=1, keepdims=True)
    n_items = len(ids_arr)
    if n_items == 0 or probs_arr.shape != (n_items, 5) or len(y_arr) != n_items:
        raise ValueError("ids, y_true, and probs_cal must be non-empty and aligned (N, 5).")

    mu = (
        np.clip(np.asarray(mu_gain_override, dtype=np.float64), 0.0, 1.0)
        if mu_gain_override is not None
        else (probs_arr @ _GAINS)
    )
    p = (
        np.clip(np.asarray(p_worth_override, dtype=np.float64), 0.0, 1.0)
        if p_worth_override is not None
        else np.clip(1.0 - probs_arr[:, 0], 0.0, 1.0)
    )

    eligible = np.ones(n_items, dtype=bool)
    if force_zero_mask is not None:
        eligible &= ~np.asarray(force_zero_mask, dtype=bool)

    mu[~eligible] = 0.0
    p[~eligible] = 0.0

    elig_idx = np.flatnonzero(eligible)
    m_elig = len(elig_idx)
    total_p = float(np.sum(p[eligible]))
    if m_elig == 0 or total_p <= 0.0:
        raise ValueError("No eligible items with positive p_worth available.")

    order_in_elig = np.lexsort((elig_idx, -p[elig_idx], -mu[elig_idx]))
    elig_sorted = elig_idx[order_in_elig]
    mu_s = mu[elig_sorted]
    p_s = p[elig_sorted]

    scale = min(1.0, float(target_eval_n) / float(n_items))
    eff_ranks = 1.0 + np.arange(m_elig + 1, dtype=np.float64) * scale
    w_all = 1.0 / np.log2(eff_ranks + 1.0)
    w_cumsum = np.cumsum(w_all)
    w_exact = 1.0 / np.log2(np.arange(1, m_elig + 1, dtype=np.float64) + 1.0)
    w_exact_cumsum = np.cumsum(w_exact)

    rows: list[dict[str, float | int]] = []
    for frac in kept_fracs:
        frac_f = float(frac)
        k = min(m_elig, max(1, int(round(frac_f * n_items))))

        best_exp_score = -1.0
        best_exp_q = 0.0
        best_exp_r = 0.0
        best_gamma = _GAMMA_GRID[0]
        best_sel = np.ones(m_elig, dtype=bool)

        for gamma in _GAMMA_GRID:
            u_vals = mu_s + gamma * p_s
            u_order = np.argsort(-u_vals, kind="mergesort")
            sel = np.zeros(m_elig, dtype=bool)
            sel[u_order[:k]] = True

            sum_p = float(np.sum(p_s[sel]))
            q_hat = float(np.dot(w_all[:k], mu_s[sel]) / w_cumsum[k - 1])
            r_hat = sum_p / total_p
            denom = q_hat + r_hat
            exp_sc = float((2.0 * q_hat * r_hat) / denom) if denom > 0.0 else 0.0
            if exp_sc > best_exp_score:
                best_exp_score = exp_sc
                best_exp_q = q_hat
                best_exp_r = r_hat
                best_gamma = float(gamma)
                best_sel = sel

        priorities = np.zeros(n_items, dtype=np.float64)
        chosen_global = elig_sorted[best_sel]
        chosen_mu = mu[chosen_global]
        mu_min = float(np.min(chosen_mu))
        mu_max = float(np.max(chosen_mu))
        if mu_max > mu_min + 1e-12:
            scaled = 0.01 + 9.99 * (chosen_mu - mu_min) / (mu_max - mu_min)
        else:
            scaled = np.full(len(chosen_global), 5.0, dtype=np.float64)
        priorities[chosen_global] = np.clip(scaled, 0.01, 10.0)

        score, q_val, r_val, m_kept = exact_competition_metric(
            ids_arr, y_arr, priorities, return_details=True
        )
        m_sel = int(np.sum(best_sel))
        exact_exp_q = (
            float(np.dot(w_exact[:m_sel], mu_s[best_sel]) / w_exact_cumsum[m_sel - 1])
            if m_sel > 0
            else 0.0
        )
        denom_ex = exact_exp_q + best_exp_r
        exact_exp_sc = float((2.0 * exact_exp_q * best_exp_r) / denom_ex) if denom_ex > 0.0 else 0.0
        rows.append(
            {
                "target_kept_frac": frac_f,
                "kept_pct": 100.0 * float(m_kept) / float(n_items),
                "n_kept": int(m_kept),
                "Q": float(q_val),
                "R": float(r_val),
                "Score": float(score),
                "expected_Q": float(exact_exp_q),
                "expected_R": float(best_exp_r),
                "expected_Score": float(exact_exp_sc),
                "gamma": float(best_gamma),
            }
        )

    return pd.DataFrame(rows)


def write_submission_csv(
    test_ids: Any,
    priorities: Any,
    out_path: str | Path,
    expected_ids: Any | None = None,
) -> Path:
    """Validate and write Kaggle submission CSV with exact 596 IDs and ['id', 'priority'] columns."""
    ids_arr = np.asarray(list(test_ids))
    prio_arr = np.asarray(priorities, dtype=np.float64)

    if ids_arr.ndim != 1 or prio_arr.ndim != 1:
        raise ValueError("test_ids and priorities must be 1D sequences.")
    if len(ids_arr) != 596 or len(prio_arr) != 596:
        raise ValueError(
            f"Submission requires exactly 596 rows, got ids={len(ids_arr)}, priorities={len(prio_arr)}."
        )
    if len(set(ids_arr.tolist())) != 596:
        raise ValueError("test_ids contains duplicate IDs.")
    if not np.all(np.isfinite(prio_arr)):
        raise ValueError("priorities contains NaN or Inf values.")
    if np.any(prio_arr < 0.0):
        raise ValueError("priorities must be nonnegative (>= 0.0).")

    if expected_ids is not None:
        exp_arr = np.asarray(list(expected_ids))
        if len(exp_arr) != 596 or not np.array_equal(ids_arr.astype(str), exp_arr.astype(str)):
            raise ValueError("test_ids order/values do not match expected submission IDs.")

    rounded_prios = np.round(prio_arr, 6)
    rounded_prios[prio_arr == 0.0] = 0.0

    out_df = pd.DataFrame(
        {
            "id": ids_arr,
            "priority": rounded_prios,
        },
        columns=["id", "priority"],
    )
    target_path = Path(out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(target_path, index=False)
    return target_path


def compute_train_test_prior_shift_audit(
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    oof_p_worth: Any,
    test_p_worth: Any,
    oof_prios: Any,
    test_prios: Any,
) -> pd.DataFrame:
    """Audit OOF vs test predicted p_worth and kept% per venue (cav, kr, lics, lpnmr) and ALL."""
    if "venue" not in train_ge_df.columns or "venue" not in test_df.columns:
        raise ValueError("train_ge_df and test_df must both contain a 'venue' column.")

    label_col = "Label" if "Label" in train_ge_df.columns else ("y_true" if "y_true" in train_ge_df.columns else "")
    if not label_col:
        raise ValueError("train_ge_df must contain 'Label' or 'y_true' column.")

    y_oof = train_ge_df[label_col].to_numpy(dtype=np.float64)
    oof_p = np.clip(np.asarray(oof_p_worth, dtype=np.float64), 0.0, 1.0)
    test_p = np.clip(np.asarray(test_p_worth, dtype=np.float64), 0.0, 1.0)
    oof_pr = np.asarray(oof_prios, dtype=np.float64)
    test_pr = np.asarray(test_prios, dtype=np.float64)

    n_oof_total = len(train_ge_df)
    n_test_total = len(test_df)
    if oof_p.shape != (n_oof_total,) or oof_pr.shape != (n_oof_total,):
        raise ValueError("oof_p_worth and oof_prios lengths must match train_ge_df.")
    if test_p.shape != (n_test_total,) or test_pr.shape != (n_test_total,):
        raise ValueError("test_p_worth and test_prios lengths must match test_df.")

    oof_venues = train_ge_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()
    test_venues = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy()

    rows: list[dict[str, Any]] = []
    for venue_key in ("cav", "kr", "lics", "lpnmr", "ALL"):
        if venue_key == "ALL":
            m_oof = np.ones(n_oof_total, dtype=bool)
            m_test = np.ones(n_test_total, dtype=bool)
        else:
            m_oof = oof_venues == venue_key
            m_test = test_venues == venue_key

        n_oof = int(np.sum(m_oof))
        n_test = int(np.sum(m_test))

        oof_true_worth_pct = 100.0 * float(np.mean(y_oof[m_oof] > 1.0)) if n_oof > 0 else 0.0
        oof_pred_worth_pct = 100.0 * float(np.mean(oof_p[m_oof])) if n_oof > 0 else 0.0
        oof_kept_pct = 100.0 * float(np.mean(oof_pr[m_oof] > 0.0)) if n_oof > 0 else 0.0

        test_pred_worth_pct = 100.0 * float(np.mean(test_p[m_test])) if n_test > 0 else 0.0
        test_kept_pct = 100.0 * float(np.mean(test_pr[m_test] > 0.0)) if n_test > 0 else 0.0

        rows.append(
            {
                "venue": venue_key,
                "n_oof": n_oof,
                "oof_true_worth_pct": oof_true_worth_pct,
                "oof_pred_worth_pct": oof_pred_worth_pct,
                "oof_kept_pct": oof_kept_pct,
                "n_test": n_test,
                "test_pred_worth_pct": test_pred_worth_pct,
                "test_kept_pct": test_kept_pct,
                "pred_worth_shift_pp": test_pred_worth_pct - oof_pred_worth_pct,
                "kept_shift_pp": test_kept_pct - oof_kept_pct,
            }
        )

    return pd.DataFrame(rows)

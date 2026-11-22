"""Dirichlet-regularized simplex blending, nested meta-CV, and prediction correlation analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.optimization.metrics import simulate_kaggle_298_splits
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature,
)

if TYPE_CHECKING:
    from src.models.base import ModelResult

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"Expected probabilities shape (N, 5), got {arr.shape}.")
    return arr / np.sum(arr, axis=1, keepdims=True)


def _finalize_simplex_weights(raw_w: np.ndarray, n_models: int) -> np.ndarray:
    w = np.asarray(raw_w, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        return np.full(n_models, 1.0 / n_models, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    s = float(np.sum(w))
    if s <= 1e-12:
        return np.full(n_models, 1.0 / n_models, dtype=np.float64)
    return w / s


class DirichletSimplexBlender:
    """Convex simplex ensemble optimizer with Dirichlet-like L2 prior toward uniform 1/M."""

    def __init__(self, reg_lambda: float = 0.05) -> None:
        self.reg_lambda = float(reg_lambda)
        self.weights_probs_: np.ndarray | None = None
        self.weights_p_: np.ndarray | None = None
        self.weights_mu_: np.ndarray | None = None

    def fit_probs_weights(
        self,
        oof_probs_list: Sequence[np.ndarray],
        y_true: np.ndarray,
    ) -> np.ndarray:
        """Optimize w >= 0, sum(w) == 1 minimizing NLL + reg_lambda * sum((w - 1/M)^2)."""
        m_models = len(oof_probs_list)
        if m_models == 0:
            raise ValueError("oof_probs_list must contain at least one model.")
        if m_models == 1:
            w = np.array([1.0], dtype=np.float64)
            self.weights_probs_ = w
            return w

        p_stack = np.stack([_normalize_probs(p) for p in oof_probs_list], axis=0)
        y_idx = np.asarray(y_true, dtype=np.int64) - 1
        n_rows = p_stack.shape[1]
        if len(y_idx) != n_rows:
            raise ValueError(f"y_true length {len(y_idx)} != probs rows {n_rows}.")
        if np.any((y_idx < 0) | (y_idx > 4)):
            raise ValueError("y_true labels must be in {1, 2, 3, 4, 5}.")

        # Extract true-class probabilities: shape (M, N)
        p_true = p_stack[:, np.arange(n_rows), y_idx]
        w0 = np.full(m_models, 1.0 / m_models, dtype=np.float64)
        reg = self.reg_lambda

        def _obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            q = np.clip(w @ p_true, 1e-12, 1.0)
            nll = float(-np.mean(np.log(q)))
            diff = w - w0
            pen = float(reg * np.sum(diff * diff))
            grad_nll = -(p_true @ (1.0 / q)) / float(n_rows)
            grad_pen = 2.0 * reg * diff
            return nll + pen, grad_nll + grad_pen

        res = minimize(
            _obj_and_grad,
            w0,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * m_models,
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: float(np.sum(w) - 1.0),
                    "jac": lambda w: np.ones(m_models, dtype=np.float64),
                }
            ],
            options={"ftol": 1e-10, "maxiter": 500},
        )
        w_opt = _finalize_simplex_weights(res.x if res.success else res.x, m_models)
        self.weights_probs_ = w_opt
        return w_opt

    def fit_decoupled_channel_weights(
        self,
        oof_p_list: Sequence[np.ndarray],
        oof_mu_list: Sequence[np.ndarray],
        y_true: np.ndarray,
        mu_loss: str = "mse",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optimize w_p (binary log-loss on y>1) and w_mu (MSE or Huber+Rank on g=(y-1)/4) on simplex."""
        if mu_loss not in {"mse", "huber_rank"}:
            raise ValueError(f"Unsupported mu_loss '{mu_loss}'; expected 'mse' or 'huber_rank'.")
        m_models = len(oof_p_list)
        if m_models == 0 or len(oof_mu_list) != m_models:
            raise ValueError("oof_p_list and oof_mu_list must be non-empty with equal length.")
        if m_models == 1:
            w = np.array([1.0], dtype=np.float64)
            self.weights_p_ = w
            self.weights_mu_ = w.copy()
            return w, w.copy()

        y_arr = np.asarray(y_true, dtype=np.float64)
        n_rows = len(y_arr)
        p_mat = np.vstack(
            [np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12) for p in oof_p_list]
        )
        mu_mat = np.vstack(
            [np.clip(np.asarray(mu, dtype=np.float64), 0.0, 1.0) for mu in oof_mu_list]
        )
        if p_mat.shape != (m_models, n_rows) or mu_mat.shape != (m_models, n_rows):
            raise ValueError("Channel prediction lengths must match y_true.")

        y_worth = (y_arr > 1.0).astype(np.float64)
        g_true = (y_arr - 1.0) / 4.0
        w0 = np.full(m_models, 1.0 / m_models, dtype=np.float64)
        reg = self.reg_lambda
        eq_constraint = {
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones(m_models, dtype=np.float64),
        }
        bounds = [(0.0, 1.0)] * m_models

        def _bce_obj(w: np.ndarray) -> tuple[float, np.ndarray]:
            p_blend = np.clip(w @ p_mat, 1e-12, 1.0 - 1e-12)
            bce = float(
                -np.mean(y_worth * np.log(p_blend) + (1.0 - y_worth) * np.log(1.0 - p_blend))
            )
            diff = w - w0
            pen = float(reg * np.sum(diff * diff))
            d_bce_dp = -((y_worth / p_blend) - ((1.0 - y_worth) / (1.0 - p_blend))) / float(n_rows)
            grad = (p_mat @ d_bce_dp) + 2.0 * reg * diff
            return bce + pen, grad

        res_p = minimize(
            _bce_obj,
            w0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=[eq_constraint],
            options={"ftol": 1e-10, "maxiter": 500},
        )
        w_p = _finalize_simplex_weights(res_p.x, m_models)

        if mu_loss == "mse":

            def _mu_obj(w: np.ndarray) -> tuple[float, np.ndarray]:
                mu_blend = w @ mu_mat
                err = mu_blend - g_true
                mse = float(np.mean(err * err))
                diff = w - w0
                pen = float(reg * np.sum(diff * diff))
                grad = (2.0 / float(n_rows)) * (mu_mat @ err) + 2.0 * reg * diff
                return mse + pen, grad

        else:
            r_true = (rankdata(g_true, method="average") - 0.5) / float(n_rows)
            huber_delta = 0.20
            rank_weight = 0.25
            tau = 0.05

            def _mu_obj(w: np.ndarray) -> tuple[float, np.ndarray]:
                mu_blend = w @ mu_mat
                err = mu_blend - g_true
                abs_err = np.abs(err)
                huber_vec = np.where(
                    abs_err <= huber_delta,
                    0.5 * err * err,
                    huber_delta * (abs_err - 0.5 * huber_delta),
                )
                loss_huber = float(np.mean(huber_vec))
                d_huber_dmu = np.clip(err, -huber_delta, huber_delta) / float(n_rows)

                diff_mat = np.clip((mu_blend[:, None] - mu_blend[None, :]) / tau, -30.0, 30.0)
                s_mat = expit(diff_mat)
                r_pred = np.mean(s_mat, axis=1)
                e_rank = r_pred - r_true
                loss_rank = rank_weight * float(np.mean(e_rank * e_rank))

                d_l_dr = rank_weight * (2.0 / float(n_rows)) * e_rank
                w_mat = s_mat * (1.0 - s_mat)
                d_rank_dmu = (1.0 / (float(n_rows) * tau)) * (
                    d_l_dr * np.sum(w_mat, axis=1) - (w_mat @ d_l_dr)
                )

                diff = w - w0
                pen = float(reg * np.sum(diff * diff))
                grad = mu_mat @ (d_huber_dmu + d_rank_dmu) + 2.0 * reg * diff
                return loss_huber + loss_rank + pen, grad

        res_mu = minimize(
            _mu_obj,
            w0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=[eq_constraint],
            options={"ftol": 1e-10, "maxiter": 500},
        )
        w_mu = _finalize_simplex_weights(res_mu.x, m_models)

        self.weights_p_ = w_p
        self.weights_mu_ = w_mu
        return w_p, w_mu

    def blend_probs(
        self,
        probs_list: Sequence[np.ndarray],
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Blend 5-class probability matrices with simplex weights."""
        w = self.weights_probs_ if weights is None else np.asarray(weights, dtype=np.float64)
        if w is None:
            raise ValueError("Prob weights are not fitted.")
        p_stack = np.stack([_normalize_probs(p) for p in probs_list], axis=0)
        blended = np.tensordot(w, p_stack, axes=(0, 0))
        return _normalize_probs(blended)

    def blend_channels(
        self,
        p_list: Sequence[np.ndarray],
        mu_list: Sequence[np.ndarray],
        weights_p: np.ndarray | None = None,
        weights_mu: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend decoupled p_worth and mu_gain vectors with simplex weights."""
        wp = self.weights_p_ if weights_p is None else np.asarray(weights_p, dtype=np.float64)
        wmu = self.weights_mu_ if weights_mu is None else np.asarray(weights_mu, dtype=np.float64)
        if wp is None or wmu is None:
            raise ValueError("Channel weights are not fitted.")
        p_mat = np.vstack([np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0) for p in p_list])
        mu_mat = np.vstack([np.clip(np.asarray(mu, dtype=np.float64), 0.0, 1.0) for mu in mu_list])
        return np.clip(wp @ p_mat, 0.0, 1.0), np.clip(wmu @ mu_mat, 0.0, 1.0)


class LogitSpaceStacker:
    """Level-2 regularized logit-space meta-learner across base model probabilities and channels."""

    def __init__(
        self,
        c_grid: Sequence[float] = (0.005, 0.02, 0.05, 0.15),
        alpha_grid: Sequence[float] = (10.0, 50.0, 200.0),
        seed: int = 42,
    ) -> None:
        self.c_grid = tuple(float(c) for c in c_grid)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.seed = int(seed)
        self.clf_probs_: LogisticRegression | None = None
        self.clf_worth_: LogisticRegression | None = None
        self.reg_mu_: Ridge | None = None
        self.best_C_probs_: float = 0.05
        self.best_C_p_: float = 0.05
        self.best_alpha_mu_: float = 50.0

    @staticmethod
    def build_meta_features(
        probs_list: Sequence[np.ndarray],
        p_list: Sequence[np.ndarray],
        mu_list: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Convert 5-class probs to centered log-probs plus logit(p_worth) and mu_gain."""
        blocks: list[np.ndarray] = []
        for probs, p_w, mu_g in zip(probs_list, p_list, mu_list):
            p_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-5, 1.0)
            lp = np.log(p_clip)
            lp_centered = lp - np.mean(lp, axis=1, keepdims=True)
            zp = logit(np.clip(np.asarray(p_w, dtype=np.float64), 1e-5, 1.0 - 1e-5))[:, None]
            mu_col = np.clip(np.asarray(mu_g, dtype=np.float64), 0.0, 1.0)[:, None]
            blocks.extend([lp_centered, zp, mu_col])
        return np.hstack(blocks)

    def fit(
        self,
        probs_list: Sequence[np.ndarray],
        p_list: Sequence[np.ndarray],
        mu_list: Sequence[np.ndarray],
        y_true: np.ndarray,
    ) -> "LogitSpaceStacker":
        """Tune C and Ridge alpha via inner 3-fold StratifiedKFold and fit final meta-learners."""
        x_meta = self.build_meta_features(probs_list, p_list, mu_list)
        y_arr = np.asarray(y_true, dtype=np.int64)
        y_worth = (y_arr > 1).astype(np.int64)
        g_true = (y_arr.astype(np.float64) - 1.0) / 4.0

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        splits = list(skf.split(x_meta, y_arr))

        best_c_probs = self.c_grid[0]
        best_ll_probs = float("inf")
        for c_val in self.c_grid:
            oof_p = np.zeros((len(y_arr), 5), dtype=np.float64)
            for tr_i, va_i in splits:
                clf = LogisticRegression(C=c_val, max_iter=1000, random_state=self.seed)
                clf.fit(x_meta[tr_i], y_arr[tr_i])
                oof_p[va_i] = clf.predict_proba(x_meta[va_i])
            ll = float(log_loss(y_arr, _normalize_probs(oof_p), labels=[1, 2, 3, 4, 5]))
            if ll < best_ll_probs:
                best_ll_probs = ll
                best_c_probs = c_val

        best_c_p = self.c_grid[0]
        best_ll_p = float("inf")
        for c_val in self.c_grid:
            oof_pw = np.zeros(len(y_arr), dtype=np.float64)
            for tr_i, va_i in splits:
                clf = LogisticRegression(C=c_val, max_iter=1000, random_state=self.seed)
                clf.fit(x_meta[tr_i], y_worth[tr_i])
                oof_pw[va_i] = clf.predict_proba(x_meta[va_i])[:, 1]
            ll_p = float(log_loss(y_worth, np.clip(oof_pw, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
            if ll_p < best_ll_p:
                best_ll_p = ll_p
                best_c_p = c_val

        best_alpha = self.alpha_grid[0]
        best_mse = float("inf")
        for a_val in self.alpha_grid:
            oof_mu = np.zeros(len(y_arr), dtype=np.float64)
            for tr_i, va_i in splits:
                reg = Ridge(alpha=a_val, random_state=self.seed)
                reg.fit(x_meta[tr_i], g_true[tr_i])
                oof_mu[va_i] = np.clip(reg.predict(x_meta[va_i]), 0.0, 1.0)
            mse = float(np.mean((oof_mu - g_true) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = a_val

        self.best_C_probs_ = float(best_c_probs)
        self.best_C_p_ = float(best_c_p)
        self.best_alpha_mu_ = float(best_alpha)

        self.clf_probs_ = LogisticRegression(C=best_c_probs, max_iter=1000, random_state=self.seed)
        self.clf_probs_.fit(x_meta, y_arr)

        self.clf_worth_ = LogisticRegression(C=best_c_p, max_iter=1000, random_state=self.seed)
        self.clf_worth_.fit(x_meta, y_worth)

        self.reg_mu_ = Ridge(alpha=best_alpha, random_state=self.seed)
        self.reg_mu_.fit(x_meta, g_true)
        return self

    def predict(
        self,
        probs_list: Sequence[np.ndarray],
        p_list: Sequence[np.ndarray],
        mu_list: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict stacked (probs, p_worth, mu_gain)."""
        if self.clf_probs_ is None or self.clf_worth_ is None or self.reg_mu_ is None:
            raise ValueError("LogitSpaceStacker must be fitted before calling predict.")
        x_meta = self.build_meta_features(probs_list, p_list, mu_list)
        probs = _normalize_probs(self.clf_probs_.predict_proba(x_meta))
        p_worth = np.clip(self.clf_worth_.predict_proba(x_meta)[:, 1], 1e-6, 1.0 - 1e-6)
        mu_gain = np.clip(self.reg_mu_.predict(x_meta), 0.0, 1.0)
        return probs, p_worth, mu_gain


class VenuePriorAligner:
    """L2-regularized per-venue additive logit bias calibration fit strictly on OOF train folds."""

    def __init__(self, reg_lambda: float = 8.0) -> None:
        self.reg_lambda = float(reg_lambda)
        self.class_biases_: dict[str, np.ndarray] = {}
        self.worth_biases_: dict[str, float] = {}

    @staticmethod
    def _clean_venues(venues: Sequence[Any] | np.ndarray) -> np.ndarray:
        return np.array(
            [str(v).strip().lower() if v is not None else "unknown" for v in venues],
            dtype=object,
        )

    def fit(
        self,
        probs: np.ndarray,
        p_worth: np.ndarray,
        y_true: np.ndarray,
        venues: Sequence[Any] | np.ndarray,
    ) -> "VenuePriorAligner":
        """Fit per-venue 5-class logit bias b_v and binary p_worth logit bias d_v."""
        probs_arr = _normalize_probs(probs)
        p_arr = np.clip(np.asarray(p_worth, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y_arr = np.asarray(y_true, dtype=np.int64)
        y_idx = y_arr - 1
        y_worth = (y_arr > 1).astype(np.float64)
        v_arr = self._clean_venues(venues)

        self.class_biases_ = {}
        self.worth_biases_ = {}
        lam = self.reg_lambda

        for v_key in np.unique(v_arr):
            mask = v_arr == v_key
            if int(np.sum(mask)) < 5:
                continue
            z_v = np.log(probs_arr[mask])
            y_v = y_idx[mask]
            n_v = len(y_v)
            row_idx = np.arange(n_v)

            def _multi_obj(b: np.ndarray) -> tuple[float, np.ndarray]:
                logits = z_v + b[None, :]
                logits -= np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(logits)
                p_hat = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                nll = float(-np.sum(np.log(np.clip(p_hat[row_idx, y_v], 1e-12, 1.0))))
                pen = 0.5 * lam * float(np.sum(b * b))
                grad = np.sum(p_hat, axis=0)
                np.add.at(grad, y_v, -1.0)
                grad += lam * b
                return nll + pen, grad

            res_m = minimize(
                _multi_obj,
                x0=np.zeros(5, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-2.5, 2.5)] * 5,
            )
            b_opt = np.asarray(res_m.x, dtype=np.float64)
            b_opt -= np.mean(b_opt)
            self.class_biases_[str(v_key)] = b_opt

            s_v = logit(p_arr[mask])
            yw_v = y_worth[mask]

            def _bin_obj(d_arr: np.ndarray) -> tuple[float, np.ndarray]:
                d = float(d_arr[0])
                s = s_v + d
                bce = float(np.sum(np.logaddexp(0.0, s) - yw_v * s))
                pen = 0.5 * lam * (d * d)
                grad = float(np.sum(expit(s) - yw_v)) + lam * d
                return bce + pen, np.array([grad], dtype=np.float64)

            res_b = minimize(
                _bin_obj,
                x0=np.array([0.0], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-2.5, 2.5)],
            )
            self.worth_biases_[str(v_key)] = float(res_b.x[0])

        return self

    def transform_probs(
        self,
        probs: np.ndarray,
        venues: Sequence[Any] | np.ndarray,
    ) -> np.ndarray:
        """Apply fitted per-venue 5-class logit shifts."""
        probs_arr = _normalize_probs(probs)
        v_arr = self._clean_venues(venues)
        logits = np.log(probs_arr)
        for v_key, b_vec in self.class_biases_.items():
            mask = v_arr == v_key
            if np.any(mask):
                logits[mask] += b_vec[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return _normalize_probs(exp_l / np.sum(exp_l, axis=1, keepdims=True))

    def transform_p_worth(
        self,
        p_worth: np.ndarray,
        venues: Sequence[Any] | np.ndarray,
    ) -> np.ndarray:
        """Apply fitted per-venue binary p_worth logit shifts."""
        p_arr = np.clip(np.asarray(p_worth, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        v_arr = self._clean_venues(venues)
        s = logit(p_arr)
        for v_key, d_val in self.worth_biases_.items():
            mask = v_arr == v_key
            if np.any(mask):
                s[mask] += d_val
        return np.clip(expit(s), 1e-6, 1.0 - 1e-6)


def _classification_and_rank_stats(
    y_true: np.ndarray,
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    p_worth: np.ndarray | None = None,
    mu_gain: np.ndarray | None = None,
) -> dict[str, float]:
    y_arr = np.asarray(y_true, dtype=np.int64)
    labels = [1, 2, 3, 4, 5]
    ll_raw = float(log_loss(y_arr, _normalize_probs(probs_raw), labels=labels))
    ll_cal = float(log_loss(y_arr, _normalize_probs(probs_cal), labels=labels))

    y_worth = (y_arr > 1).astype(np.int64)
    p_eval = (
        np.clip(np.asarray(p_worth, dtype=np.float64), 0.0, 1.0)
        if p_worth is not None
        else np.clip(1.0 - probs_cal[:, 0], 0.0, 1.0)
    )
    mu_eval = (
        np.clip(np.asarray(mu_gain, dtype=np.float64), 0.0, 1.0)
        if mu_gain is not None
        else (probs_cal @ _GAINS)
    )
    y_worth_f = y_worth.astype(np.float64)
    p_clip = np.clip(p_eval, 1e-12, 1.0 - 1e-12)
    binary_ll = float(
        -np.mean(y_worth_f * np.log(p_clip) + (1.0 - y_worth_f) * np.log(1.0 - p_clip))
    )
    auc = float(roc_auc_score(y_worth, p_eval)) if len(np.unique(y_worth)) > 1 else 0.5
    rho_stat = spearmanr(y_arr, mu_eval).statistic
    rho = float(rho_stat) if np.isfinite(rho_stat) else 0.0
    g_true = (y_arr.astype(np.float64) - 1.0) / 4.0
    mse_gain = float(np.mean((mu_eval - g_true) ** 2))
    return {
        "logloss_raw": ll_raw,
        "logloss_cal": ll_cal,
        "binary_logloss": binary_ll,
        "binary_auc": auc,
        "spearman_rho": rho,
        "mse_gain": mse_gain,
    }


def _select_channel_mode(
    nested_prob_derived: dict[str, float],
    nested_override_decoupled: dict[str, float],
    require_both_mean_and_p10: bool,
) -> str:
    """Select winning channel mode ('override_decoupled' vs 'prob_derived')."""
    if require_both_mean_and_p10:
        cond = (
            nested_override_decoupled["mean_298"] > nested_prob_derived["mean_298"]
            and nested_override_decoupled["p10_298"] >= nested_prob_derived["p10_298"]
        )
    else:
        cond = nested_override_decoupled["mean_298"] > nested_prob_derived["mean_298"]
    return "override_decoupled" if cond else "prob_derived"


def _evaluate_nested_strategy_predictions(
    ids_arr: np.ndarray,
    y_arr: np.ndarray,
    fzm_arr: np.ndarray,
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    p_ovr: np.ndarray,
    mu_ovr: np.ndarray,
    target_eval_n: int,
    n_trials: int,
    seed: int,
    require_both_mean_and_p10: bool,
) -> dict[str, Any]:
    """Simulate 298-splits and classification diagnostics for one nested meta-OOF strategy."""
    post_prob_nested = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
    post_prob_nested.temperature_ = 1.0
    post_prob_nested.temperature_probs_ = 1.0
    nested_prob_derived = simulate_kaggle_298_splits(
        ids=ids_arr,
        y_true=y_arr,
        oof_probs=probs_cal,
        postprocessor=post_prob_nested,
        force_zero_mask=fzm_arr,
        n_trials=n_trials,
        seed=seed,
    )

    post_ovr_nested = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post_ovr_nested.temperature_ = 1.0
    post_ovr_nested.temperature_probs_ = 1.0
    nested_override_decoupled = simulate_kaggle_298_splits(
        ids=ids_arr,
        y_true=y_arr,
        oof_probs=probs_cal,
        postprocessor=post_ovr_nested,
        force_zero_mask=fzm_arr,
        n_trials=n_trials,
        seed=seed,
        p_worth_override=p_ovr,
        mu_gain_override=mu_ovr,
    )

    diag_prob = _classification_and_rank_stats(y_arr, probs_raw, probs_cal)
    diag_ovr = _classification_and_rank_stats(
        y_arr,
        probs_raw,
        probs_cal,
        p_worth=p_ovr,
        mu_gain=mu_ovr,
    )
    prob_full = {**nested_prob_derived, **diag_prob}
    ovr_full = {**nested_override_decoupled, **diag_ovr}

    mode = _select_channel_mode(
        nested_prob_derived=nested_prob_derived,
        nested_override_decoupled=nested_override_decoupled,
        require_both_mean_and_p10=require_both_mean_and_p10,
    )
    if mode == "override_decoupled":
        primary = dict(ovr_full)
        hedge = dict(prob_full)
        hedge_mode = "prob_derived"
    else:
        primary = dict(prob_full)
        if require_both_mean_and_p10:
            hedge = dict(ovr_full)
            hedge_mode = "override_decoupled"
        else:
            hedge = dict(prob_full)
            hedge_mode = "prob_derived"

    return {
        "winning_channel_mode": mode,
        "hedge_channel_mode": hedge_mode,
        "nested_primary": primary,
        "nested_hedge": hedge,
        "nested_prob_derived": prob_full,
        "nested_override_decoupled": ovr_full,
    }


def evaluate_nested_meta_cv(
    ids_ge: Any,
    y_ge: Any,
    force_zero_ge: Any,
    results: Sequence[ModelResult | Any],
    reg_lambda: float = 0.05,
    n_meta_folds: int = 5,
    n_trials: int = 1000,
    seed: int = 42,
    target_eval_n: int = 298,
    require_both_mean_and_p10: bool = False,
    mu_loss: str = "mse",
    try_logit_stacking: bool = False,
    logit_stacker_Cs: Sequence[float] = (0.005, 0.02, 0.05, 0.15),
    logit_stacker_ridge_alphas: Sequence[float] = (10.0, 50.0, 200.0),
    venue_labels: Sequence[Any] | np.ndarray | None = None,
    venue_prior_lambda: float | None = None,
) -> dict[str, Any]:
    """Run nested meta-CV on id >= 713 to prevent meta-overfitting, plus full-fit comparison.

    Inside each of ``n_meta_folds`` stratified folds on ``id >= 713``, fits Dirichlet simplex
    weights (``w_probs``, ``w_p``, ``w_mu``) and logit temperature ``T`` strictly on 4/5 of rows
    and predicts the held-out 1/5. Optionally compares Level 1 Simplex vs Level 2
    ``LogitSpaceStacker`` vs 50/50 Meta-Hybrid and optional per-venue logit prior alignment.
    """
    if len(results) == 0:
        raise ValueError("results must contain at least one ModelResult.")

    ids_arr = np.asarray(list(ids_ge))
    y_arr = np.asarray(y_ge, dtype=np.int64)
    fzm_arr = (
        np.zeros(len(ids_arr), dtype=bool)
        if force_zero_ge is None
        else np.asarray(force_zero_ge, dtype=bool)
    )
    venues_arr = (
        VenuePriorAligner._clean_venues(venue_labels)
        if venue_labels is not None
        else None
    )
    if venues_arr is not None and len(venues_arr) != len(ids_arr):
        raise ValueError("venue_labels length must match ids_ge.")

    n_rows = len(ids_arr)
    m_models = len(results)

    probs_list = [_normalize_probs(r.oof_probs_l1) for r in results]
    p_list = [np.clip(np.asarray(r.oof_p_worth_l1, dtype=np.float64), 0.0, 1.0) for r in results]
    mu_list = [np.clip(np.asarray(r.oof_mu_gain_l1, dtype=np.float64), 0.0, 1.0) for r in results]
    model_names = [str(r.name) for r in results]

    for idx, p in enumerate(probs_list):
        if p.shape[0] != n_rows or len(p_list[idx]) != n_rows or len(mu_list[idx]) != n_rows:
            raise ValueError(
                f"Model '{model_names[idx]}' OOF length does not match ids_ge ({n_rows})."
            )

    skf = StratifiedKFold(n_splits=int(n_meta_folds), shuffle=True, random_state=int(seed))
    nested_probs_raw = np.zeros((n_rows, 5), dtype=np.float64)
    nested_probs_cal = np.zeros((n_rows, 5), dtype=np.float64)
    nested_p_ovr_raw = np.zeros(n_rows, dtype=np.float64)
    nested_mu_ovr_raw = np.zeros(n_rows, dtype=np.float64)
    nested_p_ovr = np.zeros(n_rows, dtype=np.float64)
    nested_mu_ovr = np.zeros(n_rows, dtype=np.float64)

    if try_logit_stacking:
        stk_probs_raw = np.zeros((n_rows, 5), dtype=np.float64)
        stk_probs_cal = np.zeros((n_rows, 5), dtype=np.float64)
        stk_p_ovr_raw = np.zeros(n_rows, dtype=np.float64)
        stk_mu_ovr_raw = np.zeros(n_rows, dtype=np.float64)
        stk_p_ovr = np.zeros(n_rows, dtype=np.float64)
        stk_mu_ovr = np.zeros(n_rows, dtype=np.float64)

        hyb_probs_raw = np.zeros((n_rows, 5), dtype=np.float64)
        hyb_probs_cal = np.zeros((n_rows, 5), dtype=np.float64)
        hyb_p_ovr_raw = np.zeros(n_rows, dtype=np.float64)
        hyb_mu_ovr_raw = np.zeros(n_rows, dtype=np.float64)
        hyb_p_ovr = np.zeros(n_rows, dtype=np.float64)
        hyb_mu_ovr = np.zeros(n_rows, dtype=np.float64)

    fold_w_probs: list[np.ndarray] = []
    fold_w_p: list[np.ndarray] = []
    fold_w_mu: list[np.ndarray] = []
    fold_temps: list[float] = []
    fold_platt_a: list[float] = []
    fold_platt_b: list[float] = []
    fold_affine_a: list[float] = []
    fold_affine_b: list[float] = []

    use_venue_align = venues_arr is not None and venue_prior_lambda is not None

    for fold_idx, (tr_meta, va_meta) in enumerate(skf.split(np.zeros(n_rows), y_arr)):
        blender_f = DirichletSimplexBlender(reg_lambda=reg_lambda)
        wp_f = blender_f.fit_probs_weights([p[tr_meta] for p in probs_list], y_arr[tr_meta])
        w_p_f, w_mu_f = blender_f.fit_decoupled_channel_weights(
            [p[tr_meta] for p in p_list],
            [mu[tr_meta] for mu in mu_list],
            y_arr[tr_meta],
            mu_loss=mu_loss,
        )

        tr_blend_probs = blender_f.blend_probs([p[tr_meta] for p in probs_list], weights=wp_f)
        va_blend_probs = blender_f.blend_probs([p[va_meta] for p in probs_list], weights=wp_f)
        tr_p_ovr, tr_mu_ovr = blender_f.blend_channels(
            [p[tr_meta] for p in p_list],
            [mu[tr_meta] for mu in mu_list],
            weights_p=w_p_f,
            weights_mu=w_mu_f,
        )
        va_p_ovr, va_mu_ovr = blender_f.blend_channels(
            [p[va_meta] for p in p_list],
            [mu[va_meta] for mu in mu_list],
            weights_p=w_p_f,
            weights_mu=w_mu_f,
        )

        post_f = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
        post_f.fit_calibration(
            tr_blend_probs,
            y_arr[tr_meta],
            p_worth_override=tr_p_ovr,
            mu_gain_override=tr_mu_ovr,
        )

        va_l1_probs_cal = _apply_temperature(va_blend_probs, post_f.temperature_)
        va_l1_p_cal = post_f.calibrate_p_worth(va_p_ovr)
        va_l1_mu_cal = post_f.calibrate_mu_gain(va_mu_ovr)

        if use_venue_align:
            tr_l1_probs_cal = _apply_temperature(tr_blend_probs, post_f.temperature_)
            tr_l1_p_cal = post_f.calibrate_p_worth(tr_p_ovr)
            v_align_f = VenuePriorAligner(reg_lambda=float(venue_prior_lambda))
            v_align_f.fit(tr_l1_probs_cal, tr_l1_p_cal, y_arr[tr_meta], venues_arr[tr_meta])
            va_l1_probs_cal = v_align_f.transform_probs(va_l1_probs_cal, venues_arr[va_meta])
            va_l1_p_cal = v_align_f.transform_p_worth(va_l1_p_cal, venues_arr[va_meta])

        nested_probs_raw[va_meta] = va_blend_probs
        nested_probs_cal[va_meta] = va_l1_probs_cal
        nested_p_ovr_raw[va_meta] = va_p_ovr
        nested_mu_ovr_raw[va_meta] = va_mu_ovr
        nested_p_ovr[va_meta] = va_l1_p_cal
        nested_mu_ovr[va_meta] = va_l1_mu_cal

        fold_w_probs.append(wp_f)
        fold_w_p.append(w_p_f)
        fold_w_mu.append(w_mu_f)
        fold_temps.append(float(post_f.temperature_))
        fold_platt_a.append(float(post_f.platt_a_p_))
        fold_platt_b.append(float(post_f.platt_b_p_))
        fold_affine_a.append(float(post_f.affine_a_mu_))
        fold_affine_b.append(float(post_f.affine_b_mu_))

        if try_logit_stacking:
            stacker_f = LogitSpaceStacker(
                c_grid=logit_stacker_Cs,
                alpha_grid=logit_stacker_ridge_alphas,
                seed=int(seed) + fold_idx,
            )
            stacker_f.fit(
                [p[tr_meta] for p in probs_list],
                [p[tr_meta] for p in p_list],
                [mu[tr_meta] for mu in mu_list],
                y_arr[tr_meta],
            )
            tr_stk_p5, tr_stk_pw, tr_stk_mu = stacker_f.predict(
                [p[tr_meta] for p in probs_list],
                [p[tr_meta] for p in p_list],
                [mu[tr_meta] for mu in mu_list],
            )
            va_stk_p5, va_stk_pw, va_stk_mu = stacker_f.predict(
                [p[va_meta] for p in probs_list],
                [p[va_meta] for p in p_list],
                [mu[va_meta] for mu in mu_list],
            )
            post_stk_f = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
            post_stk_f.fit_calibration(
                tr_stk_p5,
                y_arr[tr_meta],
                p_worth_override=tr_stk_pw,
                mu_gain_override=tr_stk_mu,
            )
            va_stk_cal = _apply_temperature(va_stk_p5, post_stk_f.temperature_)
            va_stk_pw_cal = post_stk_f.calibrate_p_worth(va_stk_pw)
            va_stk_mu_cal = post_stk_f.calibrate_mu_gain(va_stk_mu)
            if use_venue_align:
                v_align_s = VenuePriorAligner(reg_lambda=float(venue_prior_lambda))
                v_align_s.fit(
                    _apply_temperature(tr_stk_p5, post_stk_f.temperature_),
                    post_stk_f.calibrate_p_worth(tr_stk_pw),
                    y_arr[tr_meta],
                    venues_arr[tr_meta],
                )
                va_stk_cal = v_align_s.transform_probs(va_stk_cal, venues_arr[va_meta])
                va_stk_pw_cal = v_align_s.transform_p_worth(va_stk_pw_cal, venues_arr[va_meta])

            stk_probs_raw[va_meta] = va_stk_p5
            stk_probs_cal[va_meta] = va_stk_cal
            stk_p_ovr_raw[va_meta] = va_stk_pw
            stk_mu_ovr_raw[va_meta] = va_stk_mu
            stk_p_ovr[va_meta] = va_stk_pw_cal
            stk_mu_ovr[va_meta] = va_stk_mu_cal

            tr_hyb_p5 = _normalize_probs(0.5 * tr_blend_probs + 0.5 * tr_stk_p5)
            tr_hyb_pw = 0.5 * tr_p_ovr + 0.5 * tr_stk_pw
            tr_hyb_mu = 0.5 * tr_mu_ovr + 0.5 * tr_stk_mu
            va_hyb_p5 = _normalize_probs(0.5 * va_blend_probs + 0.5 * va_stk_p5)
            va_hyb_pw = 0.5 * va_p_ovr + 0.5 * va_stk_pw
            va_hyb_mu = 0.5 * va_mu_ovr + 0.5 * va_stk_mu

            post_hyb_f = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
            post_hyb_f.fit_calibration(
                tr_hyb_p5,
                y_arr[tr_meta],
                p_worth_override=tr_hyb_pw,
                mu_gain_override=tr_hyb_mu,
            )
            va_hyb_cal = _apply_temperature(va_hyb_p5, post_hyb_f.temperature_)
            va_hyb_pw_cal = post_hyb_f.calibrate_p_worth(va_hyb_pw)
            va_hyb_mu_cal = post_hyb_f.calibrate_mu_gain(va_hyb_mu)
            if use_venue_align:
                v_align_h = VenuePriorAligner(reg_lambda=float(venue_prior_lambda))
                v_align_h.fit(
                    _apply_temperature(tr_hyb_p5, post_hyb_f.temperature_),
                    post_hyb_f.calibrate_p_worth(tr_hyb_pw),
                    y_arr[tr_meta],
                    venues_arr[tr_meta],
                )
                va_hyb_cal = v_align_h.transform_probs(va_hyb_cal, venues_arr[va_meta])
                va_hyb_pw_cal = v_align_h.transform_p_worth(va_hyb_pw_cal, venues_arr[va_meta])

            hyb_probs_raw[va_meta] = va_hyb_p5
            hyb_probs_cal[va_meta] = va_hyb_cal
            hyb_p_ovr_raw[va_meta] = va_hyb_pw
            hyb_mu_ovr_raw[va_meta] = va_hyb_mu
            hyb_p_ovr[va_meta] = va_hyb_pw_cal
            hyb_mu_ovr[va_meta] = va_hyb_mu_cal

    l1_eval = _evaluate_nested_strategy_predictions(
        ids_arr=ids_arr,
        y_arr=y_arr,
        fzm_arr=fzm_arr,
        probs_raw=nested_probs_raw,
        probs_cal=nested_probs_cal,
        p_ovr=nested_p_ovr,
        mu_ovr=nested_mu_ovr,
        target_eval_n=target_eval_n,
        n_trials=n_trials,
        seed=seed,
        require_both_mean_and_p10=require_both_mean_and_p10,
    )

    meta_strategy = "l1_simplex"
    chosen_eval = l1_eval
    chosen_nested_probs_raw = nested_probs_raw
    chosen_nested_probs_cal = nested_probs_cal
    chosen_nested_p_ovr = nested_p_ovr
    chosen_nested_mu_ovr = nested_mu_ovr
    chosen_nested_p_ovr_raw = nested_p_ovr_raw
    chosen_nested_mu_ovr_raw = nested_mu_ovr_raw

    meta_strategy_comparison: dict[str, Any] = {
        "l1_simplex": {
            "winning_channel_mode": l1_eval["winning_channel_mode"],
            **l1_eval["nested_primary"],
        }
    }

    if try_logit_stacking:
        stk_eval = _evaluate_nested_strategy_predictions(
            ids_arr=ids_arr,
            y_arr=y_arr,
            fzm_arr=fzm_arr,
            probs_raw=stk_probs_raw,
            probs_cal=stk_probs_cal,
            p_ovr=stk_p_ovr,
            mu_ovr=stk_mu_ovr,
            target_eval_n=target_eval_n,
            n_trials=n_trials,
            seed=seed,
            require_both_mean_and_p10=require_both_mean_and_p10,
        )
        hyb_eval = _evaluate_nested_strategy_predictions(
            ids_arr=ids_arr,
            y_arr=y_arr,
            fzm_arr=fzm_arr,
            probs_raw=hyb_probs_raw,
            probs_cal=hyb_probs_cal,
            p_ovr=hyb_p_ovr,
            mu_ovr=hyb_mu_ovr,
            target_eval_n=target_eval_n,
            n_trials=n_trials,
            seed=seed,
            require_both_mean_and_p10=require_both_mean_and_p10,
        )
        meta_strategy_comparison["l2_logit_stacker"] = {
            "winning_channel_mode": stk_eval["winning_channel_mode"],
            **stk_eval["nested_primary"],
        }
        meta_strategy_comparison["meta_hybrid_50_50"] = {
            "winning_channel_mode": hyb_eval["winning_channel_mode"],
            **hyb_eval["nested_primary"],
        }

        l1_prim = l1_eval["nested_primary"]
        best_cand_score = float(l1_prim["mean_298"])
        for strat_name, strat_eval, arrs in (
            (
                "l2_logit_stacker",
                stk_eval,
                (stk_probs_raw, stk_probs_cal, stk_p_ovr, stk_mu_ovr, stk_p_ovr_raw, stk_mu_ovr_raw),
            ),
            (
                "meta_hybrid_50_50",
                hyb_eval,
                (hyb_probs_raw, hyb_probs_cal, hyb_p_ovr, hyb_mu_ovr, hyb_p_ovr_raw, hyb_mu_ovr_raw),
            ),
        ):
            c_prim = strat_eval["nested_primary"]
            beats_l1 = (
                float(c_prim["mean_298"]) > float(l1_prim["mean_298"])
                and float(c_prim["p10_298"]) >= float(l1_prim["p10_298"])
                and float(c_prim["logloss_cal"]) <= float(l1_prim["logloss_cal"])
            )
            if beats_l1 and float(c_prim["mean_298"]) > best_cand_score:
                best_cand_score = float(c_prim["mean_298"])
                meta_strategy = strat_name
                chosen_eval = strat_eval
                (
                    chosen_nested_probs_raw,
                    chosen_nested_probs_cal,
                    chosen_nested_p_ovr,
                    chosen_nested_mu_ovr,
                    chosen_nested_p_ovr_raw,
                    chosen_nested_mu_ovr_raw,
                ) = arrs

    winning_channel_mode = chosen_eval["winning_channel_mode"]
    hedge_channel_mode = chosen_eval["hedge_channel_mode"]
    nested_primary = chosen_eval["nested_primary"]
    nested_hedge = chosen_eval["nested_hedge"]
    nested_prob_derived = chosen_eval["nested_prob_derived"]
    nested_override_decoupled = chosen_eval["nested_override_decoupled"]

    # Full-fit on all OOF rows for final test inference and comparison
    blender_full = DirichletSimplexBlender(reg_lambda=reg_lambda)
    w_probs_full = blender_full.fit_probs_weights(probs_list, y_arr)
    w_p_full, w_mu_full = blender_full.fit_decoupled_channel_weights(
        p_list, mu_list, y_arr, mu_loss=mu_loss
    )
    simplex_full_probs_raw = blender_full.blend_probs(probs_list, weights=w_probs_full)
    simplex_full_p_ovr_raw, simplex_full_mu_ovr_raw = blender_full.blend_channels(
        p_list, mu_list, weights_p=w_p_full, weights_mu=w_mu_full
    )

    logit_stacker_full: LogitSpaceStacker | None = None
    if meta_strategy != "l1_simplex":
        logit_stacker_full = LogitSpaceStacker(
            c_grid=logit_stacker_Cs,
            alpha_grid=logit_stacker_ridge_alphas,
            seed=int(seed),
        ).fit(probs_list, p_list, mu_list, y_arr)
        stk_full_p5, stk_full_pw, stk_full_mu = logit_stacker_full.predict(
            probs_list, p_list, mu_list
        )
        if meta_strategy == "l2_logit_stacker":
            full_probs_raw = stk_full_p5
            full_p_ovr_raw = stk_full_pw
            full_mu_ovr_raw = stk_full_mu
        else:
            full_probs_raw = _normalize_probs(0.5 * simplex_full_probs_raw + 0.5 * stk_full_p5)
            full_p_ovr_raw = 0.5 * simplex_full_p_ovr_raw + 0.5 * stk_full_pw
            full_mu_ovr_raw = 0.5 * simplex_full_mu_ovr_raw + 0.5 * stk_full_mu
    else:
        full_probs_raw = simplex_full_probs_raw
        full_p_ovr_raw = simplex_full_p_ovr_raw
        full_mu_ovr_raw = simplex_full_mu_ovr_raw

    post_full_hedge = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
    post_full_hedge.fit_temperature(full_probs_raw, y_arr)
    t_full = float(post_full_hedge.temperature_)
    full_probs_cal = _apply_temperature(full_probs_raw, t_full)

    post_full_ovr = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
    post_full_ovr.fit_calibration(
        full_probs_raw,
        y_arr,
        p_worth_override=full_p_ovr_raw,
        mu_gain_override=full_mu_ovr_raw,
    )
    full_p_ovr = post_full_ovr.calibrate_p_worth(full_p_ovr_raw)
    full_mu_ovr = post_full_ovr.calibrate_mu_gain(full_mu_ovr_raw)

    venue_aligner_full: VenuePriorAligner | None = None
    if use_venue_align:
        venue_aligner_full = VenuePriorAligner(reg_lambda=float(venue_prior_lambda)).fit(
            full_probs_cal, full_p_ovr, y_arr, venues_arr
        )
        full_probs_cal_eval = venue_aligner_full.transform_probs(full_probs_cal, venues_arr)
        full_p_ovr_eval = venue_aligner_full.transform_p_worth(full_p_ovr, venues_arr)

        post_full_prob_eval = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
        post_full_prob_eval.temperature_ = 1.0
        post_full_prob_eval.temperature_probs_ = 1.0
        full_prob_derived = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=full_probs_cal_eval,
            postprocessor=post_full_prob_eval,
            force_zero_mask=fzm_arr,
            n_trials=n_trials,
            seed=seed,
        )

        post_full_ovr_eval = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
        post_full_ovr_eval.temperature_ = 1.0
        post_full_ovr_eval.temperature_probs_ = 1.0
        full_override_decoupled = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=full_probs_cal_eval,
            postprocessor=post_full_ovr_eval,
            force_zero_mask=fzm_arr,
            n_trials=n_trials,
            seed=seed,
            p_worth_override=full_p_ovr_eval,
            mu_gain_override=full_mu_ovr,
        )
        full_probs_cal_final = full_probs_cal_eval
        full_p_ovr_final = full_p_ovr_eval
    else:
        full_prob_derived = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=full_probs_raw,
            postprocessor=post_full_hedge,
            force_zero_mask=fzm_arr,
            n_trials=n_trials,
            seed=seed,
        )
        full_override_decoupled = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=full_probs_raw,
            postprocessor=post_full_ovr,
            force_zero_mask=fzm_arr,
            n_trials=n_trials,
            seed=seed,
            p_worth_override=full_p_ovr_raw,
            mu_gain_override=full_mu_ovr_raw,
        )
        full_probs_cal_final = full_probs_cal
        full_p_ovr_final = full_p_ovr

    full_diag_prob = _classification_and_rank_stats(y_arr, full_probs_raw, full_probs_cal_final)
    full_diag_ovr = _classification_and_rank_stats(
        y_arr,
        full_probs_raw,
        full_probs_cal_final,
        p_worth=full_p_ovr_final,
        mu_gain=full_mu_ovr,
    )
    full_prob_full = {**full_prob_derived, **full_diag_prob}
    full_ovr_full = {**full_override_decoupled, **full_diag_ovr}

    if winning_channel_mode == "override_decoupled":
        full_primary = dict(full_ovr_full)
        post_primary = post_full_ovr
    else:
        full_primary = dict(full_prob_full)
        post_primary = post_full_hedge

    simplex_venue_aligner: VenuePriorAligner | None = None
    if meta_strategy != "l1_simplex" and winning_channel_mode == "prob_derived":
        hedge_strategy = "l1_simplex"
        hedge_channel_mode = str(l1_eval["winning_channel_mode"])
        nested_hedge = dict(l1_eval["nested_primary"])

        post_sx_hedge = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=False)
        post_sx_hedge.fit_temperature(simplex_full_probs_raw, y_arr)
        sx_probs_cal = _apply_temperature(simplex_full_probs_raw, float(post_sx_hedge.temperature_))

        post_sx_ovr = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=True)
        post_sx_ovr.fit_calibration(
            simplex_full_probs_raw,
            y_arr,
            p_worth_override=simplex_full_p_ovr_raw,
            mu_gain_override=simplex_full_mu_ovr_raw,
        )
        sx_p_ovr = post_sx_ovr.calibrate_p_worth(simplex_full_p_ovr_raw)
        sx_mu_ovr = post_sx_ovr.calibrate_mu_gain(simplex_full_mu_ovr_raw)

        if use_venue_align:
            simplex_venue_aligner = VenuePriorAligner(reg_lambda=float(venue_prior_lambda)).fit(
                sx_probs_cal, sx_p_ovr, y_arr, venues_arr
            )
            sx_probs_eval = simplex_venue_aligner.transform_probs(sx_probs_cal, venues_arr)
            sx_p_eval = simplex_venue_aligner.transform_p_worth(sx_p_ovr, venues_arr)
            p_eval_post = OptimalPriorityPostProcessor(
                target_eval_n=target_eval_n, decoupled=(hedge_channel_mode == "override_decoupled")
            )
            p_eval_post.temperature_ = 1.0
            p_eval_post.temperature_probs_ = 1.0
            sx_sim = simulate_kaggle_298_splits(
                ids=ids_arr,
                y_true=y_arr,
                oof_probs=sx_probs_eval,
                postprocessor=p_eval_post,
                force_zero_mask=fzm_arr,
                n_trials=n_trials,
                seed=seed,
                p_worth_override=sx_p_eval if hedge_channel_mode == "override_decoupled" else None,
                mu_gain_override=sx_mu_ovr if hedge_channel_mode == "override_decoupled" else None,
            )
        else:
            sx_probs_eval = sx_probs_cal
            sx_p_eval = sx_p_ovr
            sx_sim = simulate_kaggle_298_splits(
                ids=ids_arr,
                y_true=y_arr,
                oof_probs=simplex_full_probs_raw,
                postprocessor=post_sx_ovr if hedge_channel_mode == "override_decoupled" else post_sx_hedge,
                force_zero_mask=fzm_arr,
                n_trials=n_trials,
                seed=seed,
                p_worth_override=simplex_full_p_ovr_raw if hedge_channel_mode == "override_decoupled" else None,
                mu_gain_override=simplex_full_mu_ovr_raw if hedge_channel_mode == "override_decoupled" else None,
            )

        sx_diag = _classification_and_rank_stats(
            y_arr,
            simplex_full_probs_raw,
            sx_probs_eval,
            p_worth=sx_p_eval if hedge_channel_mode == "override_decoupled" else None,
            mu_gain=sx_mu_ovr if hedge_channel_mode == "override_decoupled" else None,
        )
        full_hedge = {**sx_sim, **sx_diag}
        post_hedge = post_sx_ovr if hedge_channel_mode == "override_decoupled" else post_sx_hedge
    else:
        hedge_strategy = meta_strategy
        if winning_channel_mode == "override_decoupled":
            full_hedge = dict(full_prob_full)
            post_hedge = post_full_hedge
        elif require_both_mean_and_p10:
            full_hedge = dict(full_ovr_full)
            post_hedge = post_full_ovr
        else:
            full_hedge = dict(full_prob_full)
            post_hedge = post_full_hedge

    w_probs_stack = np.vstack(fold_w_probs)
    w_p_stack = np.vstack(fold_w_p)
    w_mu_stack = np.vstack(fold_w_mu)

    return {
        "model_names": model_names,
        "n_models": m_models,
        "reg_lambda": float(reg_lambda),
        "n_meta_folds": int(n_meta_folds),
        "mu_loss": str(mu_loss),
        "meta_strategy": meta_strategy,
        "hedge_strategy": hedge_strategy,
        "meta_strategy_comparison": meta_strategy_comparison,
        "logit_stacker": logit_stacker_full,
        "venue_prior_lambda": float(venue_prior_lambda) if venue_prior_lambda is not None else None,
        "venue_aligner": venue_aligner_full,
        "simplex_venue_aligner": simplex_venue_aligner,
        "winning_channel_mode": winning_channel_mode,
        "hedge_channel_mode": hedge_channel_mode,
        "use_overrides": winning_channel_mode == "override_decoupled",
        "hedge_use_overrides": hedge_channel_mode == "override_decoupled",
        "temperature": t_full,
        "meta_temperatures": fold_temps,
        "platt_p": {
            "a": float(post_full_ovr.platt_a_p_),
            "b": float(post_full_ovr.platt_b_p_),
            "fold_a": fold_platt_a,
            "fold_b": fold_platt_b,
        },
        "affine_mu": {
            "a": float(post_full_ovr.affine_a_mu_),
            "b": float(post_full_ovr.affine_b_mu_),
            "fold_a": fold_affine_a,
            "fold_b": fold_affine_b,
        },
        "post_primary": post_primary,
        "post_hedge": post_hedge,
        "post_full_ovr": post_full_ovr,
        "post_full_hedge": post_full_hedge,
        "weights_probs": {name: float(w) for name, w in zip(model_names, w_probs_full)},
        "weights_p": {name: float(w) for name, w in zip(model_names, w_p_full)},
        "weights_mu": {name: float(w) for name, w in zip(model_names, w_mu_full)},
        "weights_probs_vec": w_probs_full,
        "weights_p_vec": w_p_full,
        "weights_mu_vec": w_mu_full,
        "meta_weights_probs_mean": {
            name: float(w) for name, w in zip(model_names, np.mean(w_probs_stack, axis=0))
        },
        "meta_weights_probs_std": {
            name: float(w) for name, w in zip(model_names, np.std(w_probs_stack, axis=0))
        },
        "meta_weights_p_mean": {
            name: float(w) for name, w in zip(model_names, np.mean(w_p_stack, axis=0))
        },
        "meta_weights_mu_mean": {
            name: float(w) for name, w in zip(model_names, np.mean(w_mu_stack, axis=0))
        },
        "nested_primary": nested_primary,
        "nested_hedge": nested_hedge,
        "nested_prob_derived": nested_prob_derived,
        "nested_override_decoupled": nested_override_decoupled,
        "full_primary": full_primary,
        "full_hedge": full_hedge,
        "full_prob_derived": full_prob_full,
        "full_override_decoupled": full_ovr_full,
        "predictions": {
            "nested_oof_probs_raw": chosen_nested_probs_raw,
            "nested_oof_probs_cal": chosen_nested_probs_cal,
            "nested_oof_p_ovr": chosen_nested_p_ovr,
            "nested_oof_mu_ovr": chosen_nested_mu_ovr,
            "nested_oof_p_ovr_raw": chosen_nested_p_ovr_raw,
            "nested_oof_mu_ovr_raw": chosen_nested_mu_ovr_raw,
            "full_oof_probs_raw": full_probs_raw,
            "full_oof_probs_cal": full_probs_cal_final,
            "full_oof_p_ovr": full_p_ovr_final,
            "full_oof_mu_ovr": full_mu_ovr,
            "full_oof_p_ovr_raw": full_p_ovr_raw,
            "full_oof_mu_ovr_raw": full_mu_ovr_raw,
        },
    }


def _clone_calibrated_postprocessor(
    src: OptimalPriorityPostProcessor,
    target_eval_n: int,
    decoupled: bool,
) -> OptimalPriorityPostProcessor:
    post = OptimalPriorityPostProcessor(target_eval_n=target_eval_n, decoupled=decoupled)
    post.temperature_ = float(src.temperature_)
    post.temperature_probs_ = float(getattr(src, "temperature_probs_", src.temperature_))
    post.platt_a_p_ = float(getattr(src, "platt_a_p_", 1.0))
    post.platt_b_p_ = float(getattr(src, "platt_b_p_", 0.0))
    post.affine_a_mu_ = float(getattr(src, "affine_a_mu_", 1.0))
    post.affine_b_mu_ = float(getattr(src, "affine_b_mu_", 0.0))
    post.has_p_calibration_ = bool(getattr(src, "has_p_calibration_", False))
    post.has_mu_calibration_ = bool(getattr(src, "has_mu_calibration_", False))
    return post


def evaluate_layer2_ensemble(
    ids_ge: Any,
    y_ge: Any,
    force_zero_ge: Any,
    results: Sequence[ModelResult | Any],
    weights_probs: np.ndarray,
    weights_p: np.ndarray,
    weights_mu: np.ndarray,
    temperature: float,
    use_overrides: bool,
    n_trials: int = 1000,
    seed: int = 42,
    target_eval_n: int = 298,
    postprocessor: OptimalPriorityPostProcessor | None = None,
    platt_p: dict[str, Any] | tuple[float, float] | None = None,
    affine_mu: dict[str, Any] | tuple[float, float] | None = None,
    meta_strategy: str = "l1_simplex",
    logit_stacker: LogitSpaceStacker | None = None,
    venue_aligner: VenuePriorAligner | None = None,
    venue_labels: Sequence[Any] | np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate fixed ensemble weights and calibration on Layer 2 Author-GroupKFold OOF."""
    ids_arr = np.asarray(list(ids_ge))
    y_arr = np.asarray(y_ge, dtype=np.int64)
    fzm_arr = (
        np.zeros(len(ids_arr), dtype=bool)
        if force_zero_ge is None
        else np.asarray(force_zero_ge, dtype=bool)
    )

    probs_list_l2 = [_normalize_probs(r.oof_probs_l2) for r in results]
    p_list_l2 = [np.clip(np.asarray(r.oof_p_worth_l2, dtype=np.float64), 0.0, 1.0) for r in results]
    mu_list_l2 = [np.clip(np.asarray(r.oof_mu_gain_l2, dtype=np.float64), 0.0, 1.0) for r in results]

    blender = DirichletSimplexBlender()
    simplex_probs_l2 = blender.blend_probs(probs_list_l2, weights=weights_probs)
    simplex_p_l2, simplex_mu_l2 = blender.blend_channels(
        p_list_l2, mu_list_l2, weights_p=weights_p, weights_mu=weights_mu
    )

    if logit_stacker is not None and meta_strategy != "l1_simplex":
        stk_p5, stk_pw, stk_mu = logit_stacker.predict(probs_list_l2, p_list_l2, mu_list_l2)
        if meta_strategy == "l2_logit_stacker":
            probs_l2_raw, p_l2_ovr, mu_l2_ovr = stk_p5, stk_pw, stk_mu
        else:
            probs_l2_raw = _normalize_probs(0.5 * simplex_probs_l2 + 0.5 * stk_p5)
            p_l2_ovr = 0.5 * simplex_p_l2 + 0.5 * stk_pw
            mu_l2_ovr = 0.5 * simplex_mu_l2 + 0.5 * stk_mu
    else:
        probs_l2_raw = simplex_probs_l2
        p_l2_ovr, mu_l2_ovr = simplex_p_l2, simplex_mu_l2

    if postprocessor is not None:
        post = _clone_calibrated_postprocessor(
            postprocessor, target_eval_n=target_eval_n, decoupled=bool(use_overrides)
        )
    else:
        post = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=bool(use_overrides)
        )
        post.temperature_ = float(temperature)
        post.temperature_probs_ = float(temperature)
        if platt_p is not None or affine_mu is not None:
            if platt_p is not None:
                if isinstance(platt_p, dict):
                    post.platt_a_p_ = float(platt_p["a"])
                    post.platt_b_p_ = float(platt_p["b"])
                else:
                    post.platt_a_p_ = float(platt_p[0])
                    post.platt_b_p_ = float(platt_p[1])
                post.has_p_calibration_ = True
            if affine_mu is not None:
                if isinstance(affine_mu, dict):
                    post.affine_a_mu_ = float(affine_mu["a"])
                    post.affine_b_mu_ = float(affine_mu["b"])
                else:
                    post.affine_a_mu_ = float(affine_mu[0])
                    post.affine_b_mu_ = float(affine_mu[1])
                post.has_mu_calibration_ = True
        elif bool(use_overrides) and all(
            hasattr(r, "oof_probs_l1") and len(r.oof_probs_l1) == len(y_arr) for r in results
        ):
            probs_list_l1 = [_normalize_probs(r.oof_probs_l1) for r in results]
            p_list_l1 = [
                np.clip(np.asarray(r.oof_p_worth_l1, dtype=np.float64), 0.0, 1.0)
                for r in results
            ]
            mu_list_l1 = [
                np.clip(np.asarray(r.oof_mu_gain_l1, dtype=np.float64), 0.0, 1.0)
                for r in results
            ]
            probs_l1_raw = blender.blend_probs(probs_list_l1, weights=weights_probs)
            p_l1_ovr, mu_l1_ovr = blender.blend_channels(
                p_list_l1, mu_list_l1, weights_p=weights_p, weights_mu=weights_mu
            )
            post.fit_calibration(
                probs_l1_raw,
                y_arr,
                p_worth_override=p_l1_ovr,
                mu_gain_override=mu_l1_ovr,
            )
            post.temperature_ = float(temperature)
            post.temperature_probs_ = float(temperature)

    probs_l2_cal = _apply_temperature(probs_l2_raw, float(post.temperature_))
    p_l2_eval = post.calibrate_p_worth(p_l2_ovr) if use_overrides else None
    mu_l2_eval = post.calibrate_mu_gain(mu_l2_ovr) if use_overrides else None

    if venue_aligner is not None and venue_labels is not None:
        probs_l2_cal_aligned = venue_aligner.transform_probs(probs_l2_cal, venue_labels)
        p_l2_eval_aligned = (
            venue_aligner.transform_p_worth(p_l2_eval, venue_labels)
            if p_l2_eval is not None
            else None
        )
        post_eval = OptimalPriorityPostProcessor(
            target_eval_n=target_eval_n, decoupled=bool(use_overrides)
        )
        post_eval.temperature_ = 1.0
        post_eval.temperature_probs_ = 1.0
        sim = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=probs_l2_cal_aligned,
            postprocessor=post_eval,
            force_zero_mask=fzm_arr,
            n_trials=n_trials,
            seed=seed,
            p_worth_override=p_l2_eval_aligned if use_overrides else None,
            mu_gain_override=mu_l2_eval if use_overrides else None,
        )
        diag = _classification_and_rank_stats(
            y_arr,
            probs_l2_raw,
            probs_l2_cal_aligned,
            p_worth=p_l2_eval_aligned,
            mu_gain=mu_l2_eval,
        )
    else:
        sim = simulate_kaggle_298_splits(
            ids=ids_arr,
            y_true=y_arr,
            oof_probs=probs_l2_raw,
            postprocessor=post,
            force_zero_mask=fzm_arr,
            n_trials=n_trials,
            seed=seed,
            p_worth_override=p_l2_ovr if use_overrides else None,
            mu_gain_override=mu_l2_ovr if use_overrides else None,
        )
        diag = _classification_and_rank_stats(
            y_arr,
            probs_l2_raw,
            probs_l2_cal,
            p_worth=p_l2_eval,
            mu_gain=mu_l2_eval,
        )
    return {**sim, **diag}


def compute_prediction_correlation_matrix(
    results: Sequence[ModelResult | Any],
) -> dict[str, pd.DataFrame]:
    """Compute Pearson and Spearman correlation matrices of mu_gain and p_worth across models."""
    if len(results) == 0:
        raise ValueError("results must contain at least one ModelResult.")

    mu_dict = {
        str(r.name): np.asarray(r.oof_mu_gain_l1, dtype=np.float64)
        for r in results
    }
    p_dict = {
        str(r.name): np.asarray(r.oof_p_worth_l1, dtype=np.float64)
        for r in results
    }
    mu_df = pd.DataFrame(mu_dict)
    p_df = pd.DataFrame(p_dict)

    return {
        "mu_pearson": mu_df.corr(method="pearson"),
        "mu_spearman": mu_df.corr(method="spearman"),
        "p_pearson": p_df.corr(method="pearson"),
        "p_spearman": p_df.corr(method="spearman"),
    }


def compute_inter_family_correlation_stats(
    results: Sequence[ModelResult | Any],
    corr_mu: pd.DataFrame,
) -> tuple[float, float]:
    """Return (mean_overall_offdiag, mean_inter_family_offdiag) from mu correlation matrix."""
    n = len(results)
    if n < 2:
        return 1.0, 1.0

    overall_vals: list[float] = []
    inter_vals: list[float] = []
    for i in range(n):
        name_i = str(results[i].name)
        fam_i = str(getattr(results[i], "family", name_i))
        if name_i not in corr_mu.index:
            continue
        for j in range(i + 1, n):
            name_j = str(results[j].name)
            fam_j = str(getattr(results[j], "family", name_j))
            if name_j not in corr_mu.columns:
                continue
            val = float(corr_mu.loc[name_i, name_j])
            if not np.isfinite(val):
                continue
            overall_vals.append(val)
            if fam_i != fam_j:
                inter_vals.append(val)

    mean_overall = float(np.mean(overall_vals)) if overall_vals else 1.0
    mean_inter = float(np.mean(inter_vals)) if inter_vals else mean_overall
    return mean_overall, mean_inter

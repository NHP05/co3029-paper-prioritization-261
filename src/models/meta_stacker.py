"""Convex non-negative simplex meta-stacker fitted strictly via Target-1781 LOFO OOF."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

from src.models.common import FoldModelResult, expected_gain_from_cum4
from src.models.venn_abers_calibrator import enforce_cumulative_monotonicity
from src.utils.logger import get_logger

logger = get_logger("Method4.MetaStacker")


@dataclass
class MetaStackerResult:
    """Nested Leave-One-Fold-Out Target-1781 meta-stacker predictions and weights."""

    raw_meta_oof_cum: np.ndarray
    raw_meta_test_cum_per_fold: np.ndarray
    raw_meta_test_cum_mean: np.ndarray
    raw_meta_oof_g: np.ndarray
    raw_meta_test_g: np.ndarray
    model_names_per_threshold: Dict[int, List[str]]
    weights_per_threshold: Dict[int, Dict[str, float]]


class ConvexNonNegativeMetaStacker:
    """Fits per-threshold simplex weights (w >= 0, sum w = 1) strictly on Target-1781 OOF.

    Uses nested Leave-One-Fold-Out so fold k meta-predictions never observe fold k
    labels and never observe Hist-713 (id < 713) rows.
    """

    def __init__(
        self,
        l2_uniform_reg: float = 0.015,
        brier_blend: float = 0.10,
        exclude_frontmatter_in_fit: bool = True,
        objective: str = "hybrid_mc298",
    ) -> None:
        self.l2_uniform_reg = float(l2_uniform_reg)
        self.brier_blend = float(brier_blend)
        self.exclude_frontmatter_in_fit = bool(exclude_frontmatter_in_fit)
        self.objective = str(objective)

    def _fit_simplex_weights(self, X: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Solves convex optimization over probability simplex w >= 0, sum(w) = 1."""
        m = X.shape[1]
        if m == 1 or len(X) < 10 or len(np.unique(z)) < 2:
            return np.full(m, 1.0 / m, dtype=np.float64)

        w0 = np.full(m, 1.0 / m, dtype=np.float64)
        Xc = np.clip(X, 1e-6, 1.0 - 1e-6)
        zf = z.astype(np.float64)

        def objective(w: np.ndarray) -> Tuple[float, np.ndarray]:
            p = np.clip(Xc @ w, 1e-6, 1.0 - 1e-6)
            bce_loss = -np.mean(zf * np.log(p) + (1.0 - zf) * np.log(1.0 - p))
            brier_loss = np.mean((p - zf) ** 2)
            reg_loss = self.l2_uniform_reg * float(np.dot(w, w))
            total = (1.0 - self.brier_blend) * float(bce_loss) + self.brier_blend * float(brier_loss) + reg_loss

            # Analytical gradient w.r.t. w (L2 shrinkage toward simplex sparsity without forcing weight onto weak models)
            d_bce_dp = -(zf / p - (1.0 - zf) / (1.0 - p)) / len(zf)
            d_brier_dp = 2.0 * (p - zf) / len(zf)
            d_loss_dp = (1.0 - self.brier_blend) * d_bce_dp + self.brier_blend * d_brier_dp
            grad = (Xc.T @ d_loss_dp) + 2.0 * self.l2_uniform_reg * w
            return total, grad

        res = minimize(
            objective,
            w0,
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            options={"ftol": 1e-9, "maxiter": 250},
        )
        if not res.success or not np.all(np.isfinite(res.x)):
            return w0
        w_opt = np.maximum(0.0, np.asarray(res.x, dtype=np.float64))
        s = float(np.sum(w_opt))
        return w_opt / s if s > 1e-12 else w0

    def _optimize_mc298_weights(
        self,
        X: np.ndarray,
        y: np.ndarray,
        ids: Optional[np.ndarray] = None,
        w_warm: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Refines simplex weights directly for scale-aligned MC-298 competition metric."""
        m = X.shape[1]
        if w_warm is None:
            w_warm = np.full(m, 1.0 / m, dtype=np.float64)
        if m <= 1 or len(X) < 15 or len(np.unique(y)) < 2 or int(np.sum(y >= 2)) == 0:
            return w_warm

        from src.metrics.competition_metric import CompetitionMetric

        y_arr = np.asarray(y, dtype=np.float64)
        ids_arr = np.arange(len(y_arr)) if ids is None else np.asarray(ids)

        def get_metric_score(w: np.ndarray) -> float:
            w_pos = np.maximum(0.0, w)
            s = float(np.sum(w_pos))
            w_norm = w_pos / s if s > 1e-12 else np.full(m, 1.0 / m)
            prio = X @ w_norm
            res = CompetitionMetric.compute_scale_aligned_metrics(
                priorities=prio,
                labels=y_arr,
                ids=ids_arr,
            )
            return float(res["Score"])

        score_warm = get_metric_score(w_warm)
        if m <= 6:
            score_unif = get_metric_score(np.full(m, 1.0 / m))
            best_base_score = max(score_warm, score_unif)
            best_base_w = w_warm if score_warm >= score_unif else np.full(m, 1.0 / m)
            bounds = [(0.0, 1.0)] * m
        else:
            # Restrict coordinate search to active proper-scoring-rule support so zero-weight weak rankers stay 0.0
            active_sup = w_warm >= 0.015
            if not np.any(active_sup):
                active_sup = np.ones(m, dtype=bool)
            w_init = np.where(active_sup, w_warm, 0.0)
            w_init /= max(1e-12, float(np.sum(w_init)))
            best_base_score = get_metric_score(w_init)
            best_base_w = w_init
            bounds = [(0.0, 1.0) if active_sup[i] else (0.0, 0.0) for i in range(m)]

        def loss_func(w: np.ndarray) -> float:
            w_pos = np.maximum(0.0, w)
            s = float(np.sum(w_pos))
            w_norm = w_pos / s if s > 1e-12 else best_base_w
            prio = X @ w_norm
            res = CompetitionMetric.compute_scale_aligned_metrics(
                priorities=prio,
                labels=y_arr,
                ids=ids_arr,
            )
            # Regularize toward warm proper-scoring-rule anchor (or uniform for tiny synthetic m<=6)
            anchor = np.full(m, 1.0 / m) if m <= 6 else w_warm
            reg = self.l2_uniform_reg * float(np.sum((w_norm - anchor) ** 2))
            return -float(res["Score"]) + reg

        try:
            res_opt = minimize(
                loss_func,
                best_base_w,
                method="Powell",
                bounds=bounds,
                options={"maxiter": 60, "ftol": 1e-6},
            )
            if res_opt.success and np.all(np.isfinite(res_opt.x)):
                w_cand = np.maximum(0.0, np.asarray(res_opt.x, dtype=np.float64))
                if m > 6:
                    w_cand = np.where(w_warm >= 0.015, w_cand, 0.0)
                s = float(np.sum(w_cand))
                w_cand = w_cand / s if s > 1e-12 else best_base_w
                score_cand = get_metric_score(w_cand)
                if score_cand >= best_base_score - 1e-9:
                    return w_cand
        except Exception as exc:
            logger.debug(f"Direct MC-298 optimization skipped on exception: {exc}")

        return best_base_w

    def fit_predict_oof_and_test(
        self,
        base_results: Dict[str, FoldModelResult],
        y_all: np.ndarray,
        folds_all: np.ndarray,
        is_target_domain: np.ndarray,
        is_frontmatter: Optional[np.ndarray] = None,
        ids_all: Optional[np.ndarray] = None,
    ) -> MetaStackerResult:
        available = [r for r in base_results.values() if r.available]
        if not available:
            raise ValueError("No available base FoldModelResult entries provided to ConvexNonNegativeMetaStacker.")

        y = np.asarray(y_all, dtype=np.int64)
        folds = np.asarray(folds_all, dtype=np.int64)
        target_mask = np.asarray(is_target_domain, dtype=bool)
        if not np.any(target_mask):
            raise ValueError("ConvexNonNegativeMetaStacker requires Target-1781 rows (is_target_domain=True).")

        if is_frontmatter is not None and self.exclude_frontmatter_in_fit:
            fm = np.asarray(is_frontmatter, dtype=bool)
            cand_fit_mask = target_mask & (~fm)
            fit_eligible_mask = cand_fit_mask if int(np.sum(cand_fit_mask)) >= 30 else target_mask
        else:
            fit_eligible_mask = target_mask

        unique_folds = np.sort(
            np.array([int(k) for k in np.unique(folds[target_mask]) if int(k) >= 0], dtype=np.int64)
        )
        if len(unique_folds) == 0:
            unique_folds = np.sort(
                np.array([int(k) for k in np.unique(folds) if int(k) >= 0], dtype=np.int64)
            )
        n_train = len(y)
        ids_use = np.arange(n_train) if ids_all is None else np.asarray(ids_all)
        n_folds_test = available[0].test_cum_per_fold.shape[0]
        n_test = available[0].test_cum_per_fold.shape[1]
        if n_folds_test != len(unique_folds):
            # Align carefully even if folds are non-contiguous
            n_folds_test = min(n_folds_test, len(unique_folds))

        raw_oof = np.zeros((n_train, 4), dtype=np.float64)
        raw_test_per_fold = np.zeros((n_folds_test, n_test, 4), dtype=np.float64)
        model_names_per_thr: Dict[int, List[str]] = {}
        weights_per_thr: Dict[int, Dict[str, float]] = {}

        for j, c in enumerate((2, 3, 4, 5)):
            eligible = [r for r in available if c in r.active_thresholds]
            if not eligible:
                eligible = available
            names = [r.model_name for r in eligible]
            model_names_per_thr[c] = names

            X_oof = np.column_stack([np.clip(r.oof_cum[:, j], 1e-6, 1.0 - 1e-6) for r in eligible])
            z_thr = (y >= c).astype(np.int64)

            fold_weights: List[np.ndarray] = []
            for f_idx, f_val in enumerate(unique_folds):
                fit_mask = fit_eligible_mask & (folds != f_val)
                val_mask = folds == f_val
                if not np.any(fit_mask):
                    fit_mask = fit_eligible_mask
                w_kf = self._fit_simplex_weights(X_oof[fit_mask], z_thr[fit_mask])
                if self.objective == "direct_mc298":
                    w_kf = self._optimize_mc298_weights(
                        X=X_oof[fit_mask],
                        y=y[fit_mask],
                        ids=ids_use[fit_mask],
                        w_warm=w_kf,
                    )
                elif self.objective == "hybrid_mc298" and c == 2:
                    w_mc = self._optimize_mc298_weights(
                        X=X_oof[fit_mask],
                        y=y[fit_mask],
                        ids=ids_use[fit_mask],
                        w_warm=w_kf,
                    )
                    w_kf = 0.90 * w_kf + 0.10 * w_mc
                    w_kf /= max(1e-12, float(np.sum(w_kf)))
                fold_weights.append(w_kf)
                raw_oof[val_mask, j] = np.clip(X_oof[val_mask] @ w_kf, 1e-6, 1.0 - 1e-6)
                if f_idx < n_folds_test:
                    X_te_f = np.column_stack(
                        [np.clip(r.test_cum_per_fold[f_idx, :, j], 1e-6, 1.0 - 1e-6) for r in eligible]
                    )
                    raw_test_per_fold[f_idx, :, j] = np.clip(X_te_f @ w_kf, 1e-6, 1.0 - 1e-6)

            mean_w = np.mean(np.vstack(fold_weights), axis=0)
            mean_w /= max(1e-12, float(np.sum(mean_w)))
            weights_per_thr[c] = {nm: float(wt) for nm, wt in zip(names, mean_w)}

        raw_oof = enforce_cumulative_monotonicity(raw_oof)
        for f_idx in range(n_folds_test):
            raw_test_per_fold[f_idx] = enforce_cumulative_monotonicity(raw_test_per_fold[f_idx])
        raw_test_mean = enforce_cumulative_monotonicity(np.mean(raw_test_per_fold, axis=0))

        logger.info(
            "Target-1781 Meta-Stacker fitted strictly on Target OOF "
            f"(N_target_fit={int(np.sum(fit_eligible_mask))}, top weights c=2: "
            + ", ".join(
                f"{k}={v:.3f}"
                for k, v in sorted(weights_per_thr[2].items(), key=lambda kv: -kv[1])[:5]
            )
            + ")"
        )
        return MetaStackerResult(
            raw_meta_oof_cum=raw_oof,
            raw_meta_test_cum_per_fold=raw_test_per_fold,
            raw_meta_test_cum_mean=raw_test_mean,
            raw_meta_oof_g=expected_gain_from_cum4(raw_oof),
            raw_meta_test_g=expected_gain_from_cum4(raw_test_mean),
            model_names_per_threshold=model_names_per_thr,
            weights_per_threshold=weights_per_thr,
        )

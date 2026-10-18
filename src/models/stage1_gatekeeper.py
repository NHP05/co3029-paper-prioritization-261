"""Stage 1 Gatekeeper: Domain-Adapted Binary Classifier, CORAL Ordinal Probability Estimator, & Per-Venue Calibrator."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.base_model import BaseModel
from src.utils.system_env import detect_hardware, load_all_configs


class Stage1Gatekeeper(BaseModel):
    """
    Domain-Adapted Binary Gatekeeper & CORAL Ordinal Probability Estimator:
    1. Predicts binary survival probability p_surv(x) = P(y >= 2 | x) using an ensemble of
       L2 Logistic Regression, LightGBM, HistGradientBoosting (plus optional CatBoost/XGBoost).
    2. Estimates the full 5-class ordinal probability distribution p_i = (p_1, p_2, p_3, p_4, p_5)
       via Cumulative Link / CORAL Ordinal Classification:
         q_{i,k} = P(y_i >= k | x_i) for k in {2, 3, 4, 5}, p_{i,k} = max(0, q_{i,k} - q_{i,k+1}).
    3. Supports Importance-Weighted Domain Adaptation (w_iclp = 0.45, w_non_iclp = 1.15)
       and Per-Venue Log-Odds Probability Calibration.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config or load_all_configs())
        s1_cfg = self.config.get("stage1_gatekeeper", {})
        weights = s1_cfg.get("ensemble_weights", {})
        self.w_logreg: float = float(weights.get("logistic_sparse", 0.42))
        self.w_lgbm: float = float(weights.get("lgbm_tabular", 0.34))
        self.w_hgb: float = float(weights.get("HistGB_tabular", 0.24))

        lr_params = s1_cfg.get("logistic_regression", {})
        lgb_params = s1_cfg.get("lightgbm", {})
        hgb_params = s1_cfg.get("hist_gb", {})
        seed = int(lr_params.get("random_state", 42))
        hw = detect_hardware()
        n_jobs = max(1, min(4, hw["num_workers"]))

        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()

        self.logreg = LogisticRegression(
            C=float(lr_params.get("C", 1.25)),
            max_iter=int(lr_params.get("max_iter", 1000)),
            solver=str(lr_params.get("solver", "lbfgs")),
            random_state=seed,
        )
        self.logreg_rel = LogisticRegression(
            C=float(lr_params.get("C", 1.25)) * 0.85,
            max_iter=int(lr_params.get("max_iter", 1000)),
            solver=str(lr_params.get("solver", "lbfgs")),
            random_state=seed,
        )
        self.lgbm = LGBMClassifier(
            n_estimators=int(lgb_params.get("n_estimators", 340)),
            learning_rate=float(lgb_params.get("learning_rate", 0.03)),
            num_leaves=int(lgb_params.get("num_leaves", 15)),
            max_depth=int(lgb_params.get("max_depth", 4)),
            min_child_samples=int(lgb_params.get("min_child_samples", 25)),
            subsample=float(lgb_params.get("subsample", 0.85)),
            colsample_bytree=float(lgb_params.get("colsample_bytree", 0.75)),
            reg_alpha=float(lgb_params.get("reg_alpha", 1.0)),
            reg_lambda=float(lgb_params.get("reg_lambda", 5.0)),
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        self.hgb = HistGradientBoostingClassifier(
            max_iter=int(hgb_params.get("max_iter", 250)),
            learning_rate=float(hgb_params.get("learning_rate", 0.035)),
            max_leaf_nodes=int(hgb_params.get("max_leaf_nodes", 15)),
            max_depth=int(hgb_params.get("max_depth", 4)),
            min_samples_leaf=int(hgb_params.get("min_samples_leaf", 25)),
            l2_regularization=float(hgb_params.get("l2_regularization", 5.0)),
            random_state=seed,
        )

        # CORAL Ordinal cumulative classifiers for k in {3, 4, 5} (k=2 is the main gatekeeper)
        self.coral_lr_ge3 = LogisticRegression(C=1.1, max_iter=800, solver="lbfgs", random_state=seed)
        self.coral_lr_ge4 = LogisticRegression(C=1.0, max_iter=800, solver="lbfgs", random_state=seed)
        self.coral_lr_ge5 = LogisticRegression(C=0.9, max_iter=800, solver="lbfgs", random_state=seed)

        self.coral_hgb_ge3 = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.035, max_leaf_nodes=15, max_depth=4,
            min_samples_leaf=25, l2_regularization=5.0, random_state=seed,
        )
        self.coral_hgb_ge4 = HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.035, max_leaf_nodes=15, max_depth=4,
            min_samples_leaf=25, l2_regularization=5.0, random_state=seed,
        )
        self.coral_hgb_ge5 = HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.035, max_leaf_nodes=12, max_depth=4,
            min_samples_leaf=25, l2_regularization=6.0, random_state=seed,
        )

        self.has_multi_levels_: dict[int, bool] = {3: False, 4: False, 5: False}
        self.linear_col_indices_: list[int] = []

    def _prepare_matrices(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None,
        fit: bool = False,
    ) -> tuple[np.ndarray, sparse.csr_matrix | np.ndarray]:
        if fit:
            self.feature_names_ = list(X_tab.columns)
            self.linear_col_indices_ = [
                i
                for i, c in enumerate(self.feature_names_)
                if not c.startswith("sparse_oof_")
                and not c.startswith("emb_probe_")
                and not c.startswith("inter_")
            ]
            X_imp = self.imputer.fit_transform(X_tab.to_numpy(dtype=np.float32))
            X_scaled = self.scaler.fit_transform(X_imp)
        else:
            X_imp = self.imputer.transform(X_tab[self.feature_names_].to_numpy(dtype=np.float32))
            X_scaled = self.scaler.transform(X_imp)

        lin_idx = self.linear_col_indices_ if self.linear_col_indices_ else list(range(X_scaled.shape[1]))
        X_scaled_clipped = np.clip(X_scaled[:, lin_idx], -4.5, 4.5) * 0.16
        if X_sparse is not None:
            X_linear = sparse.hstack(
                [X_sparse, sparse.csr_matrix(X_scaled_clipped)], format="csr"
            )
        else:
            X_linear = X_scaled
        return X_imp, X_linear

    def fit(
        self,
        X_tab: pd.DataFrame,
        y: np.ndarray,
        X_sparse: sparse.csr_matrix | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> "Stage1Gatekeeper":
        """Fit binary gatekeeper and CORAL ordinal classifiers with domain & relevance weights."""
        y_arr = np.asarray(y, dtype=np.float64)
        w_dom = (
            np.ones_like(y_arr)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )

        if y_arr.max() > 1.0:
            y_bin = (y_arr >= 2.0).astype(int)
            rel_weights = w_dom * np.where(y_arr >= 2.0, 0.5 + 0.35 * (y_arr - 1.0), 1.25)
        else:
            y_bin = y_arr.astype(int)
            rel_weights = w_dom

        X_imp, X_linear = self._prepare_matrices(X_tab, X_sparse, fit=True)
        X_tab_df = pd.DataFrame(X_imp, columns=self.feature_names_)

        self.logreg.fit(X_linear, y_bin, sample_weight=w_dom)
        self.logreg_rel.fit(X_linear, y_bin, sample_weight=rel_weights)
        self.lgbm.fit(X_tab_df, y_bin, sample_weight=rel_weights)
        self.hgb.fit(X_imp, y_bin, sample_weight=rel_weights)

        # Fit CORAL Ordinal heads if multi-class labels {1..5} are provided
        for k, lr_m, hgb_m in [
            (3, self.coral_lr_ge3, self.coral_hgb_ge3),
            (4, self.coral_lr_ge4, self.coral_hgb_ge4),
            (5, self.coral_lr_ge5, self.coral_hgb_ge5),
        ]:
            yk = (y_arr >= float(k)).astype(int)
            if len(np.unique(yk)) >= 2:
                lr_m.fit(X_linear, yk, sample_weight=w_dom)
                hgb_m.fit(X_imp, yk, sample_weight=w_dom)
                self.has_multi_levels_[k] = True
            else:
                self.has_multi_levels_[k] = False

        self.is_fitted = True
        return self

    def predict_proba(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> np.ndarray:
        """Predict binary survival probability P(y >= 2 | x) in [0, 1]."""
        if not self.is_fitted:
            raise RuntimeError("Stage1Gatekeeper must be fitted before predict_proba.")
        X_imp, X_linear = self._prepare_matrices(X_tab, X_sparse, fit=False)
        X_tab_df = pd.DataFrame(X_imp, columns=self.feature_names_)

        p_lr = 0.50 * self.logreg.predict_proba(X_linear)[:, 1] + 0.50 * self.logreg_rel.predict_proba(X_linear)[:, 1]
        p_lgb = self.lgbm.predict_proba(X_tab_df)[:, 1]
        p_hgb = self.hgb.predict_proba(X_imp)[:, 1]

        w_sum = self.w_logreg + self.w_lgbm + self.w_hgb
        prob = (
            self.w_logreg * p_lr + self.w_lgbm * p_lgb + self.w_hgb * p_hgb
        ) / max(w_sum, 1e-8)
        return np.clip(prob, 0.0, 1.0).astype(np.float32)

    def predict_ordinal_proba(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> np.ndarray:
        """
        Predict CORAL Ordinal 5-class probability distribution (N, 5) for classes y in {1, 2, 3, 4, 5}:
          q_{i,k} = P(y_i >= k | x_i),  p_{i,k} = max(0, q_{i,k} - q_{i,k+1}).
        """
        q2 = self.predict_proba(X_tab, X_sparse).astype(np.float64)
        X_imp, X_linear = self._prepare_matrices(X_tab, X_sparse, fit=False)

        if self.has_multi_levels_.get(3, False):
            q3 = 0.55 * self.coral_lr_ge3.predict_proba(X_linear)[:, 1] + 0.45 * self.coral_hgb_ge3.predict_proba(X_imp)[:, 1]
        else:
            q3 = q2 * 0.65

        if self.has_multi_levels_.get(4, False):
            q4 = 0.55 * self.coral_lr_ge4.predict_proba(X_linear)[:, 1] + 0.45 * self.coral_hgb_ge4.predict_proba(X_imp)[:, 1]
        else:
            q4 = q3 * 0.55

        if self.has_multi_levels_.get(5, False):
            q5 = 0.55 * self.coral_lr_ge5.predict_proba(X_linear)[:, 1] + 0.45 * self.coral_hgb_ge5.predict_proba(X_imp)[:, 1]
        else:
            q5 = q4 * 0.35

        # Enforce monotonicity: 1 >= q2 >= q3 >= q4 >= q5 >= 0
        q2 = np.clip(q2, 0.0, 1.0)
        q3 = np.minimum(q2, np.clip(q3, 0.0, 1.0))
        q4 = np.minimum(q3, np.clip(q4, 0.0, 1.0))
        q5 = np.minimum(q4, np.clip(q5, 0.0, 1.0))

        p1 = 1.0 - q2
        p2 = np.maximum(0.0, q2 - q3)
        p3 = np.maximum(0.0, q3 - q4)
        p4 = np.maximum(0.0, q4 - q5)
        p5 = q5

        P = np.column_stack([p1, p2, p3, p4, p5])
        row_sums = P.sum(axis=1, keepdims=True)
        P = np.where(row_sums > 1e-8, P / row_sums, 0.2)
        return P.astype(np.float32)

    @staticmethod
    def calibrate_per_venue(
        probs: np.ndarray,
        venues: np.ndarray,
        venue_read_priors: dict[str, float],
        blend: float = 0.35,
    ) -> np.ndarray:
        """
        Apply Per-Venue Platt Log-Odds Probability Calibration so that the mean survival
        probability within each venue aligns with the empirical prior P_train(y >= 2 | v),
        preserving exact within-venue rank monotonicity.
        """
        p_arr = np.clip(np.asarray(probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        v_arr = np.asarray(venues).astype(str)
        out = p_arr.copy()

        for v in pd.unique(v_arr):
            if v not in venue_read_priors:
                continue
            mask = v_arr == v
            if not np.any(mask):
                continue
            target_prior = float(np.clip(venue_read_priors[v], 0.05, 0.95))
            cur_mean = float(np.clip(np.mean(p_arr[mask]), 0.05, 0.95))
            log_odds_shift = blend * (logit(target_prior) - logit(cur_mean))
            out[mask] = expit(logit(p_arr[mask]) + log_odds_shift)

        return out.astype(np.float32)

    def predict(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> np.ndarray:
        """Alias for predict_proba returning P(y >= 2 | x)."""
        return self.predict_proba(X_tab, X_sparse)

    def get_feature_importance(self) -> pd.DataFrame:
        """Return LightGBM feature importances across all tabular features."""
        if not self.is_fitted:
            raise RuntimeError("Stage1Gatekeeper must be fitted first.")
        imp = self.lgbm.feature_importances_
        df_imp = pd.DataFrame(
            {"feature": self.feature_names_, "importance": imp}
        ).sort_values("importance", ascending=False)
        return df_imp.reset_index(drop=True)

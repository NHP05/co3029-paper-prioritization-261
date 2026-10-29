"""Stage 1 Cumulative Ordinal Gatekeeper with Multi-Modal Ensemble and (Venue, Year) Calibration."""

from __future__ import annotations
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from scipy import sparse
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader
from src.models.venue_year_calibrator import VenueYearCalibrator

logger = get_logger(__name__)


class Stage1OrdinalGate:
    """Cumulative 4-threshold ordinal gate predicting calibrated survival probability r_hat = P(y >= 2)."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_stage1_config()
        self.thresholds = cfg.get("ordinal_gate", {}).get("thresholds", [1, 2, 3, 4])
        self.lgbm_params = cfg.get("lgbm_params", {})

        # Models per threshold: (lgbm, logistic)
        self.lgbm_models: Dict[int, LGBMClassifier] = {}
        self.linear_models: Dict[int, LogisticRegression] = {}
        self.scaler = MaxAbsScaler()
        self.vy_calibrator = VenueYearCalibrator(m0=8.0)
        self.is_fitted = False

    def fit(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
        y: np.ndarray,
        train_df: pd.DataFrame,
        sample_weights: np.ndarray | None = None,
    ) -> "Stage1OrdinalGate":
        """Fits binary classifiers for each ordinal threshold k in {1, 2, 3, 4} strictly on fold training data."""
        logger.info(f"Training Stage 1 Ordinal Gate across {len(self.thresholds)} thresholds on {len(y)} samples...")

        # 1. Fit hierarchical (venue, year) calibrator on fold training data
        self.vy_calibrator.fit(train_df)

        # 2. Scale dense features to [-1, 1] so logistic regression converges rapidly
        X_dense_scaled = self.scaler.fit_transform(X_dense)
        X_dense_sparse = sparse.csr_matrix(X_dense_scaled)
        X_full = sparse.hstack([X_sparse, X_dense_sparse], format="csr")

        for k in self.thresholds:
            z_k = (y > k).astype(int)
            pos_ratio = float(np.mean(z_k))

            # LightGBM on dense features
            from src.utils.hardware_runtime import HardwareRuntime
            n_threads = HardwareRuntime.get_num_workers()
            lgbm = LGBMClassifier(
                n_estimators=self.lgbm_params.get("n_estimators", 350),
                learning_rate=self.lgbm_params.get("learning_rate", 0.035),
                num_leaves=self.lgbm_params.get("num_leaves", 31),
                max_depth=self.lgbm_params.get("max_depth", 6),
                subsample=self.lgbm_params.get("subsample", 0.85),
                colsample_bytree=self.lgbm_params.get("colsample_bytree", 0.80),
                random_state=42,
                n_jobs=n_threads,
                max_bin=255,
                force_col_wise=True,
                verbose=-1,
            )
            lgbm.fit(X_dense, z_k, sample_weight=sample_weights)
            self.lgbm_models[k] = lgbm

            # Logistic Regression on full sparse + scaled dense
            lr = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", random_state=42)
            lr.fit(X_full, z_k, sample_weight=sample_weights)
            self.linear_models[k] = lr

        self.is_fitted = True
        return self

    def predict_raw_cumulative(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
    ) -> Dict[int, np.ndarray]:
        """Predicts blended cumulative probabilities for each threshold."""
        X_dense_scaled = self.scaler.transform(X_dense)
        X_dense_sparse = sparse.csr_matrix(X_dense_scaled)
        X_full = sparse.hstack([X_sparse, X_dense_sparse], format="csr")

        preds: Dict[int, np.ndarray] = {}
        for k in self.thresholds:
            p_lgbm = self.lgbm_models[k].predict_proba(X_dense)[:, 1]
            p_lr = self.linear_models[k].predict_proba(X_full)[:, 1]
            # 60% LGBM + 40% Linear
            preds[k] = 0.60 * p_lgbm + 0.40 * p_lr
        return preds

    def predict_survival_probability(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
        query_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts survival probability r_hat = P(y >= 2) and full 5-class distribution.

        Args:
            X_dense: Dense feature matrix.
            X_sparse: Sparse feature matrix.
            query_df: DataFrame containing query metadata (venue, year, is_frontmatter_collision).

        Returns:
            Tuple of (r_hat_calibrated, probs_5class).
        """
        cum_preds = self.predict_raw_cumulative(X_dense, X_sparse)

        # Monotonicity projection: P(y > 1) >= P(y > 2) >= P(y > 3) >= P(y > 4)
        p1 = cum_preds[1]
        p2 = np.minimum(p1, cum_preds[2])
        p3 = np.minimum(p2, cum_preds[3])
        p4 = np.minimum(p3, cum_preds[4])

        # Raw survival probability is P(y > 1) = P(y >= 2)
        raw_r = p1

        # Apply (venue, year) empirical Bayes calibration
        venues = query_df["venue"].values
        years = query_df["year"].values
        is_frontmatter = query_df.get("is_frontmatter_collision", pd.Series(0, index=query_df.index)).values == 1

        r_cal = self.vy_calibrator.calibrate_probabilities(
            raw_probs=raw_r,
            venues=venues,
            years=years,
            is_frontmatter=is_frontmatter,
        )

        # 5-class posterior distribution
        N = len(X_dense)
        probs_5class = np.zeros((N, 5), dtype=np.float32)
        probs_5class[:, 0] = np.clip(1.0 - p1, 0.0, 1.0)
        probs_5class[:, 1] = np.clip(p1 - p2, 0.0, 1.0)
        probs_5class[:, 2] = np.clip(p2 - p3, 0.0, 1.0)
        probs_5class[:, 3] = np.clip(p3 - p4, 0.0, 1.0)
        probs_5class[:, 4] = np.clip(p4, 0.0, 1.0)

        # Normalize to sum to 1.0
        row_sums = np.sum(probs_5class, axis=1, keepdims=True) + 1e-12
        probs_5class = probs_5class / row_sums

        return r_cal, probs_5class

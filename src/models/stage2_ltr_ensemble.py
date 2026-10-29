"""Stage 2 Learning-to-Rank (LTR) Ensemble with Decoupled Feature Space."""

from __future__ import annotations
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from scipy import sparse, stats
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MaxAbsScaler

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader
from src.models.dh_dcg_surrogate_net import DHDCGSurrogateNet

logger = get_logger(__name__)


class Stage2LTREnsemble:
    """Stage 2 LTR Ensemble predicting conditional expected gain g_hat_cond."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_stage2_config()
        self.lgbm_cfg = cfg.get("lgbm_lambdamart", {})
        self.ridge_cfg = cfg.get("ridge_ranker", {})

        self.lgbm_model: LGBMRegressor | None = None
        self.ridge_model: Ridge | None = None
        self.scaler = MaxAbsScaler()
        self.surrogate_net: DHDCGSurrogateNet | None = None
        self.is_fitted = False

    def fit(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
        y: np.ndarray,
    ) -> "Stage2LTREnsemble":
        """Fits Stage 2 models on decoupled features using exponential weights w = 2^(y-1)."""
        logger.info(f"Training Stage 2 LTR Ensemble on {len(y)} samples (Decoupled features)...")

        # Branch 1: LightGBM trained on conditional readable papers (y >= 2)
        pos_mask = (y >= 2)
        X_dense_pos = X_dense[pos_mask]
        g_target_pos = (y[pos_mask] - 1.0) / 4.0
        w_exp_pos = (2.0 ** (y[pos_mask] - 1.0)).astype(np.float32)

        from src.utils.hardware_runtime import HardwareRuntime
        n_threads = HardwareRuntime.get_num_workers()
        self.lgbm_model = LGBMRegressor(
            n_estimators=self.lgbm_cfg.get("n_estimators", 450),
            learning_rate=self.lgbm_cfg.get("learning_rate", 0.03),
            num_leaves=self.lgbm_cfg.get("num_leaves", 31),
            max_depth=self.lgbm_cfg.get("max_depth", 6),
            subsample=self.lgbm_cfg.get("subsample", 0.85),
            colsample_bytree=self.lgbm_cfg.get("colsample_bytree", 0.75),
            reg_alpha=self.lgbm_cfg.get("reg_alpha", 0.05),
            reg_lambda=self.lgbm_cfg.get("reg_lambda", 0.5),
            random_state=42,
            n_jobs=n_threads,
            max_bin=255,
            force_col_wise=True,
            verbose=-1,
        )
        self.lgbm_model.fit(X_dense_pos, g_target_pos, sample_weight=w_exp_pos)

        # Target gain g in [0, 1] on full dataset for Ridge and Neural Net
        g_target = (y - 1.0) / 4.0
        w_exp = (2.0 ** (y - 1.0)).astype(np.float32)

        # 2. Ridge on full sparse + scaled dense with exponential weights
        X_dense_scaled = self.scaler.fit_transform(X_dense)
        X_dense_sparse = sparse.csr_matrix(X_dense_scaled)
        X_full = sparse.hstack([X_sparse, X_dense_sparse], format="csr")

        self.ridge_model = Ridge(alpha=5.0, random_state=42)
        self.ridge_model.fit(X_full, g_target, sample_weight=w_exp)

        # 3. DH-DCG Surrogate Net
        self.surrogate_net = DHDCGSurrogateNet(in_dim=X_dense.shape[1], hidden_dim=128)
        self.surrogate_net.fit(X_dense, y, epochs=30, batch_size=128)

        self.is_fitted = True
        logger.info("Stage 2 LTR Ensemble training complete.")
        return self

    def predict_conditional_gain(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
    ) -> np.ndarray:
        """Predicts conditional expected gain g_hat_cond in [0, 1]."""
        if not self.is_fitted or self.lgbm_model is None or self.ridge_model is None or self.surrogate_net is None:
            raise ValueError("Stage2LTREnsemble is not fitted.")

        # 1. LGBM prediction
        g_lgbm = self.lgbm_model.predict(X_dense)

        # 2. Ridge prediction
        X_dense_scaled = self.scaler.transform(X_dense)
        X_dense_sparse = sparse.csr_matrix(X_dense_scaled)
        X_full = sparse.hstack([X_sparse, X_dense_sparse], format="csr")
        g_ridge = self.ridge_model.predict(X_full)

        # 3. Surrogate Net prediction
        _, g_net = self.surrogate_net.predict(X_dense)

        # Rank transform and blend using Gaussian Copula Probit Rank Averaging
        N = len(X_dense)

        def to_probit_ranks(scores: np.ndarray) -> np.ndarray:
            ranks = stats.rankdata(scores)
            norm_ranks = (ranks - 0.5) / N
            return stats.norm.ppf(np.clip(norm_ranks, 1e-4, 1.0 - 1e-4))

        u_lgbm = to_probit_ranks(g_lgbm)
        u_ridge = to_probit_ranks(g_ridge)
        u_net = to_probit_ranks(g_net)

        # Blend: 45% LGBM + 30% Ridge + 25% Surrogate Net
        u_blend = 0.45 * u_lgbm + 0.30 * u_ridge + 0.25 * u_net
        # Map back to [0, 1]
        g_hat_cond = stats.norm.cdf(u_blend)
        return g_hat_cond

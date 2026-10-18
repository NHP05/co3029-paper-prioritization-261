"""Stage 2 Ranker: Hybrid Pointwise-Listwise Ranker (Asymmetric GBDT/Ridge + LambdaMART + ContextualPaperRankNet)."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.base_model import BaseModel
from src.utils.hardware import get_autocast_context
from src.utils.memory_manager import release_memory
from src.utils.system_env import detect_hardware, load_all_configs


class ContextualPaperRankNet(nn.Module):
    """
    Lightweight Multi-Task Neural Ranker:
    Residual MLP with LayerNorm, SiLU, Dropout & Cosine Prototype Attention,
    predicting both continuous relevance score s_hat and cumulative ordinal logits q_{>=2..5}.
    """

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25, n_prototypes: int = 8) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        # Learnable Cosine Prototype Attention bank
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, hidden_dim) * 0.1)
        self.proto_head = nn.Linear(n_prototypes, hidden_dim)

        self.score_head = nn.Linear(hidden_dim, 1)
        self.ordinal_head = nn.Linear(hidden_dim, 4)  # logits for y >= 2, 3, 4, 5

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(x)
        h = F.silu(h + self.res_block(h))

        h_norm = F.normalize(h, p=2, dim=-1)
        p_norm = F.normalize(self.prototypes, p=2, dim=-1)
        cos_sim = torch.mm(h_norm, p_norm.t())  # (B, n_prototypes)
        attn = F.softmax(cos_sim * 4.0, dim=-1)
        h_Contextual = h + 0.25 * self.proto_head(attn)

        s_raw = 1.0 + 4.0 * torch.sigmoid(self.score_head(h_Contextual).squeeze(-1))
        ord_logits = self.ordinal_head(h_Contextual)
        return s_raw, ord_logits


class Stage2Ranker(BaseModel):
    """
    Hybrid Pointwise-Pairwise-Listwise Ranker & Multi-Task Neural Network:
    - Branch 1: Asymmetric Exponential Pointwise Regressors (Ridge + LightGBM + HistGB) with w_i = w_dom * 2^(y_i - 1).
    - Branch 2: Listwise / Pairwise LambdaMART (LGBMRanker with objective='lambdarank', label_gain=[0,1,3,7,15]).
    - Branch 3: ContextualPaperRankNet trained with Composite Differentiable Ranking Loss (BCE-Focal + CORAL + ListNet).
    - Core Probability Auxiliary Booster head predicting P(y >= 4 | x) and P(y == 5 | x).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config or load_all_configs())
        s2_cfg = self.config.get("stage2_ranker", {})
        weights = s2_cfg.get("ensemble_weights", {})
        self.w_ridge: float = float(weights.get("ridge_sparse", 0.36))
        self.w_lgbm: float = float(weights.get("lgbm_regressor", 0.26))
        self.w_hgb: float = float(weights.get("hist_gb_regressor", 0.16))
        self.w_lambdamart: float = float(weights.get("lambdamart_ranker", 0.12))
        self.w_ranknet: float = float(weights.get("neural_ranknet", 0.10))

        exp_cfg = s2_cfg.get("exponential_weighting", {})
        self.exp_enabled: bool = bool(exp_cfg.get("enabled", True))
        self.exp_base: float = float(exp_cfg.get("base", 2.0))
        self.exp_blend_ratio: float = float(exp_cfg.get("blend_ratio", 0.45))

        core_cfg = s2_cfg.get("core_booster", {})
        self.alpha: float = float(core_cfg.get("default_alpha", 0.70))

        lm_cfg = s2_cfg.get("lambdamart", {})
        self.lambdamart_enabled: bool = bool(lm_cfg.get("enabled", True))

        nn_cfg = s2_cfg.get("neural_ranknet", {})
        self.ranknet_enabled: bool = bool(nn_cfg.get("enabled", True))
        self.nn_hidden_dim: int = int(nn_cfg.get("hidden_dim", 128))
        self.nn_dropout: float = float(nn_cfg.get("dropout", 0.25))
        self.nn_epochs: int = int(nn_cfg.get("epochs", 40))
        self.nn_batch_size: int = int(nn_cfg.get("batch_size", 128))
        self.nn_lr: float = float(nn_cfg.get("learning_rate", 0.0025))
        self.nn_wd: float = float(nn_cfg.get("weight_decay", 0.01))
        self.lambda_ord: float = float(nn_cfg.get("lambda_ord", 0.40))
        self.lambda_list: float = float(nn_cfg.get("lambda_list", 0.35))
        self.temp_gain: float = float(nn_cfg.get("temp_gain", 0.40))
        self.temp_score: float = float(nn_cfg.get("temp_score", 0.50))

        ridge_params = s2_cfg.get("ridge_regression", {})
        lgb_params = s2_cfg.get("lightgbm", {})
        hgb_params = s2_cfg.get("hist_gb", {})
        self.seed = int(lgb_params.get("random_state", 42))

        hw = detect_hardware()
        self.device: str = hw["device"]
        n_jobs = max(1, min(4, hw["num_workers"]))

        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.linear_col_indices_: list[int] = []

        # Branch 1: Standard and Exponentially-Weighted Ridge, LGBM, and HistGB heads
        base_alpha = float(ridge_params.get("alpha", 2.0))
        self.ridge_std = Ridge(alpha=base_alpha, random_state=self.seed)
        self.ridge_exp = Ridge(alpha=base_alpha * 1.4, random_state=self.seed)

        self.lgbm_std = LGBMRegressor(
            n_estimators=int(lgb_params.get("n_estimators", 320)),
            learning_rate=float(lgb_params.get("learning_rate", 0.025)),
            num_leaves=int(lgb_params.get("num_leaves", 15)),
            max_depth=int(lgb_params.get("max_depth", 4)),
            min_child_samples=int(lgb_params.get("min_child_samples", 25)),
            subsample=float(lgb_params.get("subsample", 0.85)),
            colsample_bytree=float(lgb_params.get("colsample_bytree", 0.75)),
            reg_alpha=float(lgb_params.get("reg_alpha", 1.5)),
            reg_lambda=float(lgb_params.get("reg_lambda", 5.0)),
            random_state=self.seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        self.lgbm_exp = LGBMRegressor(
            n_estimators=260,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=28,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=2.0,
            reg_lambda=8.0,
            random_state=self.seed,
            n_jobs=n_jobs,
            verbose=-1,
        )

        self.hgb_std = HistGradientBoostingRegressor(
            max_iter=int(hgb_params.get("max_iter", 240)),
            learning_rate=float(hgb_params.get("learning_rate", 0.03)),
            max_leaf_nodes=int(hgb_params.get("max_leaf_nodes", 15)),
            max_depth=int(hgb_params.get("max_depth", 4)),
            min_samples_leaf=int(hgb_params.get("min_samples_leaf", 25)),
            l2_regularization=float(hgb_params.get("l2_regularization", 5.0)),
            random_state=self.seed,
        )
        self.hgb_exp = HistGradientBoostingRegressor(
            max_iter=220,
            learning_rate=0.028,
            max_leaf_nodes=15,
            max_depth=4,
            min_samples_leaf=28,
            l2_regularization=8.0,
            random_state=self.seed,
        )

        # Branch 2: Listwise / Pairwise LambdaMART (LGBMRanker)
        self.lgbm_ranker = LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            label_gain=list(lm_cfg.get("label_gain", [0, 1, 2, 4, 8])),
            n_estimators=int(lm_cfg.get("n_estimators", 140)),
            learning_rate=float(lm_cfg.get("learning_rate", 0.02)),
            num_leaves=int(lm_cfg.get("num_leaves", 15)),
            max_depth=int(lm_cfg.get("max_depth", 4)),
            min_child_samples=int(lm_cfg.get("min_child_samples", 25)),
            subsample=float(lm_cfg.get("subsample", 0.85)),
            colsample_bytree=float(lm_cfg.get("colsample_bytree", 0.75)),
            reg_alpha=float(lm_cfg.get("reg_alpha", 2.0)),
            reg_lambda=float(lm_cfg.get("reg_lambda", 10.0)),
            random_state=self.seed,
            n_jobs=n_jobs,
            verbose=-1,
        )
        self.ranker_min_: float = 0.0
        self.ranker_max_: float = 1.0

        # Branch 3: ContextualPaperRankNet (PyTorch)
        self.ranknet_: ContextualPaperRankNet | None = None
        self.nn_col_indices_: list[int] = []

        # Core Probability Auxiliary Booster Heads: P(y >= 4 | x) and P(y == 5 | x)
        self.core_clf_lr = LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=self.seed
        )
        self.must_read_clf_lr = LogisticRegression(
            C=0.8, max_iter=1000, solver="lbfgs", random_state=self.seed
        )
        self.core_clf_lgb = LGBMClassifier(
            n_estimators=260,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=1.5,
            reg_lambda=5.0,
            random_state=self.seed,
            n_jobs=n_jobs,
            verbose=-1,
        )

    @staticmethod
    def compute_exponential_weights(y: np.ndarray, base: float = 2.0) -> np.ndarray:
        """Compute exponential sample weights w(y_i) = base^(y_i - 1)."""
        y_arr = np.asarray(y, dtype=np.float64)
        return np.power(base, y_arr - 1.0)

    def _prepare_matrices(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None,
        fit: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix | np.ndarray]:
        if fit:
            self.feature_names_ = list(X_tab.columns)
            self.linear_col_indices_ = [
                i
                for i, c in enumerate(self.feature_names_)
                if not c.startswith("sparse_oof_")
                and not c.startswith("emb_probe_")
                and not c.startswith("inter_")
            ]
            self.nn_col_indices_ = [
                i
                for i, c in enumerate(self.feature_names_)
                if not c.startswith("inter_")
            ]
            X_imp = self.imputer.fit_transform(X_tab.to_numpy(dtype=np.float32))
            X_scaled = self.scaler.fit_transform(X_imp)
        else:
            X_imp = self.imputer.transform(
                X_tab[self.feature_names_].to_numpy(dtype=np.float32)
            )
            X_scaled = self.scaler.transform(X_imp)

        lin_idx = self.linear_col_indices_ if self.linear_col_indices_ else list(range(X_scaled.shape[1]))
        nn_idx = self.nn_col_indices_ if self.nn_col_indices_ else list(range(X_scaled.shape[1]))
        X_scaled_clipped = np.clip(X_scaled[:, lin_idx], -4.5, 4.5) * 0.16
        if X_sparse is not None:
            X_linear = sparse.hstack(
                [X_sparse, sparse.csr_matrix(X_scaled_clipped)], format="csr"
            )
        else:
            X_linear = X_scaled
        return X_imp, np.clip(X_scaled[:, nn_idx], -5.0, 5.0).astype(np.float32), X_linear

    def _fit_lambdamart(
        self, X_tab_df: pd.DataFrame, y_int: np.ndarray, sample_weight: np.ndarray
    ) -> None:
        """Fit LGBMRanker using Sim-298-sized query groups (~250 samples per query group)."""
        n = len(y_int)
        y_zero_idx = np.clip(y_int - 1, 0, 4).astype(np.int32)
        group_size = 240
        groups: list[int] = []
        rem = n
        while rem > 0:
            g = min(group_size, rem)
            if rem - g < 40:
                g = rem
            groups.append(g)
            rem -= g

        self.lgbm_ranker.fit(
            X_tab_df,
            y_zero_idx,
            group=groups,
            sample_weight=sample_weight,
        )
        raw_pred = self.lgbm_ranker.predict(X_tab_df)
        self.ranker_min_ = float(np.percentile(raw_pred, 2))
        self.ranker_max_ = float(np.percentile(raw_pred, 98))

    def _fit_neural_ranknet(
        self, X_scaled: np.ndarray, y_cont: np.ndarray, domain_weights: np.ndarray
    ) -> None:
        """
        Train ContextualPaperRankNet with Composite Differentiable Ranking Loss:
          L(theta) = L_BCE-Focal(q_ge2, I_{y>=2}) + lambda_ord * sum_{k=2}^5 BCE(q_gek, I_{y>=k})
                     + lambda_list * L_ListNet(s_hat, g)
        """
        torch.manual_seed(self.seed)
        n_samples, in_dim = X_scaled.shape
        net = ContextualPaperRankNet(
            in_features=in_dim,
            hidden_dim=self.nn_hidden_dim,
            dropout=self.nn_dropout,
        ).to(self.device)
        net.train()

        optimizer = torch.optim.AdamW(
            net.parameters(), lr=self.nn_lr, weight_decay=self.nn_wd
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.nn_epochs
        )

        X_t = torch.from_numpy(X_scaled).to(self.device)
        y_t = torch.from_numpy(y_cont.astype(np.float32)).to(self.device)
        w_t = torch.from_numpy(domain_weights.astype(np.float32)).to(self.device)
        g_t = (y_t - 1.0) / 4.0

        ord_targets = torch.stack(
            [(y_t >= float(k)).float() for k in (2, 3, 4, 5)], dim=1
        )  # (N, 4)

        rng = np.random.default_rng(self.seed)
        bs = min(self.nn_batch_size, n_samples)

        for _ in range(self.nn_epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                if len(idx) < 8:
                    continue
                bx = X_t[idx]
                bg = g_t[idx]
                bw = w_t[idx]
                bord = ord_targets[idx]

                optimizer.zero_grad(set_to_none=True)
                with get_autocast_context(self.device, use_bfloat16=True):
                    s_pred, ord_logits = net(bx)

                    # 1. BCE-Focal loss on survival q_ge2
                    logit_ge2 = ord_logits[:, 0]
                    bce_ge2 = F.binary_cross_entropy_with_logits(
                        logit_ge2, bord[:, 0], reduction="none"
                    )
                    p_ge2 = torch.sigmoid(logit_ge2)
                    pt = bord[:, 0] * p_ge2 + (1.0 - bord[:, 0]) * (1.0 - p_ge2)
                    focal_ge2 = (((1.0 - pt) ** 1.5) * bce_ge2 * bw).mean()

                    # 2. CORAL Ordinal BCE loss across thresholds k in {2, 3, 4, 5}
                    ord_bce = (
                        F.binary_cross_entropy_with_logits(
                            ord_logits, bord, reduction="none"
                        ).mean(dim=1)
                        * bw
                    ).mean()

                    # 3. ListNet Softmax Cross-Entropy + Weighted SmoothL1 loss
                    target_dist = F.softmax(bg / self.temp_gain, dim=0)
                    pred_log_dist = F.log_softmax((s_pred - 1.0) / (4.0 * self.temp_score), dim=0)
                    listnet_loss = -torch.sum(target_dist * pred_log_dist)

                    exp_w = torch.pow(2.0, y_t[idx] - 1.0) * bw
                    reg_loss = (
                        F.smooth_l1_loss(s_pred, y_t[idx], reduction="none") * exp_w
                    ).mean() / 4.0

                    loss = (
                        focal_ge2
                        + self.lambda_ord * ord_bce
                        + self.lambda_list * listnet_loss
                        + 0.35 * reg_loss
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

        net.eval()
        self.ranknet_ = net
        del X_t, y_t, w_t, g_t, ord_targets

    def _predict_neural_ranknet(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.ranknet_ is None:
            return np.full(len(X_scaled), 2.5, dtype=np.float32)
        self.ranknet_.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(X_scaled).to(self.device)
            s_pred, ord_logits = self.ranknet_(X_t)
            ord_probs = torch.sigmoid(ord_logits)
            s_ord = 1.0 + ord_probs.sum(dim=1)
            s_comb = (0.55 * s_pred + 0.45 * s_ord).cpu().numpy()
            del X_t, s_pred, ord_logits, ord_probs
        return np.clip(s_comb, 1.0, 5.0).astype(np.float32)

    def fit(
        self,
        X_tab: pd.DataFrame,
        y: np.ndarray,
        X_sparse: sparse.csr_matrix | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> "Stage2Ranker":
        """Fit pointwise, listwise LambdaMART, ContextualPaperRankNet, and core booster heads."""
        y_cont = np.asarray(y, dtype=np.float64)
        y_core = (y_cont >= 4.0).astype(int)
        y_eq5 = (y_cont >= 5.0).astype(int)

        w_dom = (
            np.ones_like(y_cont)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        exp_weights = (
            w_dom * self.compute_exponential_weights(y_cont, self.exp_base)
            if self.exp_enabled
            else w_dom
        )

        X_imp, X_scaled, X_linear = self._prepare_matrices(X_tab, X_sparse, fit=True)
        X_tab_df = pd.DataFrame(X_imp, columns=self.feature_names_)

        # Branch 1: Pointwise Regressors
        self.ridge_std.fit(X_linear, y_cont, sample_weight=w_dom)
        self.ridge_exp.fit(X_linear, y_cont, sample_weight=exp_weights)

        self.lgbm_std.fit(X_tab_df, y_cont, sample_weight=w_dom)
        self.lgbm_exp.fit(X_tab_df, y_cont, sample_weight=exp_weights)

        self.hgb_std.fit(X_imp, y_cont, sample_weight=w_dom)
        self.hgb_exp.fit(X_imp, y_cont, sample_weight=exp_weights)

        # Branch 2: Listwise LambdaMART
        if self.lambdamart_enabled and len(np.unique(y_cont)) >= 2:
            self._fit_lambdamart(X_tab_df, y_cont.astype(np.int32), w_dom)

        # Branch 3: Multi-Task Neural RankNet
        if self.ranknet_enabled and len(np.unique(y_cont)) >= 2:
            self._fit_neural_ranknet(X_scaled, y_cont, w_dom)

        # Core Probability Auxiliary Booster Heads
        if len(np.unique(y_core)) >= 2:
            self.core_clf_lr.fit(X_linear, y_core, sample_weight=w_dom)
            self.core_clf_lgb.fit(X_tab_df, y_core, sample_weight=w_dom)
        if len(np.unique(y_eq5)) >= 2:
            self.must_read_clf_lr.fit(X_linear, y_eq5, sample_weight=w_dom)

        self.is_fitted = True
        return self

    def predict_components(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (s_reg, p_core) combining Pointwise, LambdaMART, and ContextualPaperRankNet."""
        if not self.is_fitted:
            raise RuntimeError("Stage2Ranker must be fitted before predict_components.")
        X_imp, X_scaled, X_linear = self._prepare_matrices(X_tab, X_sparse, fit=False)
        X_tab_df = pd.DataFrame(X_imp, columns=self.feature_names_)

        b = self.exp_blend_ratio
        s_ridge = np.clip(
            (1.0 - b) * self.ridge_std.predict(X_linear) + b * self.ridge_exp.predict(X_linear),
            1.0,
            5.5,
        )
        s_lgb = np.clip(
            0.65 * self.lgbm_std.predict(X_tab_df) + 0.35 * self.lgbm_exp.predict(X_tab_df),
            1.0,
            5.5,
        )
        s_hgb = np.clip(
            0.65 * self.hgb_std.predict(X_imp) + 0.35 * self.hgb_exp.predict(X_imp),
            1.0,
            5.5,
        )

        # LambdaMART listwise score mapped into [1.0, 5.0]
        if self.lambdamart_enabled:
            raw_lm = self.lgbm_ranker.predict(X_tab_df)
            denom = max(self.ranker_max_ - self.ranker_min_, 1e-6)
            s_lm = 1.0 + 4.0 * np.clip((raw_lm - self.ranker_min_) / denom, 0.0, 1.0)
            w_lm = self.w_lambdamart
        else:
            s_lm = np.zeros_like(s_ridge)
            w_lm = 0.0

        # ContextualPaperRankNet neural score in [1.0, 5.0]
        if self.ranknet_enabled and self.ranknet_ is not None:
            s_nn = self._predict_neural_ranknet(X_scaled)
            w_nn = self.w_ranknet
        else:
            s_nn = np.zeros_like(s_ridge)
            w_nn = 0.0

        w_sum = self.w_ridge + self.w_lgbm + self.w_hgb + w_lm + w_nn
        s_reg = (
            self.w_ridge * s_ridge
            + self.w_lgbm * s_lgb
            + self.w_hgb * s_hgb
            + w_lm * s_lm
            + w_nn * s_nn
        ) / max(w_sum, 1e-8)

        p_ge4_lr = self.core_clf_lr.predict_proba(X_linear)[:, 1]
        p_eq5_lr = self.must_read_clf_lr.predict_proba(X_linear)[:, 1]
        p_ge4_lgb = self.core_clf_lgb.predict_proba(X_tab_df)[:, 1]
        p_core = (0.45 * p_ge4_lr + 0.35 * p_ge4_lgb + 0.20 * p_eq5_lr).astype(np.float32)

        return s_reg.astype(np.float32), p_core

    def predict(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> np.ndarray:
        """Predict final ranking score s_final(x) mapped into [1.0, 5.0]."""
        s_reg, p_core = self.predict_components(X_tab, X_sparse)
        s_raw = 1.0 + 4.0 * (s_reg - 1.0 + self.alpha * p_core) / (4.0 + max(self.alpha, 0.0))
        return np.clip(s_raw, 1.0, 5.0).astype(np.float32)

    def get_feature_importance(self) -> pd.DataFrame:
        """Return average LightGBM regressor + LambdaMART feature importances sorted descending."""
        if not self.is_fitted:
            raise RuntimeError("Stage2Ranker must be fitted first.")
        imp = (
            0.40 * self.lgbm_std.feature_importances_
            + 0.40 * self.lgbm_exp.feature_importances_
            + 0.20 * self.lgbm_ranker.feature_importances_
        )
        df_imp = pd.DataFrame(
            {"feature": self.feature_names_, "importance": imp}
        ).sort_values("importance", ascending=False)
        return df_imp.reset_index(drop=True)

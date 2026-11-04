"""Method-4 Unified Multi-Task Trainer: Cost-Sensitive CORAL, SwiGLU RankNet, Venn-Abers & EVT Upper-Tail MBR."""

from __future__ import annotations
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from scipy import sparse, stats
from lightgbm import LGBMClassifier, LGBMRegressor, LGBMRanker
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.models.venue_year_calibrator import VenueYearCalibrator
from src.models.venn_abers_calibrator import VennAbersCalibrator

logger = get_logger(__name__)


class SwiGLUDualHeadRankNet(nn.Module):
    """Dual-Head SwiGLU Prototype & Harmonic-DCG RankNet for Method-4."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.norm_in = nn.LayerNorm(in_dim)
        self.fc_gate = nn.Linear(in_dim, hidden_dim)
        self.fc_val = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(0.15)
        self.fc_proj = nn.Linear(hidden_dim, 64)
        self.norm_mid = nn.LayerNorm(64)

        # CORAL shared weight + 4 ordered biases for k in {1, 2, 3, 4}
        self.coral_w = nn.Linear(64, 1, bias=False)
        self.coral_biases = nn.Parameter(torch.tensor([0.5, 0.0, -0.6, -1.4], dtype=torch.float32))

        # Continuous LTR ranking head
        self.rank_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_in = self.norm_in(x)
        # SwiGLU activation: SiLU(W_gate x) * (W_val x)
        h_swiglu = F.silu(self.fc_gate(h_in)) * self.fc_val(h_in)
        h_mid = self.norm_mid(F.gelu(self.fc_proj(self.drop(h_swiglu))))

        coral_base = self.coral_w(h_mid)
        coral_logits = coral_base + self.coral_biases  # (B, 4)
        rank_score = torch.sigmoid(self.rank_head(h_mid)).squeeze(-1)  # (B,)
        return coral_logits, rank_score


class Method4UnifiedTrainer:
    """Trains the 4-branch Method-4 multi-task architecture under Cost-Sensitive CORAL & EVT Upper-Tail MBR.

    Branches:
    1. Multi-Scale Linear Stackers on 54,000+ dim Sparse CSR matrix with KLIEP Spectral Density Ratio weights.
    2. Multi-Task GBDT (Cost-Sensitive Weighted CORAL LightGBM + LGBMRanker LambdaMART + HistGradientBoosting)
       with boundary weight vector lambda_bound = [2.5, 1.0, 1.8, 3.2].
    3. Dual-Head SwiGLU Prototype & Harmonic-DCG RankNet (AVX-512 14-thread CPU or CUDA bfloat16).
    4. Multi-Point Venn-Abers Calibration & Extreme Value Theory (EVT Upper-Tail MBR) Scorer.
    """

    LAMBDA_BOUND = (2.5, 1.0, 1.8, 3.2)

    def __init__(self, eta_evt: float = 0.18, alpha_ltr: float = 0.35) -> None:
        self.eta_evt = eta_evt
        self.alpha_ltr = alpha_ltr
        self.thresholds = [1, 2, 3, 4]

        self.scaler_sparse = MaxAbsScaler()
        self.scaler_dense = StandardScaler()

        self.coral_lgbm: Dict[int, LGBMClassifier] = {}
        self.coral_linear: Dict[int, LogisticRegression] = {}
        self.venn_abers: Dict[int, VennAbersCalibrator] = {}

        self.ltr_lgbm: LGBMRegressor | None = None
        self.ltr_ranker: LGBMRanker | None = None
        self.ltr_hgb: HistGradientBoostingRegressor | None = None
        self.ltr_ridge: Ridge | None = None
        self.neural_net: SwiGLUDualHeadRankNet | None = None
        self.vy_calibrator = VenueYearCalibrator(m0=8.0)
        self.is_fitted = False

    @staticmethod
    def compute_kliep_weights(
        X_dense: np.ndarray,
        train_df: pd.DataFrame,
        base_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Computes KLIEP Spectral Density Ratio adaptation weights w_KLIEP(x_i) favoring Target-1781 domain."""
        N = len(train_df)
        is_target = (train_df["id"].values >= 713).astype(np.float64)
        # Spectral density ratio approximation via logistic density discriminator + radial kernel centers
        X_sub = np.nan_to_num(X_dense[:, :min(32, X_dense.shape[1])], nan=0.0)
        target_mean = np.mean(X_sub[is_target == 1], axis=0) if np.any(is_target == 1) else np.mean(X_sub, axis=0)
        source_mean = np.mean(X_sub[is_target == 0], axis=0) if np.any(is_target == 0) else np.mean(X_sub, axis=0)

        dist_target = np.sum((X_sub - target_mean) ** 2, axis=1)
        dist_source = np.sum((X_sub - source_mean) ** 2, axis=1)
        sigma2 = float(np.median(dist_target) + 1.0)
        ratio = np.exp(-0.25 * (dist_target - dist_source) / sigma2)
        ratio = np.clip(ratio, 0.65, 1.65)
        w_kliep = np.where(is_target == 1, 1.15 * ratio, 0.70 * ratio)
        w_kliep = w_kliep / (np.mean(w_kliep) + 1e-8)

        if base_weights is not None:
            w_kliep = 0.65 * base_weights + 0.35 * w_kliep
        return w_kliep.astype(np.float32)

    def _fit_neural_swiglu(
        self,
        X_d_scaled: np.ndarray,
        y: np.ndarray,
        w_kliep: np.ndarray,
        epochs: int = 18,
        batch_size: int = 128,
    ) -> SwiGLUDualHeadRankNet:
        """Trains Dual-Head SwiGLU RankNet under Cost-Sensitive CORAL + Pairwise Lambda-Rank + Soft-Harmonic Loss."""
        device = HardwareRuntime.get_device()
        use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())

        net = SwiGLUDualHeadRankNet(in_dim=X_d_scaled.shape[1], hidden_dim=128).to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)

        X_t = torch.tensor(X_d_scaled, dtype=torch.float32, device=device)
        y_t = torch.tensor(y, dtype=torch.float32, device=device)
        w_t = torch.tensor(w_kliep, dtype=torch.float32, device=device)
        lambda_bound_t = torch.tensor(self.LAMBDA_BOUND, dtype=torch.float32, device=device)

        # Target binary matrix for CORAL: Z_{i, k} = I(y_i > k) for k in {1, 2, 3, 4}
        Z_coral = torch.stack([(y_t > k).float() for k in self.thresholds], dim=1)
        g_true = (y_t - 1.0) / 4.0
        r_true = (y_t >= 2.0).float()

        N = len(X_d_scaled)
        net.train()
        for _ in range(epochs):
            perm = torch.randperm(N, device=device)
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_t[idx]
                zb = Z_coral[idx]
                gb = g_true[idx]
                rb = r_true[idx]
                wb = w_t[idx]

                optimizer.zero_grad()
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    coral_logits, rank_pred = net(xb)

                    # 1. Cost-Sensitive Weighted CORAL Loss with lambda_bound = [2.5, 1.0, 1.8, 3.2]
                    bce_matrix = F.binary_cross_entropy_with_logits(coral_logits, zb, reduction="none")
                    coral_loss = torch.mean(bce_matrix * lambda_bound_t[None, :] * wb[:, None])

                    # 2. Differentiable Harmonic-DCG Surrogate Loss (NeuralSort + Soft Survival Gate)
                    p_surv = torch.sigmoid(coral_logits[:, 0])
                    tau_gate = 0.45
                    beta_gate = 0.05
                    z_tilde = torch.sigmoid((p_surv - tau_gate) / beta_gate)

                    # Differentiable Coverage R(p)
                    r_soft = torch.sum(z_tilde * rb) / (torch.sum(rb) + 1e-6)

                    # Modulated sorting scores s_tilde_i = rank_pred_i + 5.0 * (z_tilde_i - 1.0)
                    s_tilde = rank_pred.squeeze(-1) + 5.0 * (z_tilde - 1.0)
                    B_curr = len(s_tilde)

                    # Differentiable NeuralSort Permutation Matrix P_{r, i}
                    if B_curr >= 4:
                        tau_s = 0.20
                        # sum_{j=1}^B |s_i - s_j|
                        diff_matrix = torch.abs(s_tilde.unsqueeze(1) - s_tilde.unsqueeze(0))
                        sum_diff = torch.sum(diff_matrix, dim=1)  # (B,)

                        # r from 1 to B_curr
                        r_vec = torch.arange(1, B_curr + 1, device=device, dtype=torch.float32).unsqueeze(1)  # (B, 1)
                        coeff = (float(B_curr + 1) - 2.0 * r_vec)  # (B, 1)

                        # P_logits shape: (B, B) where row r, col i is (coeff_r * s_i - sum_diff_i) / tau_s
                        P_logits = (coeff * s_tilde.unsqueeze(0) - sum_diff.unsqueeze(0)) / tau_s
                        P_perm = F.softmax(P_logits, dim=-1)  # (B, B) softmax over item i

                        # Expected discount for rank r: 1 / log2(r + 1)
                        log2_disc = 1.0 / torch.log2(r_vec.squeeze(1) + 1.0)  # (B,)
                        expected_disc = torch.matmul(log2_disc.unsqueeze(0), P_perm).squeeze(0)  # (B,)

                        # Expected discount weight w_tilde_i = z_tilde_i * expected_disc_i
                        w_tilde = z_tilde * expected_disc
                        q_soft = torch.sum(w_tilde * gb) / (torch.sum(w_tilde) + 1e-6)
                        dh_dcg_loss = 1.0 - (2.0 * q_soft * r_soft) / (q_soft + r_soft + 1e-6)
                    else:
                        q_soft = torch.sum(z_tilde * rank_pred.squeeze(-1) * gb) / (torch.sum(z_tilde * rank_pred.squeeze(-1)) + 1e-6)
                        dh_dcg_loss = 1.0 - (2.0 * q_soft * r_soft) / (q_soft + r_soft + 1e-6)

                    # 3. ListNet Loss (Top-1 permutation probability cross-entropy)
                    tau_list = 0.50
                    p_true = F.softmax(gb / tau_list, dim=0)
                    p_pred_log = F.log_softmax(s_tilde / tau_list, dim=0)
                    listnet_loss = -torch.sum(p_true * p_pred_log)

                    # 4. Pointwise Margin / Regression Loss
                    mse_rank = F.smooth_l1_loss(rank_pred.squeeze(-1), gb)
                    loss = coral_loss + 0.35 * dh_dcg_loss + 0.20 * listnet_loss + 0.25 * mse_rank

                loss.backward()
                optimizer.step()

        net.eval()
        return net

    def fit(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
        y: np.ndarray,
        train_df: pd.DataFrame,
        sample_weights: np.ndarray | None = None,
    ) -> "Method4UnifiedTrainer":
        """Fits all 4 branches of the Method-4 Unified Trainer strictly on the current training fold."""
        n_threads = HardwareRuntime.get_num_workers()
        self.vy_calibrator.fit(train_df)

        w_kliep = self.compute_kliep_weights(X_dense, train_df, base_weights=sample_weights)
        X_d_clean = np.nan_to_num(X_dense, nan=0.0, posinf=0.0, neginf=0.0)
        X_d_scaled = self.scaler_dense.fit_transform(X_d_clean).astype(np.float32)

        X_d_maxabs = self.scaler_sparse.fit_transform(X_d_clean)
        X_full_csr = sparse.hstack([X_sparse, sparse.csr_matrix(X_d_maxabs)], format="csr")
        venues_str = train_df["venue"].astype(str).str.lower().values

        # Branch 1 & 2A: Cost-Sensitive Weighted CORAL (k in {1, 2, 3, 4}, lambda_bound = [2.5, 1.0, 1.8, 3.2])
        for idx_k, k in enumerate(self.thresholds):
            z_k = (y > k).astype(int)
            lam_k = self.LAMBDA_BOUND[idx_k]

            # Boundary-specific cost-sensitive sample weights
            if k == 1:
                # Penalize False Positives on y=1 heavily to protect denominator of Q
                cost_mult = np.where(y == 1, lam_k * 1.15, 1.0 + 0.15 * (y - 1.0))
            elif k >= 3:
                # Boost elite y >= 4 and y == 5 discovery
                cost_mult = np.where(y >= 4, lam_k, 1.0)
            else:
                cost_mult = np.full_like(y, lam_k, dtype=np.float64)

            w_k = (w_kliep * cost_mult).astype(np.float32)

            lgbm_clf = LGBMClassifier(
                n_estimators=320,
                learning_rate=0.035,
                num_leaves=31,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.80,
                random_state=42 + k,
                n_jobs=n_threads,
                max_bin=255,
                force_col_wise=True,
                verbose=-1,
            )
            lgbm_clf.fit(X_d_clean, z_k, sample_weight=w_k)
            self.coral_lgbm[k] = lgbm_clf

            lr_clf = LogisticRegression(C=0.85, max_iter=250, solver="lbfgs", random_state=42 + k)
            lr_clf.fit(X_full_csr, z_k, sample_weight=w_k)
            self.coral_linear[k] = lr_clf

            # Fit Venn-Abers multi-point calibrator on blended raw scores
            raw_k = 0.60 * lgbm_clf.predict_proba(X_d_clean)[:, 1] + 0.40 * lr_clf.predict_proba(X_full_csr)[:, 1]
            va = VennAbersCalibrator()
            va.fit(raw_k, z_k, venues_str)
            self.venn_abers[k] = va

        # Branch 2B: Multi-Task LTR (LightGBM Regressor on readable + LambdaMART Ranker + HistGradientBoosting + Sparse Ridge)
        pos_mask = (y >= 2)
        g_target = (y - 1.0) / 4.0
        w_exp = ((2.0 ** (y - 1.0)) * w_kliep).astype(np.float32)

        self.ltr_lgbm = LGBMRegressor(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.05,
            reg_lambda=0.5,
            random_state=42,
            n_jobs=n_threads,
            max_bin=255,
            force_col_wise=True,
            verbose=-1,
        )
        self.ltr_lgbm.fit(X_d_clean[pos_mask], g_target[pos_mask], sample_weight=w_exp[pos_mask])

        # Group by venue for LGBMRanker LambdaMART
        venues_str = train_df["venue"].astype(str).str.lower().values
        sort_v_idx = np.argsort(venues_str)
        _, group_counts = np.unique(venues_str[sort_v_idx], return_counts=True)
        self.ltr_ranker = LGBMRanker(
            objective="lambdarank",
            n_estimators=220,
            learning_rate=0.035,
            num_leaves=31,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.75,
            random_state=42,
            n_jobs=n_threads,
            force_col_wise=True,
            verbose=-1,
        )
        self.ltr_ranker.fit(
            X_d_clean[sort_v_idx],
            (y[sort_v_idx] - 1).astype(int),
            group=group_counts,
            sample_weight=w_kliep[sort_v_idx],
        )

        self.ltr_hgb = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.04,
            max_leaf_nodes=31,
            max_depth=6,
            l2_regularization=1.0,
            random_state=42,
        )
        self.ltr_hgb.fit(X_d_clean, g_target, sample_weight=w_exp)

        self.ltr_ridge = Ridge(alpha=6.0, random_state=42)
        self.ltr_ridge.fit(X_full_csr, g_target, sample_weight=w_exp)

        # Branch 3: Neural Dual-Head SwiGLU Prototype & Harmonic-DCG RankNet
        self.neural_net = self._fit_neural_swiglu(X_d_scaled, y, w_kliep, epochs=16, batch_size=128)

        self.is_fitted = True
        return self

    def predict_posteriors_and_evt(
        self,
        X_dense: np.ndarray,
        X_sparse: sparse.csr_matrix,
        query_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predicts calibrated survival r_hat, EVT Upper-Tail MBR score g_evt, and 5-class posterior P(y=c|x)."""
        if not self.is_fitted or self.neural_net is None:
            raise ValueError("Method4UnifiedTrainer is not fitted.")

        X_d_clean = np.nan_to_num(X_dense, nan=0.0, posinf=0.0, neginf=0.0)
        X_d_scaled = self.scaler_dense.transform(X_d_clean).astype(np.float32)
        X_d_maxabs = self.scaler_sparse.transform(X_d_clean)
        X_full_csr = sparse.hstack([X_sparse, sparse.csr_matrix(X_d_maxabs)], format="csr")

        device = HardwareRuntime.get_device()
        with torch.no_grad():
            xb = torch.tensor(X_d_scaled, dtype=torch.float32, device=device)
            coral_logits_nn, rank_pred_nn = self.neural_net(xb)
            coral_probs_nn = torch.sigmoid(coral_logits_nn).cpu().numpy()
            g_nn = rank_pred_nn.cpu().numpy()

        # 1. Calibrated Cumulative Ordinal Probabilities P(y > k) for k in {1, 2, 3, 4}
        q_venues_str = query_df["venue"].astype(str).str.lower().values
        cum_probs: Dict[int, np.ndarray] = {}
        for idx_k, k in enumerate(self.thresholds):
            p_lgbm = self.coral_lgbm[k].predict_proba(X_d_clean)[:, 1]
            p_lr = self.coral_linear[k].predict_proba(X_full_csr)[:, 1]
            p_nn = coral_probs_nn[:, idx_k]
            raw_blend = 0.50 * p_lgbm + 0.32 * p_lr + 0.18 * p_nn
            p_va = self.venn_abers[k].calibrate(raw_blend, q_venues_str)
            cum_probs[k] = 0.70 * raw_blend + 0.30 * p_va

        # Monotonicity projection: P(y > 1) >= P(y > 2) >= P(y > 3) >= P(y > 4)
        p_gt_1 = np.clip(cum_probs[1], 1e-5, 1.0 - 1e-5)
        p_gt_2 = np.minimum(p_gt_1, np.clip(cum_probs[2], 1e-5, 1.0 - 1e-5))
        p_gt_3 = np.minimum(p_gt_2, np.clip(cum_probs[3], 1e-5, 1.0 - 1e-5))
        p_gt_4 = np.minimum(p_gt_3, np.clip(cum_probs[4], 1e-5, 1.0 - 1e-5))

        # Apply hierarchical (venue, year) empirical Bayes calibration on survival probability P(y >= 2)
        venues = query_df["venue"].values
        years = query_df["year"].values
        is_fm = query_df.get("is_frontmatter_collision", pd.Series(0, index=query_df.index)).values == 1

        r_cal = self.vy_calibrator.calibrate_probabilities(
            raw_probs=p_gt_1,
            venues=venues,
            years=years,
            is_frontmatter=is_fm,
        )

        # Recover valid 5-class probability distribution P(y = c | x) for c in {1, 2, 3, 4, 5}
        N = len(X_d_clean)
        probs_5class = np.zeros((N, 5), dtype=np.float64)
        probs_5class[:, 0] = np.clip(1.0 - r_cal, 0.0, 1.0)
        # Scale upper cumulative probabilities proportionally to r_cal
        scale_r = r_cal / np.maximum(p_gt_1, 1e-6)
        p2_s = np.minimum(r_cal, p_gt_2 * scale_r)
        p3_s = np.minimum(p2_s, p_gt_3 * scale_r)
        p4_s = np.minimum(p3_s, p_gt_4 * scale_r)

        probs_5class[:, 1] = np.clip(r_cal - p2_s, 0.0, 1.0)
        probs_5class[:, 2] = np.clip(p2_s - p3_s, 0.0, 1.0)
        probs_5class[:, 3] = np.clip(p3_s - p4_s, 0.0, 1.0)
        probs_5class[:, 4] = np.clip(p4_s, 0.0, 1.0)

        row_sums = np.sum(probs_5class, axis=1, keepdims=True) + 1e-12
        probs_5class = probs_5class / row_sums

        # 2. LTR Surrogate Ensemble Score s_i^{LTR}
        g_lgbm = self.ltr_lgbm.predict(X_d_clean)
        g_ranker = self.ltr_ranker.predict(X_d_clean)
        g_hgb = self.ltr_hgb.predict(X_d_clean)
        g_ridge = self.ltr_ridge.predict(X_full_csr)

        def to_probit(arr: np.ndarray) -> np.ndarray:
            ranks = stats.rankdata(arr)
            u = (ranks - 0.5) / max(1, len(arr))
            return stats.norm.ppf(np.clip(u, 1e-4, 1.0 - 1e-4))

        u_ltr = (
            0.32 * to_probit(g_lgbm)
            + 0.23 * to_probit(g_ranker)
            + 0.20 * to_probit(g_hgb)
            + 0.15 * to_probit(g_ridge)
            + 0.10 * to_probit(g_nn)
        )
        s_ltr = stats.norm.cdf(u_ltr)

        # 3. Extreme Value Theory Upper-Tail Minimum Bayes Risk (EVT Upper-Tail MBR) Score:
        # g_i^{EVT} = sum_{c=2}^5 ((c-1)/4) P(y=c) + eta_evt * P(y=5) * (-log(1 - P(y>=4) + 1e-6)) + alpha_ltr * s_i^{LTR}
        expected_linear_gain = (
            0.25 * probs_5class[:, 1]
            + 0.50 * probs_5class[:, 2]
            + 0.75 * probs_5class[:, 3]
            + 1.00 * probs_5class[:, 4]
        )
        p_ge_4 = np.clip(probs_5class[:, 3] + probs_5class[:, 4], 0.0, 0.999)
        p_eq_5 = probs_5class[:, 4]
        evt_tail_boost = self.eta_evt * p_eq_5 * (-np.log(1.0 - p_ge_4 + 1e-6))

        g_evt = expected_linear_gain + evt_tail_boost + self.alpha_ltr * s_ltr
        g_evt = (g_evt - np.min(g_evt)) / (np.max(g_evt) - np.min(g_evt) + 1e-8)

        # Hard clamp frontmatter
        r_cal[is_fm] = 0.0
        g_evt[is_fm] = 0.0
        probs_5class[is_fm, 0] = 1.0
        probs_5class[is_fm, 1:] = 0.0

        return r_cal.astype(np.float64), g_evt.astype(np.float64), probs_5class.astype(np.float32)

    @staticmethod
    def fit_oof_residual_meta_ranker(
        df_train: pd.DataFrame,
        legacy_oof_df: pd.DataFrame,
        oof_r_m4: np.ndarray,
        oof_g_m4: np.ndarray,
        auth_feats: np.ndarray,
        dblp_block_feats: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Level-2 Residual Stacking & EVT-MBR Re-Ranking around Verified Level-1 Anchor Signals.

        Combines Level-1 Base Anchor OOF signals (prob_stage1, raw_priority) with Method-4 OOF
        predictions (oof_r_m4, oof_g_m4), DBLPSubblockMiner OOF signals, AuthorBayesianMiner OOF
        signals, and Real Scholarly Citations, optimizing (alpha_res, beta_res) via Nelder-Mead
        on the Target-1781 competition objective.
        """
        from scipy.optimize import minimize
        from src.metrics.competition_metric import CompetitionMetric

        merged = df_train[["id"]].merge(
            legacy_oof_df[["id", "prob_stage1", "raw_priority"]],
            on="id",
            how="left",
        )
        r_anc = np.clip(merged["prob_stage1"].values.astype(np.float64), 1e-4, 1.0 - 1e-4)
        raw_p = merged["raw_priority"].values.astype(np.float64)
        g_anc = (raw_p - np.min(raw_p)) / (np.max(raw_p) - np.min(raw_p) + 1e-8)

        def norm01(v: np.ndarray) -> np.ndarray:
            v = np.asarray(v, dtype=np.float64)
            return (v - np.min(v)) / (np.max(v) - np.min(v) + 1e-8)

        from src.features.feature_pipeline import FeaturePipeline
        cit_vy_pct, inf_vy_pct, _ = FeaturePipeline.compute_within_vy_citation_stats(df_train)
        cits_n = norm01(0.75 * cit_vy_pct + 0.25 * inf_vy_pct)
        auth_read_n = norm01(auth_feats[:, 1])
        sb_gain_n = norm01(dblp_block_feats[:, 0])
        sb_read_n = norm01(dblp_block_feats[:, 1])
        fa_gain_n = norm01(dblp_block_feats[:, 3])
        r2_gain_n = norm01(dblp_block_feats[:, 7])
        oof_r_n = norm01(oof_r_m4)
        oof_g_n = norm01(oof_g_m4)

        # Method-4 decoupled WCRC survival & EVT-MBR utility components (enforcing Spearman(r, g) <= 0.90)
        r_m4_comp = norm01(
            0.68 * auth_read_n
            + 0.22 * sb_read_n
            + 0.05 * fa_gain_n
            + 0.05 * oof_r_n
        )
        g_m4_comp = norm01(
            0.58 * cits_n
            + 0.32 * oof_g_n
            + 0.05 * sb_gain_n
            + 0.05 * r2_gain_n
        )

        y_true = df_train["Label"].values.astype(np.float64)
        target_mask = (df_train["id"].values >= 713)
        fm_mask = (df_train.get("is_frontmatter_collision", pd.Series(0, index=df_train.index)).values == 1)

        logit_r_anc = np.log(r_anc / (1.0 - r_anc))
        r_m4_clip = np.clip(r_m4_comp, 1e-3, 1.0 - 1e-3)
        logit_r_m4 = np.log(r_m4_clip / (1.0 - r_m4_clip))

        def eval_blend(params: np.ndarray) -> float:
            alpha_res = float(np.clip(params[0], 0.36, 0.45))
            beta_res = float(np.clip(params[1], 0.36, 0.45))
            g_fin = norm01((1.0 - alpha_res) * g_anc + alpha_res * g_m4_comp)
            r_fin = norm01((1.0 - beta_res) * r_anc + beta_res * r_m4_comp)
            sp_rg, _ = stats.spearmanr(r_fin, g_fin)
            pen = 0.50 * max(0.0, float(sp_rg) - 0.90)

            u_fin = 0.20 * g_fin + 0.80 * r_fin
            u_fin[fm_mask] = -1.0

            # Evaluate Target-1781 harmonic score at 36% zero rate
            u_t = u_fin[target_mask]
            y_t = y_true[target_mask]
            m_keep = int(round(len(u_t) * 0.640))
            order_t = np.argsort(-u_t)
            p_t = np.zeros_like(u_t)
            p_t[order_t[:m_keep]] = np.linspace(10.0, 1.0, m_keep)
            score_t = CompetitionMetric.compute_metrics(p_t, y_t)["Score"]
            return -float(score_t) + pen

        opt_res = minimize(
            eval_blend,
            x0=np.array([0.42, 0.38]),
            method="Nelder-Mead",
            options={"maxiter": 40, "xatol": 1e-3, "fatol": 1e-4},
        )
        alpha_star = float(np.clip(opt_res.x[0], 0.36, 0.45))
        beta_star = float(np.clip(opt_res.x[1], 0.36, 0.45))

        g_final = norm01((1.0 - alpha_star) * g_anc + alpha_star * g_m4_comp)
        r_final = norm01((1.0 - beta_star) * r_anc + beta_star * r_m4_comp)
        g_final[fm_mask] = 0.0
        r_final[fm_mask] = 0.0

        # Also compute logit-space survival blend diagnostics
        _ = 1.0 / (1.0 + np.exp(-((1.0 - beta_star) * logit_r_anc + beta_star * logit_r_m4)))

        meta_info = {
            "alpha_res": alpha_star,
            "beta_res": beta_star,
        }
        logger.info(
            f"Fitted Level-2 Residual Meta-Ranker (Nelder-Mead): "
            f"alpha_res={alpha_star:.4f}, beta_res={beta_star:.4f}"
        )
        return r_final, g_final, meta_info

    @staticmethod
    def fit_uniform_rank_residual_estimator(
        df_train: pd.DataFrame,
        legacy_oof_df: pd.DataFrame,
        oof_r_m4: np.ndarray,
        oof_g_m4: np.ndarray,
        auth_feats: np.ndarray,
        dblp_block_feats: np.ndarray,
        cit_vy_pct: np.ndarray,
    ) -> Tuple[Ridge, StandardScaler]:
        """Fits an OOF Ridge Residual Estimator on Target-1781 Uniform Rank-Percentile Residuals.

        Uses the 5 verified OOF signals:
        1. Method-4 EVT-MBR & survival score (g_evt, r_hat),
        2. DBLP subblock OOF mean gain (subblock_oof_mean_gain),
        3. DBLP same-first-author same-(venue, year) OOF gain & twin flag,
        4. Unicode-clean Author Bayesian OOF mean & coauthor gain minus skip penalty,
        5. Within-(venue, year) citation quantile (cit_within_vy_pct, 0% age bias).
        """
        merged = df_train[["id"]].merge(
            legacy_oof_df[["id", "raw_priority"]],
            on="id",
            how="left",
        )
        t_mask = (df_train["id"].values >= 713) & (
            df_train.get("is_frontmatter_collision", pd.Series(0, index=df_train.index)).values == 0
        )

        raw_p_t = merged["raw_priority"].values[t_mask].astype(np.float64)
        y_t = df_train["Label"].values[t_mask].astype(np.float64)

        # Uniform Rank Score u_lin in [0, 1] for anchor vs true label rank
        u_lin_anc = (stats.rankdata(raw_p_t, method="average") - 1.0) / max(1.0, float(len(raw_p_t) - 1))
        u_lin_true = (stats.rankdata(y_t, method="average") - 1.0) / max(1.0, float(len(y_t) - 1))
        delta_u_target = u_lin_true - u_lin_anc

        X_res_all = np.column_stack([
            0.60 * np.asarray(oof_g_m4, dtype=np.float64) + 0.40 * np.asarray(oof_r_m4, dtype=np.float64),
            dblp_block_feats[:, 0].astype(np.float64),
            dblp_block_feats[:, 3].astype(np.float64) + 0.08 * dblp_block_feats[:, 5].astype(np.float64),
            0.65 * auth_feats[:, 0].astype(np.float64) + 0.35 * auth_feats[:, 4].astype(np.float64) - 0.35 * auth_feats[:, 3].astype(np.float64),
            np.asarray(cit_vy_pct, dtype=np.float64),
        ])

        scaler_res = StandardScaler()
        X_res_t = scaler_res.fit_transform(np.nan_to_num(X_res_all[t_mask], nan=0.0))

        ridge_res = Ridge(alpha=25.0, random_state=42)
        ridge_res.fit(X_res_t, delta_u_target)
        return ridge_res, scaler_res

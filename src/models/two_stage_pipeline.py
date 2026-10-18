"""Two-Stage Orchestrator with Importance-Weighted Domain Adaptation, Minimum Bayes Risk Ranking, and Prior-Anchored Per-Venue Thresholds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.metrics.competition_metric import (
    apply_temperature_scaling_and_jitter,
    compute_analytical_marginal_utility,
    compute_competition_metric,
    compute_risk_averse_expected_gain,
    optimize_per_venue_thresholds,
    optimize_threshold,
)
from src.models.stage1_gatekeeper import Stage1Gatekeeper
from src.models.stage2_ranker import Stage2Ranker
from src.utils.memory_manager import release_memory
from src.utils.system_env import load_all_configs


class TwoStagePipeline:
    """
    Coordinates K-Fold training of Stage 1 (Domain-Adapted Gatekeeper & CORAL Ordinal Estimator)
    and Stage 2 (Hybrid Pointwise-Listwise-Neural Ranker), computes Minimum Bayes Risk (MBR)
    Risk-Averse Expected Gain, optimizes Prior-Anchored per-venue thresholds tau* on Non-ICLP & Sim-298,
    and applies Temperature Scaling + Anti-Tie-Breaking Jitter.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        dom_cfg = self.config.get("domain_adaptation", {})
        self.dom_enabled: bool = bool(dom_cfg.get("enabled", True))
        self.iclp_weight: float = float(dom_cfg.get("iclp_weight", 0.45))
        self.non_iclp_weight: float = float(dom_cfg.get("non_iclp_weight", 1.15))

        s1_cfg = self.config.get("stage1_gatekeeper", {})
        self.enable_venue_calib: bool = bool(
            s1_cfg.get("enable_per_venue_calibration", True)
        )
        self.calib_blend: float = float(s1_cfg.get("calibration_blend", 0.35))

        t_cfg = s1_cfg.get("threshold_optimization", {})
        self.tau_min: float = float(t_cfg.get("tau_min", 0.15))
        self.tau_max: float = float(t_cfg.get("tau_max", 0.85))
        self.tau_steps: int = int(t_cfg.get("tau_steps", 141))
        self.venue_adaptive: bool = bool(t_cfg.get("venue_adaptive_shift", True))
        self.cd_rounds: int = int(t_cfg.get("coordinate_descent_rounds", 5))
        self.q_boost_weight: float = float(t_cfg.get("q_relevance_boost_weight", 0.16))
        self.venue_zero_corridors: dict[str, list[float]] = dict(
            t_cfg.get(
                "venue_zero_rate_corridors",
                {
                    "cav": [0.40, 0.50],
                    "lics": [0.42, 0.53],
                    "kr": [0.21, 0.32],
                    "lpnmr": [0.12, 0.24],
                    "iclp": [0.20, 0.34],
                },
            )
        )
        self.venue_skip_priors: dict[str, float] = dict(
            t_cfg.get(
                "venue_train_skip_priors",
                {
                    "cav": 0.4566,
                    "lics": 0.4768,
                    "kr": 0.2678,
                    "lpnmr": 0.1810,
                    "iclp": 0.2566,
                },
            )
        )

        s2_cfg = self.config.get("stage2_ranker", {})
        core_cfg = s2_cfg.get("core_booster", {})
        self.alpha_candidates: list[float] = [
            float(x) for x in core_cfg.get("alpha_candidates", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ]
        self.best_alpha_: float = float(core_cfg.get("default_alpha", 0.70))

        mbr_cfg = s2_cfg.get("minimum_bayes_risk", {})
        self.mbr_enabled: bool = bool(mbr_cfg.get("enabled", True))
        self.beta_1: float = float(mbr_cfg.get("beta_1_pointwise", 0.52))
        self.beta_2: float = float(mbr_cfg.get("beta_2_expected_gain", 0.28))
        self.beta_3: float = float(mbr_cfg.get("beta_3_core_prob", 0.20))
        self.lambda_fp: float = float(mbr_cfg.get("lambda_fp_penalty", 0.32))
        self.omega_1: float = float(mbr_cfg.get("marginal_omega_1", 0.52))

        post_cfg = s2_cfg.get("postprocessing", {})
        self.temperature: float = float(post_cfg.get("temperature", 0.65))
        self.jitter_scale: float = float(post_cfg.get("anti_tie_jitter_scale", 1e-6))

        self.stage1_models_: list[Stage1Gatekeeper] = []
        self.stage2_models_: list[Stage2Ranker] = []
        self.venue_read_priors_: dict[str, float] = {}
        self.optimal_tau_: float = 0.45
        self.venue_taus_: dict[str, float] = {}
        self.oof_zero_rate_: float = 0.36
        self.threshold_curve_: pd.DataFrame | None = None
        self.oof_predictions_: pd.DataFrame | None = None

    def compute_domain_weights(self, venues: np.ndarray | None, n_samples: int) -> np.ndarray:
        """Compute Importance-Weighted Domain Adaptation weights w_domain(v_i)."""
        if not self.dom_enabled or venues is None:
            return np.ones(n_samples, dtype=np.float64)
        v_arr = np.asarray(venues).astype(str)
        return np.where(v_arr == "iclp", self.iclp_weight, self.non_iclp_weight).astype(
            np.float64
        )

    @staticmethod
    def _extract_hard_suppress_mask(X_tab: pd.DataFrame) -> np.ndarray:
        """Identify papers that violate hard domain rules (Proceedings Front-Matter or Exact Label=1 DOI match)."""
        n = len(X_tab)
        mask = np.zeros(n, dtype=bool)
        for col in ("is_proceedings_frontmatter", "is_proceedings_volume", "is_exact_label1_match"):
            if col in X_tab.columns:
                mask |= X_tab[col].to_numpy(dtype=np.float32) > 0.5
        return mask

    @staticmethod
    def combine_gate_and_rank(
        prob_stage1: np.ndarray,
        rank_stage2: np.ndarray,
        proceedings_flag: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Harmonize Stage 1 survival probability and Stage 2 continuous rank score.
        Front-matter / Proceedings volumes and hard-negative matches are suppressed.
        """
        norm_rank = np.clip((rank_stage2 - 1.0) / 4.0, 0.0, 1.0)
        unified_prob = (0.52 * prob_stage1 + 0.48 * norm_rank).astype(np.float32)

        raw_priority = (0.95 * rank_stage2 + 0.05 * (1.0 + 4.0 * prob_stage1)).astype(
            np.float32
        )

        if proceedings_flag is not None:
            is_proc = np.asarray(proceedings_flag) > 0
            unified_prob = np.where(is_proc, 0.005, unified_prob).astype(np.float32)
            raw_priority = np.where(is_proc, 0.005, raw_priority).astype(np.float32)

        return unified_prob, raw_priority

    def fit_cv(
        self,
        ids: np.ndarray,
        X_tab: pd.DataFrame,
        y: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]],
        X_sparse: sparse.csr_matrix | None = None,
        venues: np.ndarray | None = None,
        sim_subsets: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Train Stage 1 & Stage 2 across K folds, compute MBR rank scores, and optimize Prior-Anchored thresholds."""
        n_samples = len(y)
        oof_prob_s1 = np.zeros(n_samples, dtype=np.float32)
        oof_ord_probs = np.zeros((n_samples, 5), dtype=np.float32)
        oof_s_reg = np.zeros(n_samples, dtype=np.float32)
        oof_p_core = np.zeros(n_samples, dtype=np.float32)

        self.stage1_models_.clear()
        self.stage2_models_.clear()

        domain_weights = self.compute_domain_weights(venues, n_samples)

        if venues is not None:
            v_arr = np.asarray(venues).astype(str)
            self.venue_read_priors_ = {
                v: float(np.mean(y[v_arr == v] >= 2))
                for v in pd.unique(v_arr)
            }
        else:
            self.venue_read_priors_ = {
                k: 1.0 - v for k, v in self.venue_skip_priors.items()
            }

        for tr_idx, val_idx in folds:
            X_tab_tr = X_tab.iloc[tr_idx]
            X_tab_val = X_tab.iloc[val_idx]
            y_tr = y[tr_idx]
            w_tr = domain_weights[tr_idx]
            X_sp_tr = X_sparse[tr_idx] if X_sparse is not None else None
            X_sp_val = X_sparse[val_idx] if X_sparse is not None else None

            m1 = Stage1Gatekeeper(self.config)
            m1.fit(X_tab_tr, y_tr, X_sp_tr, sample_weight=w_tr)
            oof_prob_s1[val_idx] = m1.predict_proba(X_tab_val, X_sp_val)
            oof_ord_probs[val_idx] = m1.predict_ordinal_proba(X_tab_val, X_sp_val)
            self.stage1_models_.append(m1)

            m2 = Stage2Ranker(self.config)
            m2.fit(X_tab_tr, y_tr, X_sp_tr, sample_weight=w_tr)
            s_reg_val, p_core_val = m2.predict_components(X_tab_val, X_sp_val)
            oof_s_reg[val_idx] = s_reg_val
            oof_p_core[val_idx] = p_core_val
            self.stage2_models_.append(m2)

            release_memory(X_tab_tr, X_tab_val, X_sp_tr, X_sp_val)

        if venues is not None and self.enable_venue_calib:
            oof_prob_s1 = Stage1Gatekeeper.calibrate_per_venue(
                oof_prob_s1, venues, self.venue_read_priors_, blend=self.calib_blend
            )

        hard_suppress_mask = self._extract_hard_suppress_mask(X_tab)

        # Tune alpha in [0.5, 1.0] for Core Probability Booster
        best_alpha = self.best_alpha_
        best_alpha_q = -1.0
        for cand_alpha in self.alpha_candidates:
            cand_s2 = oof_s_reg + cand_alpha * oof_p_core
            if self.mbr_enabled:
                _, cand_mbr = compute_risk_averse_expected_gain(
                    cand_s2, oof_ord_probs, oof_p_core,
                    beta_1=self.beta_1, beta_2=self.beta_2,
                    beta_3=self.beta_3, lambda_fp=self.lambda_fp,
                )
            else:
                cand_mbr = cand_s2
            _, cand_prio = self.combine_gate_and_rank(oof_prob_s1, cand_mbr, hard_suppress_mask)
            tau_q36 = float(np.quantile(oof_prob_s1, 0.36))
            masked_cand = np.where(oof_prob_s1 >= tau_q36, cand_prio, 0.0)
            q_folds = [
                compute_competition_metric(ids[v_idx], y[v_idx], masked_cand[v_idx])["Q"]
                for _, v_idx in folds
            ]
            mean_q = float(np.mean(q_folds))
            if mean_q > best_alpha_q:
                best_alpha_q = mean_q
                best_alpha = float(cand_alpha)

        self.best_alpha_ = best_alpha
        for m2 in self.stage2_models_:
            m2.alpha = best_alpha

        oof_s2_boosted = (oof_s_reg + self.best_alpha_ * oof_p_core).astype(np.float32)

        if self.mbr_enabled:
            u_rank_norm, oof_rank_s2 = compute_risk_averse_expected_gain(
                oof_s2_boosted,
                oof_ord_probs,
                oof_p_core,
                beta_1=self.beta_1,
                beta_2=self.beta_2,
                beta_3=self.beta_3,
                lambda_fp=self.lambda_fp,
            )
            unified_prob = compute_analytical_marginal_utility(
                oof_prob_s1,
                u_rank_norm,
                omega_1=self.omega_1,
                hard_suppress_mask=hard_suppress_mask,
            )
            _, raw_priority = self.combine_gate_and_rank(
                oof_prob_s1, oof_rank_s2, hard_suppress_mask
            )
        else:
            oof_rank_s2 = oof_s2_boosted
            unified_prob, raw_priority = self.combine_gate_and_rank(
                oof_prob_s1, oof_rank_s2, hard_suppress_mask
            )

        # 1. Scalar threshold optimization
        best_tau, curve_df = optimize_threshold(
            ids=ids,
            y_true=y,
            prob_pos=unified_prob,
            rank_scores=raw_priority,
            tau_min=self.tau_min,
            tau_max=self.tau_max,
            tau_steps=self.tau_steps,
            folds=folds,
        )
        self.optimal_tau_ = best_tau
        self.threshold_curve_ = curve_df

        # 2. Prior-Anchored Per-Venue Adaptive Threshold Optimization on Non-ICLP & Sim-298
        if venues is not None and self.venue_adaptive:
            venue_arr = np.asarray(venues).astype(str)
            venue_taus, _ = optimize_per_venue_thresholds(
                ids=ids,
                y_true=y,
                venues=venue_arr,
                prob_pos=unified_prob,
                rank_scores=raw_priority,
                folds=folds,
                init_tau=self.optimal_tau_,
                tau_min=self.tau_min,
                tau_max=self.tau_max,
                n_rounds=self.cd_rounds,
                q_relevance_boost_weight=self.q_boost_weight,
                venue_zero_rate_corridors=self.venue_zero_corridors,
                sim_subsets=sim_subsets,
            )
            self.venue_taus_ = venue_taus
            tau_vec = np.array(
                [self.venue_taus_.get(v, self.optimal_tau_) for v in venue_arr],
                dtype=np.float32,
            )
            keep_mask = (unified_prob >= tau_vec) & (~hard_suppress_mask)
        else:
            self.venue_taus_ = {"global": self.optimal_tau_}
            keep_mask = (unified_prob >= self.optimal_tau_) & (~hard_suppress_mask)

        # 3. Apply Temperature Scaling & Anti-Tie-Breaking Jitter
        oof_final_priority = apply_temperature_scaling_and_jitter(
            raw_scores=raw_priority,
            keep_mask=keep_mask,
            temperature=self.temperature,
            jitter_scale=self.jitter_scale,
        ).astype(np.float32)

        self.oof_zero_rate_ = float(np.mean(oof_final_priority <= 0.0))

        self.oof_predictions_ = pd.DataFrame(
            {
                "id": ids,
                "Label": y,
                "prob_stage1": oof_prob_s1,
                "prob_label1_risk": oof_ord_probs[:, 0],
                "rank_stage2": oof_rank_s2,
                "p_core_stage2": oof_p_core,
                "unified_prob": unified_prob,
                "raw_priority": raw_priority,
                "priority": oof_final_priority,
            }
        )

        overall_metrics = compute_competition_metric(ids, y, oof_final_priority)
        fold_metrics: list[dict[str, float]] = []
        for fold_idx, (_, val_idx) in enumerate(folds):
            fm = compute_competition_metric(
                ids[val_idx], y[val_idx], oof_final_priority[val_idx]
            )
            fm["fold"] = float(fold_idx)
            fold_metrics.append(fm)

        fold_df = pd.DataFrame(fold_metrics)

        non_iclp_metrics = overall_metrics
        if venues is not None:
            v_str = np.asarray(venues).astype(str)
            ni_q, ni_r, ni_s = [], [], []
            for _, val_idx in folds:
                m_ni = v_str[val_idx] != "iclp"
                if np.any(m_ni):
                    sub_idx = val_idx[m_ni]
                    res_ni = compute_competition_metric(
                        ids[sub_idx], y[sub_idx], oof_final_priority[sub_idx]
                    )
                    ni_q.append(res_ni["Q"])
                    ni_r.append(res_ni["R"])
                    ni_s.append(res_ni["Score"])
            if ni_s:
                non_iclp_metrics = {
                    "Q": float(np.mean(ni_q)),
                    "R": float(np.mean(ni_r)),
                    "Score": float(np.mean(ni_s)),
                }

        return {
            "optimal_tau": self.optimal_tau_,
            "venue_taus": dict(self.venue_taus_),
            "best_alpha": self.best_alpha_,
            "oof_zero_rate": self.oof_zero_rate_,
            "overall_metrics": overall_metrics,
            "non_iclp_metrics": non_iclp_metrics,
            "fold_mean_Q": float(fold_df["Q"].mean()),
            "fold_std_Q": float(fold_df["Q"].std()),
            "fold_mean_R": float(fold_df["R"].mean()),
            "fold_std_R": float(fold_df["R"].std()),
            "fold_mean_Score": float(fold_df["Score"].mean()),
            "fold_std_Score": float(fold_df["Score"].std()),
            "fold_metrics_df": fold_df,
            "threshold_curve_df": curve_df,
            "oof_df": self.oof_predictions_,
        }

    def predict_test(
        self,
        X_tab_test: pd.DataFrame,
        X_sparse_test: sparse.csr_matrix | None = None,
        venues_test: np.ndarray | None = None,
        calibrate_zero_rate: bool = True,
        target_zero_rate_bounds: tuple[float, float] = (0.34, 0.40),
    ) -> pd.DataFrame:
        """
        Predict Stage 1 probability, Stage 2 MBR ranking score, and apply Prior-Anchored
        per-venue thresholds tau* plus Temperature Scaling and Anti-Tie-Breaking Jitter on Test Set.
        """
        if not self.stage1_models_ or not self.stage2_models_:
            raise RuntimeError(
                "TwoStagePipeline must be fitted via fit_cv before predict_test."
            )

        n_test = len(X_tab_test)
        n_folds = len(self.stage1_models_)
        prob_s1 = np.zeros(n_test, dtype=np.float32)
        ord_probs_test = np.zeros((n_test, 5), dtype=np.float32)
        s_reg_test = np.zeros(n_test, dtype=np.float32)
        p_core_test = np.zeros(n_test, dtype=np.float32)

        for m1, m2 in zip(self.stage1_models_, self.stage2_models_):
            prob_s1 += m1.predict_proba(X_tab_test, X_sparse_test) / n_folds
            ord_probs_test += m1.predict_ordinal_proba(X_tab_test, X_sparse_test) / n_folds
            sr, pc = m2.predict_components(X_tab_test, X_sparse_test)
            s_reg_test += sr / n_folds
            p_core_test += pc / n_folds

        if venues_test is not None and self.enable_venue_calib:
            prob_s1 = Stage1Gatekeeper.calibrate_per_venue(
                prob_s1, venues_test, self.venue_read_priors_, blend=self.calib_blend
            )

        hard_suppress_mask = self._extract_hard_suppress_mask(X_tab_test)
        s2_boosted = (s_reg_test + self.best_alpha_ * p_core_test).astype(np.float32)

        if self.mbr_enabled:
            u_rank_norm, rank_s2 = compute_risk_averse_expected_gain(
                s2_boosted,
                ord_probs_test,
                p_core_test,
                beta_1=self.beta_1,
                beta_2=self.beta_2,
                beta_3=self.beta_3,
                lambda_fp=self.lambda_fp,
            )
            unified_prob = compute_analytical_marginal_utility(
                prob_s1,
                u_rank_norm,
                omega_1=self.omega_1,
                hard_suppress_mask=hard_suppress_mask,
            )
            _, raw_priority = self.combine_gate_and_rank(
                prob_s1, rank_s2, hard_suppress_mask
            )
        else:
            rank_s2 = s2_boosted
            unified_prob, raw_priority = self.combine_gate_and_rank(
                prob_s1, rank_s2, hard_suppress_mask
            )

        if venues_test is not None and self.venue_taus_:
            v_arr = np.asarray(venues_test).astype(str)
            tau_vec = np.array(
                [self.venue_taus_.get(v, self.optimal_tau_) for v in v_arr],
                dtype=np.float32,
            )
            # Enforce Prior-Anchored per-venue zero-rate corridors on Test.csv
            if calibrate_zero_rate:
                for v in pd.unique(v_arr):
                    m_v = v_arr == v
                    if not np.any(m_v) or v not in self.venue_zero_corridors:
                        continue
                    low_z, high_z = (
                        float(self.venue_zero_corridors[v][0]),
                        float(self.venue_zero_corridors[v][1]),
                    )
                    target_z = float(np.clip(
                        self.venue_skip_priors.get(v, 0.5 * (low_z + high_z)),
                        low_z,
                        high_z,
                    ))
                    p_v = unified_prob[m_v]
                    anchored_t = float(np.quantile(p_v, target_z))
                    tau_vec[m_v] = anchored_t
        else:
            tau_vec = np.full(n_test, self.optimal_tau_, dtype=np.float32)

        keep_mask = (unified_prob >= tau_vec) & (~hard_suppress_mask)
        final_priority = apply_temperature_scaling_and_jitter(
            raw_scores=raw_priority,
            keep_mask=keep_mask,
            temperature=self.temperature,
            jitter_scale=self.jitter_scale,
        )

        return pd.DataFrame(
            {
                "prob_stage1": prob_s1,
                "prob_label1_risk": ord_probs_test[:, 0],
                "rank_stage2": rank_s2,
                "p_core_stage2": p_core_test,
                "unified_prob": unified_prob,
                "raw_priority": raw_priority,
                "effective_tau": tau_vec,
                "priority": final_priority,
            },
            index=X_tab_test.index,
        )

    def get_aggregated_feature_importance(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return fold-averaged feature importances for Stage 1 and Stage 2."""
        s1_dfs = [m.get_feature_importance() for m in self.stage1_models_]
        s2_dfs = [m.get_feature_importance() for m in self.stage2_models_]

        s1_agg = (
            pd.concat(s1_dfs)
            .groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        s2_agg = (
            pd.concat(s2_dfs)
            .groupby("feature", as_index=False)["importance"]
            .mean()
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        return s1_agg, s2_agg

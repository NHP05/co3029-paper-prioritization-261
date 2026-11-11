"""Cascade Gatekeeper & Elite Portfolio Ranker (Method-4 Tier 4B).

Two-Stage Decision Cascade:
1. False-Positive Suppressor Gate: Identifies and purges high-risk skips (y=1)
   from the Stage-1 candidate active set, preventing dilution of Relevance Q.
2. Positive Tail Rescuer Gate: Identifies and rescues high-confidence false negatives
   (y >= 2) from the rejected inactive set, recovering lost Coverage R.
3. Upper-Tail Elite Ranker: Re-ranks active papers by blending continuous baseline priority
   with predicted elite probability P(y >= 4), concentrating 5-star and 4-star papers
   at the highest discount ranks (w_r = 1 / log2(r + 1)).
"""

from __future__ import annotations
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.utils.logger import get_logger

logger = get_logger(__name__)


class CascadeGatekeeperRanker:
    """Two-Stage Cascade Gatekeeper, Positive Tail Rescuer, and Elite Portfolio Ranker."""

    def __init__(
        self,
        n_estimators: int = 260,
        max_depth: int = 7,
        learning_rate: float = 0.06,
        min_child_samples: int = 3,
        colsample_bytree: float = 0.85,
        reg_lambda: float = 1.0,
        elite_weight: float = 1.00,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.elite_weight = elite_weight
        self.random_state = random_state

        self.gate_drop: LGBMClassifier | None = None
        self.gate_rescue: LGBMClassifier | None = None
        self.elite_ranker: LGBMClassifier | None = None
        self.m_star5: LGBMClassifier | None = None
        self.m_star4: LGBMClassifier | None = None
        self.m_star3: LGBMClassifier | None = None
        self.m_star2: LGBMClassifier | None = None
        self.is_fitted = False

    @staticmethod
    def build_gate_features(
        df: pd.DataFrame,
        r_hat: np.ndarray,
        g_hat: np.ndarray,
        p_base: np.ndarray,
        ab_feats: np.ndarray,
        dblp_feats: np.ndarray,
        cit_vy_pct: np.ndarray,
        inf_vy_pct: np.ndarray,
        sem_margin: np.ndarray,
        polarity: np.ndarray,
    ) -> np.ndarray:
        """Constructs standardized 34-dimensional orthogonal feature matrix for Gatekeeper."""
        title_len = df["title"].astype(str).str.len().values
        years = df["year"].values
        venue_series = df["venue"].astype(str).str.lower()
        is_cav = (venue_series == "cav").values.astype(np.float32)
        is_lics = (venue_series == "lics").values.astype(np.float32)
        is_kr = (venue_series == "kr").values.astype(np.float32)
        is_lpnmr = (venue_series == "lpnmr").values.astype(np.float32)

        def _count_authors(a: Any) -> float:
            s = str(a).strip()
            if not s or s.lower() in ("nan", "none", "null"):
                return 0.0
            return float(len([p for p in s.split(",") if p.strip()]))

        auth_cnt = df["authors"].apply(_count_authors).values.astype(np.float32) if "authors" in df.columns else np.zeros(len(df), dtype=np.float32)
        has_abs = (df.get("abstract_or_tldr", pd.Series([""] * len(df))).astype(str).str.len() > 20).values.astype(np.float32)

        from src.features.feature_pipeline import FeaturePipeline
        _, _, cit_vy_z = FeaturePipeline.compute_within_vy_citation_stats(df)

        X_rich = np.column_stack([
            np.asarray(r_hat, dtype=np.float32),
            np.asarray(g_hat, dtype=np.float32),
            np.asarray(p_base, dtype=np.float32),
            np.asarray(ab_feats, dtype=np.float32),
            np.asarray(dblp_feats, dtype=np.float32),
            np.asarray(cit_vy_pct, dtype=np.float32),
            np.asarray(inf_vy_pct, dtype=np.float32),
            np.asarray(sem_margin, dtype=np.float32),
            np.asarray(polarity, dtype=np.float32),
            np.asarray(title_len, dtype=np.float32),
            np.asarray(years, dtype=np.float32),
            is_cav, is_lics, is_kr, is_lpnmr,
            auth_cnt, has_abs, cit_vy_z,
        ])
        return np.nan_to_num(X_rich, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        p_train: np.ndarray,
    ) -> "CascadeGatekeeperRanker":
        """Fits Gate Drop, Gate Rescue, and Elite Ranker on training fold data."""
        X_tr = np.nan_to_num(np.asarray(X_train, dtype=np.float32), nan=0.0)
        y_tr = np.asarray(y_train, dtype=np.float32)
        p_tr = np.asarray(p_train, dtype=np.float32)

        trn_act = (p_tr > 0.0)
        trn_inact = ~trn_act

        # 1. Gate Drop (trained on active candidates to detect y == 1 skips)
        y_trn_skip = (y_tr[trn_act] == 1.0).astype(int)
        self.gate_drop = LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
        )
        self.gate_drop.fit(X_tr[trn_act], y_trn_skip)

        # 2. Gate Rescue (trained on inactive set to detect y >= 2 positives)
        y_trn_pos = (y_tr[trn_inact] >= 2.0).astype(int)
        self.gate_rescue = LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
        )
        self.gate_rescue.fit(X_tr[trn_inact], y_trn_pos)

        # 3. Ordinal Multi-Threshold Super-Elite Rankers (trained on active set)
        y_trn_act = y_tr[trn_act]
        X_trn_act = X_tr[trn_act]

        self.m_star5 = LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
        )
        self.m_star5.fit(X_trn_act, (y_trn_act == 5.0).astype(int))

        self.m_star4 = LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
        )
        self.m_star4.fit(X_trn_act, (y_trn_act >= 4.0).astype(int))

        self.m_star3 = LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
        )
        self.m_star3.fit(X_trn_act, (y_trn_act >= 3.0).astype(int))

        self.m_star2 = LGBMClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=-1,
        )
        self.m_star2.fit(X_trn_act, (y_trn_act >= 2.0).astype(int))

        # Backward compatibility alias
        self.elite_ranker = self.m_star4

        self.is_fitted = True
        return self

    def refine_priorities(
        self,
        X_query: np.ndarray,
        p_base: np.ndarray,
        k_drop: int = 34,
        k_rescue: int = 32,
        elite_weight: Optional[float] = None,
        is_frontmatter: Optional[np.ndarray] = None,
        venue_series: Optional[np.ndarray | pd.Series] = None,
        venue_quotas: Optional[Dict[str, int | float]] = None,
        joint_ranking: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Applies Gatekeeper drop, positive rescue, and ordinal super-elite re-ranking to candidate priorities."""
        if not self.is_fitted or self.gate_drop is None or self.gate_rescue is None:
            raise ValueError("CascadeGatekeeperRanker is not fitted.")

        ew = self.elite_weight if elite_weight is None else elite_weight
        X_q = np.nan_to_num(np.asarray(X_query, dtype=np.float32), nan=0.0)
        p_in = np.asarray(p_base, dtype=np.float64).copy()
        N = len(p_in)

        fm_mask = np.zeros(N, dtype=bool)
        if is_frontmatter is not None:
            fm_mask = is_frontmatter.astype(bool)
            p_in[fm_mask] = 0.0

        val_act = (p_in > 0.0) & (~fm_mask)
        val_inact = (~val_act) & (~fm_mask)
        val_act_indices = np.where(val_act)[0]
        val_inact_indices = np.where(val_inact)[0]

        if len(val_act_indices) == 0:
            return np.zeros(N, dtype=np.float64), {}

        # 1. Predict Skip probability on active set
        p_skip = self.gate_drop.predict_proba(X_q[val_act])[:, 1]
        n_drop = min(k_drop, max(0, len(val_act_indices) - 10))
        drop_candidates = np.argsort(-p_skip)[:n_drop]
        drop_val_idx = set(val_act_indices[drop_candidates])

        # 2. Predict Positive probability on inactive set
        p_pos = self.gate_rescue.predict_proba(X_q[val_inact])[:, 1]
        v_arr = np.char.lower(np.asarray(venue_series).astype(str)) if venue_series is not None else None

        rescue_candidates_list: List[int] = []
        if v_arr is not None and venue_quotas:
            for v_name, quota in venue_quotas.items():
                v_inact_local = [i for i, idx in enumerate(val_inact_indices) if v_arr[idx] == v_name]
                if v_inact_local:
                    if isinstance(quota, float):
                        q_effective = max(4, int(round(len(v_inact_local) * quota)))
                    else:
                        q_effective = int(quota)
                    top_v = np.argsort(-p_pos[v_inact_local])[:q_effective]
                    for vi in top_v:
                        rescue_candidates_list.append(val_inact_indices[v_inact_local[vi]])

        # Fill remainder from global highest
        already_rescued = set(rescue_candidates_list)
        rem_inact_local = [i for i, idx in enumerate(val_inact_indices) if idx not in already_rescued]
        needed_res = min(k_rescue, len(val_inact_indices)) - len(rescue_candidates_list)
        if needed_res > 0 and rem_inact_local:
            top_rem = np.argsort(-p_pos[rem_inact_local])[:needed_res]
            for ri in top_rem:
                rescue_candidates_list.append(val_inact_indices[rem_inact_local[ri]])

        rescue_val_idx = np.array(rescue_candidates_list, dtype=int)

        # 3. Formulate active candidate set (kept Stage-1 candidates + rescued Stage-2 candidates)
        kept_act = [idx for idx in val_act_indices if idx not in drop_val_idx]
        p_refined = np.zeros(N, dtype=np.float64)
        all_active = list(kept_act) + list(rescue_val_idx)

        if len(all_active) > 0:
            if joint_ranking:
                # 4. Hardy-Littlewood-Pólya Joint Bayes-optimal re-ranking on ALL active candidates
                if self.m_star5 is not None and self.m_star4 is not None and self.m_star3 is not None and self.m_star2 is not None:
                    p5_all = self.m_star5.predict_proba(X_q[all_active])[:, 1]
                    p4_all = self.m_star4.predict_proba(X_q[all_active])[:, 1]
                    p3_all = self.m_star3.predict_proba(X_q[all_active])[:, 1]
                    p2_all = self.m_star2.predict_proba(X_q[all_active])[:, 1]
                    bayes_gain_all = 0.25 * (p2_all + p3_all + p4_all + p5_all)
                elif self.m_star5 is not None and self.m_star4 is not None and self.m_star3 is not None:
                    p5_all = self.m_star5.predict_proba(X_q[all_active])[:, 1]
                    p4_all = self.m_star4.predict_proba(X_q[all_active])[:, 1]
                    p3_all = self.m_star3.predict_proba(X_q[all_active])[:, 1]
                    bayes_gain_all = 0.55 * p5_all + 0.40 * p4_all + 0.15 * p3_all
                else:
                    bayes_gain_all = self.elite_ranker.predict_proba(X_q[all_active])[:, 1]

                sort_all = np.argsort(-bayes_gain_all)
                grid_all = np.linspace(10.0, 0.5, len(all_active))
                for r_pos, ai in enumerate(sort_all):
                    p_refined[all_active[ai]] = float(grid_all[r_pos])
            else:
                # Separated bands fallback (kept items in [1.8, 10.0], rescued items in tail below kept)
                if len(kept_act) > 0:
                    if self.m_star5 is not None and self.m_star4 is not None and self.m_star3 is not None and self.m_star2 is not None:
                        p5 = self.m_star5.predict_proba(X_q[kept_act])[:, 1]
                        p4 = self.m_star4.predict_proba(X_q[kept_act])[:, 1]
                        p3 = self.m_star3.predict_proba(X_q[kept_act])[:, 1]
                        p2 = self.m_star2.predict_proba(X_q[kept_act])[:, 1]
                        bayes_gain = 0.25 * (p2 + p3 + p4 + p5)
                    else:
                        bayes_gain = self.elite_ranker.predict_proba(X_q[kept_act])[:, 1]

                    p_kept_raw = p_in[kept_act]
                    p_min_k, p_max_k = np.min(p_kept_raw), np.max(p_kept_raw)
                    p_norm = (p_kept_raw - p_min_k) / max(1e-8, p_max_k - p_min_k)
                    blended_score = (1.0 - ew) * p_norm + ew * bayes_gain
                    sort_kept = np.argsort(-blended_score)
                    priorities_grid = np.linspace(10.0, 1.8, len(kept_act))
                    for r_pos, kept_i in enumerate(sort_kept):
                        p_refined[kept_act[kept_i]] = float(priorities_grid[r_pos])

                if len(rescue_val_idx) > 0:
                    idx_map = {idx: i for i, idx in enumerate(val_inact_indices)}
                    p_pos_rescues = np.array([p_pos[idx_map[rid]] for rid in rescue_val_idx])
                    if self.m_star5 is not None and self.m_star4 is not None and self.m_star3 is not None and self.m_star2 is not None:
                        p5_r = self.m_star5.predict_proba(X_q[rescue_val_idx])[:, 1]
                        p4_r = self.m_star4.predict_proba(X_q[rescue_val_idx])[:, 1]
                        p3_r = self.m_star3.predict_proba(X_q[rescue_val_idx])[:, 1]
                        p2_r = self.m_star2.predict_proba(X_q[rescue_val_idx])[:, 1]
                        bg_r = 0.25 * (p2_r + p3_r + p4_r + p5_r)
                    else:
                        bg_r = self.elite_ranker.predict_proba(X_q[rescue_val_idx])[:, 1]
                    sort_res = np.argsort(-(p_pos_rescues * bg_r))
                    sorted_rescues = rescue_val_idx[sort_res]
                    min_kept_p = float(np.min(p_refined[p_refined > 0.0])) if np.any(p_refined > 0.0) else 1.5
                    for rank_r, rid in enumerate(sorted_rescues):
                        p_refined[rid] = float(min_kept_p * (0.85 - 0.01 * rank_r))

        # Quarantine frontmatter strictly to 0.0
        p_refined[fm_mask] = 0.0

        diagnostics = {
            "initial_active_count": int(np.sum(val_act)),
            "dropped_skips_count": len(drop_val_idx),
            "rescued_positives_count": len(rescue_val_idx),
            "final_active_count": int(np.sum(p_refined > 0.0)),
        }
        return p_refined, diagnostics

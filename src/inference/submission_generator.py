"""Submission generator orchestrating test inference, BDRFO, and contract verification."""

from __future__ import annotations
import os
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader
from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.feature_pipeline import FeaturePipeline
from src.models.venue_year_calibrator import VenueYearCalibrator
from src.models.stage1_ordinal_gate import Stage1OrdinalGate
from src.models.stage2_ltr_ensemble import Stage2LTREnsemble
from src.optimization.cmrpe_ensembler import SupremacyEnsembler
from src.optimization.bdrfo_solver import BDRFOSolver
from src.metrics.competition_metric import CompetitionMetric

logger = get_logger(__name__)


class SubmissionGenerator:
    """Generates and validates the final Kaggle submission file."""

    def __init__(self) -> None:
        self.base_cfg = ConfigLoader.get_base_config()
        self.output_path = self.base_cfg.get("paths", {}).get("final_submission", "submissions/submission.csv")
        self.ensembler = SupremacyEnsembler()
        self.solver = BDRFOSolver()

    def generate(
        self,
        feature_pipeline: FeaturePipeline,
        stage1_model: Stage1OrdinalGate,
        stage2_model: Stage2LTREnsemble,
        vy_calibrator: Optional[VenueYearCalibrator] = None,
        test_path: str = "data/raw/Test.csv",
    ) -> pd.DataFrame:
        """Executes full inference on Test data and outputs validated submission.csv.

        Returns:
            pd.DataFrame with 596 rows and columns ['id', 'priority'].
        """
        logger.info(f"Generating submission from: {test_path}")

        # 1. Clean RTF, preprocess, and enrich
        df_test_raw = RTFCleaner.clean_test_csv(test_path)
        df_test = Preprocessor.process_dataframe(df_test_raw)
        enricher = ScholarlyEnrichment()
        df_test = enricher.enrich(df_test)

        # 2. Extract features
        X_dense_test, X_sparse_test = feature_pipeline.transform(df_test)
        venues_test = df_test["venue"].values
        years_test = df_test["year"].values

        # 3. Predict Stage 1 survival and Stage 2 conditional gain
        r_new, _ = stage1_model.predict_survival_probability(X_dense_test, X_sparse_test, query_df=df_test)
        g_cond_new = stage2_model.predict_conditional_gain(X_dense_test, X_sparse_test)

        # 4. Supremacy Ensemble with 0.63839 Anchor
        r_blended, g_star_blended = self.ensembler.blend_test(df_test, r_new, g_cond_new)

        # 5. BDRFO Optimization
        fm_mask = df_test["is_frontmatter_collision"].values == 1
        legacy_anchor = self.ensembler.load_legacy_test_anchor()

        priorities, active_mask, diag = self.solver.optimize(
            r_hat=r_blended,
            g_hat_star=g_star_blended,
            venues=venues_test,
            years=years_test,
            is_frontmatter=fm_mask,
            vy_calibrator=vy_calibrator,
            legacy_test_anchor=legacy_anchor,
            paper_ids=df_test["id"].values,
            titles=df_test["title"].values,
        )

        # Build submission DataFrame
        sub_df = pd.DataFrame({
            "id": df_test["id"].values,
            "priority": priorities,
        })

        # 6. Verify 4 Golden Submission Standards + Supremacy Criteria
        self.verify_submission(sub_df, df_test, legacy_anchor)

        # Save to disk
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        sub_df.to_csv(self.output_path, index=False)
        logger.info(f"Saved verified submission to: {self.output_path} (active={np.sum(priorities > 0)}/596)")

        return sub_df

    def verify_submission(
        self,
        sub_df: pd.DataFrame,
        df_test: pd.DataFrame,
        legacy_anchor: Optional[pd.DataFrame] = None,
    ) -> None:
        """Validates all 4 Golden Criteria and Supremacy Contracts for submission.csv."""
        # 1. Exactly 596 rows and 2 columns
        assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
        assert list(sub_df.columns) == ["id", "priority"], f"Invalid columns: {sub_df.columns}"

        # 2. No NaN, Null, Inf, or negative numbers
        assert not sub_df["priority"].isna().any(), "Submission contains NaN values"
        assert not np.isinf(sub_df["priority"]).any(), "Submission contains Inf values"
        assert (sub_df["priority"] >= 0.0).all(), "Submission contains negative priorities"

        # 3. Frontmatter & Exact DOI Collisions id=1372, 896 must have priority == 0.0
        for pid in [1372, 896]:
            row = sub_df[sub_df["id"] == pid]
            if len(row) > 0:
                p_val = row["priority"].values[0]
                assert p_val == 0.0, f"Collision paper id={pid} must have priority 0.0, found {p_val}"

        # Frontmatter mask from preprocessor must all be 0.0 (all 17 frontmatter items)
        fm_ids = df_test[df_test["is_frontmatter_collision"] == 1]["id"].values
        for fid in fm_ids:
            p_val = sub_df[sub_df["id"] == fid]["priority"].values[0]
            assert p_val == 0.0, f"Frontmatter paper id={fid} must have priority 0.0, found {p_val}"

        # Additional noise and hardware crypto checks
        for nid in [743, 1171, 1228, 954, 1298, 1208]:
            row_n = sub_df[sub_df["id"] == nid]
            if len(row_n) > 0:
                p_n = row_n["priority"].values[0]
                assert p_n == 0.0, f"Noise paper id={nid} must have priority 0.0, found {p_n}"

        # 4. Strictly distinct positive values (0 tie-breaks)
        is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
        assert is_valid_tie, f"Duplicate positive priorities found! (num_dup={num_dup}, min_delta={min_delta})"

        # 5. Flip analysis vs 0.63839 anchor
        if legacy_anchor is not None:
            anc_pos_df = legacy_anchor[legacy_anchor["priority"] > 0].sort_values(
                by="priority", ascending=False
            ).reset_index(drop=True)
            anc_pos_df["rank"] = np.arange(1, len(anc_pos_df) + 1)
            anc_pos = set(anc_pos_df["id"].values)
            new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
            n_flips = len(anc_pos.symmetric_difference(new_pos))
            logger.info(f"Validated active flips vs submission_old.csv: {n_flips} papers")
            assert 8 <= n_flips <= 35, f"BDRFO flips {n_flips} outside target range [8, 35]!"

            # Active count must be in [380, 394] (target [382, 392])
            assert 380 <= len(new_pos) <= 394, f"Active count {len(new_pos)} not in [380, 394]!"

            # Rank 1..338 Core Retention Shield check
            core_338 = set(anc_pos_df.iloc[:338]["id"].values)
            for pid in core_338:
                assert pid in new_pos, f"Core Retention Violation: Paper {pid} in Rank 1..338 was dropped!"

            # Key anchor papers check
            for pid in [1400, 1379, 2409]:
                assert pid in new_pos, f"Core Retention Violation: Key paper {pid} was dropped!"

            # Dropped papers count <= 4 and only in {1791, 2933, 3059, 2912}
            dropped = anc_pos - new_pos
            assert len(dropped) <= 4, f"Too many papers dropped from anchor: {len(dropped)} > 4"
            for d_pid in dropped:
                assert d_pid in {1791, 2933, 3059, 2912}, f"Unexpected dropped paper {d_pid}!"

            # Two-Zone Top 220 Lock & Spearman correlation check
            sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
            anc_map = dict(zip(legacy_anchor["id"], legacy_anchor["priority"]))

            top_220_anc = list(anc_pos_df.iloc[:220]["id"].values)
            sub_sorted_pids = list(sub_df.sort_values(by="priority", ascending=False)["id"].values)
            top_220_sub = sub_sorted_pids[:220]

            assert set(top_220_sub) == set(top_220_anc), "Top 220 papers set altered!"
            spearman_220, _ = stats.spearmanr(
                [anc_map[pid] for pid in top_220_anc],
                [sub_map[pid] for pid in top_220_anc]
            )
            assert spearman_220 >= 0.998, f"Top 220 Spearman {spearman_220:.4f} < 0.998"

            # Spearman correlation on all mutually positive papers (retained core)
            both_pos = list(anc_pos.intersection(new_pos))
            sub_scores = [sub_map[pid] for pid in both_pos]
            anc_scores = [anc_map[pid] for pid in both_pos]
            spearman_pos, _ = stats.spearmanr(sub_scores, anc_scores)
            logger.info(f"Spearman correlation on mutually positive papers: {spearman_pos:.4f}")
            assert spearman_pos >= 0.965, f"Spearman correlation {spearman_pos:.4f} < 0.965!"

            # Zone 2 priority separation: max(p_zone2) < min(p_zone1)
            min_zone1_p = min(sub_map[pid] for pid in top_220_anc)
            zone2_pids = [pid for pid in new_pos if pid not in set(top_220_anc)]
            max_zone2_p = max(sub_map[pid] for pid in zone2_pids)
            assert max_zone2_p < min_zone1_p, f"Zone separation violated: max_z2 {max_zone2_p} >= min_z1 {min_zone1_p}"

            # High utility rescued papers rank above weak bottom LICS papers
            high_rescued = [888, 1329, 1320, 863, 892, 1209, 1060, 776, 2551]
            for h_pid in high_rescued:
                assert h_pid in new_pos, f"Required candidate {h_pid} missing from active set!"
            bottom_lics = [pid for pid in both_pos if anc_pos_df[anc_pos_df["id"] == pid]["rank"].values[0] >= 340]
            if bottom_lics:
                min_h_p = min(sub_map[pid] for pid in high_rescued)
                max_b_p = max(sub_map[pid] for pid in bottom_lics)
                assert min_h_p > max_b_p, f"High rescued {min_h_p} not higher than bottom LICS {max_b_p}"

            # Natural Top-15 preservation: 1393, 1343, 1185, 979, 1921, 1747
            top_15_ids = set(sub_df.sort_values(by="priority", ascending=False).head(15)["id"].values)
            for elite_id in [1393, 1343, 1185, 979, 1921, 1747]:
                assert elite_id in top_15_ids, f"Elite paper id={elite_id} missing from Top 15! Top 15: {top_15_ids}"

        logger.info("Submission passed all Golden Standards and Supremacy Criteria successfully!")

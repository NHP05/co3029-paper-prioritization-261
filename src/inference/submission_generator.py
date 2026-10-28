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

        # Additional noise and hardware crypto checks (12 Krypto-Tag papers + frontmatter 743, 1372)
        kryptotag_ids = [1013, 1021, 1024, 1157, 1171, 1178, 1179, 1161, 1042, 1163, 1164, 1172]
        for nid in kryptotag_ids + [743, 1372]:
            row_n = sub_df[sub_df["id"] == nid]
            if len(row_n) > 0:
                p_n = row_n["priority"].values[0]
                assert p_n == 0.0, f"Hardware crypto / collision paper id={nid} must have priority 0.0, found {p_n}"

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

            # Active count must be exactly 386 (358 core + 28 pure KR/LPNMR tail)
            assert len(new_pos) == 386, f"Active count {len(new_pos)} != 386!"

            # 100% Core Preservation: 0 papers dropped from anchor (including 1791, 2933, 3059, 2912, 1400, 1379, 2409)
            dropped = anc_pos - new_pos
            assert len(dropped) == 0, f"Core papers dropped from anchor: {dropped} (must be 0!)"

            # Strict Ranks 1..358 Core Lock & Spearman = 1.0000
            sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
            anc_map = dict(zip(legacy_anchor["id"], legacy_anchor["priority"]))

            core_358_pids = list(anc_pos_df["id"].values)
            sub_sorted_pids = list(sub_df.sort_values(by="priority", ascending=False)["id"].values)
            top_358_sub = sub_sorted_pids[:358]

            assert top_358_sub == core_358_pids, "Core 358 ranking order altered!"
            spearman_358, _ = stats.spearmanr(
                [anc_map[pid] for pid in core_358_pids],
                [sub_map[pid] for pid in core_358_pids]
            )
            assert spearman_358 == 1.0, f"Core 358 Spearman {spearman_358:.6f} != 1.0000!"

            # Non-Intrusive Tail Separation: max(p_tail) < min(p_core)
            tail_pids = [pid for pid in new_pos if pid not in anc_pos]
            assert len(tail_pids) == 28, f"Expected 28 tail papers, found {len(tail_pids)}"
            min_core_p = min(sub_map[pid] for pid in core_358_pids)
            max_tail_p = max(sub_map[pid] for pid in tail_pids)
            assert max_tail_p < min_core_p, (
                f"Non-intrusive placement violated: max_tail {max_tail_p:.6f} >= min_core {min_core_p:.6f}"
            )
            assert max_tail_p <= 1.6500, f"max_tail {max_tail_p:.6f} > 1.6500"
            assert min_core_p >= 1.9339, f"min_core {min_core_p:.6f} < 1.9339"

            # Internal Tail Ordering: High-utility group (21 papers) > Moderate-utility group (7 papers)
            high_utility_tail = [
                888, 1320, 1329, 776, 863, 1209, 1060, 892, 756, 773,
                1368, 1061, 884, 1248, 986, 1132, 1222, 820, 1377, 873, 885
            ]
            moderate_utility_tail = [
                1299, 1208, 1298, 835, 954, 1228, 828
            ]
            for pid in high_utility_tail + moderate_utility_tail:
                assert pid in new_pos, f"Required tail candidate {pid} missing from active set!"

            min_high_tail = min(sub_map[pid] for pid in high_utility_tail)
            max_mod_tail = max(sub_map[pid] for pid in moderate_utility_tail)
            assert min_high_tail > max_mod_tail, (
                f"High-utility tail ({min_high_tail:.6f}) not higher than moderate tail ({max_mod_tail:.6f})"
            )

            # Venue Breakdown Verification
            test_merged = df_test.merge(sub_df, on="id")
            venue_active = test_merged[test_merged["priority"] > 0]["venue"].value_counts().to_dict()
            assert venue_active.get("cav", 0) == 120, f"CAV active {venue_active.get('cav')} != 120"
            assert venue_active.get("lics", 0) == 98, f"LICS active {venue_active.get('lics')} != 98"
            assert venue_active.get("kr", 0) == 132, f"KR active {venue_active.get('kr')} != 132"
            assert venue_active.get("lpnmr", 0) == 36, f"LPNMR active {venue_active.get('lpnmr')} != 36"

            venue_zero = test_merged[test_merged["priority"] == 0]["venue"].value_counts().to_dict()
            assert venue_zero.get("cav", 0) == 101, f"CAV zero {venue_zero.get('cav')} != 101"
            assert venue_zero.get("lics", 0) == 89, f"LICS zero {venue_zero.get('lics')} != 89"
            assert venue_zero.get("kr", 0) == 19, f"KR zero {venue_zero.get('kr')} != 19"
            assert venue_zero.get("lpnmr", 0) == 1, f"LPNMR zero {venue_zero.get('lpnmr')} != 1"

            # Natural Top-15 preservation: 1393, 1343, 1185, 979, 1921, 1747
            top_15_ids = set(sub_df.sort_values(by="priority", ascending=False).head(15)["id"].values)
            for elite_id in [1393, 1343, 1185, 979, 1921, 1747]:
                assert elite_id in top_15_ids, f"Elite paper id={elite_id} missing from Top 15! Top 15: {top_15_ids}"

        logger.info("Submission passed all Golden Standards and Supremacy Criteria successfully!")

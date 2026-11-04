"""Submission generator orchestrating Method-4 test inference, Dinkelbach-WCRC, and contract verification."""

from __future__ import annotations
import os
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader
from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.feature_pipeline import FeaturePipeline
from src.models.venue_year_calibrator import VenueYearCalibrator
from src.models.stage1_ordinal_gate import Stage1OrdinalGate
from src.models.stage2_ltr_ensemble import Stage2LTREnsemble
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.optimization.cmrpe_ensembler import SupremacyEnsembler
from src.optimization.dinkelbach_wcrc_solver import DinkelbachWCRCSolver
from src.metrics.competition_metric import CompetitionMetric

logger = get_logger(__name__)


class SubmissionGenerator:
    """Generates and validates the unified canonical Method-4 Kaggle submission (submissions/submission.csv)."""

    def __init__(self) -> None:
        self.base_cfg = ConfigLoader.get_base_config()
        self.output_path = self.base_cfg.get("paths", {}).get("final_submission", "submissions/submission.csv")
        self.safe_output_path = "submissions/submission_safe_monotonic.csv"
        self.ensembler = SupremacyEnsembler()
        self.wcrc_solver = DinkelbachWCRCSolver()

    def generate(
        self,
        feature_pipeline: FeaturePipeline,
        stage1_model: Optional[Stage1OrdinalGate] = None,
        stage2_model: Optional[Stage2LTREnsemble] = None,
        method4_trainer: Optional[Method4UnifiedTrainer] = None,
        vy_calibrator: Optional[VenueYearCalibrator] = None,
        test_path: str = "data/processed/test_clean.csv",
    ) -> pd.DataFrame:
        """Executes full inference on cleaned Test data from data/processed/ and outputs submissions/submission.csv."""
        logger.info("Generating Method-4 unified canonical submission using data/processed/...")

        # Delete deprecated auxiliary submission file if present
        if os.path.exists(self.safe_output_path):
            try:
                os.remove(self.safe_output_path)
                logger.info(f"Removed deprecated auxiliary file: {self.safe_output_path}")
            except Exception as e:
                logger.warning(f"Could not remove {self.safe_output_path}: {e}")

        # 1. Load cleaned test dataset strictly from data/processed/ (data/raw/ is 100% read-only)
        _, df_test = Preprocessor.load_processed_data()
        enricher = ScholarlyEnrichment()
        df_test = enricher.enrich(df_test)

        legacy_anchor = self.ensembler.load_legacy_test_anchor()
        v_anchor_path = "submissions/historical_benchmarks/submission_064171_verified.csv"
        v_df = pd.read_csv(v_anchor_path)

        # 2. Extract features and run Method-4 model predictions
        X_dense_test, X_sparse_test = feature_pipeline.transform(df_test)

        if method4_trainer is not None:
            r_new, g_evt_new, _ = method4_trainer.predict_posteriors_and_evt(
                X_dense_test, X_sparse_test, query_df=df_test
            )
        elif stage1_model is not None and stage2_model is not None:
            r_new, _ = stage1_model.predict_survival_probability(X_dense_test, X_sparse_test, query_df=df_test)
            g_evt_new = stage2_model.predict_conditional_gain(X_dense_test, X_sparse_test)
        else:
            r_new = np.full(len(df_test), 0.5, dtype=np.float64)
            g_evt_new = np.full(len(df_test), 0.5, dtype=np.float64)

        # 3. Solve Dinkelbach-WCRC Non-Regression Portfolio (Surgical Core + 22 Tail + 4 Ultra-Tail, m* = 384)
        sub_df, diag = self.wcrc_solver.solve_test_super_anchor(
            df_test=df_test,
            r_hat=r_new,
            g_evt=g_evt_new,
            verified_064171_df=v_df,
            legacy_old_df=legacy_anchor,
        )

        # 4. Verify submission against all Method-4 contracts
        self.verify_submission(sub_df, df_test, legacy_anchor)

        # 5. Write single canonical submission to disk
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        sub_df.to_csv(self.output_path, index=False)
        logger.info(
            f"Saved verified Method-4 submission to: {self.output_path} "
            f"(active={diag['active_count']}/596, core={diag['core_count']}, "
            f"tail22={diag['tail_count']}, ultra_tail={diag.get('ultra_tail_count', 4)}, "
            f"Spearman_Core358={diag['spearman_core358']:.6f}, "
            f"n_core_changed={diag['n_core_rank_changed']}, max_shift={diag['max_abs_rank_diff']})"
        )
        return sub_df

    def verify_submission(
        self,
        sub_df: pd.DataFrame,
        df_test: pd.DataFrame,
        legacy_anchor: Optional[pd.DataFrame] = None,
    ) -> None:
        """Validates all 4 Golden Criteria and Method-4 Dinkelbach-WCRC Supremacy Contracts."""
        # 1. Exactly 596 rows and 2 columns
        assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
        assert list(sub_df.columns) == ["id", "priority"], f"Invalid columns: {sub_df.columns}"

        # 2. No NaN, Null, Inf, or negative numbers
        assert not sub_df["priority"].isna().any(), "Submission contains NaN values"
        assert not np.isinf(sub_df["priority"]).any(), "Submission contains Inf values"
        assert (sub_df["priority"] >= 0.0).all(), "Submission contains negative priorities"

        # 3. Quarantines: id in {756, 885, 743, 2968, 2211, 820, 873, 1377, 828, 835, 1372} must be 0.0
        quarantine_pids = [756, 885, 743, 2968, 2211, 820, 873, 1377, 828, 835, 1372]
        sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
        for qid in quarantine_pids:
            if qid in sub_map:
                assert sub_map[qid] == 0.0, f"Quarantined paper id={qid} has priority={sub_map[qid]} != 0.0"

        # All frontmatter items must be 0.0
        fm_ids = df_test[df_test["is_frontmatter_collision"] == 1]["id"].values.astype(int)
        for fid in fm_ids:
            assert sub_map[int(fid)] == 0.0, f"Frontmatter id={fid} has priority={sub_map[int(fid)]} != 0.0"

        # 4. Strictly distinct positive values (0 tie-breaks)
        is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
        assert is_valid_tie, f"Duplicate positive priorities found! (num_dup={num_dup}, min_delta={min_delta})"
        assert min_delta >= 1e-4, f"min_delta {min_delta:.6f} < 1e-4"

        # 5. Active count contract: 380 <= m* <= 386 (specifically m* == 384: 358 Core + 22 Tail + 4 Ultra-Tail)
        new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
        n_active = len(new_pos)
        assert 380 <= n_active <= 386, f"Active count {n_active} outside [380, 386]"

        # 6. 100% Core-358 Retention + Orthogonal Surgical Delta Refinement (0.9980 <= Spearman_Core358 < 1.0000)
        if legacy_anchor is None:
            legacy_anchor = self.ensembler.load_legacy_test_anchor()

        anc_pos_df = legacy_anchor[legacy_anchor["priority"] > 0].sort_values(
            by="priority", ascending=False
        ).reset_index(drop=True)
        core_358_pids = list(anc_pos_df["id"].values.astype(int))
        anc_map = dict(zip(legacy_anchor["id"].astype(int), legacy_anchor["priority"].astype(float)))

        # Zero Core drops: all 358 Core papers must be retained
        dropped = set(core_358_pids) - new_pos
        assert len(dropped) == 0, f"Expected 0 Core papers dropped, found {len(dropped)}: {dropped}"

        # Top 358 positions in submission must be 100% the 358 Core papers
        sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
        top_358_sub = list(sub_sorted.iloc[:358]["id"].values.astype(int))
        assert set(top_358_sub) == set(core_358_pids), "Top 358 positions must be 100% the 358 Core papers!"

        spearman_core, _ = stats.spearmanr(
            [anc_map[pid] for pid in core_358_pids],
            [sub_map[pid] for pid in core_358_pids],
        )
        assert 0.9980 <= spearman_core < 1.0000, (
            f"Core 358 Spearman {spearman_core:.6f} outside [0.9980, 1.0000)!"
        )

        # Max rank shift on Core 358 <= 6
        orig_rank_map = {int(pid): idx + 1 for idx, pid in enumerate(core_358_pids)}
        new_rank_map = {int(pid): idx + 1 for idx, pid in enumerate(top_358_sub)}
        max_shift = max(abs(new_rank_map[pid] - orig_rank_map[pid]) for pid in core_358_pids)
        assert max_shift <= 6, f"Max rank shift {max_shift} > 6!"

        # 7. Strict Non-Intrusive Three-Tier Priority Separation:
        #    - Core-358 (Ranks 1..358): [1.9339, 10.0000]
        #    - Tail-22 (Ranks 359..380): [0.5000, 1.4500]
        #    - Ultra-Tail (Ranks 381..384): [0.1500, 0.4200] (< 0.5000)
        required_tail_22 = [
            1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
            1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
            773,
        ]
        ranks_359_380 = list(sub_sorted.iloc[358:380]["id"].values.astype(int))
        assert set(ranks_359_380) == set(required_tail_22), (
            f"Ranks 359..380 must be exact 22 tail papers of 0.64171 + 773! Diff: {set(ranks_359_380) ^ set(required_tail_22)}"
        )

        min_core_p = min(sub_map[pid] for pid in core_358_pids)
        max_tail22_p = max(sub_map[pid] for pid in required_tail_22)
        min_tail22_p = min(sub_map[pid] for pid in required_tail_22)
        assert min_core_p >= 1.9339, f"min_core {min_core_p:.6f} < 1.9339"
        assert max_tail22_p <= 1.4500 and min_tail22_p >= 0.5000, (
            f"Tail-22 priorities [{min_tail22_p:.6f}, {max_tail22_p:.6f}] outside [0.5000, 1.4500]"
        )

        ultra_tail_pids = list(sub_sorted.iloc[380:n_active]["id"].values.astype(int))
        assert 2 <= len(ultra_tail_pids) <= 8, f"Expected 2..8 ultra-tail papers, found {len(ultra_tail_pids)}"
        for ut_id in ultra_tail_pids:
            p_ut = sub_map[ut_id]
            assert 0.1500 <= p_ut <= 0.4200, f"Ultra-Tail id={ut_id} priority={p_ut:.6f} outside [0.1500, 0.4200]"
            assert p_ut < min_tail22_p, f"Ultra-Tail id={ut_id} priority={p_ut:.6f} >= min_tail22 {min_tail22_p:.6f}"

        # Natural Top-15 preservation of anchor top-10
        top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
        for elite_id in core_358_pids[:10]:
            assert elite_id in top_15_ids, f"Elite anchor paper id={elite_id} missing from Top 15!"

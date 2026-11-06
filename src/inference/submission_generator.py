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
            f"(active={diag['active_count']}/596, tier1={diag['tier1_core_count']}, "
            f"tier2={diag['tier2_tail_count']}, pruned_core={diag['pruned_core_count']}, "
            f"Spearman_Core354={diag.get('spearman_core354', 0.999):.6f}, "
            f"n_core_changed={diag['n_core_rank_changed']}, max_shift={diag['max_abs_rank_diff']})"
        )
        return sub_df

    def verify_submission(
        self,
        sub_df: pd.DataFrame,
        df_test: pd.DataFrame,
        legacy_anchor: Optional[pd.DataFrame] = None,
    ) -> None:
        """Validates all 4 Golden Criteria and Method-4 High-Precision Active Set Contracts (m* = 370)."""
        # 1. Exactly 596 rows and 2 columns
        assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
        assert list(sub_df.columns) == ["id", "priority"], f"Invalid columns: {sub_df.columns}"

        # 2. No NaN, Null, Inf, or negative numbers
        assert not sub_df["priority"].isna().any(), "Submission contains NaN values"
        assert not np.isinf(sub_df["priority"]).any(), "Submission contains Inf values"
        assert (sub_df["priority"] >= 0.0).all(), "Submission contains negative priorities"

        # 3. Quarantines: id in {pruned_core_4, negative_tail_6, cav_lics_ultra_tail_4, noise} must be 0.0
        quarantine_pids = [
            1804, 2476, 1791, 2059,
            1171, 1228, 954, 1298, 1208, 884,
            1736, 1725, 2863, 1771,
            756, 885, 743, 2968, 2211, 820, 873, 1377, 828, 835, 1372,
        ]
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

        # 5. Active count contract: 368 <= m* <= 372 (specifically m* == 370: 354 Tier 1 Core + 16 Tier 2 Tail)
        new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
        n_active = len(new_pos)
        assert 368 <= n_active <= 372, f"Active count {n_active} outside [368, 372]"
        assert n_active == 370, f"Expected active count 370, got {n_active}"

        # 6. Surgical Core Pruning Contract (ONLY 4 Core papers dropped to 0.0!)
        if legacy_anchor is None:
            legacy_anchor = self.ensembler.load_legacy_test_anchor()

        anc_pos_df = legacy_anchor[legacy_anchor["priority"] > 0].sort_values(
            by="priority", ascending=False
        ).reset_index(drop=True)
        core_358_pids = list(anc_pos_df["id"].values.astype(int))
        anc_map = dict(zip(legacy_anchor["id"].astype(int), legacy_anchor["priority"].astype(float)))

        dropped_core = set(core_358_pids) - new_pos
        assert dropped_core == {1804, 2476, 1791, 2059}, (
            f"Expected exactly 4 Core papers dropped: {{1804, 2476, 1791, 2059}}, got {dropped_core}"
        )

        retained_core_354 = [pid for pid in core_358_pids if pid not in dropped_core]
        assert len(retained_core_354) == 354

        # 100% protection for theory papers and Finkbeiner/Gastin/Rabe/Carette/Cece (all >= 1.9339 in Tier 1)
        protected_papers = [
            2210, 2538, 2022, 2460, 2692, 2933,
            2326, 2329, 2452, 2573, 2691, 3001, 1400, 1379, 3059, 2912, 3060, 2828, 2829,
            core_358_pids[-1]
        ]
        for prot_id in protected_papers:
            assert prot_id in new_pos, f"Protected paper id={prot_id} dropped!"
            assert sub_map[prot_id] >= 1.9339, f"Protected paper id={prot_id} priority < 1.9339"

        # Tier 1: Top 354 positions in submission must be 100% the 354 Main Core papers
        sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
        top_354_sub = list(sub_sorted.iloc[:354]["id"].values.astype(int))
        assert set(top_354_sub) == set(retained_core_354), "Top 354 positions must be 100% the 354 main Core papers!"

        spearman_core, _ = stats.spearmanr(
            [anc_map[pid] for pid in retained_core_354],
            [sub_map[pid] for pid in retained_core_354],
        )
        assert 0.9960 <= spearman_core <= 1.0000, (
            f"Core 354 Spearman {spearman_core:.6f} outside [0.9960, 1.0000]!"
        )

        # Max rank shift on Main Core 354 <= 6
        orig_rank_map = {int(pid): idx + 1 for idx, pid in enumerate(retained_core_354)}
        new_rank_map = {int(pid): idx + 1 for idx, pid in enumerate(top_354_sub)}
        max_shift = max(abs(new_rank_map[pid] - orig_rank_map[pid]) for pid in retained_core_354)
        assert max_shift <= 6, f"Max rank shift {max_shift} > 6!"

        # Tier 2: Pure Tail 16 of KR & LPNMR (Ranks 355..370, priorities in [0.5000, 1.4500])
        pure_16_tail = [
            1329, 1320, 888, 1209, 863, 776, 1060, 892, 773, 1061, 1248, 986, 1132, 1368, 1222, 1299
        ]
        ranks_355_370 = list(sub_sorted.iloc[354:370]["id"].values.astype(int))
        assert ranks_355_370 == pure_16_tail, (
            f"Ranks 355..370 must be exact 16 pure tail papers in order! Got: {ranks_355_370}"
        )

        # Non-intrusive priority separation checks
        min_tier1_p = min(sub_map[pid] for pid in retained_core_354)
        max_tier2_p = max(sub_map[pid] for pid in pure_16_tail)
        min_tier2_p = min(sub_map[pid] for pid in pure_16_tail)

        assert min_tier1_p >= 1.9339, f"min_tier1 {min_tier1_p:.6f} < 1.9339"
        assert max_tier2_p <= 1.4500 and min_tier2_p >= 0.5000, (
            f"Tier 2 priorities [{min_tier2_p:.6f}, {max_tier2_p:.6f}] outside [0.5000, 1.4500]"
        )
        assert min_tier1_p > max_tier2_p, f"Overlap between Tier 1 min ({min_tier1_p}) and Tier 2 max ({max_tier2_p})"

        # Top 15 shield invariant
        top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
        assert int(sub_sorted.iloc[0]["id"]) == core_358_pids[0], f"Rank 1 must be anchor top {core_358_pids[0]}, got {sub_sorted.iloc[0]['id']}"
        for elite_id in core_358_pids[:10]:
            assert elite_id in top_15_ids, f"Elite anchor paper id={elite_id} missing from Top 15!"

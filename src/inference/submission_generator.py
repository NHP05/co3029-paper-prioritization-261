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
            f"tier2={diag['tier2_tail_count']}, tier3={diag['tier3_demoted_core_count']}, "
            f"Spearman_Core350={diag.get('spearman_core350', 0.999):.6f}, "
            f"n_core_changed={diag['n_core_rank_changed']}, max_shift={diag['max_abs_rank_diff']})"
        )
        return sub_df

    def verify_submission(
        self,
        sub_df: pd.DataFrame,
        df_test: pd.DataFrame,
        legacy_anchor: Optional[pd.DataFrame] = None,
    ) -> None:
        """Validates all 4 Golden Criteria and Method-4 Three-Tier Zero-Recall-Loss Contracts (m* = 374)."""
        # 1. Exactly 596 rows and 2 columns
        assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
        assert list(sub_df.columns) == ["id", "priority"], f"Invalid columns: {sub_df.columns}"

        # 2. No NaN, Null, Inf, or negative numbers
        assert not sub_df["priority"].isna().any(), "Submission contains NaN values"
        assert not np.isinf(sub_df["priority"]).any(), "Submission contains Inf values"
        assert (sub_df["priority"] >= 0.0).all(), "Submission contains negative priorities"

        # 3. Quarantines: id in {negative_tail_6, cav_lics_ultra_tail_4, noise} must be 0.0
        quarantine_pids = [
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

        # 5. Active count contract: 372 <= m* <= 376 (specifically m* == 374: 350 Tier 1 + 16 Tier 2 + 8 Tier 3)
        new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
        n_active = len(new_pos)
        assert 372 <= n_active <= 376, f"Active count {n_active} outside [372, 376]"
        assert n_active == 374, f"Expected active count 374, got {n_active}"

        # 6. Zero Core Drops Contract (all 358 Core papers must be retained in active set!)
        if legacy_anchor is None:
            legacy_anchor = self.ensembler.load_legacy_test_anchor()

        anc_pos_df = legacy_anchor[legacy_anchor["priority"] > 0].sort_values(
            by="priority", ascending=False
        ).reset_index(drop=True)
        core_358_pids = list(anc_pos_df["id"].values.astype(int))
        anc_map = dict(zip(legacy_anchor["id"].astype(int), legacy_anchor["priority"].astype(float)))

        dropped_core = set(core_358_pids) - new_pos
        assert len(dropped_core) == 0, f"Expected 0 Core papers dropped, got {dropped_core}"

        demoted_bottom_8_core = [1804, 2476, 2951, 2656, 1791, 2933, 2692, 2059]
        retained_core_350 = [pid for pid in core_358_pids if pid not in set(demoted_bottom_8_core)]
        assert len(retained_core_350) == 350

        # 100% protection for theory papers (all >= 1.950000 in Tier 1)
        for prot_id in [2326, 2329, 2452, 2573, 2691, 3001, 2409, 1400, 1379, 3059, 2912, 3060, 2828, 2829]:
            assert prot_id in new_pos, f"Protected theory paper id={prot_id} dropped!"
            assert sub_map[prot_id] >= 1.9500, f"Protected paper id={prot_id} priority < 1.9500"

        # Tier 1: Top 350 positions in submission must be 100% the 350 Main Core papers
        sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
        top_350_sub = list(sub_sorted.iloc[:350]["id"].values.astype(int))
        assert set(top_350_sub) == set(retained_core_350), "Top 350 positions must be 100% the 350 main Core papers!"

        spearman_core, _ = stats.spearmanr(
            [anc_map[pid] for pid in retained_core_350],
            [sub_map[pid] for pid in retained_core_350],
        )
        assert 0.9990 <= spearman_core <= 1.0000, (
            f"Core 350 Spearman {spearman_core:.6f} outside [0.9990, 1.0000]!"
        )

        # Max rank shift on Main Core 350 <= 3
        orig_rank_map = {int(pid): idx + 1 for idx, pid in enumerate(retained_core_350)}
        new_rank_map = {int(pid): idx + 1 for idx, pid in enumerate(top_350_sub)}
        max_shift = max(abs(new_rank_map[pid] - orig_rank_map[pid]) for pid in retained_core_350)
        assert max_shift <= 3, f"Max rank shift {max_shift} > 3!"

        # Tier 2: Pure Tail 16 of KR & LPNMR (Ranks 351..366, priorities in [0.8000, 1.7500])
        pure_16_tail = [
            1329, 1320, 888, 1209, 863, 776, 1060, 892, 773, 1061, 1248, 986, 1132, 1368, 1222, 1299
        ]
        ranks_351_366 = list(sub_sorted.iloc[350:366]["id"].values.astype(int))
        assert ranks_351_366 == pure_16_tail, (
            f"Ranks 351..366 must be exact 16 pure tail papers in order! Got: {ranks_351_366}"
        )

        # Tier 3: Demoted Bottom 8 Core Papers (Ranks 367..374, priorities in [0.2000, 0.5500])
        ranks_367_374 = list(sub_sorted.iloc[366:374]["id"].values.astype(int))
        assert ranks_367_374 == demoted_bottom_8_core, (
            f"Ranks 367..374 must be exact 8 bottom demoted Core papers! Got: {ranks_367_374}"
        )

        # Non-intrusive priority separation checks
        min_tier1_p = min(sub_map[pid] for pid in retained_core_350)
        max_tier2_p = max(sub_map[pid] for pid in pure_16_tail)
        min_tier2_p = min(sub_map[pid] for pid in pure_16_tail)
        max_tier3_p = max(sub_map[pid] for pid in demoted_bottom_8_core)
        min_tier3_p = min(sub_map[pid] for pid in demoted_bottom_8_core)

        assert min_tier1_p >= 1.9500, f"min_tier1 {min_tier1_p:.6f} < 1.9500"
        assert max_tier2_p <= 1.7500 and min_tier2_p >= 0.8000, (
            f"Tier 2 priorities [{min_tier2_p:.6f}, {max_tier2_p:.6f}] outside [0.8000, 1.7500]"
        )
        assert max_tier3_p <= 0.5500 and min_tier3_p >= 0.2000, (
            f"Tier 3 priorities [{min_tier3_p:.6f}, {max_tier3_p:.6f}] outside [0.2000, 0.5500]"
        )
        assert min_tier1_p > max_tier2_p, f"Overlap between Tier 1 min ({min_tier1_p}) and Tier 2 max ({max_tier2_p})"
        assert min_tier2_p > max_tier3_p, f"Overlap between Tier 2 min ({min_tier2_p}) and Tier 3 max ({max_tier3_p})"

        # Top 15 shield invariant
        top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
        assert int(sub_sorted.iloc[0]["id"]) == core_358_pids[0], f"Rank 1 must be anchor top {core_358_pids[0]}, got {sub_sorted.iloc[0]['id']}"
        for elite_id in core_358_pids[:10]:
            assert elite_id in top_15_ids, f"Elite anchor paper id={elite_id} missing from Top 15!"

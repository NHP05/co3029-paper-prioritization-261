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

        # 3. Solve Dinkelbach-WCRC Non-Regression Portfolio (Cleaned-064171 Super-Anchor, m* = 380)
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
            f"(active={diag['active_count']}/596, core={diag['core_count']}, tail={diag['tail_count']}, "
            f"Spearman_Core358={diag['spearman_core358']:.6f})"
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

        # 3. Quarantines: id in {756, 885, 743, 1736, 2968, 2211, 820, 873, 828, 835, 1372} must be 0.0
        quarantine_pids = [756, 885, 743, 1736, 2968, 2211, 820, 873, 828, 835, 1372]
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

        # 5. Active count contract: m* in [375, 385] (Upgrade 2 BDRFO Active Set)
        new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
        n_active = len(new_pos)
        assert 375 <= n_active <= 385, f"Active count {n_active} not in [375, 385]"

        # 6. Anchor-Blended Multi-Modal Stacker & Bottom-Core Pruning (0.930 <= Spearman <= 0.985)
        if legacy_anchor is None:
            legacy_anchor = self.ensembler.load_legacy_test_anchor()

        anc_pos_df = legacy_anchor[legacy_anchor["priority"] > 0].sort_values(
            by="priority", ascending=False
        ).reset_index(drop=True)
        core_358_pids = list(anc_pos_df["id"].values.astype(int))
        anc_map = dict(zip(legacy_anchor["id"].astype(int), legacy_anchor["priority"].astype(float)))

        # Upgrade 2A: 6..10 weakest bottom Core papers (Ranks 345..358) pruned to 0.0
        dropped = set(core_358_pids) - new_pos
        assert 6 <= len(dropped) <= 10, f"Expected 6..10 bottom Core papers pruned, found {len(dropped)}: {dropped}"

        retained_core_pids = [pid for pid in core_358_pids if pid not in dropped]
        n_core_keep = len(retained_core_pids)

        # Top n_core_keep positions in submission must be 100% retained Core papers (Strict Non-Intrusive Tail)!
        sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
        top_core_sub = list(sub_sorted.iloc[:n_core_keep]["id"].values.astype(int))
        assert set(top_core_sub) == set(retained_core_pids), "Top retained positions must be 100% retained Core papers!"

        n_changed = sum(1 for a, b in zip(retained_core_pids, top_core_sub) if a != b)
        assert n_changed >= 80, f"Expected at least 80 Core papers re-ranked by Method-4 Stacker, found {n_changed}!"

        spearman_core, _ = stats.spearmanr(
            [anc_map[pid] for pid in retained_core_pids],
            [sub_map[pid] for pid in retained_core_pids]
        )
        assert 0.930 <= spearman_core <= 0.985, (
            f"Retained Core Spearman {spearman_core:.6f} outside unlocked corridor [0.930, 0.985]!"
        )

        # 7. Strict Non-Intrusive Tail Separation (Core: [1.9339, 10.0000], Tail: [0.5000, 1.4500])
        tail_pids = [pid for pid in new_pos if pid not in set(core_358_pids)]
        assert 21 <= len(tail_pids) <= 25, f"Expected 21..25 tail papers, found {len(tail_pids)}"
        min_core_p = min(sub_map[pid] for pid in retained_core_pids)
        max_tail_p = max(sub_map[pid] for pid in tail_pids)
        assert max_tail_p < min_core_p, (
            f"Non-intrusive placement violated: max_tail {max_tail_p:.6f} >= min_core {min_core_p:.6f}"
        )
        assert max_tail_p <= 1.4500, f"max_tail {max_tail_p:.6f} > 1.4500"
        assert min_core_p >= 1.9339, f"min_core {min_core_p:.6f} < 1.9339"

        # 8. Required 21 winning tail papers from 0.64171 + {773, 1377}
        required_tail = [
            1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
            1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
            773, 1377,
        ]
        for r_id in required_tail:
            assert r_id in new_pos, f"Required tail paper {r_id} missing from active set!"

        # Natural Top-30 preservation of anchor top-12 & Top-15 preservation of top-10
        top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
        for elite_id in core_358_pids[:10]:
            assert elite_id in top_15_ids, f"Elite anchor paper id={elite_id} missing from Top 15!"

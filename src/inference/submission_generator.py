"""Submission generator orchestrating test inference, BDRFO, and contract verification."""

from __future__ import annotations
import os
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader
from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor
from src.features.feature_pipeline import FeaturePipeline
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
        test_path: str = "data/raw/Test.csv",
    ) -> pd.DataFrame:
        """Executes full inference on Test data and outputs validated submission.csv.

        Returns:
            pd.DataFrame with 596 rows and columns ['id', 'priority'].
        """
        logger.info(f"Generating submission from: {test_path}")

        # 1. Clean RTF and preprocess
        df_test_raw = RTFCleaner.clean_test_csv(test_path)
        df_test = Preprocessor.process_dataframe(df_test_raw)

        # 2. Extract features
        X_dense_test, X_sparse_test = feature_pipeline.transform(df_test)
        venues_test = df_test["venue"].values

        # 3. Predict Stage 1 survival and Stage 2 conditional gain
        r_new, _ = stage1_model.predict_survival_probability(X_dense_test, X_sparse_test, venues_test)
        g_cond_new = stage2_model.predict_conditional_gain(X_dense_test, X_sparse_test)

        # 4. Supremacy Ensemble with 0.63839 Anchor
        r_blended, g_star_blended = self.ensembler.blend_test(df_test, r_new, g_cond_new)

        # 5. BDRFO Optimization
        fm_mask = df_test["is_frontmatter_collision"].values == 1
        priorities, active_mask, diag = self.solver.optimize(
            r_hat=r_blended,
            g_hat_star=g_star_blended,
            venues=venues_test,
            is_frontmatter=fm_mask,
        )

        # Build submission DataFrame
        sub_df = pd.DataFrame({
            "id": df_test["id"].values,
            "priority": priorities,
        })

        # 6. Verify 4 Golden Submission Standards
        self.verify_submission(sub_df, df_test)

        # Save to disk
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        sub_df.to_csv(self.output_path, index=False)
        logger.info(f"Saved verified submission to: {self.output_path} (active={np.sum(priorities > 0)}/596)")

        return sub_df

    def verify_submission(self, sub_df: pd.DataFrame, df_test: pd.DataFrame) -> None:
        """Validates all 4 Golden Criteria for submission.csv."""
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

        # 4. Strictly distinct positive values (0 tie-breaks)
        is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
        assert is_valid_tie, f"Duplicate positive priorities found! (num_dup={num_dup}, min_delta={min_delta})"

        logger.info("Submission passed all 4 Golden Standards successfully!")

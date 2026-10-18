"""Inference predictor orchestrating Test Set prediction and validated submission generation."""

from __future__ import annotations

from typing import Any

from src.data.loader import DataLoader
from src.inference.postprocessor import SubmissionPostprocessor
from src.utils.logger import get_logger
from src.utils.system_env import load_all_configs
from src.validation.cross_validator import CrossValidationEngine


class InferencePredictor:
    """Runs end-to-end training + OOF per-venue threshold optimization + Test Set inference."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        self.loader = DataLoader(self.config)
        self.cv_engine = CrossValidationEngine(self.config)
        self.postprocessor = SubmissionPostprocessor(self.config)
        self.logger = get_logger("co3029.predictor")

    def run_full_train_and_inference(self) -> dict[str, Any]:
        """Load datasets, run 8-fold CV, predict on Test.csv using per-venue tau*, and export submission.csv."""
        train_df, test_df, _ = self.loader.load_all(save_processed=True)
        cv_results = self.cv_engine.run_cv(train_df, test_df)

        assert self.cv_engine.X_test_tab_ is not None
        assert self.cv_engine.test_proc_ is not None

        venues_test = self.cv_engine.test_proc_["venue"].to_numpy()
        test_preds_df = self.cv_engine.pipeline.predict_test(
            self.cv_engine.X_test_tab_,
            self.cv_engine.X_test_sparse_,
            venues_test=venues_test,
            calibrate_zero_rate=True,
        )

        test_ids = self.cv_engine.test_proc_["id"].to_numpy()
        priorities = test_preds_df["priority"].to_numpy()

        sub_df, validation_report, sub_path = self.postprocessor.format_and_save(
            test_ids=test_ids,
            priorities=priorities,
            save_timestamped=True,
        )

        return {
            "cv_results": cv_results,
            "test_predictions_df": test_preds_df,
            "submission_df": sub_df,
            "validation_report": validation_report,
            "submission_path": sub_path,
        }

"""Script to run full training, threshold optimization, and generate validated submission.csv."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Any
import pandas as pd

from scripts.run_train_cv import export_cv_artifacts
from src.inference.predictor import InferencePredictor
from src.utils.logger import get_logger
from src.utils.system_env import load_all_configs, resolve_path, set_global_seed


def run_inference() -> dict[str, Any]:
    """Execute full Two-Stage training, CV evaluation, and Test Set submission generation."""
    config = load_all_configs()
    set_global_seed(int(config.get("project", {}).get("seed", 42)))
    logger = get_logger("co3029.run_inference")

    predictor = InferencePredictor(config)
    output = predictor.run_full_train_and_inference()

    fig_dir = resolve_path(config.get("paths", {}).get("figures_dir", "reports/figures"))
    tbl_dir = resolve_path(config.get("paths", {}).get("tables_dir", "reports/tables"))
    export_cv_artifacts(
        predictor.cv_engine,
        output["cv_results"],
        fig_dir,
        tbl_dir,
        test_preds_df=output["test_predictions_df"],
    )

    val_rep = output["validation_report"]
    pd.DataFrame([val_rep]).to_csv(tbl_dir / "submission_validation_summary.csv", index=False)
    logger.info(f"Submission successfully generated and verified: {val_rep}")
    return output


if __name__ == "__main__":
    run_inference()

"""Execution script for Method2 Breakthrough Architecture.
Runs 8-Fold Cross-Validation, Tri-Metric Evaluation Gate, and Generates Submissions.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import yaml

from src.data.forensics_preprocessor import load_raw_data_with_forensics
from src.models.method2_pipeline import Method2UnifiedPipeline


def validate_final_submission(csv_path: str | Path) -> None:
    """Validate 4 strict competition submission rules."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Submission file missing at {path}")

    df = pd.read_csv(path)
    if len(df) != 596:
        raise ValueError(f"Submission must have exactly 596 rows, got {len(df)}")
    if list(df.columns) != ["id", "priority"]:
        raise ValueError(f"Columns must be exactly ['id', 'priority'], got {list(df.columns)}")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in submission.")
    if df["priority"].isna().any() or np.isinf(df["priority"]).any():
        raise ValueError("NaN or Inf found in submission priorities.")

    # Recommended papers must have distinct priority values
    pos_prio = df[df["priority"] > 0]["priority"]
    if pos_prio.duplicated().any():
        raise ValueError("Recommended papers (priority > 0) must have unique priority values.")

    print(f"[+] Submission validation PASSED 100%! ({len(df)} rows, {len(pos_prio)} recommended, {596 - len(pos_prio)} filtered)")


def main():
    parser = argparse.ArgumentParser(description="Run Method2 Unified Breakthrough Pipeline")
    parser.add_argument("--config", default="configs/method2_config.yaml", help="Path to config file")
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    print("=" * 75)
    print("      METHOD2: UNIFIED DINKELBACH-KNAPSACK FRACTIONAL RANKING")
    print("      & MONDRIAN CONFORMAL RISK CONTROL (CO3029 HK261)")
    print("=" * 75)

    start_time = time.time()

    train_path = config.get("paths", {}).get("train_data", "data/raw/train.csv")
    test_path = config.get("paths", {}).get("test_data", "data/raw/Test.csv")
    sub_method2_path = config.get("paths", {}).get("method2_submission_output", "submissions/submission_method2.csv")
    sub_main_path = config.get("paths", {}).get("submission_output", "submissions/submission.csv")

    # 1. Load Data with Deep Forensics
    print(f"[*] Loading raw datasets with deep forensics: {train_path} & {test_path}...")
    df_train, df_test = load_raw_data_with_forensics(train_path, test_path)

    # 2. Instantiate and Run Pipeline
    pipeline = Method2UnifiedPipeline(config=config)
    oof_priorities, test_priorities, metrics = pipeline.fit_and_evaluate(df_train, df_test)

    # 3. Save Submissions
    Path("submissions").mkdir(parents=True, exist_ok=True)
    df_sub = pd.DataFrame({
        "id": df_test["id"].astype(str),
        "priority": np.round(test_priorities, 8),
    })

    df_sub.to_csv(sub_method2_path, index=False)
    print(f"[+] Method2 submission saved to: {sub_method2_path}")

    df_sub.to_csv(sub_main_path, index=False)
    print(f"[+] Synced main submission: {sub_main_path}")

    # 4. Strict Validation
    validate_final_submission(sub_main_path)

    elapsed = time.time() - start_time
    print("\n" + "=" * 75)
    print("                   TRI-METRIC VALIDATION RESULTS")
    print("=" * 75)
    print(f"1. Full 8-Fold OOF Score        : {metrics['OOF_Full_Score']:.4f}  (Q={metrics['OOF_Full_Q']:.4f}, R={metrics['OOF_Full_R']:.4f})")
    print(f"2. Non-ICLP 8-Fold OOF Score    : {metrics['OOF_Non_ICLP_Score']:.4f}  (Q={metrics['OOF_Non_ICLP_Q']:.4f}, R={metrics['OOF_Non_ICLP_R']:.4f})")
    print(f"3. Monte Carlo Sim-298 (500 MC) : {metrics['Monte_Carlo_Sim298_Mean']:.4f} \u00b1 {metrics['Monte_Carlo_Sim298_Std']:.4f}")
    print(f"   CVaR-5% Tail Risk Bound      : {metrics['Monte_Carlo_Sim298_CVaR5']:.4f}")
    print(f"4. Selected Test Papers (m*)    : {metrics['m_selected_test']} / 596 (Filter Ratio: {metrics['filtering_ratio_test']*100:.2f}%)")
    print(f"5. Total Execution Time         : {elapsed:.2f} seconds")
    print("=" * 75)


if __name__ == "__main__":
    main()

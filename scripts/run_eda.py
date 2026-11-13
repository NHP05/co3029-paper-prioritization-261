"""Exploratory Data Analysis script reading strictly from data/processed/."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from scripts._runtime_utils import load_clean_data
from src.utils.logger import get_logger

logger = get_logger("EDA")


def run_eda(
    processed_dir: str = "data/processed",
    tables_dir: str = "reports/tables",
) -> None:
    """Compute honest distribution, missingness, domain, and frontmatter summaries."""
    logger.info(f"Running EDA on processed datasets in {processed_dir}...")
    os.makedirs(tables_dir, exist_ok=True)

    train_proc, test_proc = load_clean_data({
        "raw_dir": "data/raw",
        "raw_train": "data/raw/train.csv",
        "raw_test": "data/raw/Test.csv",
        "processed_dir": processed_dir,
    })

    venue_label_dist = pd.crosstab(train_proc["venue"], train_proc["Label"], margins=True)
    venue_label_dist.to_csv(os.path.join(tables_dir, "label_venue_distribution.csv"))

    missing_summary = pd.DataFrame({
        "train_missing": train_proc.isna().sum(),
        "train_missing_pct": (train_proc.isna().sum() / max(len(train_proc), 1)) * 100.0,
        "test_missing": test_proc.isna().sum(),
        "test_missing_pct": (test_proc.isna().sum() / max(len(test_proc), 1)) * 100.0,
    })
    missing_summary.to_csv(os.path.join(tables_dir, "missing_value_summary.csv"))

    domain_rows = [
        {
            "split": "train_hist",
            "n_rows": int((~train_proc["is_target_domain"].astype(bool)).sum()),
            "n_frontmatter": int(
                ((~train_proc["is_target_domain"].astype(bool)) & train_proc["is_frontmatter"].astype(bool)).sum()
            ),
            "n_authors_missing": int(
                ((~train_proc["is_target_domain"].astype(bool)) & train_proc["authors_missing"].astype(bool)).sum()
            ),
        },
        {
            "split": "train_target",
            "n_rows": int(train_proc["is_target_domain"].astype(bool).sum()),
            "n_frontmatter": int(
                (train_proc["is_target_domain"].astype(bool) & train_proc["is_frontmatter"].astype(bool)).sum()
            ),
            "n_authors_missing": int(
                (train_proc["is_target_domain"].astype(bool) & train_proc["authors_missing"].astype(bool)).sum()
            ),
        },
        {
            "split": "test",
            "n_rows": int(len(test_proc)),
            "n_frontmatter": int(test_proc["is_frontmatter"].astype(bool).sum()),
            "n_authors_missing": int(test_proc["authors_missing"].astype(bool).sum()),
        },
    ]
    pd.DataFrame(domain_rows).to_csv(os.path.join(tables_dir, "domain_split_summary.csv"), index=False)
    logger.info(f"Saved EDA summary tables under {tables_dir}")


if __name__ == "__main__":
    run_eda()

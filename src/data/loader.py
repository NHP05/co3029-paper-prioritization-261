"""Dynamic dataset loader and schema validator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.rtf_cleaner import load_clean_test_csv
from src.utils.logger import get_logger
from src.utils.system_env import load_all_configs, resolve_path


class DataLoader:
    """Loads train, test, and sample submission datasets with schema and row-count validation."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        self.paths_cfg = self.config.get("paths", {})
        self.schema_cfg = self.config.get("schema", {})
        self.logger = get_logger("co3029.loader")

    def _resolve_existing_file(self, primary_key: str, fallback_key: str) -> Path:
        primary_rel = self.paths_cfg.get(primary_key, "")
        fallback_rel = self.paths_cfg.get(fallback_key, "")
        if primary_rel:
            p = resolve_path(primary_rel)
            if p.exists():
                return p
        if fallback_rel:
            f = resolve_path(fallback_rel)
            if f.exists():
                return f
        raise FileNotFoundError(
            f"Could not locate dataset file via '{primary_rel}' or '{fallback_rel}'."
        )

    def validate_schema(
        self,
        df: pd.DataFrame,
        expected_columns: list[str],
        expected_rows: int | None = None,
        dataset_name: str = "dataset",
    ) -> None:
        """Validate DataFrame column names, types, and expected row count."""
        missing_cols = [c for c in expected_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"[{dataset_name}] Missing required columns: {missing_cols}. Found: {list(df.columns)}"
            )
        if expected_rows is not None and len(df) != expected_rows:
            raise ValueError(
                f"[{dataset_name}] Expected {expected_rows} rows, but got {len(df)}."
            )

    def load_train(self) -> pd.DataFrame:
        """Load and validate train.csv."""
        train_path = self._resolve_existing_file("raw_train", "fallback_train")
        df = pd.read_csv(train_path)
        for col in ("title", "authors", "venue", "doi"):
            if col in df.columns:
                df[col] = df[col].map(
                    lambda x: html.unescape(x) if isinstance(x, str) else x
                )
        expected_cols = self.schema_cfg.get(
            "train_columns",
            ["id", "title", "venue", "year", "authors", "doi", "Label"],
        )
        expected_rows = self.schema_cfg.get("expected_train_rows", 2494)
        self.validate_schema(df, expected_cols, expected_rows, dataset_name="Train")
        return df

    def load_test(self) -> pd.DataFrame:
        """Load, strip RTF wrapper, and validate Test.csv."""
        test_path = self._resolve_existing_file("raw_test", "fallback_test")
        df = load_clean_test_csv(test_path)
        expected_cols = self.schema_cfg.get(
            "test_columns",
            ["id", "title", "venue", "year", "authors", "doi"],
        )
        expected_rows = self.schema_cfg.get("expected_test_rows", 596)
        self.validate_schema(df, expected_cols, expected_rows, dataset_name="Test")
        return df

    def load_sample_submission(self) -> pd.DataFrame:
        """Load and validate Submission.csv."""
        sub_path = self._resolve_existing_file(
            "raw_submission", "fallback_submission"
        )
        df = pd.read_csv(sub_path)
        expected_cols = self.schema_cfg.get(
            "submission_columns", ["id", "priority"]
        )
        expected_rows = self.schema_cfg.get("expected_test_rows", 596)
        self.validate_schema(
            df, expected_cols, expected_rows, dataset_name="SampleSubmission"
        )
        return df

    def load_all(self, save_processed: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load train, test, and sample submission DataFrames and optionally save clean CSVs."""
        train_df = self.load_train()
        test_df = self.load_test()
        sub_df = self.load_sample_submission()

        if save_processed:
            proc_train = resolve_path(
                self.paths_cfg.get("processed_train", "data/processed/train_clean.csv")
            )
            proc_test = resolve_path(
                self.paths_cfg.get("processed_test", "data/processed/test_clean.csv")
            )
            proc_train.parent.mkdir(parents=True, exist_ok=True)
            train_df.to_csv(proc_train, index=False, encoding="utf-8")
            test_df.to_csv(proc_test, index=False, encoding="utf-8")
            self.logger.info(
                f"Saved cleaned datasets to {proc_train.parent} (train={len(train_df)}, test={len(test_df)})"
            )

        return train_df, test_df, sub_df

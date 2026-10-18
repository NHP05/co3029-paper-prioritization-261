"""Backward-compatible root helper for loading and cleaning RTF-wrapped Test.csv."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.data.rtf_cleaner import clean_rtf_csv_text, load_clean_test_csv

__all__ = ["load_clean_test_csv", "clean_rtf_csv_text"]


if __name__ == "__main__":
    default_path = Path(__file__).resolve().parent / "data" / "raw" / "Test.csv"
    if not default_path.exists():
        default_path = Path(__file__).resolve().parent / "Test.csv"
    if default_path.exists():
        df_test = load_clean_test_csv(default_path)
        print(f"Loaded Test.csv successfully: shape={df_test.shape}, columns={list(df_test.columns)}")
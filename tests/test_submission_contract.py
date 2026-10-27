"""Test final submission contract compliance."""

from __future__ import annotations
import os
import pytest
import pandas as pd
import numpy as np

from src.inference.submission_generator import SubmissionGenerator
from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor


def test_submission_exists_and_compliant() -> None:
    """Verifies that submissions/submission.csv satisfies all 4 Golden Criteria if generated."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated. Run inference first.")

    sub_df = pd.read_csv(sub_path)
    test_raw = RTFCleaner.clean_test_csv("data/raw/Test.csv")
    test_proc = Preprocessor.process_dataframe(test_raw)

    gen = SubmissionGenerator()
    gen.verify_submission(sub_df, test_proc)

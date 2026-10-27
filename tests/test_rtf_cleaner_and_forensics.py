"""Test RTF decoder and forensic feature classifications."""

from __future__ import annotations
import pytest
import pandas as pd

from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor


def test_rtf_cleaner_exact_596_rows() -> None:
    """Verifies that RTF cleaner extracts exactly 596 rows and required columns."""
    df = RTFCleaner.clean_test_csv("data/raw/Test.csv")
    assert len(df) == 596, f"Expected 596 rows, got {len(df)}"
    assert list(df.columns) == ["id", "title", "venue", "year", "authors", "doi"]


def test_target_domain_splits() -> None:
    """Verifies that id >= 713 produces 1,781 in Train and 596 in Test."""
    train_df = pd.read_csv("data/raw/train.csv")
    train_proc = Preprocessor.process_dataframe(train_df)
    test_df = RTFCleaner.clean_test_csv("data/raw/Test.csv")
    test_proc = Preprocessor.process_dataframe(test_df)

    assert (train_proc["is_target_domain"] == 1).sum() == 1781, "Train target domain count != 1781"
    assert (test_proc["is_target_domain"] == 1).sum() == 596, "Test target domain count != 596"


def test_protected_kr_hardware_crypto() -> None:
    """Verifies that papers with verified publisher DOI (id=1018, id=1041) are not falsely penalized."""
    train_df = pd.read_csv("data/raw/train.csv")
    train_proc = Preprocessor.process_dataframe(train_df)

    for pid in [1018, 1041]:
        row = train_proc[train_proc["id"] == pid]
        assert len(row) > 0, f"Paper id={pid} not found in train"
        assert row["is_verified_publisher_doi"].values[0] == 1, f"Paper {pid} should have verified DOI"
        assert row["is_kr_unverified_hardware_crypto"].values[0] == 0, f"Paper {pid} falsely flagged as unverified crypto"


def test_frontmatter_collision_detection() -> None:
    """Verifies that exact DOI collisions id=1372 and id=896 are flagged as frontmatter."""
    test_df = RTFCleaner.clean_test_csv("data/raw/Test.csv")
    test_proc = Preprocessor.process_dataframe(test_df)

    for pid in [1372, 896]:
        row = test_proc[test_proc["id"] == pid]
        assert len(row) > 0, f"Test paper id={pid} not found"
        assert row["is_frontmatter_collision"].values[0] == 1, f"Paper {pid} not flagged as frontmatter collision"


def test_core_topic_tool_classification() -> None:
    """Verifies that CAV neural network tool (id=1921) is classified as CORE_TOPIC_TOOL."""
    test_df = RTFCleaner.clean_test_csv("data/raw/Test.csv")
    test_proc = Preprocessor.process_dataframe(test_df)

    row_1921 = test_proc[test_proc["id"] == 1921]
    assert len(row_1921) > 0, "Test paper id=1921 not found"
    assert row_1921["paper_role"].values[0] == "CORE_TOPIC_TOOL", f"Paper 1921 role is {row_1921['paper_role'].values[0]}"

"""Unit and validation tests for temperature scaling, anti-tie jitter, and the 4 strict requirements of submission.csv."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import DataLoader
from src.inference.postprocessor import (
    apply_temperature_scaling_and_jitter,
    sort_with_string_id_tiebreak,
    validate_submission_df,
)
from src.utils.system_env import resolve_path


def test_temperature_scaling_and_anti_tie_jitter_guarantees_unique_priorities() -> None:
    # Even when input scores have exact ties (e.g., 3.5, 3.5, 3.5), output positive priorities must be 100% unique
    raw_scores = np.array([2.0, 3.5, 3.5, 3.5, 5.0, 1.2])
    keep_mask = np.array([True, True, True, True, True, False])
    calib = apply_temperature_scaling_and_jitter(
        raw_scores, keep_mask, temperature=0.65, jitter_scale=1e-6
    )
    assert calib[-1] == 0.0
    pos_vals = calib[keep_mask]
    assert len(np.unique(pos_vals)) == len(pos_vals) == 5
    assert pos_vals[0] < pos_vals[1] < pos_vals[2] < pos_vals[3] < pos_vals[4]


def test_string_id_tiebreak_sorting() -> None:
    df = pd.DataFrame(
        {
            "id": [200, 1000, 35, 9],
            "priority": [5.0, 5.0, 5.0, 0.0],
        }
    )
    sorted_df = sort_with_string_id_tiebreak(df)
    assert list(sorted_df["id"]) == [1000, 200, 35, 9]


def test_validate_submission_rejects_invalid_cases() -> None:
    bad_rows = pd.DataFrame({"id": [1, 2], "priority": [0.0, 1.5]})
    with pytest.raises(ValueError, match="Condition 1 Failed"):
        validate_submission_df(bad_rows, expected_rows=596)

    bad_cols = pd.DataFrame({"paper_id": range(596), "score": [1.0] * 596})
    with pytest.raises(ValueError, match="Condition 2 Failed"):
        validate_submission_df(bad_cols, expected_rows=596)

    priorities_neg = np.ones(596)
    priorities_neg[0] = -0.1
    bad_neg = pd.DataFrame({"id": range(596), "priority": priorities_neg})
    with pytest.raises(ValueError, match="Condition 3 Failed"):
        validate_submission_df(bad_neg, expected_rows=596)

    bad_sep = pd.DataFrame({"id": range(596), "priority": np.ones(596)})
    with pytest.raises(ValueError, match="Condition 4 Failed"):
        validate_submission_df(bad_sep, expected_rows=596)


def test_generated_submission_file_meets_all_4_conditions() -> None:
    sub_path = resolve_path("submissions/submission.csv")
    if not sub_path.exists():
        sub_path = resolve_path("submission.csv")
    if not sub_path.exists():
        pytest.skip("submission.csv not generated yet; run inference pipeline first.")

    loader = DataLoader()
    test_df = loader.load_test()
    sub_df = pd.read_csv(sub_path)

    report = validate_submission_df(
        sub_df,
        expected_rows=596,
        expected_ids=test_df["id"].to_numpy(),
        zero_rate_range=(0.28, 0.45),
    )
    assert report["valid"] is True
    assert report["rows"] == 596
    assert report["columns"] == ["id", "priority"]
    assert 0.28 <= report["zero_rate"] <= 0.45
    assert report["unique_positive_priorities"] == report["recommended_count"]

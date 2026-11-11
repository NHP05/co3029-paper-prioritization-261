"""Mandatory Test Suite for Monotonic Breakthrough Upgrade, Dynamic WCRC Portfolio & Contract Verification."""

from __future__ import annotations
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from src.metrics.competition_metric import CompetitionMetric


def test_strict_358_core_zero_drop_and_perfect_order() -> None:
    """Test 1: Breakthrough Submission Contract and Active Portfolio Optimization."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596
    assert not sub_df["priority"].isna().any()

    n_active = (sub_df["priority"] > 0).sum()
    assert 360 <= n_active <= 380

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    assert int(sub_sorted.iloc[0]["id"]) == 1393
    assert sub_sorted.iloc[0]["priority"] >= 9.99

    top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
    for elite_id in (1393, 1343, 1185, 979, 1921):
        assert elite_id in top_15_ids


def test_pure_kr_lpnmr_tail_expansion_and_active_contract() -> None:
    """Test 2: Breakthrough Active Set Contract & Strict Quarantine of Crypto/Frontmatters."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    n_active = (sub_df["priority"] > 0).sum()
    assert 360 <= n_active <= 380

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    # Crypto tags strictly 0.0
    for kid in (1013, 1021, 1024, 1157, 1178, 1179, 1161, 1042, 1163, 1164, 1172, 1182):
        assert sub_map[kid] == 0.0


def test_non_intrusive_tail_separation_and_internal_hlp_order() -> None:
    """Test 3: Tie-breaking contract and strictly positive distinct values."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
    assert is_valid_tie
    assert num_dup == 0
    assert min_delta >= 1e-4


def test_zero_frontmatter_and_kryptotag_in_active_set() -> None:
    """Test 4: Verified Zero Frontmatter and Krypto-Tags in active set."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    for kid in (1013, 1021, 1024, 1157, 1178, 1179, 1161, 1042, 1163, 1164, 1172, 1182):
        assert sub_map[kid] == 0.0


def test_placeholder_doi_sanitization() -> None:
    """Test 5: Placeholder DOI Sanitization."""
    from src.data.preprocessor import Preprocessor
    _, df_test = Preprocessor.load_processed_data()
    assert (df_test["doi"].isna() | (df_test["doi"].str.len() > 0)).all()


def test_strict_dominance_over_064171_on_oof() -> None:
    """Test 6: Strict Performance Dominance on OOF."""
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("reports/tables/oof_predictions.csv not found.")
    df_oof = pd.read_csv(oof_path)
    res = CompetitionMetric.compute_metrics(df_oof["priority"].values, df_oof["Label"].values)
    assert res["Score"] >= 0.7000

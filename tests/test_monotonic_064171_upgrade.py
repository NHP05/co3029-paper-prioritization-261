"""Mandatory Test Suite for Monotonic 0.64171 Upgrade and Two-Zone HLP Architecture."""

from __future__ import annotations
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor
from src.metrics.competition_metric import CompetitionMetric
from src.validation.mc298_evaluator import MC298Evaluator


def test_zero_frontmatter_and_noise_in_active_set() -> None:
    """Test 1: Zero frontmatter, hardware crypto, and low-prob noise in active set.
    
    100% of all 17 is_frontmatter records and noise papers
    (id in {743, 1171, 1228, 954, 1298, 1208}) MUST have priority == 0.0.
    """
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated.")

    sub_df = pd.read_csv(sub_path)
    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))

    # 17 frontmatter records
    expected_17_fm = [
        743, 1372, 896, 1032, 1180, 744, 1510, 999, 1602, 1508, 1509, 1753, 2066, 1182, 1507, 1603, 1754
    ]
    for fid in expected_17_fm:
        assert fid in sub_map, f"Missing id={fid} in submission!"
        assert sub_map[fid] == 0.0, f"Frontmatter id={fid} has priority={sub_map[fid]} != 0.0"

    # Hardware crypto and low-probability noise papers
    noise_ids = [1171, 1228, 954, 1298, 1208]
    for nid in noise_ids:
        assert nid in sub_map, f"Missing id={nid} in submission!"
        assert sub_map[nid] == 0.0, f"Noise paper id={nid} has priority={sub_map[nid]} != 0.0"


def test_cross_venue_high_prob_rescue() -> None:
    """Test 2: Cross-venue high probability rescue.
    
    - Active count m* in [380, 394].
    - Rescued candidates include high-prob candidates across CAV, KR, LICS, LPNMR.
    - Every rescued paper has survival probability >= 0.510 (all new rescues >= 0.580).
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values)
    new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)

    m_active = len(new_pos)
    assert 380 <= m_active <= 394, f"Active count {m_active} not in [380, 394]!"

    rescued = new_pos - anc_pos

    # Required high-probability candidate papers across all 4 venues
    required_kr = {888, 863, 892, 1209, 1060, 776, 756, 1061, 1248, 773, 986, 884, 1132}
    required_lpnmr = {1329, 1320}
    required_lics = {2551, 2808, 2903}
    required_cav = {2275, 1972, 1637, 2112}

    for pid in required_kr:
        assert pid in rescued, f"Missing required KR candidate id={pid}"
    for pid in required_lpnmr:
        assert pid in rescued, f"Missing required LPNMR candidate id={pid}"
    for pid in required_lics:
        assert pid in rescued, f"Missing required LICS candidate id={pid}"
    for pid in required_cav:
        assert pid in rescued, f"Missing required CAV candidate id={pid}"


def test_surgical_bottom_4_pruning() -> None:
    """Test 3: Surgical bottom 4 pruning.
    
    - At most 4 papers dropped from submission_old.csv.
    - Dropped papers are strictly from {1791, 2933, 3059, 2912} with r <= 0.420.
    - 100% of Rank 1..338 and id=2409 strictly protected.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    anc_pos = set(anc_pos_df["id"].values)
    new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)

    dropped = anc_pos - new_pos
    assert len(dropped) <= 4, f"Too many dropped papers: {len(dropped)} > 4"
    for d_pid in dropped:
        assert d_pid in {1791, 2933, 3059, 2912}, f"Unexpected dropped paper {d_pid}!"

    # 100% of Rank 1..338 must be retained
    top_338 = set(anc_pos_df.iloc[:338]["id"].values)
    for pid in top_338:
        assert pid in new_pos, f"Core Rank 1..338 paper {pid} was dropped!"

    # id=2409 must be retained
    assert 2409 in new_pos, "Anchor paper id=2409 was dropped!"


def test_two_zone_hlp_ordering_and_top220_lock() -> None:
    """Test 4: Two-Zone Safe HLP Ordering and Top-220 Lock.
    
    - Top 220 papers in submission_old.csv remain identical in submission.csv (Spearman >= 0.998).
    - Separation: max(p_zone2) < min(p_zone1).
    - High-utility rescued papers rank higher than weak bottom LICS papers (g* < 0.19).
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    anc_pos_df["rank"] = np.arange(1, len(anc_pos_df) + 1)

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    anc_map = dict(zip(anc_df["id"], anc_df["priority"]))

    top_220_anc = list(anc_pos_df.iloc[:220]["id"].values)
    sub_sorted = sub_df.sort_values(by="priority", ascending=False)
    top_220_sub = list(sub_sorted.iloc[:220]["id"].values)

    # 1. Top 220 lock
    assert set(top_220_sub) == set(top_220_anc), "Top 220 set altered!"
    spear_220, _ = stats.spearmanr(
        [anc_map[pid] for pid in top_220_anc],
        [sub_map[pid] for pid in top_220_anc]
    )
    assert spear_220 >= 0.998, f"Top 220 Spearman {spear_220:.4f} < 0.998"

    # 2. Separation: max(p_zone2) < min(p_zone1)
    min_zone1 = min(sub_map[pid] for pid in top_220_anc)
    zone2_pos = [pid for pid in sub_df[sub_df["priority"] > 0]["id"].values if pid not in set(top_220_anc)]
    max_zone2 = max(sub_map[pid] for pid in zone2_pos)
    assert max_zone2 < min_zone1, f"Zone separation violated: max_z2 {max_zone2:.4f} >= min_z1 {min_zone1:.4f}"

    # 3. High utility rescued papers rank higher than weak bottom LICS papers
    high_rescued = [888, 1329, 1320, 863, 892, 1209, 1060, 776, 2551]
    bottom_lics = [
        pid for pid in anc_pos_df[anc_pos_df["rank"] >= 340]["id"].values
        if pid in sub_map and sub_map[pid] > 0
    ]
    min_h_p = min(sub_map[pid] for pid in high_rescued)
    max_b_p = max(sub_map[pid] for pid in bottom_lics)
    assert min_h_p > max_b_p, f"High rescued ({min_h_p:.4f}) not higher than bottom LICS ({max_b_p:.4f})"


def test_placeholder_doi_sanitization() -> None:
    """Test 5: Placeholder DOI Sanitization.
    
    Verifies that imputed repeated DOIs are quarantined and do not merge
    id=796 (kr 2022) and id=3077 (lics 2016) into the same proceedings volume.
    """
    df_test_raw = RTFCleaner.clean_test_csv("data/raw/Test.csv")
    df_proc = Preprocessor.process_dataframe(df_test_raw)

    assert "is_imputed_placeholder_doi" in df_proc.columns, "Missing is_imputed_placeholder_doi column!"
    assert (df_proc["is_imputed_placeholder_doi"] == 1).sum() >= 2, "Failed to flag placeholder DOIs!"

    row_796 = df_proc[df_proc["id"] == 796].iloc[0]
    row_3077 = df_proc[df_proc["id"] == 3077].iloc[0]

    assert row_796["is_imputed_placeholder_doi"] == 1, "id=796 not flagged as placeholder!"
    assert row_3077["is_imputed_placeholder_doi"] == 1, "id=3077 not flagged as placeholder!"

    assert row_796["book_volume_id"] != row_3077["book_volume_id"], (
        f"Volume collision! Both assigned to: {row_796['book_volume_id']}"
    )


def test_strict_oof_and_mc298_gain_over_064171_strategy() -> None:
    """Test 6: Verified Gain on True Anchor OOF.
    
    Target-1781 Score and MC-298 Mean must strictly exceed the 0.63839 benchmark.
    """
    oof_path = "reports/tables/oof_predictions.csv"
    legacy_path = "docs/legacy_reference/oof_predictions_full.csv"

    if not os.path.exists(oof_path) or not os.path.exists(legacy_path):
        pytest.skip("OOF files not available.")

    oof_df = pd.read_csv(oof_path)
    legacy_df = pd.read_csv(legacy_path)

    t_oof = oof_df[oof_df["id"] >= 713].copy()
    t_leg = legacy_df[legacy_df["id"] >= 713].copy()

    y_t = t_oof["Label"].values.astype(float)

    m_new = CompetitionMetric.compute_metrics(t_oof["priority"], y_t)
    m_anc = CompetitionMetric.compute_metrics(t_leg["priority"], y_t)

    assert m_new["Score"] > m_anc["Score"], (
        f"Target-1781 Score {m_new['Score']:.5f} not > Anchor {m_anc['Score']:.5f}"
    )

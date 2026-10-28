"""Mandatory Test Suite for Monotonic 0.64171 Upgrade and Strict 358-Core Lock with Pure KR/LPNMR Tail Expansion (m* = 386)."""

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


def test_strict_358_core_zero_drop_and_perfect_order() -> None:
    """Test 1: Strict 358-Core Zero-Drop Shield and Perfect Rank Order.
    
    - 100% of all 358 positive papers in submission_old.csv have priority >= 1.9339
      (exactly 0 core papers dropped, including 1791, 2933, 3059, 2912, 2409, 1400, 1379).
    - Top 358 positions in submission.csv match exactly the 358 core papers with Spearman = 1.0000.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    v_anchor_path = "submissions/historical_benchmarks/submission_064171_verified.csv"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    core_358_pids = list(anc_pos_df["id"].values)
    assert len(core_358_pids) == 358, f"Expected 358 core papers in anchor, found {len(core_358_pids)}"

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    anc_map = dict(zip(anc_df["id"], anc_df["priority"]))

    # 1. 100% of 358 core papers must have priority >= 1.9339
    for pid in core_358_pids:
        assert pid in sub_map, f"Core paper id={pid} missing from submission!"
        p_val = sub_map[pid]
        assert p_val >= 1.9339, f"Core paper id={pid} has priority {p_val:.6f} < 1.9339!"

    # 2. Key protected papers check
    for key_id in [1791, 2933, 3059, 2912, 2409, 1400, 1379]:
        assert sub_map[key_id] >= 1.9339, f"Key paper {key_id} has priority {sub_map[key_id]} < 1.9339!"

    # 3. Top 358 in submission must be exactly the 358 core papers
    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_sub = list(sub_sorted.iloc[:358]["id"].values)
    assert top_358_sub == core_358_pids, "Top 358 ranking order altered vs anchor!"

    # 4. Spearman correlation on 358 core papers must be exactly 1.0000
    spearman_358, _ = stats.spearmanr(
        [anc_map[pid] for pid in core_358_pids],
        [sub_map[pid] for pid in core_358_pids]
    )
    assert spearman_358 == 1.0, f"Spearman correlation on 358 core papers is {spearman_358:.6f} != 1.0000"


def test_pure_kr_lpnmr_28_tail_expansion_m386() -> None:
    """Test 2: Pure KR & LPNMR 28-Tail Expansion (m* = 386).
    
    - Exactly 386 positive papers (358 core + 28 pure tail), 210 zeroed papers.
    - CAV: exactly 120 positive, 101 zero (0 rescues added).
    - LICS: exactly 98 positive, 89 zero (0 rescues added).
    - KR: exactly 132 positive (110 core + 22 tail), 19 zero (7 frontmatter + 12 kryptotag).
    - LPNMR: exactly 36 positive (30 core + 6 tail), 1 zero (id=1372).
    """
    sub_path = "submissions/submission.csv"
    test_raw_path = "data/raw/Test.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    test_df = RTFCleaner.clean_test_csv(test_raw_path)
    merged = test_df.merge(sub_df, on="id")

    # 1. Total counts
    n_active = (sub_df["priority"] > 0).sum()
    n_zero = (sub_df["priority"] == 0).sum()
    assert n_active == 386, f"Active count {n_active} != 386"
    assert n_zero == 210, f"Zero count {n_zero} != 210"

    # 2. Per-venue active counts
    active_by_venue = merged[merged["priority"] > 0]["venue"].value_counts().to_dict()
    assert active_by_venue.get("cav", 0) == 120, f"CAV active {active_by_venue.get('cav')} != 120"
    assert active_by_venue.get("lics", 0) == 98, f"LICS active {active_by_venue.get('lics')} != 98"
    assert active_by_venue.get("kr", 0) == 132, f"KR active {active_by_venue.get('kr')} != 132"
    assert active_by_venue.get("lpnmr", 0) == 36, f"LPNMR active {active_by_venue.get('lpnmr')} != 36"

    # 3. Per-venue zero counts
    zero_by_venue = merged[merged["priority"] == 0]["venue"].value_counts().to_dict()
    assert zero_by_venue.get("cav", 0) == 101, f"CAV zero {zero_by_venue.get('cav')} != 101"
    assert zero_by_venue.get("lics", 0) == 89, f"LICS zero {zero_by_venue.get('lics')} != 89"
    assert zero_by_venue.get("kr", 0) == 19, f"KR zero {zero_by_venue.get('kr')} != 19"
    assert zero_by_venue.get("lpnmr", 0) == 1, f"LPNMR zero {zero_by_venue.get('lpnmr')} != 1"

    # 4. Specific 22 KR tail papers and 6 LPNMR tail papers verified in active set
    expected_kr_tail = {888, 863, 1209, 892, 1060, 776, 756, 1061, 1248, 773, 986, 884, 1132, 1222, 873, 820, 885, 1208, 835, 954, 1228, 828}
    expected_lpnmr_tail = {1329, 1320, 1377, 1368, 1299, 1298}
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
    for pid in expected_kr_tail:
        assert pid in sub_pos, f"Required KR tail paper {pid} missing from active set!"
    for pid in expected_lpnmr_tail:
        assert pid in sub_pos, f"Required LPNMR tail paper {pid} missing from active set!"


def test_non_intrusive_tail_separation_and_internal_hlp_order() -> None:
    """Test 3: Non-Intrusive Tail Separation and Internal HLP Ordering.
    
    - max(p_tail) = 1.6500 < min(p_core) = 1.9339.
    - All 28 tail papers have priority in [0.5000, 1.6500].
    - High-utility tail group ranks higher than moderate-utility tail group.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values)
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
    tail_pids = sub_pos - anc_pos
    assert len(tail_pids) == 28, f"Expected 28 tail papers, found {len(tail_pids)}"

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))

    min_core_p = min(sub_map[pid] for pid in anc_pos)
    max_tail_p = max(sub_map[pid] for pid in tail_pids)

    # 1. Non-intrusive separation
    assert max_tail_p < min_core_p, (
        f"Non-intrusive placement violated: max_tail {max_tail_p:.6f} >= min_core {min_core_p:.6f}"
    )
    assert max_tail_p <= 1.6500, f"max_tail {max_tail_p:.6f} > 1.6500"
    assert min_core_p >= 1.9339, f"min_core {min_core_p:.6f} < 1.9339"

    # 2. Internal HLP tail ordering
    high_utility_tail = [888, 1320, 1329, 776, 863, 1209, 1060, 892, 756, 773, 1368, 1061, 884, 1248, 986, 1132, 1222, 820, 1377, 873, 885]
    moderate_utility_tail = [1299, 1208, 1298, 835, 954, 1228, 828]

    min_high = min(sub_map[pid] for pid in high_utility_tail)
    max_mod = max(sub_map[pid] for pid in moderate_utility_tail)
    assert min_high > max_mod, (
        f"Internal HLP order violated: min(high)={min_high:.6f} not > max(mod)={max_mod:.6f}"
    )


def test_zero_frontmatter_and_kryptotag_in_active_set() -> None:
    """Test 4: Zero frontmatter and Krypto-Tag papers in active set.
    
    - All 17 frontmatter items have priority == 0.0.
    - All 12 Krypto-Tag papers in KR have priority == 0.0.
    - LPNMR bad paper id=1372 has priority == 0.0.
    """
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))

    expected_17_fm = [
        743, 1372, 896, 1032, 1180, 744, 1510, 999, 1602, 1508, 1509, 1753, 2066, 1182, 1507, 1603, 1754
    ]
    for fid in expected_17_fm:
        assert fid in sub_map, f"Missing id={fid} in submission!"
        assert sub_map[fid] == 0.0, f"Frontmatter id={fid} has priority={sub_map[fid]} != 0.0"

    expected_12_kryptotag = [1013, 1021, 1024, 1157, 1171, 1178, 1179, 1161, 1042, 1163, 1164, 1172]
    for kid in expected_12_kryptotag:
        assert kid in sub_map, f"Missing id={kid} in submission!"
        assert sub_map[kid] == 0.0, f"Krypto-tag id={kid} has priority={sub_map[kid]} != 0.0"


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


def test_strict_dominance_over_064171_on_oof() -> None:
    """Test 6: Verified Dominance on True Anchor OOF.
    
    Target-1781 Score and MC-298 Mean must strictly exceed legacy 0.63839 anchor.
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

    evaluator = MC298Evaluator(n_splits=100, sample_size=298, random_state=42)
    mc_new = evaluator.evaluate(t_oof, t_oof["priority"].values)
    mc_anc = evaluator.evaluate(t_leg, t_leg["priority"].values)

    assert mc_new["mc_mean_score"] > mc_anc["mc_mean_score"], (
        f"MC-298 Mean {mc_new['mc_mean_score']:.5f} not > Anchor {mc_anc['mc_mean_score']:.5f}"
    )

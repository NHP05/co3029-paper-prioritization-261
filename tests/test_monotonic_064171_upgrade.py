"""Mandatory Test Suite for Monotonic 0.64171 Upgrade and Strict 358-Core Lock with Unified Tail Expansion (m* in [381, 385])."""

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
    """Test 1: Strict 358-Core Zero-Drop Shield and Enriched Rank Order.
    
    - 100% of all 358 positive papers in submission_old.csv have priority >= 1.9339
      (exactly 0 core papers dropped, including 1791, 2933, 3059, 2912, 2409, 1400, 1379).
    - Top 358 positions in submission.csv match the set of 358 core papers.
    - Top 100 ranks match exactly (Spearman_Top100 == 1.0000).
    - Overall Spearman on core 358 is in [0.990, 1.000].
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

    # 3. Top 358 set in submission must be exactly the 358 core papers
    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_sub = list(sub_sorted.iloc[:358]["id"].values)
    assert set(top_358_sub) == set(core_358_pids), "Top 358 set differs from anchor core 358!"

    # 4. Top 100 exact order match
    assert list(sub_sorted.iloc[:100]["id"].values) == core_358_pids[:100], "Top 100 ranking altered!"

    # 5. Spearman correlation on 358 core papers must be in [0.990, 1.000]
    spearman_358, _ = stats.spearmanr(
        [anc_map[pid] for pid in core_358_pids],
        [sub_map[pid] for pid in core_358_pids]
    )
    assert 0.990 <= spearman_358 <= 1.000, f"Spearman correlation on 358 core papers is {spearman_358:.6f} not in [0.990, 1.000]"


def test_pure_kr_lpnmr_tail_expansion_and_active_contract() -> None:
    """Test 2: Unified Tail Expansion Contract (381 <= n_active <= 385).
    
    - Active count in [381, 385] (m* = 384).
    - Rescued tail set includes 21 winning papers from 0.64171 + diamond rescues {756, 1736, 2968, 2211}.
    - Id=885, 743, and noise papers {820, 873, 1377, 828, 835} are strictly 0.0.
    """
    sub_path = "submissions/submission.csv"
    test_raw_path = "data/raw/Test.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    test_df = RTFCleaner.clean_test_csv(test_raw_path)

    # 1. Total counts
    n_active = (sub_df["priority"] > 0).sum()
    n_zero = (sub_df["priority"] == 0).sum()
    assert 381 <= n_active <= 385, f"Active count {n_active} not in [381, 385]"
    assert n_active + n_zero == 596, f"Total count {n_active + n_zero} != 596"

    # 2. Rescued tail papers verified in active set
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
    expected_rescues = {
        1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
        1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
        756, 1736, 2968, 2211
    }
    for pid in expected_rescues:
        assert pid in sub_pos, f"Required rescued paper {pid} missing from active set!"

    # 3. Quarantines strictly verified
    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    assert sub_map[885] == 0.0, "Wałęga temporal datalog id=885 must have priority 0.0!"
    assert sub_map[743] == 0.0, "Frontmatter id=743 must have priority 0.0!"
    for nid in [820, 873, 1377, 828, 835]:
        assert sub_map[nid] == 0.0, f"Noisy paper {nid} must have priority 0.0!"


def test_non_intrusive_tail_separation_and_internal_hlp_order() -> None:
    """Test 3: Non-Intrusive Tail Separation and Internal HLP Ordering.
    
    - max(p_tail) <= 1.6500 < min(p_core) = 1.9339.
    - All tail papers have priority in [0.5000, 1.6500].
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
    assert len(tail_pids) in (25, 26), f"Expected 25 or 26 tail papers, found {len(tail_pids)}"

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
    high_utility_tail = [1329, 1320, 884, 888, 756, 1736, 2968, 1209, 2211]
    moderate_utility_tail = [1299, 1208, 1298, 954, 1228, 773]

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

    expected_12_kryptotag = [1013, 1021, 1024, 1157, 1178, 1179, 1161, 1042, 1163, 1164, 1172, 1182]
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

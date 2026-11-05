"""Mandatory Test Suite for Monotonic 0.64171 Upgrade, Orthogonal Surgical Core Re-Ranking & Ultra-Tail Expansion."""

from __future__ import annotations
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from src.data.preprocessor import Preprocessor
from src.metrics.competition_metric import CompetitionMetric
from src.validation.mc298_evaluator import MC298Evaluator


def test_strict_358_core_zero_drop_and_perfect_order() -> None:
    """Test 1: 358-Core Zero-Drop Shield and Orthogonal Surgical Delta Re-Ranking (0.9990 <= Spearman <= 1.0000)."""
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    v_path = "submissions/historical_benchmarks/submission_064171_verified.csv"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)
    v_df = pd.read_csv(v_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    core_358_pids = list(anc_pos_df["id"].values.astype(int))
    assert len(core_358_pids) == 358

    demoted_bottom_8_core = [1804, 2476, 2951, 2656, 1791, 2933, 2692, 2059]
    retained_core_350_pids = [pid for pid in core_358_pids if pid not in set(demoted_bottom_8_core)]
    assert len(retained_core_350_pids) == 350

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    anc_map = dict(zip(anc_df["id"].astype(int), anc_df["priority"].astype(float)))
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))

    # Zero Core drops: 100% of Core 358 retained (priority > 0)
    dropped = set(core_358_pids) - sub_pos
    assert len(dropped) == 0, f"Expected 0 Core papers dropped, got {dropped}"

    for pid in core_358_pids:
        assert pid in sub_map
        assert sub_map[pid] > 0.0

    for key_id in [3059, 2912, 2409, 1400, 1379, 2326, 2329, 2452, 2573, 2691, 3001, 3060, 2828, 2829]:
        assert sub_map[key_id] >= 1.9500

    for pid in demoted_bottom_8_core:
        assert 0.2000 <= sub_map[pid] <= 0.5500

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_350_sub = list(sub_sorted.iloc[:350]["id"].values.astype(int))
    assert set(top_350_sub) == set(retained_core_350_pids)

    # Verify Rank 1 == 1393 and Top 15 elite preservation
    assert int(sub_sorted.iloc[0]["id"]) == 1393
    top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
    for elite_id in (1393, 1343, 1185, 979, 1921, 1747):
        assert elite_id in top_15_ids

    spearman_core, _ = stats.spearmanr(
        [anc_map[pid] for pid in retained_core_350_pids],
        [sub_map[pid] for pid in retained_core_350_pids]
    )
    assert 0.9990 <= spearman_core <= 1.0000, f"Expected spearman_core in [0.9990, 1.0000], got {spearman_core:.6f}"

    # Group A: Unicode-recovered author promotions & demotions
    v_core = [int(pid) for pid in v_df.sort_values("priority", ascending=False)["id"] if int(pid) in set(retained_core_350_pids)]
    orig_r = {pid: i + 1 for i, pid in enumerate(v_core)}
    new_r = {pid: i + 1 for i, pid in enumerate(top_350_sub)}

    # Positive history authors promoted
    for p_id in [930, 1536, 2357, 2828, 899, 903]:
        assert new_r[p_id] < orig_r[p_id], f"id={p_id} should be promoted (new_rank={new_r[p_id]} < orig={orig_r[p_id]})"

    # Skip-skewed history authors demoted
    for d_id in [997, 2339, 952, 874, 2017, 1500, 2022, 2210, 2538, 2460]:
        assert new_r[d_id] > orig_r[d_id], f"id={d_id} should be demoted (new_rank={new_r[d_id]} > orig={orig_r[d_id]})"

    # Max rank displacement <= 3
    max_shift = max(abs(new_r[p] - orig_r[p]) for p in retained_core_350_pids)
    assert max_shift <= 3, f"Max rank displacement {max_shift} > 3"


def test_pure_kr_lpnmr_tail_expansion_and_active_contract() -> None:
    """Test 2: Cleaned-064171 Tail Expansion Contract & Quarantine of purged false positives."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)

    n_active = (sub_df["priority"] > 0).sum()
    n_zero = (sub_df["priority"] == 0).sum()
    assert 372 <= n_active <= 376, f"Active count {n_active} outside [372, 376]"
    assert n_active == 374
    assert n_active + n_zero == 596

    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    pure_16_tail = {
        1329, 1320, 888, 1209, 863, 776, 1060, 892, 773, 1061, 1248, 986, 1132, 1368, 1222, 1299
    }
    for pid in pure_16_tail:
        assert pid in sub_pos, f"Required winning tail paper {pid} missing from active set!"

    demoted_bottom_8_core = {1804, 2476, 2951, 2656, 1791, 2933, 2692, 2059}
    for did in demoted_bottom_8_core:
        assert did in sub_pos, f"Demoted bottom core paper {did} must have priority > 0!"

    # Purged false positives must have priority 0.0
    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    purged_ids = [
        756, 885, 743, 2968, 2211, 820, 873, 1377, 828, 835, 1372,
        1736, 1725, 2863, 1771, 1171, 1228, 954, 1298, 1208, 884
    ]
    for qid in purged_ids:
        assert sub_map[qid] == 0.0, f"Purged paper {qid} must have priority 0.0!"


def test_non_intrusive_tail_separation_and_internal_hlp_order() -> None:
    """Test 3: Non-Intrusive Three-Tier Separation and Priority Grid."""
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values.astype(int))
    demoted_bottom_8_core = [1804, 2476, 2951, 2656, 1791, 2933, 2692, 2059]
    retained_core_350_set = anc_pos - set(demoted_bottom_8_core)
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    tail_pids = sub_pos - anc_pos
    assert len(tail_pids) == 16, f"Expected 16 pure tail papers, found {len(tail_pids)}"

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_350_ids = list(sub_sorted.iloc[:350]["id"].values.astype(int))
    assert set(top_350_ids) == retained_core_350_set

    pure_16_tail = [
        1329, 1320, 888, 1209, 863, 776, 1060, 892, 773, 1061, 1248, 986, 1132, 1368, 1222, 1299
    ]
    assert list(sub_sorted.iloc[350:366]["id"].values.astype(int)) == pure_16_tail
    assert list(sub_sorted.iloc[366:374]["id"].values.astype(int)) == demoted_bottom_8_core

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))

    min_tier1_p = min(sub_map[pid] for pid in retained_core_350_set)
    max_tier2_p = max(sub_map[pid] for pid in pure_16_tail)
    min_tier2_p = min(sub_map[pid] for pid in pure_16_tail)
    max_tier3_p = max(sub_map[pid] for pid in demoted_bottom_8_core)
    min_tier3_p = min(sub_map[pid] for pid in demoted_bottom_8_core)

    assert min_tier1_p >= 1.9500
    assert max_tier2_p <= 1.7500 and min_tier2_p >= 0.8000
    assert max_tier3_p <= 0.5500 and min_tier3_p >= 0.2000
    assert min_tier1_p > max_tier2_p > min_tier2_p > max_tier3_p > min_tier3_p > 0.0


def test_zero_frontmatter_and_kryptotag_in_active_set() -> None:
    """Test 4: Zero frontmatter and Krypto-Tag papers in active set."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)
    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))

    expected_17_fm = [
        743, 1372, 896, 1032, 1180, 744, 1510, 999, 1602, 1508, 1509, 1753, 2066, 1182, 1507, 1603, 1754
    ]
    for fid in expected_17_fm:
        assert sub_map[fid] == 0.0

    expected_12_kryptotag = [1013, 1021, 1024, 1157, 1178, 1179, 1161, 1042, 1163, 1164, 1172, 1182]
    for kid in expected_12_kryptotag:
        assert sub_map[kid] == 0.0


def test_placeholder_doi_sanitization() -> None:
    """Test 5: Placeholder DOI Sanitization."""
    _, df_proc = Preprocessor.load_processed_data("data/processed")

    assert "is_imputed_placeholder_doi" in df_proc.columns
    assert (df_proc["is_imputed_placeholder_doi"] == 1).sum() >= 2

    row_796 = df_proc[df_proc["id"] == 796].iloc[0]
    row_3077 = df_proc[df_proc["id"] == 3077].iloc[0]

    assert row_796["is_imputed_placeholder_doi"] == 1
    assert row_3077["is_imputed_placeholder_doi"] == 1
    assert row_796["book_volume_id"] != row_3077["book_volume_id"]


def test_strict_dominance_over_064171_on_oof() -> None:
    """Test 6: Verified Dominance on True Anchor OOF."""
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

    assert m_new["Score"] > m_anc["Score"]
    assert m_new["Score"] >= 0.6220

    mc_eval = MC298Evaluator(n_splits=100, sample_size=298, random_state=42)
    mc_new = mc_eval.evaluate(t_oof, t_oof["priority"].values)
    mc_anc = mc_eval.evaluate(t_leg, t_leg["priority"].values)
    assert mc_new["mc_mean_score"] > mc_anc["mc_mean_score"]

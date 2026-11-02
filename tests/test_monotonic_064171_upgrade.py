"""Mandatory Test Suite for Monotonic 0.64171 Upgrade, Unlocked Level-2 Residual Core Re-Ranking & Pure KR/LPNMR Tail."""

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
    """Test 1: 358-Core Zero-Drop Shield and Unlocked Level-2 Residual Re-Ranking (0.920 <= Spearman < 0.9999)."""
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    core_358_pids = list(anc_pos_df["id"].values.astype(int))
    assert len(core_358_pids) == 358

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    anc_map = dict(zip(anc_df["id"].astype(int), anc_df["priority"].astype(float)))

    for pid in core_358_pids:
        assert pid in sub_map
        assert sub_map[pid] >= 1.5000

    for key_id in [1791, 2933, 3059, 2912, 2409, 1400, 1379]:
        assert sub_map[key_id] >= 1.5000

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_340_sub = list(sub_sorted.iloc[:340]["id"].values.astype(int))
    assert set(top_340_sub).issubset(set(core_358_pids))

    reranked_core_358 = [int(pid) for pid in sub_sorted["id"].values if int(pid) in set(core_358_pids)]
    assert set(reranked_core_358) == set(core_358_pids)

    # Verify Rank 1 == 1393 and Top 15 elite preservation
    assert int(sub_sorted.iloc[0]["id"]) == 1393
    top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
    for elite_id in (1393, 1343, 1185, 979, 1921, 1747):
        assert elite_id in top_15_ids

    # Verify genuine re-ranking by Method-4 (not locked at 1.0000!)
    n_changed = sum(1 for a, b in zip(core_358_pids, reranked_core_358) if a != b)
    assert n_changed >= 50, f"Expected at least 50 Core papers re-ranked by Method-4, got {n_changed}!"

    spearman_358, _ = stats.spearmanr(
        [anc_map[pid] for pid in core_358_pids],
        [sub_map[pid] for pid in core_358_pids]
    )
    assert 0.9920 <= spearman_358 <= 0.9998, f"Expected 0.9920 <= spearman_358 <= 0.9998, got {spearman_358:.6f}"


def test_pure_kr_lpnmr_tail_expansion_and_active_contract() -> None:
    """Test 2: Cleaned-064171 Tail Expansion Contract & Quarantine of id=756, 743, 885."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)

    n_active = (sub_df["priority"] > 0).sum()
    n_zero = (sub_df["priority"] == 0).sum()
    assert 379 <= n_active <= 381, f"Active count {n_active} not in [379, 381]"
    assert n_active + n_zero == 596

    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    expected_winning_21 = {
        1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
        1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
    }
    for pid in expected_winning_21:
        assert pid in sub_pos, f"Required winning tail paper {pid} missing from active set!"

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    for qid in [756, 885, 743, 1736, 2968, 2211, 820, 873, 1377, 828, 835]:
        assert sub_map[qid] == 0.0, f"Quarantined paper {qid} must have priority 0.0!"


def test_non_intrusive_tail_separation_and_internal_hlp_order() -> None:
    """Test 3: Non-Intrusive Tail Separation and Internal HLP Ordering."""
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values.astype(int))
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    tail_pids = sub_pos - anc_pos
    assert len(tail_pids) in (21, 22, 23), f"Expected 21..23 tail papers, found {len(tail_pids)}"

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_340_ids = list(sub_sorted.iloc[:340]["id"].values.astype(int))
    assert set(top_340_ids).issubset(anc_pos)

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))

    min_core_top340_p = min(sub_map[pid] for pid in top_340_ids)
    max_tail_p = max(sub_map[pid] for pid in tail_pids)

    assert max_tail_p < min_core_top340_p
    assert min_core_top340_p >= 2.1000

    elite_kr_lpnmr = [1329, 1320, 888, 863, 776, 1209, 892, 1060]
    bottom_weak_core = [2951, 1500, 2933, 3059, 2912, 1791]
    assert min(sub_map[pid] for pid in elite_kr_lpnmr) > max(sub_map[pid] for pid in bottom_weak_core)

    high_utility_tail = [1329, 1320, 884, 888, 1209]
    moderate_utility_tail = [1299, 1208, 1298, 954, 1228]

    min_high = min(sub_map[pid] for pid in high_utility_tail)
    max_mod = max(sub_map[pid] for pid in moderate_utility_tail)
    assert min_high > max_mod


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

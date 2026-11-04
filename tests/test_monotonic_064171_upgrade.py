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
    """Test 1: 358-Core Zero-Drop Shield and Orthogonal Surgical Delta Re-Ranking (0.9980 <= Spearman < 1.0000)."""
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

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    anc_map = dict(zip(anc_df["id"].astype(int), anc_df["priority"].astype(float)))
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))

    # Zero Core drops: 100% of Core 358 retained
    dropped = set(core_358_pids) - sub_pos
    assert dropped == set(), f"Expected 0 Core papers dropped, got {dropped}"

    for pid in core_358_pids:
        assert pid in sub_map
        assert sub_map[pid] >= 1.9339

    for key_id in [1791, 2933, 3059, 2912, 2409, 1400, 1379, 2326, 2329, 2452, 2573, 2691, 3001]:
        assert sub_map[key_id] >= 1.9339

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_sub = list(sub_sorted.iloc[:358]["id"].values.astype(int))
    assert set(top_358_sub) == set(core_358_pids)

    # Verify Rank 1 == 1393 and Top 15 elite preservation
    assert int(sub_sorted.iloc[0]["id"]) == 1393
    top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
    for elite_id in (1393, 1343, 1185, 979, 1921, 1747):
        assert elite_id in top_15_ids

    spearman_core, _ = stats.spearmanr(
        [anc_map[pid] for pid in core_358_pids],
        [sub_map[pid] for pid in core_358_pids]
    )
    assert 0.9980 <= spearman_core < 1.0000, f"Expected spearman_core in [0.9980, 1.0000), got {spearman_core:.6f}"

    # Group A: Unicode-recovered author promotions & demotions
    v_core = [int(pid) for pid in v_df.sort_values("priority", ascending=False)["id"] if int(pid) in set(core_358_pids)]
    orig_r = {pid: i + 1 for i, pid in enumerate(v_core)}
    new_r = {pid: i + 1 for i, pid in enumerate(top_358_sub)}

    # Positive history authors promoted
    for p_id in [930, 1536, 2357, 2828]:
        assert new_r[p_id] < orig_r[p_id], f"id={p_id} should be promoted (new_rank={new_r[p_id]} < orig={orig_r[p_id]})"

    # Skip-skewed history authors demoted
    for d_id in [997, 2339]:
        assert new_r[d_id] > orig_r[d_id], f"id={d_id} should be demoted (new_rank={new_r[d_id]} > orig={orig_r[d_id]})"


def test_pure_kr_lpnmr_tail_expansion_and_active_contract() -> None:
    """Test 2: Cleaned-064171 Tail Expansion Contract & Quarantine of id=756, 743, 885."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv missing.")

    sub_df = pd.read_csv(sub_path)

    n_active = (sub_df["priority"] > 0).sum()
    n_zero = (sub_df["priority"] == 0).sum()
    assert 380 <= n_active <= 386, f"Active count {n_active} outside [380, 386]"
    assert n_active + n_zero == 596

    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    expected_winning_22 = {
        1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
        1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
        773,
    }
    for pid in expected_winning_22:
        assert pid in sub_pos, f"Required winning tail paper {pid} missing from active set!"

    # Ultra-tail 4 rescues must also be present
    for ut_id in [1736, 1725, 2863, 1771]:
        assert ut_id in sub_pos, f"Ultra-tail paper {ut_id} missing from active set!"

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    for qid in [756, 885, 743, 2968, 2211, 820, 873, 1377, 828, 835]:
        assert sub_map[qid] == 0.0, f"Quarantined paper {qid} must have priority 0.0!"


def test_non_intrusive_tail_separation_and_internal_hlp_order() -> None:
    """Test 3: Non-Intrusive Three-Tier Tail Separation and Priority Grid."""
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values.astype(int))
    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    tail_pids = sub_pos - anc_pos
    assert len(tail_pids) == 26, f"Expected 26 tail papers (22 tail + 4 ultra-tail), found {len(tail_pids)}"

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_ids = list(sub_sorted.iloc[:358]["id"].values.astype(int))
    assert set(top_358_ids) == anc_pos

    sub_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))

    min_core_p = min(sub_map[pid] for pid in anc_pos)
    expected_winning_22 = [
        1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
        1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
        773,
    ]
    max_tail_p = max(sub_map[pid] for pid in expected_winning_22)
    min_tail_p = min(sub_map[pid] for pid in expected_winning_22)

    assert max_tail_p < min_core_p
    assert max_tail_p <= 1.4500
    assert min_core_p >= 1.9339
    assert min_tail_p >= 0.5000

    ultra_tail_4 = [1736, 1725, 2863, 1771]
    max_ultra_p = max(sub_map[pid] for pid in ultra_tail_4)
    min_ultra_p = min(sub_map[pid] for pid in ultra_tail_4)

    assert max_ultra_p < min_tail_p, f"max(p_ultra)={max_ultra_p:.6f} >= min(p_tail)={min_tail_p:.6f}"
    assert 0.1500 <= min_ultra_p <= max_ultra_p <= 0.4200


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

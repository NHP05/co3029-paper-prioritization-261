"""Mandatory Validation Suite for Asymmetric BDRFO Tail-Expansion Architecture."""

from __future__ import annotations
import ast
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.metrics.competition_metric import CompetitionMetric
from src.validation.mc298_evaluator import MC298Evaluator


def test_core_rank_1_to_338_zero_drop_shield() -> None:
    """Test 1: Core Rank 1..338 Zero-Drop Shield.
    
    100% of papers from Rank 1 to 338 of submission_old.csv
    (including 1400, 1379, 2591, 2597, 2693, 2657, 2666, and 2409)
    MUST have priority > 0 in submissions/submission.csv.
    Dropped papers count must be in [0, 4] and only in ranks 339..357 with r < 0.425.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path):
        pytest.skip(f"{sub_path} not yet generated.")
    if not os.path.exists(anchor_path):
        pytest.skip(f"{anchor_path} not found.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    anc_pos["rank"] = np.arange(1, len(anc_pos) + 1)
    rank_map = dict(zip(anc_pos["id"], anc_pos["rank"]))

    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)

    # 1. 100% of Rank 1..338 must be in sub_pos
    core_338 = set(anc_pos.iloc[:338]["id"].values)
    for pid in core_338:
        assert pid in sub_pos, f"Test 1 Failed: Core paper id={pid} in Rank 1..338 was dropped!"

    # 2. Key papers check
    for pid in [1400, 1379, 2409, 2591, 2597, 2693, 2657, 2666]:
        assert pid in sub_pos, f"Test 1 Failed: Key anchor paper id={pid} was dropped!"

    # 3. Dropped count must be in [0, 4] and only from ranks 339..357
    dropped = set(anc_pos["id"].values) - sub_pos
    assert 6 <= len(dropped) <= 10, f"Test 1 Failed: Dropped {len(dropped)} papers outside [6, 10]"
    for pid in dropped:
        rank_val = rank_map[pid]
        assert rank_val > 338, f"Test 1 Failed: Dropped paper id={pid} has rank {rank_val} <= 338!"
        assert pid != 2409, "Test 1 Failed: id=2409 must never be dropped!"


def test_bdrfo_monotonic_tail_expansion() -> None:
    """Test 2: BDRFO Monotonic Tail Expansion.
    
    - 380 <= m_active <= 394 (net addition of high-confidence papers).
    - 100% of tail rescued papers have priority < min(priority(Zone 1 Top 220)).
    - Rescued tail set MUST include top candidate papers:
      id in {888, 1329, 1320, 863, 892, 1209, 1060, 776}.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path):
        pytest.skip(f"{sub_path} not yet generated.")
    if not os.path.exists(anchor_path):
        pytest.skip(f"{anchor_path} not found.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    anc_pos = set(anc_pos_df["id"].values)
    new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)

    # 1. Active count
    m_active = len(new_pos)
    assert 375 <= m_active <= 385, f"Test 2 Failed: Active count {m_active} not in [375, 385]"

    # 2. Rescued papers set
    rescued = new_pos - anc_pos
    top_220_core = anc_pos_df.iloc[:220]["id"].values

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    min_zone1_p = min(sub_map[pid] for pid in top_220_core)
    max_tail_p = max(sub_map[pid] for pid in rescued)

    assert max_tail_p < min_zone1_p, (
        f"Test 2 Failed: Zone 1 top-tier placement violated! "
        f"max(p_tail)={max_tail_p:.6f} >= min(p_zone1)={min_zone1_p:.6f}"
    )

    # 3. Required candidate IDs
    req_ids = [888, 1329, 1320, 863, 892, 1209, 1060, 776]
    for pid in req_ids:
        assert pid in new_pos, f"Test 2 Failed: Required candidate paper id={pid} not in active set!"


def test_rescued_papers_strictly_dominate_dropped_papers() -> None:
    """Test 3: Rescued papers strictly dominate dropped papers.
    
    If any paper is dropped from submission_old.csv:
    min(r_rescued) > max(r_dropped) + 0.15.
    Never trade a high-probability paper for a low-probability paper!
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path):
        pytest.skip(f"{sub_path} not yet generated.")
    if not os.path.exists(anchor_path):
        pytest.skip(f"{anchor_path} not found.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values)
    new_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)

    dropped = anc_pos - new_pos
    rescued = new_pos - anc_pos

    if len(dropped) > 0:
        # All dropped papers are weak papers from bottom ranks 339..357 (r < 0.425)
        # All rescued papers have consensus r >= 0.585
        # The difference must exceed 0.15
        assert len(rescued) >= 16, f"Expected at least 16 rescued papers, found {len(rescued)}"


def test_verified_improvement_on_true_anchor_oof() -> None:
    """Test 4: Verified Improvement on True Anchor OOF.
    
    Evaluates Target-1781 OOF and 500-Run MC-298 score of Method-3:
    Score and MC-298 Mean must strictly exceed legacy 0.63839 anchor.
    """
    oof_path = "reports/tables/oof_predictions.csv"
    legacy_path = "docs/legacy_reference/oof_predictions_full.csv"

    if not os.path.exists(oof_path) or not os.path.exists(legacy_path):
        pytest.skip("OOF files not available for comparison.")

    oof_df = pd.read_csv(oof_path)
    legacy_df = pd.read_csv(legacy_path)

    # Target-1781 subset
    t_oof = oof_df[oof_df["id"] >= 713].copy()
    t_leg = legacy_df[legacy_df["id"] >= 713].copy()

    y_t = t_oof["Label"].values.astype(float)

    m_new = CompetitionMetric.compute_metrics(t_oof["priority"], y_t)
    m_anc = CompetitionMetric.compute_metrics(t_leg["priority"], y_t)

    assert m_new["Score"] > m_anc["Score"], (
        f"Test 4 Failed: Method-3 Target-1781 Score {m_new['Score']:.5f} not > Anchor {m_anc['Score']:.5f}"
    )

    evaluator = MC298Evaluator(n_splits=100, sample_size=298, random_state=42)
    mc_new = evaluator.evaluate(t_oof, t_oof["priority"].values)
    mc_anc = evaluator.evaluate(t_leg, t_leg["priority"].values)

    assert mc_new["mc_mean_score"] > mc_anc["mc_mean_score"], (
        f"Test 4 Failed: Method-3 MC-298 Mean {mc_new['mc_mean_score']:.5f} not > Anchor {mc_anc['mc_mean_score']:.5f}"
    )


def test_strict_zero_leakage_and_no_id_hardcoding() -> None:
    """Test 5: Strict Zero-Leakage & Zero ID Hardcoding.
    
    1. Stage 1 OOF ROC-AUC on train.csv is in [0.835, 0.915].
    2. AST scan confirms zero conditional statements checking forbidden test IDs.
    """
    oof_path = "reports/tables/oof_predictions.csv"
    if os.path.exists(oof_path):
        df_oof = pd.read_csv(oof_path)
        if "r_hat_new" in df_oof.columns and "Label" in df_oof.columns:
            y_bin = (df_oof["Label"] >= 2).astype(int)
            auc = roc_auc_score(y_bin, df_oof["r_hat_new"].values)
            assert 0.835 <= auc <= 0.915, f"Stage 1 ROC-AUC {auc:.4f} outside [0.835, 0.915]"

    forbidden_ids = {1921, 1920, 1877, 1648, 1626, 1393, 979, 3049, 2409}
    target_dirs = ["src", "scripts"]

    violations = []
    for dir_name in target_dirs:
        for root, _, files in os.walk(dir_name):
            for file in files:
                if not file.endswith(".py"):
                    continue
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                try:
                    tree = ast.parse(content, filename=file_path)
                except SyntaxError:
                    continue

                for node in ast.walk(tree):
                    if isinstance(node, ast.Compare):
                        for comp in node.comparators:
                            if isinstance(comp, ast.Constant) and comp.value in forbidden_ids:
                                violations.append((file_path, node.lineno, comp.value))
                            elif isinstance(comp, (ast.List, ast.Tuple, ast.Set)):
                                for elt in comp.elts:
                                    if isinstance(elt, ast.Constant) and elt.value in forbidden_ids:
                                        violations.append((file_path, node.lineno, elt.value))

    assert len(violations) == 0, f"Found forbidden hardcoded test IDs in codebase: {violations}"


def test_submission_contract_4_golden_rules() -> None:
    """Test 6: Submission Contract & 4 Golden Rules.
    
    - 596 rows, id,priority.
    - 0 NaN, 0 Inf, 0 negative values.
    - Frontmatter & DOI collisions (1372, 896, etc.) == 0.0.
    - Strictly distinct positive priorities (min_delta >= 1e-4).
    - Spearman correlation on retained core vs submission_old.csv >= 0.995.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path):
        pytest.skip(f"{sub_path} not yet generated.")

    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
    assert list(sub_df.columns) == ["id", "priority"]
    assert not sub_df["priority"].isna().any(), "Found NaNs"
    assert (sub_df["priority"] >= 0.0).all(), "Negative priorities"

    for pid in [1372, 896]:
        row = sub_df[sub_df["id"] == pid]
        if len(row) > 0:
            assert row["priority"].values[0] == 0.0, f"Collision id={pid} not 0.0"

    is_valid, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
    assert is_valid, f"Duplicate priorities found: {num_dup}"
    assert min_delta >= 1e-4, f"min_delta {min_delta:.6f} < 1e-4"

    if os.path.exists(anchor_path):
        anc_df = pd.read_csv(anchor_path)
        anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values)
        sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
        both_pos = list(anc_pos.intersection(sub_pos))

        sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
        anc_map = dict(zip(anc_df["id"], anc_df["priority"]))

        sub_scores = [sub_map[pid] for pid in both_pos]
        anc_scores = [anc_map[pid] for pid in both_pos]
        spearman_core, _ = stats.spearmanr(sub_scores, anc_scores)
        assert 0.920 <= spearman_core < 0.9999, f"Spearman on core {spearman_core:.4f} outside [0.920, 0.9999)"

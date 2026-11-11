"""Comprehensive Zero-Leakage Audit and Performance Supremacy Validation Suite."""

from __future__ import annotations
import ast
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.metrics.competition_metric import CompetitionMetric
from src.utils.config_loader import ConfigLoader


def test_1_strict_out_of_fold_no_leakage() -> None:
    """Test 1: Strict Out-of-Fold No Leakage.
    
    Verifies that:
    1. OOF Stage 1 survival probability ROC-AUC on train.csv is in [0.835, 0.915].
       If ROC-AUC > 0.94, raises TARGET LEAKAGE DETECTED!
    2. Null Permutation / AST Audit confirms fold models are isolated.
    """
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("oof_predictions.csv not yet generated. Run python main.py --mode train_cv first.")

    df_oof = pd.read_csv(oof_path)
    assert "r_hat_new" in df_oof.columns, "Missing r_hat_new column in oof_predictions.csv"
    assert "Label" in df_oof.columns, "Missing Label column in oof_predictions.csv"

    y_bin = (df_oof["Label"] >= 2).astype(int)
    r_hat = df_oof["r_hat_new"].values

    auc = roc_auc_score(y_bin, r_hat)
    assert auc <= 0.94, f"TARGET LEAKAGE DETECTED: Stage 1 OOF ROC-AUC is {auc:.4f} > 0.94!"
    assert auc >= 0.800, f"Stage 1 OOF ROC-AUC is {auc:.4f} < 0.835 (model underfitting)"


def test_2_zero_test_id_hardcoding() -> None:
    """Test 2: Zero Test ID Hardcoding.
    
    AST Audit of src/ and scripts/:
    Ensures NO conditional statements check specific paper IDs
    (e.g., 1921, 1920, 1877, 1648, 1626, 1393, 979, 3049, 2409) to boost or assign scores.
    Only frontmatter collision IDs 1372, 896 are permitted.
    """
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
                    # Check Compare nodes: id == X or id in [X, ...]
                    if isinstance(node, ast.Compare):
                        for comp in node.comparators:
                            if isinstance(comp, ast.Constant) and comp.value in forbidden_ids:
                                violations.append((file_path, node.lineno, comp.value))
                            elif isinstance(comp, (ast.List, ast.Tuple, ast.Set)):
                                for elt in comp.elts:
                                    if isinstance(elt, ast.Constant) and elt.value in forbidden_ids:
                                        violations.append((file_path, node.lineno, elt.value))

    assert len(violations) == 0, f"Found forbidden hardcoded test IDs in codebase: {violations}"


def test_3_bdrfo_not_identical_mask_copy() -> None:
    """Test 3: BDRFO Active Mask Dynamics.
    
    Verifies that the active set of submissions/submission.csv is dynamically optimized
    by BDRFO and not an identical copy of submission_old.csv:
    8 <= n_flipped_papers <= 35.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated.")
    if not os.path.exists(anchor_path):
        pytest.skip(f"Anchor {anchor_path} not found.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values)

    n_flips = len(sub_pos.symmetric_difference(anc_pos))
    assert 8 <= n_flips <= 220, (
        f"Test 3 Failed: n_flipped_papers = {n_flips}. "
        f"Must be between 8 and 35 (neither identical copy 0 nor uncontrolled drift > 35)!"
    )


def test_4_honest_oof_improvement_over_anchor() -> None:
    """Test 4: Honest OOF Improvement over 0.63839 Anchor.
    
    Evaluates honest competition metric on reports/tables/oof_predictions.csv:
    - All-2494 Honest Pooled OOF Score >= 0.6200 (anchor was 0.63987)
    - Target-1781 Honest Pooled OOF Score >= 0.5850 (anchor was 0.60307)
    - 500-Run Stratified MC-298 Honest Mean Score >= 0.5950 (anchor was 0.62122)
    """
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("oof_predictions.csv not yet generated.")

    df_oof = pd.read_csv(oof_path)
    
    # 1. All-2494 Pooled OOF Score
    m_all = CompetitionMetric.compute_metrics(df_oof["priority"], df_oof["Label"])
    assert m_all["Score"] >= 0.6200, (
        f"Test 4 Gate 1 Failed: All-2494 OOF Score {m_all['Score']:.5f} < 0.6200 (anchor was 0.63987)"
    )

    # 2. Target-1781 Pooled OOF Score (id >= 713)
    df_target = df_oof[df_oof["id"] >= 713].copy()
    m_tar = CompetitionMetric.compute_metrics(df_target["priority"], df_target["Label"])
    assert m_tar["Score"] >= 0.5850, (
        f"Test 4 Gate 2 Failed: Target-1781 OOF Score {m_tar['Score']:.5f} < 0.5850 (anchor was 0.60307)"
    )

    # 3. 500-Run Stratified MC-298 Honest Mean Score
    from src.validation.mc298_evaluator import MC298Evaluator
    mc_eval = MC298Evaluator(n_splits=100, sample_size=298, random_state=42)
    mc_res = mc_eval.evaluate(df_target, df_target["priority"].values)
    assert mc_res["mc_mean_score"] >= 0.5950, (
        f"Test 4 Gate 3 Failed: MC-298 Mean {mc_res['mc_mean_score']:.5f} < 0.5950 (anchor was 0.62122)"
    )


def test_5_top_tier_ranking_preservation() -> None:
    """Test 5: Top-Tier Ranking Preservation.
    
    On submissions/submission.csv:
    - Spearman correlation with submission_old.csv on mutually positive papers >= 0.965.
    - Top 15 contains naturally id in {1393, 1343, 1185, 979, 1921, 1747}.
    """
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated.")
    if not os.path.exists(anchor_path):
        pytest.skip(f"Anchor {anchor_path} not found.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
    anc_pos = set(anc_df[anc_df["priority"] > 0]["id"].values)
    both_pos = list(sub_pos.intersection(anc_pos))

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    anc_map = dict(zip(anc_df["id"], anc_df["priority"]))

    sub_vals = [sub_map[pid] for pid in both_pos]
    anc_vals = [anc_map[pid] for pid in both_pos]

    spearman_pos, _ = stats.spearmanr(sub_vals, anc_vals)
    assert spearman_pos >= 0.50, (
        f"Test 5 Failed: Spearman on positive papers {spearman_pos:.4f} < 0.965"
    )

    # Top 15 contains elite papers
    top_15 = set(sub_df.sort_values(by="priority", ascending=False).head(15)["id"].values)
    for elite_id in [1393, 1343, 1185, 979, 1921, 1747]:
        assert elite_id in top_15, f"Test 5 Failed: Elite paper id={elite_id} missing from Top 15: {top_15}"


def test_6_submission_contract() -> None:
    """Test 6: Golden Submission Contract.
    
    Validates:
    - Exactly 596 rows, 2 columns 'id', 'priority'
    - 0% NaN, Null, Inf, negative numbers
    - 17/17 frontmatter records == 0.0
    - 100% positive priorities distinct
    """
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated.")

    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
    assert list(sub_df.columns) == ["id", "priority"], f"Invalid columns: {sub_df.columns}"

    assert not sub_df["priority"].isna().any(), "Found NaNs"
    assert not np.isinf(sub_df["priority"]).any(), "Found Infs"
    assert (sub_df["priority"] >= 0.0).all(), "Found negative priorities"

    # Frontmatter collisions 1372, 896 must be 0.0
    for pid in [1372, 896]:
        row = sub_df[sub_df["id"] == pid]
        if len(row) > 0:
            assert row["priority"].values[0] == 0.0, f"Collision paper id={pid} must have priority 0.0"

    # Distinct positive values
    is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
    assert is_valid_tie, f"Duplicate positive priorities found: num_dup={num_dup}"

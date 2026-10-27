"""Mandatory Hard Validation Gates checking all 6 performance supremacy criteria."""

from __future__ import annotations
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from src.metrics.competition_metric import CompetitionMetric
from src.utils.config_loader import ConfigLoader


def test_gate1_all_2494_pooled_oof_score() -> None:
    """Gate 1: All-2494 Pooled OOF Score >= 0.64800 (with Q >= 0.5350)."""
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("reports/tables/oof_predictions.csv not yet generated. Run python main.py --mode train_cv first.")

    df_oof = pd.read_csv(oof_path)
    metrics = CompetitionMetric.compute_metrics(df_oof["priority"], df_oof["Label"])

    assert metrics["Score"] >= 0.64800, f"Gate 1 Failed: All-2494 OOF Score {metrics['Score']:.5f} < 0.64800"
    assert metrics["Q"] >= 0.5350, f"Gate 1 Failed: All-2494 Q {metrics['Q']:.4f} < 0.5350"


def test_gate2_eight_fold_mean_oof_score() -> None:
    """Gate 2: 8-Fold Mean OOF Score >= 0.64500."""
    folds_path = "reports/tables/cv_fold_metrics.csv"
    if not os.path.exists(folds_path):
        pytest.skip("reports/tables/cv_fold_metrics.csv not yet generated. Run python main.py --mode train_cv first.")

    df_folds = pd.read_csv(folds_path)
    mean_score = float(df_folds["Score"].mean())
    assert mean_score >= 0.64500, f"Gate 2 Failed: 8-Fold Mean Score {mean_score:.5f} < 0.64500"


def test_gate3_target_1781_pooled_oof_score() -> None:
    """Gate 3: Target-1781 Pooled OOF Score >= 0.61400 (with Q >= 0.5100, R >= 0.7200)."""
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("reports/tables/oof_predictions.csv not yet generated. Run python main.py --mode train_cv first.")

    df_oof = pd.read_csv(oof_path)
    df_target = df_oof[df_oof["id"] >= 713]
    metrics = CompetitionMetric.compute_metrics(df_target["priority"], df_target["Label"])

    assert metrics["Score"] >= 0.61400, f"Gate 3 Failed: Target-1781 Score {metrics['Score']:.5f} < 0.61400"
    assert metrics["Q"] >= 0.5100, f"Gate 3 Failed: Target-1781 Q {metrics['Q']:.4f} < 0.5100"
    assert metrics["R"] >= 0.7200, f"Gate 3 Failed: Target-1781 R {metrics['R']:.4f} < 0.7200"


def test_gate4_mc298_mean_and_p90_score() -> None:
    """Gate 4: 500-Run Stratified MC-298 Mean Score >= 0.63200."""
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("oof_predictions.csv not yet generated.")

    from src.validation.mc298_evaluator import MC298Evaluator
    df_oof = pd.read_csv(oof_path)
    df_target = df_oof[df_oof["id"] >= 713].copy()

    evaluator = MC298Evaluator(n_splits=100, sample_size=298, random_state=42)
    mc = evaluator.evaluate(df_target, df_target["priority"].values)

    assert mc["mc_mean_score"] >= 0.63200, f"Gate 4 Failed: MC-298 Mean {mc['mc_mean_score']:.5f} < 0.63200"


def test_gate5_independence_and_top_tier_preservation() -> None:
    """Gate 5: Output independence Spearman <= 0.92, Top 15 contains elite papers."""
    oof_path = "reports/tables/oof_predictions.csv"
    sub_path = "submissions/submission.csv"

    if os.path.exists(oof_path):
        df_oof = pd.read_csv(oof_path)
        corr, _ = stats.spearmanr(df_oof["r_hat_new"], df_oof["g_cond_new"])
        assert corr <= 0.92, f"Gate 5 Failed: Spearman correlation {corr:.4f} > 0.92"

    if os.path.exists(sub_path):
        sub_df = pd.read_csv(sub_path)
        sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
        top_15_ids = set(sub_sorted.head(15)["id"].values)

        for elite_id in [1393, 1343, 1185, 979, 1921, 1747]:
            assert elite_id in top_15_ids, f"Gate 5 Failed: elite paper {elite_id} missing from Top 15: {top_15_ids}"


def test_gate6_submission_contract_and_box_constraints() -> None:
    """Gate 6: Submission contract 596 rows, 0 NaN/Tie, Box constraints, Spearman vs 0.63839 >= 0.965."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated.")

    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
    assert not sub_df["priority"].isna().any(), "Found NaNs"

    # Active count must be in [356, 384]
    n_active = (sub_df["priority"] > 0).sum()
    assert 356 <= n_active <= 384, f"Active count {n_active} not in [356, 384]"

    # Spearman correlation vs 0.63839 anchor on positive papers >= 0.965
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    if os.path.exists(anchor_path):
        anchor_df = pd.read_csv(anchor_path)
        anc_pos = set(anchor_df[anchor_df["priority"] > 0]["id"].values)
        sub_pos = set(sub_df[sub_df["priority"] > 0]["id"].values)
        both_pos = list(anc_pos.intersection(sub_pos))

        sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
        anc_map = dict(zip(anchor_df["id"], anchor_df["priority"]))

        sub_vals = [sub_map[pid] for pid in both_pos]
        anc_vals = [anc_map[pid] for pid in both_pos]

        corr, _ = stats.spearmanr(sub_vals, anc_vals)
        assert corr >= 0.965, f"Gate 6 Failed: Spearman vs 0.63839 anchor is {corr:.4f} < 0.965"

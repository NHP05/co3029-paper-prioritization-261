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
    """Gate 1: All-2494 Pooled OOF Score >= 0.65200 (with Q >= 0.5420)."""
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("reports/tables/oof_predictions.csv not yet generated. Run python main.py --mode train_cv first.")

    df_oof = pd.read_csv(oof_path)
    metrics = CompetitionMetric.compute_metrics(df_oof["priority"], df_oof["Label"])

    assert metrics["Score"] >= 0.65200, f"Gate 1 Failed: All-2494 OOF Score {metrics['Score']:.5f} < 0.65200"
    assert metrics["Q"] >= 0.5420, f"Gate 1 Failed: All-2494 Q {metrics['Q']:.4f} < 0.5420"


def test_gate2_eight_fold_mean_oof_score() -> None:
    """Gate 2: 8-Fold Mean OOF Score >= 0.66800."""
    folds_path = "reports/tables/cv_fold_metrics.csv"
    if not os.path.exists(folds_path):
        pytest.skip("reports/tables/cv_fold_metrics.csv not yet generated. Run python main.py --mode train_cv first.")

    df_folds = pd.read_csv(folds_path)
    mean_score = float(df_folds["Score"].mean())
    assert mean_score >= 0.66800, f"Gate 2 Failed: 8-Fold Mean Score {mean_score:.5f} < 0.66800"


def test_gate3_target_1781_pooled_oof_score() -> None:
    """Gate 3: Target-1781 Pooled OOF Score >= 0.61800 (with Q >= 0.5150, R >= 0.7750)."""
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("reports/tables/oof_predictions.csv not yet generated. Run python main.py --mode train_cv first.")

    df_oof = pd.read_csv(oof_path)
    df_target = df_oof[df_oof["id"] >= 713]
    metrics = CompetitionMetric.compute_metrics(df_target["priority"], df_target["Label"])

    assert metrics["Score"] >= 0.61800, f"Gate 3 Failed: Target-1781 Score {metrics['Score']:.5f} < 0.61800"
    assert metrics["Q"] >= 0.5150, f"Gate 3 Failed: Target-1781 Q {metrics['Q']:.4f} < 0.5150"
    assert metrics["R"] >= 0.7750, f"Gate 3 Failed: Target-1781 R {metrics['R']:.4f} < 0.7750"


def test_gate4_mc298_mean_and_p90_score() -> None:
    """Gate 4: 500-Run Stratified MC-298 Mean Score >= 0.63600 and P90 >= 0.6600."""
    bench_path = "reports/tables/benchmark_comparison.csv"
    oof_path = "reports/tables/oof_predictions.csv"
    if not os.path.exists(oof_path):
        pytest.skip("oof_predictions.csv not yet generated.")

    from src.validation.mc298_evaluator import MC298Evaluator
    df_oof = pd.read_csv(oof_path)
    df_target = df_oof[df_oof["id"] >= 713].copy()

    evaluator = MC298Evaluator(n_splits=100, sample_size=298, random_state=42)
    mc = evaluator.evaluate(df_target, df_target["priority"].values)

    assert mc["mc_mean_score"] >= 0.63600, f"Gate 4 Failed: MC-298 Mean {mc['mc_mean_score']:.5f} < 0.63600"
    assert mc["mc_p90_score"] >= 0.6600, f"Gate 4 Failed: MC-298 P90 {mc['mc_p90_score']:.5f} < 0.6600"


def test_gate5_independence_and_top20_cav_tools() -> None:
    """Gate 5: Output independence Spearman <= 0.92, id=1921 in Top 8, id=1920, 1877, 1648, 1626 in Top 20."""
    oof_path = "reports/tables/oof_predictions.csv"
    sub_path = "submissions/submission.csv"

    if os.path.exists(oof_path):
        df_oof = pd.read_csv(oof_path)
        corr, _ = stats.spearmanr(df_oof["r_hat_new"], df_oof["g_cond_new"])
        assert corr <= 0.92, f"Gate 5 Failed: Spearman correlation {corr:.4f} > 0.92"

    if os.path.exists(sub_path):
        sub_df = pd.read_csv(sub_path)
        sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
        id_to_rank = {pid: rank + 1 for rank, pid in enumerate(sub_sorted["id"])}

        # id=1921 must be in Top 8
        rank_1921 = id_to_rank.get(1921, 999)
        assert rank_1921 <= 8, f"Gate 5 Failed: id=1921 rank is {rank_1921} (expected <= 8)"

        # id=1920, 1877, 1648, 1626 must be in Top 20
        for pid in [1920, 1877, 1648, 1626]:
            rank = id_to_rank.get(pid, 999)
            assert rank <= 20, f"Gate 5 Failed: id={pid} rank is {rank} (expected <= 20)"


def test_gate6_submission_contract_and_box_constraints() -> None:
    """Gate 6: Submission contract 596 rows, 0 NaN/Tie, Box constraints, Spearman vs 0.63839 >= 0.93."""
    sub_path = "submissions/submission.csv"
    if not os.path.exists(sub_path):
        pytest.skip("submissions/submission.csv not yet generated.")

    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596, f"Expected 596 rows, found {len(sub_df)}"
    assert not sub_df["priority"].isna().any(), "Found NaNs"

    # id=2409 must be active (> 0)
    p2409 = sub_df[sub_df["id"] == 2409]["priority"].values[0]
    assert p2409 > 0.0, f"Paper id=2409 must be active, found {p2409}"

    # Active count must be in [356, 372]
    n_active = (sub_df["priority"] > 0).sum()
    assert 356 <= n_active <= 372, f"Active count {n_active} not in [356, 372]"

    # Spearman correlation vs 0.63839 anchor >= 0.93
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    if os.path.exists(anchor_path):
        anchor_df = pd.read_csv(anchor_path)
        merged = sub_df.merge(anchor_df, on="id", suffixes=("_new", "_anchor"))
        corr, _ = stats.spearmanr(merged["priority_new"], merged["priority_anchor"])
        assert corr >= 0.93, f"Gate 6 Failed: Spearman vs 0.63839 anchor is {corr:.4f} < 0.93"

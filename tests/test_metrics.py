"""Unit tests for CO3029 competition metric edge cases, tie-breaking, and scalar/per-venue threshold optimization."""

from __future__ import annotations

import numpy as np

from src.metrics.competition_metric import (
    compute_competition_metric,
    optimize_per_venue_thresholds,
    optimize_threshold,
)


def test_all_zero_priorities_returns_zero() -> None:
    ids = [10, 20, 30]
    y_true = [1, 3, 5]
    priorities = [0.0, 0.0, 0.0]
    res = compute_competition_metric(ids, y_true, priorities)
    assert res["Q"] == 0.0
    assert res["R"] == 0.0
    assert res["Score"] == 0.0
    assert res["recommended_count"] == 0.0


def test_perfect_oracle_ranking() -> None:
    ids = [1, 2, 3, 4, 5]
    y_true = [1, 2, 3, 4, 5]
    priorities = [0.0, 2.0, 3.0, 4.0, 5.0]
    res = compute_competition_metric(ids, y_true, priorities)
    assert np.isclose(res["R"], 1.0)
    assert 0.65 < res["Q"] <= 1.0
    expected_score = 2 * res["Q"] * res["R"] / (res["Q"] + res["R"])
    assert np.isclose(res["Score"], expected_score)


def test_string_id_tie_breaking() -> None:
    ids = [20, 100]
    y_true = [1, 5]
    priorities = [1.0, 1.0]
    res = compute_competition_metric(ids, y_true, priorities)
    w1 = 1.0
    w2 = 1.0 / np.log2(3.0)
    expected_q = (w1 * 1.0 + w2 * 0.0) / (w1 + w2)
    assert np.isclose(res["Q"], expected_q, atol=1e-6)


def test_keeping_label_1_penalizes_relevance_q() -> None:
    ids = [1, 2, 3]
    y_true = [5, 4, 1]
    res_clean = compute_competition_metric(ids, y_true, [5.0, 4.0, 0.0])
    res_noisy = compute_competition_metric(ids, y_true, [5.0, 4.0, 1.0])
    assert res_clean["R"] == res_noisy["R"] == 1.0
    assert res_clean["Q"] > res_noisy["Q"]
    assert res_clean["Score"] > res_noisy["Score"]


def test_optimize_threshold_and_per_venue_thresholds() -> None:
    rng = np.random.default_rng(42)
    ids = np.arange(120)
    venues = np.array(["cav", "lics", "kr", "lpnmr"] * 30)
    y_true = rng.choice([1, 2, 3, 4, 5], size=120, p=[0.36, 0.20, 0.18, 0.15, 0.11])
    prob_pos = np.where(
        y_true >= 2, rng.uniform(0.5, 0.95, 120), rng.uniform(0.05, 0.55, 120)
    )
    rank_scores = y_true.astype(float) + rng.normal(0, 0.2, 120)
    best_tau, curve_df = optimize_threshold(ids, y_true, prob_pos, rank_scores)
    assert 0.10 <= best_tau <= 0.90
    assert len(curve_df) == 161

    venue_taus, best_metrics = optimize_per_venue_thresholds(
        ids, y_true, venues, prob_pos, rank_scores, init_tau=best_tau, n_rounds=2
    )
    assert set(venue_taus.keys()) == {"cav", "lics", "kr", "lpnmr"}
    assert best_metrics["Score"] > 0.70

"""Unit tests for exact_competition_metric, post-processing, and 298-split simulation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.optimization.metrics import (
    compute_oracle_ceiling,
    exact_competition_metric,
    simulate_kaggle_298_splits,
)
from src.optimization.postprocess import OptimalPriorityPostProcessor


def test_exact_metric_hand_computed_example() -> None:
    """Verify exact Q, R, and harmonic mean Score against a hand-computed case."""
    ids = [10, 20, 30, 40]
    y_true = [5, 1, 3, 2]
    # Include 10 (y=5, prio=9), 20 (y=1, prio=5), 30 (y=3, prio=2); exclude 40 (prio=0)
    priorities = [9.0, 5.0, 2.0, 0.0]

    w1 = 1.0 / math.log2(2.0)  # 1.0
    w2 = 1.0 / math.log2(3.0)
    w3 = 1.0 / math.log2(4.0)  # 0.5
    g1 = (5 - 1) / 4.0  # 1.0
    g2 = (1 - 1) / 4.0  # 0.0
    g3 = (3 - 1) / 4.0  # 0.5
    expected_q = (w1 * g1 + w2 * g2 + w3 * g3) / (w1 + w2 + w3)
    # 3 worthwhile total (ids 10, 30, 40), 2 recommended (10, 30)
    expected_r = 2.0 / 3.0
    expected_score = 2.0 * expected_q * expected_r / (expected_q + expected_r)

    score, q_val, r_val, m = exact_competition_metric(
        ids, y_true, priorities, return_details=True
    )
    assert m == 3
    assert q_val == pytest.approx(expected_q, rel=1e-9, abs=1e-12)
    assert r_val == pytest.approx(expected_r, rel=1e-9, abs=1e-12)
    assert score == pytest.approx(expected_score, rel=1e-9, abs=1e-12)


def test_exact_metric_lexicographic_id_tie_breaking() -> None:
    """Tied priorities must break by ascending str(id), e.g. '1000' < '999'."""
    ids = [999, 1000]
    y_true = [1, 5]
    # Equal positive priority -> "1000" (y=5) must sort BEFORE "999" (y=1)
    priorities = [5.0, 5.0]

    w1 = 1.0 / math.log2(2.0)
    w2 = 1.0 / math.log2(3.0)
    expected_q = (w1 * 1.0 + w2 * 0.0) / (w1 + w2)

    score, q_val, r_val, m = exact_competition_metric(
        ids, y_true, priorities, return_details=True
    )
    assert m == 2
    assert r_val == pytest.approx(1.0)
    assert q_val == pytest.approx(expected_q, rel=1e-9)
    assert score == pytest.approx(2.0 * expected_q * 1.0 / (expected_q + 1.0), rel=1e-9)


def test_exact_metric_empty_and_zero_cases() -> None:
    """All-zero priorities or zero worthwhile papers must return 0.0."""
    assert exact_competition_metric([1, 2, 3], [5, 4, 1], [0.0, 0.0, 0.0]) == 0.0
    score, q_val, r_val, m = exact_competition_metric(
        [1, 2], [1, 1], [2.0, 1.0], return_details=True
    )
    assert (score, q_val, r_val, m) == (0.0, 0.0, 0.0, 2)


def test_exact_metric_validation_errors() -> None:
    """Invalid lengths, negative priorities, or non-finite inputs raise ValueError."""
    with pytest.raises(ValueError):
        exact_competition_metric([1, 2], [1], [1.0, 1.0])
    with pytest.raises(ValueError):
        exact_competition_metric([1, 2], [1, 2], [1.0, -0.1])
    with pytest.raises(ValueError):
        exact_competition_metric([1, 2], [1, 2], [1.0, float("nan")])
    with pytest.raises(ValueError):
        exact_competition_metric([1, 2], [1, float("inf")], [1.0, 1.0])


def test_postprocessor_theorem_properties_and_force_zero() -> None:
    """Verify temperature fitting, force-zero masking, and monotone {0} U [0.01, 10] output."""
    rng = np.random.default_rng(42)
    n = 620
    logits = rng.normal(size=(n, 5))
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    y_true = np.array([rng.choice([1, 2, 3, 4, 5], p=p) for p in probs])

    post = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    post.fit_temperature(probs, y_true)
    assert 0.25 <= post.temperature_ <= 4.0

    force_zero = np.zeros(n, dtype=bool)
    force_zero[:10] = True
    prios = post.transform(probs, force_zero_mask=force_zero)

    assert prios.shape == (n,)
    assert np.all(np.isfinite(prios))
    assert np.all(prios[:10] == 0.0)
    pos = prios[prios > 0.0]
    assert len(pos) > 0
    assert np.all((pos >= 0.01 - 1e-12) & (pos <= 10.0 + 1e-12))

    # Theorem 1: Higher expected gain among selected items receives >= priority
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    from src.optimization.postprocess import _apply_temperature

    mu = _apply_temperature(probs, post.temperature_) @ gains
    sel_idx = np.flatnonzero(prios > 0.0)
    order = np.argsort(mu[sel_idx])
    assert np.all(np.diff(prios[sel_idx[order]]) >= -1e-12)

    # Verify force_zero_mask items are excluded from total_p denominator:
    # if all non-forced items are identical and forced items have high p_worth,
    # keeping all non-forced items should be unaffected by forced items' p_worth.
    p_ovr = np.full(10, 0.2)
    p_ovr[:3] = 0.99
    mu_ovr = np.full(10, 0.5)
    fzm = np.array([True, True, True] + [False] * 7)
    dummy_probs = np.full((10, 5), 0.2)
    p_post = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    out_with_high_forced = p_post.transform(
        dummy_probs, p_worth_override=p_ovr, mu_gain_override=mu_ovr, force_zero_mask=fzm
    )
    p_ovr_zeroed = p_ovr.copy()
    p_ovr_zeroed[:3] = 0.0
    out_with_zero_forced = p_post.transform(
        dummy_probs, p_worth_override=p_ovr_zeroed, mu_gain_override=mu_ovr, force_zero_mask=fzm
    )
    assert np.allclose(out_with_high_forced, out_with_zero_forced, atol=1e-12)


def test_simulate_298_splits_and_oracle_ceiling() -> None:
    """Verify 298-split simulation outputs and that Oracle cut beats keep-all."""
    rng = np.random.default_rng(7)
    n = 700
    ids = np.arange(1000, 1000 + n)
    # Create skewed synthetic data with ~40% y==1 so cutting y==1 clearly helps
    y_true = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.45, 0.15, 0.15, 0.15, 0.10])

    # Informative synthetic probabilities
    probs = np.full((n, 5), 0.05, dtype=np.float64)
    for i, y in enumerate(y_true):
        probs[i, y - 1] = 0.80
    probs /= probs.sum(axis=1, keepdims=True)

    post = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    post.fit_temperature(probs, y_true)

    sim = simulate_kaggle_298_splits(
        ids=ids,
        y_true=y_true,
        oof_probs=probs,
        postprocessor=post,
        n_trials=20,
        seed=42,
    )
    expected_keys = {
        "mean_298",
        "std_298",
        "p10_298",
        "mean_Q",
        "mean_R",
        "mean_kept_pct",
        "p90_pub_priv_gap",
    }
    assert expected_keys.issubset(sim.keys())
    assert 0.0 < sim["mean_298"] <= 1.0
    assert 0.0 < sim["mean_kept_pct"] <= 100.0
    assert sim["p90_pub_priv_gap"] >= 0.0

    oracle = compute_oracle_ceiling(ids=ids, y_true=y_true, n_trials=20, seed=42)
    assert oracle["oracle_mean_298"] > oracle["keep_all_mean_298"]
    assert oracle["oracle_gain_over_keep_all"] > 0.0

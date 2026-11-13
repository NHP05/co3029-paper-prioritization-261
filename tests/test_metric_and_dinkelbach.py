"""Unit tests for CompetitionMetric (w_r^(298), str(id) tie-break) and Dinkelbach/MC298 solvers."""

from __future__ import annotations

import itertools
import numpy as np

from src.metrics.competition_metric import CompetitionMetric
from src.optimization.dinkelbach_wcrc_solver import (
    DinkelbachWCRCSolver,
    MC298MBRSolver,
    _sort_order_descending,
    compute_expected_wcrc_components,
    scale_aligned_weights,
)


def test_scale_aligned_weights_exact_boundaries() -> None:
    """Verify w_r^(298) = 1 / log2(2 + (r-1)*297/(N-1)) at r=1 and N=298."""
    for n_total in (2, 10, 298, 596, 1781, 2494):
        w_opt = scale_aligned_weights(n_total, n_total)
        w_metric = CompetitionMetric.scale_aligned_weights(n_total, n_total)
        assert np.isclose(w_opt[0], 1.0, atol=1e-12), f"r=1 must give 1.0 for N={n_total}"
        assert np.allclose(w_opt, w_metric, atol=1e-12)

    # At N=298, formula reduces identically to 1 / log2(r + 1)
    ranks = np.arange(1, 299, dtype=np.float64)
    expected_298 = 1.0 / np.log2(ranks + 1.0)
    assert np.allclose(scale_aligned_weights(298, 298), expected_298, atol=1e-12)
    assert np.allclose(CompetitionMetric.scale_aligned_weights(298, 298), expected_298, atol=1e-12)
    assert np.allclose(CompetitionMetric.exact_weights(298), expected_298, atol=1e-12)


def test_competition_metric_ascending_str_id_tie_break() -> None:
    """Verify tied scores break strictly by ascending str(id), not numeric int(id)."""
    ids = np.array([10, 2, 100, 9], dtype=np.int64)
    priorities = np.array([0.80, 0.80, 0.80, 0.80], dtype=np.float64)
    labels = np.array([1, 5, 2, 4], dtype=np.float64)

    # Lexicographical order: "10" < "100" < "2" < "9" -> indices [0, 2, 1, 3]
    order = CompetitionMetric.sort_selected_indices(priorities, ids=ids)
    assert list(order) == [0, 2, 1, 3], f"Expected str(id) order [0, 2, 1, 3], got {list(order)}"

    gains_str_order = np.array([0.0, 0.25, 1.0, 0.75], dtype=np.float64)
    w = 1.0 / np.log2(np.arange(1, 5, dtype=np.float64) + 1.0)
    expected_q = float(np.dot(w, gains_str_order) / np.sum(w))
    expected_r = 3.0 / 3.0  # labels >= 2 are {5, 2, 4}
    expected_score = float(2.0 * expected_q * expected_r / (expected_q + expected_r))

    res = CompetitionMetric.compute_metrics(priorities, labels, ids=ids)
    assert np.isclose(res["Q"], expected_q, atol=1e-12)
    assert np.isclose(res["R"], expected_r, atol=1e-12)
    assert np.isclose(res["Score"], expected_score, atol=1e-12)


def test_dinkelbach_unconstrained_and_local_moves_beat_topk() -> None:
    """Verify unconstrained m*, 1-add/1-remove/1-swap optimality, and parity/superiority over Top-K."""
    solver = DinkelbachWCRCSolver()

    # 1. Exact check on N=12 across diverse regimes (high-precision large m* vs noisy small m*)
    rng = np.random.default_rng(123)
    for regime in ("high_precision", "noisy_tail", "mixed"):
        n = 12
        ids = np.arange(100, 100 + n, dtype=np.int64)
        fm = np.zeros(n, dtype=bool)
        fm[-1] = True

        if regime == "high_precision":
            r_hat = np.linspace(0.96, 0.72, n)
            g_hat = np.linspace(0.85, 0.45, n)
        elif regime == "noisy_tail":
            r_hat = np.array([0.95, 0.90, 0.85, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.99])
            g_hat = np.array([0.85, 0.75, 0.65, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.99])
        else:
            r_hat = rng.uniform(0.05, 0.95, size=n)
            g_hat = r_hat * rng.uniform(0.25, 1.0, size=n)

        mask, _ = solver.solve(r_hat, g_hat, is_frontmatter=fm, ids=ids)
        assert not mask[fm].any(), "Frontmatter item must never be selected"

        score_dink = compute_expected_wcrc_components(
            mask, r_hat, g_hat, N_total=n, ids=ids, is_frontmatter=fm
        )["Score"]

        # Must beat or tie all naive Top-K thresholds sorted by g_hat
        valid_order = [i for i in np.argsort(-g_hat) if not fm[i]]
        best_topk = 0.0
        for k in range(1, len(valid_order) + 1):
            tk_mask = np.zeros(n, dtype=bool)
            tk_mask[valid_order[:k]] = True
            tk_score = compute_expected_wcrc_components(
                tk_mask, r_hat, g_hat, N_total=n, ids=ids, is_frontmatter=fm
            )["Score"]
            best_topk = max(best_topk, tk_score)
        assert score_dink + 1e-10 >= best_topk

        # Verify stationary fixed point under every valid 1-add, 1-remove, and 1-swap move
        valid_idx = np.flatnonzero(~fm)
        sel = set(np.flatnonzero(mask).tolist())
        unsel = [i for i in valid_idx.tolist() if i not in sel]

        for i in unsel:
            cand = mask.copy()
            cand[i] = True
            sc = compute_expected_wcrc_components(cand, r_hat, g_hat, N_total=n, ids=ids, is_frontmatter=fm)["Score"]
            assert sc <= score_dink + 1e-10
        if len(sel) > 1:
            for j in sel:
                cand = mask.copy()
                cand[j] = False
                sc = compute_expected_wcrc_components(cand, r_hat, g_hat, N_total=n, ids=ids, is_frontmatter=fm)["Score"]
                assert sc <= score_dink + 1e-10
        for i, j in itertools.product(unsel, sel):
            cand = mask.copy()
            cand[i] = True
            cand[j] = False
            sc = compute_expected_wcrc_components(cand, r_hat, g_hat, N_total=n, ids=ids, is_frontmatter=fm)["Score"]
            assert sc <= score_dink + 1e-10

        if regime == "high_precision":
            assert int(mask.sum()) >= 9, f"Expected unconstrained large m* in high_precision, got {int(mask.sum())}"
        elif regime == "noisy_tail":
            assert int(mask.sum()) <= 4, f"Expected unconstrained small m* in noisy_tail, got {int(mask.sum())}"

    # 2. Realistic calibrated case (0 <= g <= r <= 1) where high-coverage y=2 candidates beat noisy low-r candidates
    n_div = 20
    ids_div = np.arange(1, n_div + 1, dtype=np.int64)
    r_div = np.array([0.95] * 3 + [0.25] * 4 + [0.90] * 5 + [0.05] * 8, dtype=np.float64)
    g_div = np.array([0.95] * 3 + [0.25] * 4 + [0.225] * 5 + [0.02] * 8, dtype=np.float64)
    mask_div, _ = solver.solve(r_div, g_div, ids=ids_div)
    score_div = compute_expected_wcrc_components(mask_div, r_div, g_div, N_total=n_div, ids=ids_div)["Score"]

    order_g = CompetitionMetric.sort_selected_indices(g_div, ids=ids_div)
    best_topk_div = max(
        compute_expected_wcrc_components(
            np.isin(np.arange(n_div), order_g[:k]), r_div, g_div, N_total=n_div, ids=ids_div
        )["Score"]
        for k in range(1, n_div + 1)
    )
    assert score_div > best_topk_div + 1e-4, (
        f"Expected Dinkelbach ({score_div:.5f}) to strictly beat naive g-TopK ({best_topk_div:.5f})"
    )


def test_mc298_mbr_solver_improves_or_matches_dinkelbach_and_topk() -> None:
    """Verify MC298MBRSolver optimizes expected WCRC-298 across scenarios without size clamping."""
    rng = np.random.default_rng(7)
    n = 350
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    venues = np.array(["cav", "lics", "kr", "lpnmr"] * (n // 4) + ["cav", "lics"], dtype=object)
    fm = np.zeros(n, dtype=bool)
    fm[[5, 25, 120]] = True

    # Build calibrated 5-class probabilities
    raw_logits = rng.normal(0.0, 1.0, size=(n, 5))
    raw_logits[:140, 2:] += 1.5
    raw_logits[140:, 0] += 1.5
    exp_l = np.exp(raw_logits - np.max(raw_logits, axis=1, keepdims=True))
    probs_5 = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    probs_5[fm] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

    r_hat = np.sum(probs_5[:, 1:], axis=1)
    g_hat = (probs_5 @ np.array([0.0, 0.25, 0.50, 0.75, 1.0]))
    r_hat[fm] = 0.0
    g_hat[fm] = 0.0

    dink = DinkelbachWCRCSolver()
    dink_mask, _ = dink.solve(r_hat, g_hat, is_frontmatter=fm, ids=ids)

    mbr = MC298MBRSolver(n_scenarios=100, sample_size=298, seed=42)
    mbr_mask, diag = mbr.solve(
        probs_5class=probs_5,
        g_hat=g_hat,
        venues=venues,
        is_frontmatter=fm,
        ids=ids,
        init_active_mask=dink_mask,
        r_hat=r_hat,
    )

    assert mbr_mask.dtype == bool and len(mbr_mask) == n
    assert not mbr_mask[fm].any(), "Frontmatter rows must stay excluded in MBR output"
    assert diag["final_mc_score"] >= diag.get("init_mc_score", 0.0) - 1e-12

    # Compare against naive Top-K thresholds evaluated on identical scenario generator
    cand_order = _sort_order_descending(g_hat, np.flatnonzero(~fm), ids=ids)
    m_cand = len(cand_order)
    in_scen, gain_scen, pos_scen, n_pos_scen = mbr._build_scenarios(
        probs_5class=probs_5,
        fm_mask=fm,
        cand_order=cand_order,
        venues=venues,
    )
    w298 = 1.0 / np.log2(np.arange(1, m_cand + 2, dtype=np.float64) + 1.0)
    w298_cum = np.concatenate([[0.0], np.cumsum(w298)])

    for frac in (0.30, 0.50, 0.64, 0.80):
        k = max(1, int(round(frac * m_cand)))
        tk_active = np.zeros(m_cand, dtype=bool)
        tk_active[:k] = True
        h_b, _, _, _ = mbr._eval_scenarios_vectorized(
            tk_active, in_scen, gain_scen, pos_scen, n_pos_scen, w298, w298_cum
        )
        tk_mc = float(np.mean(h_b))
        assert diag["final_mc_score"] + 1e-6 >= tk_mc, (
            f"MC298MBR ({diag['final_mc_score']:.5f}) fell below Top-{k} ({tk_mc:.5f})"
        )

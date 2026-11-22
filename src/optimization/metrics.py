"""Exact Kaggle competition metric and 298-split Monte Carlo simulators."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_metric_inputs(
    ids: Any,
    y_true: Any,
    priorities: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and convert metric inputs to aligned 1D arrays."""
    ids_arr = np.asarray(list(ids))
    y_arr = np.asarray(y_true, dtype=np.float64)
    prio_arr = np.asarray(priorities, dtype=np.float64)

    if ids_arr.ndim != 1 or y_arr.ndim != 1 or prio_arr.ndim != 1:
        raise ValueError("ids, y_true, and priorities must be 1D sequences.")
    if not (len(ids_arr) == len(y_arr) == len(prio_arr)):
        raise ValueError(
            f"Length mismatch: ids={len(ids_arr)}, y_true={len(y_arr)}, priorities={len(prio_arr)}."
        )
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y_true contains non-finite values.")
    if not np.all(np.isfinite(prio_arr)):
        raise ValueError("priorities contains non-finite values.")
    if np.any(prio_arr < 0.0):
        raise ValueError("priorities must be >= 0.0.")

    return ids_arr, y_arr, prio_arr


def exact_competition_metric(
    ids: Any,
    y_true: Any,
    priorities: Any,
    return_details: bool = False,
) -> float | tuple[float, float, float, int]:
    """Compute the exact competition harmonic mean of Relevance (Q) and Coverage (R).

    Rules:
    - Exclude papers with ``priority == 0.0``.
    - Sort recommended papers descending by ``priority``, tie-breaking by ascending
      ``str(id)`` (lexicographical text order, e.g., ``"1000" < "999"``).
    - ``g_r = (y_r - 1) / 4``, ``w_r = 1 / log2(r + 1)`` for ``r = 1..m``.
    - ``Q = sum(w_r * g_r) / sum(w_r)`` (0.0 if ``m == 0``).
    - ``R = count(recommended & y > 1) / count(all y > 1)`` (0.0 if denominator is 0).
    - ``Score = 2 * Q * R / (Q + R)`` (0.0 if ``Q + R == 0``).
    """
    ids_arr, y_arr, prio_arr = _validate_metric_inputs(ids, y_true, priorities)

    if len(ids_arr) == 0:
        return (0.0, 0.0, 0.0, 0) if return_details else 0.0

    rec_indices = np.flatnonzero(prio_arr > 0.0)
    m = int(len(rec_indices))
    total_worth = int(np.sum(y_arr > 1.0))

    if m == 0 or total_worth == 0:
        return (0.0, 0.0, 0.0, m) if return_details else 0.0

    # Sort descending priority, tie-break ascending str(id)
    sorted_rec = sorted(
        rec_indices.tolist(),
        key=lambda idx: (-float(prio_arr[idx]), str(ids_arr[idx])),
    )
    y_sorted = y_arr[sorted_rec]

    ranks = np.arange(1, m + 1, dtype=np.float64)
    weights = 1.0 / np.log2(ranks + 1.0)
    gains = (y_sorted - 1.0) / 4.0

    q_val = float(np.sum(weights * gains) / np.sum(weights))
    r_val = float(np.sum(y_sorted > 1.0) / total_worth)
    denom = q_val + r_val
    score = float((2.0 * q_val * r_val) / denom) if denom > 0.0 else 0.0

    if return_details:
        return score, q_val, r_val, m
    return score


def simulate_kaggle_298_splits(
    ids: Any,
    y_true: Any,
    oof_probs: np.ndarray,
    postprocessor: Any,
    force_zero_mask: np.ndarray | None = None,
    n_trials: int = 1000,
    seed: int = 42,
    p_worth_override: np.ndarray | None = None,
    mu_gain_override: np.ndarray | None = None,
) -> dict[str, float]:
    """Simulate Kaggle 298-paper Public/Private splits via blind 596-row draws.

    In each trial, 596 indices are drawn without replacement, ``postprocessor.transform``
    is executed blindly on those 596 rows, the predictions are split into 298 Public
    and 298 Private rows, and each split is scored independently with
    ``exact_competition_metric``.
    """
    ids_arr = np.asarray(list(ids))
    y_arr = np.asarray(y_true, dtype=np.float64)
    probs_arr = np.asarray(oof_probs, dtype=np.float64)

    n_rows = len(ids_arr)
    if n_rows < 596:
        raise ValueError(f"Need at least 596 rows for 298-split simulation, got {n_rows}.")
    if probs_arr.shape[0] != n_rows or len(y_arr) != n_rows:
        raise ValueError("ids, y_true, and oof_probs must have identical row counts.")

    fzm = None if force_zero_mask is None else np.asarray(force_zero_mask, dtype=bool)
    p_ovr = None if p_worth_override is None else np.asarray(p_worth_override, dtype=np.float64)
    mu_ovr = None if mu_gain_override is None else np.asarray(mu_gain_override, dtype=np.float64)

    rng = np.random.default_rng(seed)
    split_scores: list[float] = []
    split_q: list[float] = []
    split_r: list[float] = []
    kept_pcts: list[float] = []
    pub_priv_gaps: list[float] = []

    for _ in range(n_trials):
        idx596 = rng.choice(n_rows, size=596, replace=False)
        prios = postprocessor.transform(
            probs_arr[idx596],
            p_worth_override=None if p_ovr is None else p_ovr[idx596],
            mu_gain_override=None if mu_ovr is None else mu_ovr[idx596],
            force_zero_mask=None if fzm is None else fzm[idx596],
        )
        kept_pcts.append(100.0 * float(np.mean(prios > 0.0)))

        idx_pub, idx_priv = idx596[:298], idx596[298:]
        prio_pub, prio_priv = prios[:298], prios[298:]

        s_pub, q_pub, r_pub, _ = exact_competition_metric(
            ids_arr[idx_pub], y_arr[idx_pub], prio_pub, return_details=True
        )
        s_priv, q_priv, r_priv, _ = exact_competition_metric(
            ids_arr[idx_priv], y_arr[idx_priv], prio_priv, return_details=True
        )

        split_scores.extend((s_pub, s_priv))
        split_q.extend((q_pub, q_priv))
        split_r.extend((r_pub, r_priv))
        pub_priv_gaps.append(abs(s_pub - s_priv))

    scores_arr = np.asarray(split_scores, dtype=np.float64)
    return {
        "mean_298": float(np.mean(scores_arr)),
        "std_298": float(np.std(scores_arr)),
        "p10_298": float(np.percentile(scores_arr, 10)),
        "mean_Q": float(np.mean(split_q)),
        "mean_R": float(np.mean(split_r)),
        "mean_kept_pct": float(np.mean(kept_pcts)),
        "p90_pub_priv_gap": float(np.percentile(pub_priv_gaps, 90)),
    }


def compute_oracle_ceiling(
    ids: Any,
    y_true: Any,
    n_trials: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compare Oracle y==1 exclusion vs keep-all strategies across simulated 298-splits."""
    ids_arr = np.asarray(list(ids))
    y_arr = np.asarray(y_true, dtype=np.float64)
    n_rows = len(ids_arr)
    if n_rows < 596:
        raise ValueError(f"Need at least 596 rows for 298-split oracle ceiling, got {n_rows}.")

    oracle_cut_prio = np.where(y_arr > 1.0, y_arr, 0.0)
    oracle_keep_prio = y_arr.copy()
    uniform_keep_prio = np.ones_like(y_arr, dtype=np.float64)

    rng = np.random.default_rng(seed)
    cut_scores: list[float] = []
    cut_q: list[float] = []
    cut_r: list[float] = []
    cut_kept: list[float] = []
    keep_scores: list[float] = []
    keep_q: list[float] = []
    keep_r: list[float] = []
    unif_scores: list[float] = []

    for _ in range(n_trials):
        idx596 = rng.choice(n_rows, size=596, replace=False)
        for sl in (idx596[:298], idx596[298:]):
            s_c, q_c, r_c, m_c = exact_competition_metric(
                ids_arr[sl], y_arr[sl], oracle_cut_prio[sl], return_details=True
            )
            s_k, q_k, r_k, _ = exact_competition_metric(
                ids_arr[sl], y_arr[sl], oracle_keep_prio[sl], return_details=True
            )
            s_u = exact_competition_metric(
                ids_arr[sl], y_arr[sl], uniform_keep_prio[sl], return_details=False
            )
            cut_scores.append(float(s_c))
            cut_q.append(float(q_c))
            cut_r.append(float(r_c))
            cut_kept.append(100.0 * m_c / 298.0)
            keep_scores.append(float(s_k))
            keep_q.append(float(q_k))
            keep_r.append(float(r_k))
            unif_scores.append(float(s_u))

    oracle_mean = float(np.mean(cut_scores))
    keep_mean = float(np.mean(keep_scores))
    return {
        "oracle_mean_298": oracle_mean,
        "oracle_std_298": float(np.std(cut_scores)),
        "oracle_mean_Q": float(np.mean(cut_q)),
        "oracle_mean_R": float(np.mean(cut_r)),
        "oracle_mean_kept_pct": float(np.mean(cut_kept)),
        "keep_all_mean_298": keep_mean,
        "keep_all_std_298": float(np.std(keep_scores)),
        "keep_all_mean_Q": float(np.mean(keep_q)),
        "keep_all_mean_R": float(np.mean(keep_r)),
        "uniform_keep_all_mean_298": float(np.mean(unif_scores)),
        "oracle_gain_over_keep_all": oracle_mean - keep_mean,
    }

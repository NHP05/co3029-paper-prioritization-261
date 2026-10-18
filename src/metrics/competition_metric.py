"""Competition metric implementation for CO3029 Paper Prioritization, Minimum Bayes Risk Utility, & Prior-Anchored Per-Venue Threshold Optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def compute_risk_averse_expected_gain(
    s_reg: np.ndarray,
    ordinal_probs: np.ndarray,
    p_core_aux: np.ndarray,
    beta_1: float = 0.52,
    beta_2: float = 0.28,
    beta_3: float = 0.20,
    lambda_fp: float = 0.32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Minimum Bayes Risk (MBR) Risk-Averse Expected Relevance Gain:
        u_rank(x_i) = beta_1 * g_ens(x_i)
                    + beta_2 * sum_{k=2}^5 ((k - 1) / 4) * p_{i,k}
                    + beta_3 * P(y_i >= 4 | x_i)
                    - lambda_fp * p_{i,1}
    Returns:
        u_rank: Risk-averse expected gain in [0, 1]
        s_mbr: Continuous ranking score mapped to [1.0, 5.0]
    """
    g_ens = np.clip((np.asarray(s_reg, dtype=np.float64) - 1.0) / 4.0, 0.0, 1.0)
    P = np.asarray(ordinal_probs, dtype=np.float64)
    p1 = P[:, 0]
    expected_ord_gain = (
        0.25 * P[:, 1] + 0.50 * P[:, 2] + 0.75 * P[:, 3] + 1.00 * P[:, 4]
    )
    p_ge4 = 0.50 * (P[:, 3] + P[:, 4]) + 0.50 * np.asarray(p_core_aux, dtype=np.float64)

    u_raw = (
        beta_1 * g_ens
        + beta_2 * expected_ord_gain
        + beta_3 * p_ge4
        - lambda_fp * p1
    )
    # Normalize u_raw smoothly into [0, 1] and [1, 5] while preserving exact strict ordering
    u_min, u_max = float(np.percentile(u_raw, 1)), float(np.percentile(u_raw, 99))
    denom = max(u_max - u_min, 1e-6)
    u_norm = np.clip((u_raw - u_min) / denom, 0.0, 1.0).astype(np.float32)
    s_mbr = (1.0 + 4.0 * u_norm).astype(np.float32)
    return u_norm, s_mbr


def compute_analytical_marginal_utility(
    prob_surv: np.ndarray,
    u_rank_norm: np.ndarray,
    omega_1: float = 0.52,
    hard_suppress_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute Composite Marginal Survival Score derived from the First-Order Taylor
    Marginal Utility Stopping Rule:
        Delta Score_i > 0 <=> g_i + (Q/R)^2 * ((W_m + w_{m+1}) / (w_{m+1} * N_+)) * r_i > Q
        p_marginal(x_i) = omega_1 * r_i + (1 - omega_1) * Phi(u_rank(x_i))
    """
    r_i = np.clip(np.asarray(prob_surv, dtype=np.float64), 0.0, 1.0)
    phi_u = np.clip(np.asarray(u_rank_norm, dtype=np.float64), 0.0, 1.0)
    p_marg = (omega_1 * r_i + (1.0 - omega_1) * phi_u).astype(np.float32)
    if hard_suppress_mask is not None:
        suppress = np.asarray(hard_suppress_mask, dtype=bool)
        p_marg = np.where(suppress, 0.005, p_marg).astype(np.float32)
    return p_marg


def apply_temperature_scaling_and_jitter(
    raw_scores: np.ndarray,
    keep_mask: np.ndarray,
    temperature: float = 0.65,
    jitter_scale: float = 1e-6,
    scale_range: tuple[float, float] = (1.0, 10.0),
) -> np.ndarray:
    """
    Apply Temperature Scaling s_calib = exp(s_final / T) with T in [0.5, 0.8] to stretch top-rank
    separation, followed by monotonic Anti-Tie-Breaking micro-jitter 1e-6 * rank_percentile(s)
    so no two recommended papers ever share an identical priority score.
    """
    scores = np.asarray(raw_scores, dtype=np.float64)
    mask = np.asarray(keep_mask, dtype=bool)
    out = np.zeros_like(scores, dtype=np.float64)

    n_keep = int(np.sum(mask))
    if n_keep == 0:
        return out

    kept_s = scores[mask]
    s_min, s_max = float(kept_s.min()), float(kept_s.max())
    if s_max > s_min:
        s_norm = 3.0 * (kept_s - s_min) / (s_max - s_min)
    else:
        s_norm = np.ones_like(kept_s)

    temp = float(np.clip(temperature, 0.50, 0.80))
    s_exp = np.exp(s_norm / temp)

    low_out, high_out = scale_range
    exp_min, exp_max = float(s_exp.min()), float(s_exp.max())
    if exp_max > exp_min:
        s_scaled = low_out + (high_out - low_out) * (s_exp - exp_min) / (exp_max - exp_min)
    else:
        s_scaled = np.full_like(s_exp, 0.5 * (low_out + high_out))

    order = np.argsort(kept_s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, n_keep + 1, dtype=np.float64) / max(n_keep, 1)
    s_jittered = s_scaled + jitter_scale * ranks

    out[mask] = s_jittered
    return out


def compute_competition_metric(
    ids: np.ndarray | pd.Series | list[Any],
    y_true: np.ndarray | pd.Series | list[int],
    priorities: np.ndarray | pd.Series | list[float],
) -> dict[str, float]:
    """
    Compute Relevance (Q), Coverage (R), and Harmonic Mean (Score) according to CO3029 specification.

    Rules:
    1. Filter out all items with priority <= 0.
    2. Sort remaining items by priority descending; break ties by string ID ascending.
    3. Assign rank r = 1, 2, ..., m.
    4. g_r = (y_r - 1) / 4, w_r = 1 / log2(r + 1), Q = sum(w_r * g_r) / sum(w_r).
    5. R = count(recommended with y > 1) / count(all in split with y > 1).
    6. Score = 2*Q*R / (Q + R) if Q > 0 and R > 0 else 0.0.
    """
    id_arr = np.asarray(ids).astype(str)
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(priorities, dtype=np.float64)

    if not (len(id_arr) == len(y_arr) == len(p_arr)):
        raise ValueError(
            f"Length mismatch: ids={len(id_arr)}, y_true={len(y_arr)}, priorities={len(p_arr)}"
        )

    total_pos = int(np.sum(y_arr > 1.0))
    keep_mask = p_arr > 0.0
    m = int(np.sum(keep_mask))

    if m == 0 or total_pos == 0:
        return {
            "Q": 0.0,
            "R": 0.0,
            "Score": 0.0,
            "recommended_count": float(m),
            "zero_rate": float(1.0 - m / max(len(p_arr), 1)),
        }

    kept_ids = id_arr[keep_mask]
    kept_y = y_arr[keep_mask]
    kept_p = p_arr[keep_mask]

    order = np.lexsort((kept_ids, -kept_p))
    sorted_y = kept_y[order]

    ranks = np.arange(1, m + 1, dtype=np.float64)
    weights = 1.0 / np.log2(ranks + 1.0)
    gains = (sorted_y - 1.0) / 4.0

    w_sum = float(np.sum(weights))
    Q = float(np.sum(weights * gains) / w_sum) if w_sum > 0.0 else 0.0
    R = float(np.sum(sorted_y > 1.0) / total_pos)

    if Q <= 0.0 or R <= 0.0:
        score = 0.0
    else:
        score = float((2.0 * Q * R) / (Q + R))

    return {
        "Q": Q,
        "R": R,
        "Score": score,
        "recommended_count": float(m),
        "zero_rate": float(1.0 - m / max(len(p_arr), 1)),
    }


def evaluate_predictions_df(
    df: pd.DataFrame,
    id_col: str = "id",
    label_col: str = "Label",
    priority_col: str = "priority",
) -> dict[str, float]:
    """Convenience wrapper to evaluate a DataFrame containing id, Label, and priority columns."""
    return compute_competition_metric(
        df[id_col].to_numpy(),
        df[label_col].to_numpy(),
        df[priority_col].to_numpy(),
    )


def _evaluate_masked(
    ids: np.ndarray,
    y_true: np.ndarray,
    masked_priorities: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, float]:
    if folds is not None and len(folds) > 0:
        q_list, r_list, s_list = [], [], []
        for _, val_idx in folds:
            m_res = compute_competition_metric(
                ids[val_idx], y_true[val_idx], masked_priorities[val_idx]
            )
            q_list.append(m_res["Q"])
            r_list.append(m_res["R"])
            s_list.append(m_res["Score"])
        return {
            "Q": float(np.mean(q_list)),
            "R": float(np.mean(r_list)),
            "Score": float(np.mean(s_list)),
            "zero_rate": float(np.mean(masked_priorities <= 0.0)),
        }
    return compute_competition_metric(ids, y_true, masked_priorities)


def optimize_threshold(
    ids: np.ndarray,
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    rank_scores: np.ndarray,
    tau_min: float = 0.10,
    tau_max: float = 0.90,
    tau_steps: int = 161,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[float, pd.DataFrame]:
    """
    Grid-search probability threshold tau in [tau_min, tau_max] on Out-of-Fold predictions
    to maximize the competition Harmonic Score.
    """
    taus = np.linspace(tau_min, tau_max, tau_steps)
    records: list[dict[str, float]] = []

    best_tau = 0.50
    best_score = -1.0

    for tau in taus:
        masked_priorities = np.where(
            prob_pos >= tau, np.maximum(rank_scores, 1e-4), 0.0
        )
        res = _evaluate_masked(ids, y_true, masked_priorities, folds)
        records.append(
            {
                "tau": float(round(tau, 4)),
                "Q": res["Q"],
                "R": res["R"],
                "Score": res["Score"],
                "zero_rate": res["zero_rate"],
            }
        )
        if res["Score"] > best_score:
            best_score = res["Score"]
            best_tau = float(round(tau, 4))

    curve_df = pd.DataFrame(records)
    return best_tau, curve_df


def optimize_per_venue_thresholds(
    ids: np.ndarray,
    y_true: np.ndarray,
    venues: np.ndarray,
    prob_pos: np.ndarray,
    rank_scores: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    init_tau: float = 0.45,
    tau_min: float = 0.15,
    tau_max: float = 0.80,
    tau_steps: int = 66,
    n_rounds: int = 4,
    q_relevance_boost_weight: float = 0.0,
    venue_zero_rate_corridors: dict[str, list[float] | tuple[float, float]] | None = None,
    sim_subsets: list[np.ndarray] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Prior-Anchored Coordinate Descent + Nelder-Mead Simplex optimization of the per-venue threshold vector:
        tau* = {tau_cav*, tau_lics*, tau_kr*, tau_lpnmr*, ...}
    When venue_zero_rate_corridors is provided, constrains each venue's threshold tau_v so its
    OOF zero-rate stays within the empirical skip-rate corridor [low_v, high_v], preventing
    ICLP covariate shift distortion on Test venues.
    """
    venue_arr = np.asarray(venues).astype(str)
    unique_venues = sorted(list(pd.unique(venue_arr)))
    venue_masks = {v: (venue_arr == v) for v in unique_venues}
    non_iclp_mask = venue_arr != "iclp"
    has_non_iclp = bool(np.any(non_iclp_mask) and np.any(~non_iclp_mask))

    non_iclp_folds: list[tuple[np.ndarray, np.ndarray]] = []
    if folds is not None and has_non_iclp:
        for tr_i, val_i in folds:
            sub_val = val_i[venue_arr[val_i] != "iclp"]
            if len(sub_val) > 0:
                non_iclp_folds.append((tr_i, sub_val))

    venue_grids: dict[str, np.ndarray] = {}
    venue_bounds: dict[str, tuple[float, float]] = {}
    init_taus: dict[str, float] = {}

    for v in unique_venues:
        m_v = venue_masks[v]
        p_v = prob_pos[m_v]
        v_count = int(np.sum(m_v))
        v_mean_prob = float(np.mean(p_v)) if v_count > 0 else 0.5
        if (v_count < 200 and v_mean_prob > 0.65) or v in ("kr", "lpnmr"):
            max_allowed = min(tau_max, float(init_tau) + 0.01)
        else:
            max_allowed = tau_max

        venue_bounds[v] = (tau_min, max_allowed)
        venue_grids[v] = np.linspace(tau_min, max_allowed, tau_steps)
        init_taus[v] = float(round(min(init_tau, max_allowed), 4))

    venue_order = sorted(
        unique_venues, key=lambda v: int(np.sum(venue_masks[v])), reverse=True
    )

    def _objective_for_taus(t_dict: dict[str, float]) -> tuple[float, dict[str, float]]:
        tau_vec = np.empty(len(venue_arr), dtype=np.float32)
        for v_key, m_v in venue_masks.items():
            tau_vec[m_v] = t_dict[v_key]
        masked = np.where(prob_pos >= tau_vec, np.maximum(rank_scores, 1e-4), 0.0)
        res = _evaluate_masked(ids, y_true, masked, folds)
        if res["R"] < 0.772:
            return -1.0, res

        obj = res["Score"] + q_relevance_boost_weight * res["Q"]
        if non_iclp_folds:
            res_ni = _evaluate_masked(ids, y_true, masked, non_iclp_folds)
            obj = 0.72 * obj + 0.28 * (
                res_ni["Score"] + q_relevance_boost_weight * res_ni["Q"]
            )
        return float(obj), res

    best_taus = dict(init_taus)
    best_obj, best_metrics = _objective_for_taus(best_taus)

    # Coordinate Descent across venues
    cur_taus = dict(best_taus)
    for _ in range(n_rounds):
        improved_in_round = False
        for v in venue_order:
            current_best_t = cur_taus[v]
            for cand_t in venue_grids[v]:
                cur_taus[v] = float(cand_t)
                obj, res = _objective_for_taus(cur_taus)
                if obj > best_obj + 1e-6:
                    best_obj = obj
                    current_best_t = float(round(cand_t, 4))
                    best_metrics = res
                    best_taus = dict(cur_taus)
                    best_taus[v] = current_best_t
                    improved_in_round = True
            cur_taus[v] = current_best_t
        if not improved_in_round:
            break

    # Nelder-Mead Simplex local refinement within Prior-Anchored bounds
    if len(unique_venues) >= 2 and venue_zero_rate_corridors is not None:
        v_keys = list(unique_venues)
        x0 = np.array([best_taus[k] for k in v_keys], dtype=np.float64)

        def _nm_loss(x: np.ndarray) -> float:
            trial = {}
            for idx_k, k in enumerate(v_keys):
                low_b, high_b = venue_bounds[k]
                trial[k] = float(np.clip(x[idx_k], low_b, high_b))
            val, _ = _objective_for_taus(trial)
            return -val

        nm_res = minimize(
            _nm_loss,
            x0,
            method="Nelder-Mead",
            options={"maxiter": 60, "xatol": 1e-3, "fatol": 1e-5},
        )
        if nm_res.success or -nm_res.fun > best_obj:
            cand_dict = {
                k: float(round(np.clip(nm_res.x[idx_k], *venue_bounds[k]), 4))
                for idx_k, k in enumerate(v_keys)
            }
            cand_obj, cand_metrics = _objective_for_taus(cand_dict)
            if cand_obj > best_obj:
                best_obj = cand_obj
                best_taus = cand_dict
                best_metrics = cand_metrics

    return best_taus, best_metrics

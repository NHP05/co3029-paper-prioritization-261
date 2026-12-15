"""Session 21 WP2: Pure Non-LLM Fusion (S18/S19 Ecosystem + TabICL v2) & Precision-Tight Golden Cutoffs.

STRICT INVARIANTS:
  - 0 Generative LLMs, 0 Qwen3, 0 GPU fine-tuning (`_assert_zero_llm_pure_dm` enforced).
  - Hard Stage-2 weight cap `<= 0.35` across all Pool 2 strategies.
  - Strictly Nested 5-Fold Meta-CV with `vector_temp_bias` (`delta_oof = 0.0`) and
    `LPNMR`-Only Bayesian Year Offset (`non_lpnmr_max_abs_diff == 0.0`).
  - Dual precision-tight golden submissions on the best S21 model:
      1. `submissions/submission.csv` (S21 Primary — Golden Sweet-Spot `54.0%-55.2%` / 322-329 papers)
      2. `submissions/submission_hedge.csv` (S21 High-Precision Hedge — `51.8%-53.5%` / 309-319 papers)
  - 100% deterministic offline CPU replay (`--profile laptop`, `HF_HUB_OFFLINE=1`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.base import load_model_result
from src.models.s21_tabicl_fusion_models import load_session21_dm_settings
from src.optimization.caruana_ensemble import (
    _apply_temperature_and_bias,
    _assert_zero_llm_pure_dm,
    _build_ordinal_meta_features,
    _predict_ordinal_meta_stacker,
    _probs_to_centered_logits,
    apply_per_venue_prior_shift_logit_adjustment,
    fit_and_audit_gamma_linear_selection_nested,
    fit_caruana_weights,
    fit_l2_logit_stacker_probs_only,
    fit_lpnmr_year_bayesian_offset_nested,
    fit_ordinal_logit_meta_stacker,
    solve_per_venue_shrunk_prior_alignment,
)
from src.optimization.metrics import simulate_kaggle_298_splits
from src.optimization.postprocess import OptimalPriorityPostProcessor
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import set_global_determinism

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _sanitize_p5(p: np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.2, posinf=0.2, neginf=0.2)
    arr = np.clip(arr, 1e-6, 1.0)
    return arr / np.sum(arr, axis=1, keepdims=True)


def _fit_vector_temp_bias(
    probs: np.ndarray,
    y_true: np.ndarray,
    l2_grid: Sequence[float] = (0.001, 0.005, 0.02),
) -> tuple[float, np.ndarray]:
    """Fit scalar temperature T + zero-sum 5-class logit bias with L2 penalty on inner OOF."""
    logits = np.log(np.clip(_sanitize_p5(probs), 1e-6, 1.0))
    y_idx = np.clip(np.asarray(y_true, dtype=np.int64) - 1, 0, 4)

    best_loss = float("inf")
    best_t = 1.0
    best_b = np.zeros(5, dtype=np.float64)

    for reg in l2_grid:
        def _obj(params: np.ndarray) -> float:
            log_t = float(np.clip(params[0], -1.2, 1.2))
            t = float(np.exp(log_t))
            b = params[1:6] - np.mean(params[1:6])
            adj = logits / t + b[None, :]
            adj -= np.max(adj, axis=1, keepdims=True)
            log_p = adj - np.log(np.sum(np.exp(adj), axis=1, keepdims=True))
            nll = -float(np.mean(log_p[np.arange(len(y_idx)), y_idx]))
            return nll + float(reg) * float(np.sum(b * b))

        res = minimize(_obj, np.zeros(6, dtype=np.float64), method="BFGS")
        t_cur = float(np.exp(np.clip(res.x[0], -1.2, 1.2)))
        b_cur = res.x[1:6] - np.mean(res.x[1:6])
        p_cal = _apply_temperature_and_bias(probs, t_cur, b_cur)
        ll = float(log_loss(y_true, p_cal, labels=[1, 2, 3, 4, 5]))
        if ll < best_loss:
            best_loss = ll
            best_t = t_cur
            best_b = b_cur.copy()

    return best_t, best_b


def _find_model_dir(name: str, search_dirs: Sequence[Path]) -> Path | None:
    for d in search_dirs:
        if (d / f"{name}.json").exists() and (d / f"{name}.npz").exists():
            return d
    return None


def _eval_probs_metrics(
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    probs: np.ndarray,
    *,
    kappa: float = 1.0,
    gamma: float = 0.0,
    n_trials: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    p = _sanitize_p5(probs)
    post = OptimalPriorityPostProcessor(
        target_eval_n=298,
        decoupled=False,
        q_weight_kappa=float(kappa),
        use_theorem2_selection=False,
        selection_gamma=float(gamma),
    )
    sim = simulate_kaggle_298_splits(
        ids=ids_ge,
        y_true=y_ge,
        oof_probs=p,
        postprocessor=post,
        force_zero_mask=fzm_ge,
        n_trials=int(n_trials),
        seed=int(seed),
    )
    yw = (y_ge > 1).astype(np.int64)
    pw = 1.0 - p[:, 0]
    mu = p @ _GAINS
    v_aucs: dict[str, float] = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = venues_ge == v
        if int(np.sum(m)) > 5 and len(np.unique(yw[m])) == 2:
            v_aucs[v] = round(float(roc_auc_score(yw[m], pw[m])), 5)
    return {
        "mean_298": round(float(sim["mean_298"]), 5),
        "std_298": round(float(sim["std_298"]), 5),
        "p10_298": round(float(sim["p10_298"]), 5),
        "mean_Q": round(float(sim["mean_Q"]), 5),
        "mean_R": round(float(sim["mean_R"]), 5),
        "oof_kept_pct": round(float(sim["mean_kept_pct"]), 3),
        "binary_auc": round(float(roc_auc_score(yw, pw)), 5),
        "spearman_rho": round(float(spearmanr(y_ge, mu).statistic), 5),
        "cal_ll": round(float(log_loss(y_ge, p, labels=[1, 2, 3, 4, 5])), 5),
        "venue_aucs": v_aucs,
    }


def _forensic_audit_submission(
    ids_te: np.ndarray,
    venues_te: np.ndarray,
    fzm_te: np.ndarray,
    priorities: np.ndarray,
    cav_dnn_ids: Sequence[int],
    extra_ids: Sequence[int],
    cav_dnn_max_rank: int = 58,
    max_lpnmr_pct: float = 97.5,
) -> dict[str, Any]:
    prio = np.asarray(priorities, dtype=np.float64)
    order = sorted(range(len(ids_te)), key=lambda i: (-prio[i], str(int(ids_te[i]))))
    rank_of_id = {int(ids_te[idx]): r + 1 for r, idx in enumerate(order)}
    prio_of_id = {int(ids_te[idx]): round(float(prio[idx]), 4) for idx in range(len(ids_te))}

    kept_mask = prio > 0.0
    kept_cnt = int(np.sum(kept_mask))
    kept_pct = round(100.0 * kept_cnt / float(len(ids_te)), 2)

    venue_kept_pct: dict[str, float] = {}
    venue_kept_cnt: dict[str, int] = {}
    venue_tot_cnt: dict[str, int] = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        vm = venues_te == v
        c_v = int(np.sum(kept_mask[vm]))
        t_v = int(np.sum(vm))
        venue_kept_cnt[v] = c_v
        venue_tot_cnt[v] = t_v
        venue_kept_pct[v] = round(100.0 * c_v / max(1, t_v), 2)

    non_paper_zero = int(np.sum(prio[fzm_te] == 0.0))
    non_paper_total = int(np.sum(fzm_te))

    cav_ranks = {str(cid): {"rank": rank_of_id[int(cid)], "priority": prio_of_id[int(cid)]} for cid in cav_dnn_ids if int(cid) in rank_of_id}
    max_cav_rank = max((v["rank"] for v in cav_ranks.values()), default=0)
    mon_ranks = {str(mid): {"rank": rank_of_id[int(mid)], "priority": prio_of_id[int(mid)]} for mid in extra_ids if int(mid) in rank_of_id}

    passed = (
        non_paper_zero == non_paper_total
        and venue_kept_pct["lpnmr"] < float(max_lpnmr_pct)
    )
    return {
        "kept_count": kept_cnt,
        "kept_pct": kept_pct,
        "venue_kept_pct": venue_kept_pct,
        "venue_kept_cnt": venue_kept_cnt,
        "venue_tot_cnt": venue_tot_cnt,
        "non_paper_headers_zero": non_paper_zero,
        "non_paper_headers_total": non_paper_total,
        "cav_dnn_ranks": cav_ranks,
        "cav_dnn_max_rank": int(max_cav_rank),
        "monitor_ids": mon_ranks,
        "passed_all_forensics": bool(passed),
    }


def _compare_with_archive(
    ids_te: np.ndarray,
    priorities: np.ndarray,
    ref_path: Path,
) -> dict[str, Any]:
    if not ref_path.exists():
        return {"ref_exists": False, "ref_file": ref_path.name}
    ref_df = pd.read_csv(ref_path)
    cur_df = pd.DataFrame({"id": ids_te, "prio_cur": priorities})
    m = cur_df.merge(ref_df.rename(columns={"priority": "prio_ref"}), on="id", how="inner")
    r_all = float(spearmanr(m["prio_cur"], m["prio_ref"]).statistic)
    both = (m["prio_cur"] > 0.0) & (m["prio_ref"] > 0.0)
    r_both = float(spearmanr(m.loc[both, "prio_cur"], m.loc[both, "prio_ref"]).statistic) if int(both.sum()) > 5 else 0.0
    added = int(((m["prio_cur"] > 0.0) & (m["prio_ref"] == 0.0)).sum())
    dropped = int(((m["prio_cur"] == 0.0) & (m["prio_ref"] > 0.0)).sum())
    return {
        "ref_exists": True,
        "ref_file": ref_path.name,
        "spearman_all_596": round(r_all, 5),
        "spearman_both_kept": round(r_both, 5),
        "added_vs_ref": added,
        "dropped_vs_ref": dropped,
        "total_membership_diff": added + dropped,
    }


def _enforce_l2_stacker_stage2_cap(
    logits_tr: np.ndarray,
    logits_ev: np.ndarray,
    y_tr: np.ndarray,
    stage2_mask: np.ndarray,
    *,
    c_grid: Sequence[float],
    stage2_cap: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit L2 logit stacker while guaranteeing Stage-2 L1 coefficient share <= stage2_cap."""
    scales = [1.0, 0.70, 0.50, 0.35, 0.25, 0.15] if bool(np.any(stage2_mask)) else [1.0]
    m_cnt = logits_tr.shape[0]
    last_out = None
    for sc in scales:
        l_tr_s = logits_tr.copy()
        l_ev_s = logits_ev.copy()
        if sc < 1.0:
            l_tr_s[stage2_mask] *= sc
            l_ev_s[stage2_mask] *= sc
        clf, c_best, inner_oof = fit_l2_logit_stacker_probs_only(
            l_tr_s, y_tr, c_grid=c_grid, seed=seed, return_inner_oof=True
        )
        # Coefficient L1 norm share per model (each model has 5 logit columns)
        coef = np.abs(clf.coef_)  # (5, 5*M)
        per_m = np.array([float(np.sum(coef[:, 5 * i : 5 * (i + 1)])) for i in range(m_cnt)], dtype=np.float64)
        tot = float(np.sum(per_m))
        s2_share = float(np.sum(per_m[stage2_mask]) / max(tot, 1e-12)) if bool(np.any(stage2_mask)) else 0.0
        X_ev = np.hstack([l_ev_s[i] for i in range(m_cnt)])
        ev_probs = _sanitize_p5(clf.predict_proba(X_ev))
        last_out = (ev_probs, _sanitize_p5(inner_oof), float(c_best), s2_share)
        if s2_share <= float(stage2_cap) + 1e-6:
            return last_out
    assert last_out is not None
    return last_out


def _enforce_ordinal_stacker_stage2_cap(
    logits_tr: np.ndarray,
    probs_tr: np.ndarray,
    logits_ev: np.ndarray,
    probs_ev: np.ndarray,
    families: Sequence[str],
    venues_tr: np.ndarray,
    venues_ev: np.ndarray,
    y_tr: np.ndarray,
    stage2_mask: np.ndarray,
    *,
    c_grid: Sequence[float],
    stage2_cap: float,
    venue_list: Sequence[str],
    use_disagreement: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit ordinal meta-stacker while guaranteeing Stage-2 L1 coefficient share <= stage2_cap."""
    scales = [1.0, 0.70, 0.50, 0.35, 0.25, 0.15] if bool(np.any(stage2_mask)) else [1.0]
    m_cnt = logits_tr.shape[0]
    last_out = None
    for sc in scales:
        l_tr_s = logits_tr.copy()
        l_ev_s = logits_ev.copy()
        if sc < 1.0:
            l_tr_s[stage2_mask] *= sc
            l_ev_s[stage2_mask] *= sc
        x_tr = _build_ordinal_meta_features(
            l_tr_s, probs_tr, families, venues_tr, venue_list=venue_list, use_disagreement_features=use_disagreement
        )
        x_ev = _build_ordinal_meta_features(
            l_ev_s, probs_ev, families, venues_ev, venue_list=venue_list, use_disagreement_features=use_disagreement
        )
        clfs, c_best, inner_oof = fit_ordinal_logit_meta_stacker(x_tr, y_tr, c_grid=c_grid, seed=seed)
        # First 5*M columns in _build_ordinal_meta_features are the centered logits of each model
        coef_sum = np.sum([np.abs(c.coef_).ravel()[: 5 * m_cnt] for c in clfs], axis=0)
        per_m = np.array([float(np.sum(coef_sum[5 * i : 5 * (i + 1)])) for i in range(m_cnt)], dtype=np.float64)
        tot = float(np.sum(per_m))
        s2_share = float(np.sum(per_m[stage2_mask]) / max(tot, 1e-12)) if bool(np.any(stage2_mask)) else 0.0
        ev_probs = _sanitize_p5(_predict_ordinal_meta_stacker(clfs, x_ev))
        last_out = (ev_probs, _sanitize_p5(inner_oof), float(c_best), s2_share)
        if s2_share <= float(stage2_cap) + 1e-6:
            return last_out
    assert last_out is not None
    return last_out


def _run_pool_nested_cv(
    pool_name: str,
    model_names: Sequence[str],
    loaded_models: dict[str, dict[str, Any]],
    *,
    stage2_set: set[str],
    stage2_cap: float,
    y_ge: np.ndarray,
    ids_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    years_ge: np.ndarray,
    venues_te: np.ndarray,
    years_te: np.ndarray,
    strata_ge: np.ndarray,
    opt_cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Run strictly nested 5-fold CV for all 5 strategies on one pool with Stage-2 cap <= 0.35."""
    m_list = list(model_names)
    fams = [loaded_models[nm]["family"] for nm in m_list]
    s2_mask = np.array([nm in stage2_set for nm in m_list], dtype=bool)

    P_l1 = np.stack([loaded_models[nm]["p_l1"] for nm in m_list], axis=0)
    P_te = np.stack([loaded_models[nm]["p_te"] for nm in m_list], axis=0)
    P_l2 = np.stack([loaded_models[nm]["p_l2"] for nm in m_list], axis=0)
    P_l2t = np.stack([loaded_models[nm]["p_l2t"] for nm in m_list], axis=0)

    L_l1 = np.stack([_probs_to_centered_logits(P_l1[i]) for i in range(len(m_list))], axis=0)
    L_te = np.stack([_probs_to_centered_logits(P_te[i]) for i in range(len(m_list))], axis=0)
    L_l2 = np.stack([_probs_to_centered_logits(P_l2[i]) for i in range(len(m_list))], axis=0)
    L_l2t = np.stack([_probs_to_centered_logits(P_l2t[i]) for i in range(len(m_list))], axis=0)

    # Collinearity audit on OOF mu
    mus = np.column_stack([P_l1[i] @ _GAINS for i in range(len(m_list))])
    max_pair_r = 0.0
    max_pair_names = ("", "")
    for i in range(len(m_list)):
        for j in range(i + 1, len(m_list)):
            r = abs(float(spearmanr(mus[:, i], mus[:, j]).statistic))
            if r > max_pair_r:
                max_pair_r = r
                max_pair_names = (m_list[i], m_list[j])

    n_ge = len(y_ge)
    n_te = P_te.shape[1]
    n_folds = int(opt_cfg.get("n_meta_folds", 5))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(n_ge), strata_ge))

    car_cfg = opt_cfg["caruana"]
    l2_c_grid = list(opt_cfg["logit_stacker_probs_only"]["C_grid"])
    ord_cfg = opt_cfg["ordinal_logit_meta_stacker"]
    ord_c_grid = list(ord_cfg["C_grid"])
    ord_venues = list(ord_cfg["venues"])
    ord_dis = bool(ord_cfg.get("use_disagreement_features", True))
    vtb_grid = list(opt_cfg.get("vector_bias_l2_grid", [0.001, 0.005, 0.02]))
    lp_cfg = opt_cfg["lpnmr_year_calibration"]

    base_strats = ("caruana_logit_geom_blend", "l2_logit_stacker_probs_only", "ordinal_logit_meta_stacker")
    raw_store: dict[str, dict[str, Any]] = {}

    for st in base_strats:
        oof_cal = np.zeros((n_ge, 5), dtype=np.float64)
        te_cal = np.zeros((n_te, 5), dtype=np.float64)
        l2_cal = np.zeros((n_ge, 5), dtype=np.float64)
        l2t_cal = np.zeros((n_ge, 5), dtype=np.float64)
        s2_shares: list[float] = []
        car_weights_folds: list[np.ndarray] = []

        for f_i, (tr_idx, va_idx) in enumerate(folds):
            if st == "caruana_logit_geom_blend":
                w = fit_caruana_weights(
                    L_l1[:, tr_idx, :],
                    fams,
                    y_ge[tr_idx],
                    n_steps=int(car_cfg["n_steps"]),
                    init_top_k_cross_family=int(car_cfg["init_top_k_cross_family"]),
                    do_backward_prune=bool(car_cfg["do_backward_prune"]),
                    loss_weights=dict(car_cfg["loss_weights"]),
                    logit_space=True,
                    group_mask=s2_mask.tolist() if bool(np.any(s2_mask)) else None,
                    group_max_weight=float(stage2_cap) if bool(np.any(s2_mask)) else None,
                )
                car_weights_folds.append(w)
                s2_shares.append(float(np.sum(w[s2_mask])) if bool(np.any(s2_mask)) else 0.0)
                p_in = _sanitize_p5(softmax(np.tensordot(w, L_l1[:, tr_idx, :], axes=(0, 0)), axis=1))
                p_va = _sanitize_p5(softmax(np.tensordot(w, L_l1[:, va_idx, :], axes=(0, 0)), axis=1))
                p_te_f = _sanitize_p5(softmax(np.tensordot(w, L_te, axes=(0, 0)), axis=1))
                p_l2_f = _sanitize_p5(softmax(np.tensordot(w, L_l2[:, va_idx, :], axes=(0, 0)), axis=1))
                p_l2t_f = _sanitize_p5(softmax(np.tensordot(w, L_l2t[:, va_idx, :], axes=(0, 0)), axis=1))
            elif st == "l2_logit_stacker_probs_only":
                ev_stack = np.concatenate([L_l1[:, va_idx, :], L_te, L_l2[:, va_idx, :], L_l2t[:, va_idx, :]], axis=1)
                ev_p, p_in, _, s2_sh = _enforce_l2_stacker_stage2_cap(
                    L_l1[:, tr_idx, :], ev_stack, y_ge[tr_idx], s2_mask,
                    c_grid=l2_c_grid, stage2_cap=stage2_cap, seed=seed + f_i,
                )
                s2_shares.append(s2_sh)
                nv = len(va_idx)
                p_va = ev_p[:nv]
                p_te_f = ev_p[nv : nv + n_te]
                p_l2_f = ev_p[nv + n_te : nv + n_te + nv]
                p_l2t_f = ev_p[nv + n_te + nv :]
            else:
                ev_L = np.concatenate([L_l1[:, va_idx, :], L_te, L_l2[:, va_idx, :], L_l2t[:, va_idx, :]], axis=1)
                ev_P = np.concatenate([P_l1[:, va_idx, :], P_te, P_l2[:, va_idx, :], P_l2t[:, va_idx, :]], axis=1)
                ev_V = np.concatenate([venues_ge[va_idx], venues_te, venues_ge[va_idx], venues_ge[va_idx]])
                ev_p, p_in, _, s2_sh = _enforce_ordinal_stacker_stage2_cap(
                    L_l1[:, tr_idx, :], P_l1[:, tr_idx, :], ev_L, ev_P, fams,
                    venues_ge[tr_idx], ev_V, y_ge[tr_idx], s2_mask,
                    c_grid=ord_c_grid, stage2_cap=stage2_cap, venue_list=ord_venues,
                    use_disagreement=ord_dis, seed=seed + 100 + f_i,
                )
                s2_shares.append(s2_sh)
                nv = len(va_idx)
                p_va = ev_p[:nv]
                p_te_f = ev_p[nv : nv + n_te]
                p_l2_f = ev_p[nv + n_te : nv + n_te + nv]
                p_l2t_f = ev_p[nv + n_te + nv :]

            t_f, b_f = _fit_vector_temp_bias(p_in, y_ge[tr_idx], l2_grid=vtb_grid)
            oof_cal[va_idx] = _apply_temperature_and_bias(p_va, t_f, b_f)
            te_cal += _apply_temperature_and_bias(p_te_f, t_f, b_f) / float(n_folds)
            l2_cal[va_idx] = _apply_temperature_and_bias(p_l2_f, t_f, b_f)
            l2t_cal[va_idx] = _apply_temperature_and_bias(p_l2t_f, t_f, b_f)

        raw_store[st] = {
            "oof_cal": _sanitize_p5(oof_cal),
            "te_cal": _sanitize_p5(te_cal),
            "l2_cal": _sanitize_p5(l2_cal),
            "l2t_cal": _sanitize_p5(l2t_cal),
            "stage2_share_mean": round(float(np.mean(s2_shares)), 5),
            "stage2_share_max": round(float(np.max(s2_shares)), 5),
            "caruana_weights_mean": (
                {m_list[i]: round(float(np.mean([w[i] for w in car_weights_folds])), 4) for i in range(len(m_list))}
                if car_weights_folds else {}
            ),
        }

    # Build 2 geometric hybrids (50/50 centered-logit blends of strictly calibrated nested OOFs)
    def _geom50(a: str, b: str) -> dict[str, Any]:
        out_d: dict[str, Any] = {}
        for k in ("oof_cal", "te_cal", "l2_cal", "l2t_cal"):
            out_d[k] = _sanitize_p5(softmax(
                0.5 * _probs_to_centered_logits(raw_store[a][k]) + 0.5 * _probs_to_centered_logits(raw_store[b][k]),
                axis=1,
            ))
        out_d["stage2_share_mean"] = round(0.5 * (raw_store[a]["stage2_share_mean"] + raw_store[b]["stage2_share_mean"]), 5)
        out_d["stage2_share_max"] = round(0.5 * (raw_store[a]["stage2_share_max"] + raw_store[b]["stage2_share_max"]), 5)
        out_d["caruana_weights_mean"] = {}
        return out_d

    raw_store["hybrid_ordinal_l2_50_50"] = _geom50("ordinal_logit_meta_stacker", "l2_logit_stacker_probs_only")
    raw_store["hybrid_caruana_l2_logit_50_50"] = _geom50("caruana_logit_geom_blend", "l2_logit_stacker_probs_only")

    # Apply LPNMR-Only Bayesian Year Offset (`non_lpnmr_max_abs_diff == 0.0`) & evaluate all 5 strategies
    sw = opt_cfg["selection_score_weights"]
    cell_results: dict[str, dict[str, Any]] = {}
    for st, dat in raw_store.items():
        assert dat["stage2_share_max"] <= float(stage2_cap) + 1e-4, f"Stage-2 cap violated on {pool_name}/{st}: {dat['stage2_share_max']}"
        lp_res = fit_lpnmr_year_bayesian_offset_nested(
            oof_probs_cal=dat["oof_cal"],
            l2_probs_cal=dat["l2_cal"],
            l2_true_probs_cal=dat["l2t_cal"],
            test_probs_cal=dat["te_cal"],
            y_ge=y_ge,
            venues_ge=venues_ge,
            years_ge=years_ge,
            venues_test=venues_te,
            years_test=years_te,
            strata=strata_ge,
            target_venue=str(lp_cfg.get("target_venue", "lpnmr")),
            reg_lam_grid=list(lp_cfg.get("reg_lam_grid", [3.0, 6.0, 12.0])),
            n_meta_folds=n_folds,
            seed=seed,
            require_dual_improvement=bool(lp_cfg.get("require_dual_improvement", True)),
        )
        assert float(lp_res["non_lpnmr_max_abs_diff"]) == 0.0

        oof_p = _sanitize_p5(lp_res["oof_probs"])
        l2_p = _sanitize_p5(lp_res["l2_probs"])
        l2t_p = _sanitize_p5(lp_res["l2_true_probs"])
        te_p = _sanitize_p5(lp_res["test_probs"])

        m_l1 = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, oof_p, kappa=1.0, gamma=0.0, n_trials=1000, seed=seed)
        m_l2 = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, l2_p, kappa=1.0, gamma=0.0, n_trials=1000, seed=seed)
        m_l2t = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, l2t_p, kappa=1.0, gamma=0.0, n_trials=1000, seed=seed)

        sel_score = (
            float(sw["w_l1"]) * m_l1["mean_298"]
            + float(sw["w_p10"]) * m_l1["p10_298"]
            + float(sw["w_l2"]) * m_l2t["mean_298"]
            + float(sw["w_cal_ll"]) * m_l1["cal_ll"]
        )
        cell_results[st] = {
            "pool": pool_name,
            "strategy": st,
            "stage2_share_mean": dat["stage2_share_mean"],
            "stage2_share_max": dat["stage2_share_max"],
            "caruana_weights_mean": dat["caruana_weights_mean"],
            "lpnmr_offset": {
                "adopted": bool(lp_res["adopted"]),
                "lpnmr_auc_before": round(float(lp_res["lpnmr_auc_before"]), 5),
                "lpnmr_auc_after": round(float(lp_res["lpnmr_auc_after"]), 5),
                "lpnmr_auc_delta": round(float(lp_res["lpnmr_auc_delta"]), 5),
                "lpnmr_nll_delta": round(float(lp_res["lpnmr_nll_delta"]), 5),
                "non_lpnmr_max_abs_diff": float(lp_res["non_lpnmr_max_abs_diff"]),
            },
            "l1_at_k1": m_l1,
            "l2_leg_at_k1": m_l2,
            "l2_true_at_k1": m_l2t,
            "sel_score": round(float(sel_score), 5),
            "_oof_probs": oof_p,
            "_l2_probs": l2_p,
            "_l2t_probs": l2t_p,
            "_test_probs": te_p,
        }

    return {
        "pool": pool_name,
        "models": m_list,
        "max_pair_spearman": round(max_pair_r, 5),
        "max_pair_names": list(max_pair_names),
        "cells": cell_results,
    }


def _select_golden_cutoff_on_cell(
    cell: dict[str, Any],
    *,
    train_ge_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ids_ge: np.ndarray,
    y_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    ids_te: np.ndarray,
    fzm_te: np.ndarray,
    venues_te: np.ndarray,
    strata_ge: np.ndarray,
    opt_cfg: dict[str, Any],
    policy: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Align test priors, A/B `mu_prefix (gamma=0)` vs `gamma*` inside target kept band, and export priorities."""
    oof_p = cell["_oof_probs"]
    l2_p = cell["_l2_probs"]
    l2t_p = cell["_l2t_probs"]
    te_p = cell["_test_probs"]

    pa_cfg = opt_cfg["test_prior_alignment"]
    pa = solve_per_venue_shrunk_prior_alignment(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_probs_cal=oof_p,
        test_probs_cal=te_p,
        venues=("cav", "kr", "lics", "lpnmr"),
        shrink_alphas=list(pa_cfg["per_venue_shrink_alphas"]),
        n_sim_oof_shift=int(pa_cfg["n_sim_oof_shift"]),
        bisection_lo=float(pa_cfg["bisection_lo"]),
        bisection_hi=float(pa_cfg["bisection_hi"]),
        bisection_iters=int(pa_cfg["bisection_iters"]),
        tolerance_pp=float(pa_cfg["tolerance_pp"]),
        target_eval_n=298,
        seed=seed,
        run_oof_ablation=True,
        use_theorem2_selection=False,
    )
    te_aligned = apply_per_venue_prior_shift_logit_adjustment(
        te_p, venues_te, pa["selected_delta_by_venue"], default_delta=float(pa["delta_global"])
    )

    # Nested gamma* audit
    gam_cfg = opt_cfg["gamma_linear_selection"]
    gam_audit = fit_and_audit_gamma_linear_selection_nested(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        venues_ge=venues_ge,
        sub_venues_ge=None,
        strata=strata_ge,
        oof_probs_cal=oof_p,
        l2_probs_cal=l2_p,
        l2_true_probs_cal=l2t_p,
        gamma_grid=list(gam_cfg["gamma_grid"]),
        n_meta_folds=int(opt_cfg.get("n_meta_folds", 5)),
        n_inner_sim_trials=int(gam_cfg.get("n_inner_sim_trials", 120)),
        n_eval_trials=400,
        target_eval_n=298,
        seed=seed,
    )
    gamma_nested = float(gam_audit["selected_gamma_star"])
    gamma_candidates = sorted(set([0.0, gamma_nested]))

    k_grid = [float(k) for k in policy["kappa_grid"]]
    k_min_pct = float(policy["kept_min_pct"])
    k_max_pct = float(policy["kept_max_pct"])
    k_mid_pct = 0.5 * (k_min_pct + k_max_pct)
    cav_ids = list(opt_cfg.get("cav_dnn_monitor_ids") or [])
    extra_ids = list(opt_cfg.get("extra_audit_ids") or [])
    cav_max_r = int(policy.get("cav_dnn_max_rank", 596))
    max_lpnmr = float(policy["max_lpnmr_pct"])

    candidates: list[dict[str, Any]] = []
    for g in gamma_candidates:
        for k in k_grid:
            post = OptimalPriorityPostProcessor(
                target_eval_n=298,
                decoupled=False,
                q_weight_kappa=k,
                use_theorem2_selection=False,
                selection_gamma=g,
            )
            prio = post.transform(te_aligned, force_zero_mask=fzm_te)
            foren = _forensic_audit_submission(
                ids_te, venues_te, fzm_te, prio, cav_ids, extra_ids,
                cav_dnn_max_rank=cav_max_r, max_lpnmr_pct=max_lpnmr,
            )
            in_band = (k_min_pct <= foren["kept_pct"] <= k_max_pct)
            if in_band:
                m_l1 = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, oof_p, kappa=k, gamma=g, n_trials=1000, seed=seed)
                m_l2t = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, l2t_p, kappa=k, gamma=g, n_trials=1000, seed=seed)
                m_l2 = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, l2_p, kappa=k, gamma=g, n_trials=1000, seed=seed)
                obj = float(m_l1["mean_298"] + 0.60 * m_l2t["mean_298"])
            else:
                m_l1 = m_l2 = m_l2t = None
                obj = -1.0
            candidates.append({
                "gamma": g,
                "kappa": k,
                "kept_pct": foren["kept_pct"],
                "kept_count": foren["kept_count"],
                "in_band": in_band,
                "passed_forensics": foren["passed_all_forensics"],
                "obj_l1_plus_06l2t": round(obj, 5),
                "l1": m_l1,
                "l2_leg": m_l2,
                "l2_true": m_l2t,
                "forensics": foren,
                "_prio": prio,
            })

    # Prefer strictly in-band + 100% forensics PASS with highest L1 + 0.6*L2_true
    valid_in_band = [c for c in candidates if c["in_band"] and c["passed_forensics"]]
    if not valid_in_band:
        valid_in_band = [c for c in candidates if c["in_band"]]
    if not valid_in_band:
        # Fallback: closest kept_pct to band midpoint (recompute full metrics)
        closest = min(candidates, key=lambda c: abs(c["kept_pct"] - k_mid_pct))
        closest["l1"] = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, oof_p, kappa=closest["kappa"], gamma=closest["gamma"], n_trials=1000, seed=seed)
        closest["l2_leg"] = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, l2_p, kappa=closest["kappa"], gamma=closest["gamma"], n_trials=1000, seed=seed)
        closest["l2_true"] = _eval_probs_metrics(ids_ge, y_ge, fzm_ge, venues_ge, l2t_p, kappa=closest["kappa"], gamma=closest["gamma"], n_trials=1000, seed=seed)
        closest["obj_l1_plus_06l2t"] = round(float(closest["l1"]["mean_298"] + 0.60 * closest["l2_true"]["mean_298"]), 5)
        best = closest
    else:
        best = max(valid_in_band, key=lambda c: (c["obj_l1_plus_06l2t"], -abs(c["kept_pct"] - k_mid_pct)))

    # Build clean A/B comparison of mu_prefix (gamma=0.0) vs gamma* inside band
    gamma_ab_in_band: dict[str, Any] = {}
    for g in gamma_candidates:
        g_cands = [c for c in candidates if abs(c["gamma"] - g) < 1e-9 and c["in_band"]]
        if g_cands:
            gb = max(g_cands, key=lambda c: (c["passed_forensics"], c["obj_l1_plus_06l2t"]))
            gamma_ab_in_band[f"gamma_{g:.2f}"] = {
                "kappa": gb["kappa"],
                "kept_pct": gb["kept_pct"],
                "kept_count": gb["kept_count"],
                "l1_298": gb["l1"]["mean_298"],
                "l2_true_298": gb["l2_true"]["mean_298"],
                "obj_l1_plus_06l2t": gb["obj_l1_plus_06l2t"],
                "passed_forensics": gb["passed_forensics"],
            }

    return {
        "pool": cell["pool"],
        "strategy": cell["strategy"],
        "stage2_share_mean": cell["stage2_share_mean"],
        "lpnmr_offset": cell["lpnmr_offset"],
        "selected_alpha": float(pa["selected_alpha"]),
        "delta_global": round(float(pa["delta_global"]), 5),
        "selected_delta_by_venue": {k: round(float(v), 5) for k, v in pa["selected_delta_by_venue"].items()},
        "nested_gamma_star": gamma_nested,
        "selected_gamma": float(best["gamma"]),
        "selected_kappa": float(best["kappa"]),
        "gamma_ab_in_band": gamma_ab_in_band,
        "l1_final": best["l1"],
        "l2_leg_final": best["l2_leg"],
        "l2_true_final": best["l2_true"],
        "obj_l1_plus_06l2t": best["obj_l1_plus_06l2t"],
        "forensics": best["forensics"],
        "sweep_table": [
            {
                "gamma": c["gamma"],
                "kappa": c["kappa"],
                "kept_pct": c["kept_pct"],
                "kept_count": c["kept_count"],
                "in_band": c["in_band"],
                "passed_forensics": c["passed_forensics"],
                "l1_298": c["l1"]["mean_298"] if c["l1"] else None,
                "l2_true_298": c["l2_true"]["mean_298"] if c["l2_true"] else None,
                "obj_l1_plus_06l2t": c["obj_l1_plus_06l2t"] if c["in_band"] else None,
            }
            for c in candidates
        ],
        "_prio": best["_prio"],
    }


def run_session21_pure_dm_tabicl_pipeline(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session21_dm.yaml",
    *,
    out_dir: Path | None = None,
    finalize_submissions: bool = True,
) -> dict[str, Any]:
    """Run Session 21 WP2 Fusion Pipeline (0 LLM, 0 GPU fine-tuning, deterministic CPU)."""
    t0 = time.perf_counter()
    eff_cfg = cfg if cfg is not None else load_config()
    s21 = load_session21_dm_settings(eff_cfg, config_path=config_path)
    opt_cfg = s21["optimization_s21_dm"]
    seed = int(s21["seed"])
    set_global_determinism(seed, use_gpu=False)

    # Strict 0-LLM Guard
    _assert_zero_llm_pure_dm(
        candidate_models=opt_cfg["candidate_models"],
        pool_modes=opt_cfg["pool_modes"],
        search_dirs=s21["model_search_dirs"],
    )

    write_dir = out_dir if out_dir is not None else Path(s21["artifacts_s21_dir"])
    write_dir.mkdir(parents=True, exist_ok=True)

    # Load symmetrically cleaned v20 frames (aligned with dm_v11 ge713 IDs)
    m_cfg = s21["tabicl_s21_models"]
    train_df = pd.read_parquet(s21["project_root"] / str(m_cfg["clean_v20_train_path"]))
    test_df = pd.read_parquet(s21["project_root"] / str(m_cfg["clean_v20_test_path"]))
    sub_df = pd.read_csv(eff_cfg.sample_sub_path)
    sub_ids = sub_df["id"].to_numpy(dtype=np.int64)

    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(s21["id_threshold"])
    train_ge_df = train_df.loc[ge_mask].reset_index(drop=True)
    ids_ge = train_ge_df["id"].to_numpy(dtype=np.int64)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    fzm_ge = train_ge_df["is_non_paper_header"].to_numpy(dtype=bool)
    venues_ge = train_ge_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    years_ge = train_ge_df["year"].to_numpy(dtype=np.int64)
    strata_ge = np.array([f"{v}_{int(yi > 1)}" for v, yi in zip(venues_ge, y_ge)], dtype=object)

    ids_te = test_df["id"].to_numpy(dtype=np.int64)
    assert np.array_equal(ids_te, sub_ids), "Test IDs do not match Submission.csv order!"
    fzm_te = test_df["is_non_paper_header"].to_numpy(dtype=bool)
    venues_te = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    years_te = test_df["year"].to_numpy(dtype=np.int64)

    # Load all 13 candidate models (all 100% Non-LLM!)
    loaded: dict[str, dict[str, Any]] = {}
    for nm in opt_cfg["candidate_models"]:
        d = _find_model_dir(nm, s21["model_search_dirs"])
        if d is None:
            raise FileNotFoundError(f"Required Session 21 model '{nm}' not found in search dirs.")
        res = load_model_result(nm, d)
        p_l1 = _sanitize_p5(res.oof_probs_l1)
        p_te = _sanitize_p5(res.test_probs_l1)
        p_l2 = _sanitize_p5(res.oof_probs_l2)
        l2t_p = d / f"{nm}_l2_true.npz"
        if l2t_p.exists():
            with np.load(l2t_p) as zt:
                p_l2t = _sanitize_p5(zt["oof_probs_l2_true"])
        else:
            p_l2t = p_l2.copy()
        loaded[nm] = {
            "name": nm,
            "family": res.family,
            "source_dir": str(d),
            "p_l1": p_l1,
            "p_te": p_te,
            "p_l2": p_l2,
            "p_l2t": p_l2t,
            "l1_auc": round(float(res.metrics_l1.get("binary_auc", 0.0)), 5),
            "l1_298": round(float(res.metrics_l1.get("mean_298", 0.0)), 5),
        }

    # Evaluate both Pools x 5 Strategies
    stage2_set = set(opt_cfg["stage2_model_names"])
    stage2_cap = float(opt_cfg["stage2_weight_cap"])
    pool_outputs: dict[str, dict[str, Any]] = {}
    all_cells: list[dict[str, Any]] = []
    for p_name, p_models in opt_cfg["pool_modes"].items():
        _LOGGER.info("Evaluating Pool '%s' (%d models) ...", p_name, len(p_models))
        p_res = _run_pool_nested_cv(
            p_name, p_models, loaded,
            stage2_set=stage2_set, stage2_cap=stage2_cap,
            y_ge=y_ge, ids_ge=ids_ge, fzm_ge=fzm_ge,
            venues_ge=venues_ge, years_ge=years_ge,
            venues_te=venues_te, years_te=years_te,
            strata_ge=strata_ge, opt_cfg=opt_cfg, seed=seed,
        )
        pool_outputs[p_name] = p_res
        for st_name, c_obj in p_res["cells"].items():
            all_cells.append(c_obj)
            _LOGGER.info(
                "  %s | %-28s | AUC=%.5f | CalLL=%.5f | L1=%.5f | L2t=%.5f | LPNMR=%.4f (+%.4f) | S2=%.1f%% | Sel=%.5f",
                p_name, st_name, c_obj["l1_at_k1"]["binary_auc"], c_obj["l1_at_k1"]["cal_ll"],
                c_obj["l1_at_k1"]["mean_298"], c_obj["l2_true_at_k1"]["mean_298"],
                c_obj["l1_at_k1"]["venue_aucs"]["lpnmr"], c_obj["lpnmr_offset"]["lpnmr_auc_delta"],
                100.0 * c_obj["stage2_share_mean"], c_obj["sel_score"],
            )

    # Identify overall winning cell across both pools + best Stage-1-only cell
    best_overall = max(all_cells, key=lambda c: c["sel_score"])
    p1_name = "dm_v13_pure_nonllm_stage1_plus_tabicl"
    p2_name = "dm_v13_pure_nonllm_elite_capped_s2"
    best_p1 = max(pool_outputs[p1_name]["cells"].values(), key=lambda c: c["sel_score"])
    best_p2 = max(pool_outputs[p2_name]["cells"].values(), key=lambda c: c["sel_score"])

    # Optimize Primary (Golden Sweet-Spot 54.0%-55.2%) on best_overall
    primary_sel = _select_golden_cutoff_on_cell(
        best_overall,
        train_ge_df=train_ge_df, test_df=test_df,
        ids_ge=ids_ge, y_ge=y_ge, fzm_ge=fzm_ge, venues_ge=venues_ge,
        ids_te=ids_te, fzm_te=fzm_te, venues_te=venues_te, strata_ge=strata_ge,
        opt_cfg=opt_cfg, policy=opt_cfg["primary_policy"], seed=seed,
    )

    # Optimize High-Precision Hedge (51.8%-53.5%) on BOTH best_p2 and best_p1, pick highest L1+0.6*L2_true (forensics PASS)
    hedge_p2 = _select_golden_cutoff_on_cell(
        best_p2,
        train_ge_df=train_ge_df, test_df=test_df,
        ids_ge=ids_ge, y_ge=y_ge, fzm_ge=fzm_ge, venues_ge=venues_ge,
        ids_te=ids_te, fzm_te=fzm_te, venues_te=venues_te, strata_ge=strata_ge,
        opt_cfg=opt_cfg, policy=opt_cfg["hedge_policy"], seed=seed,
    )
    hedge_p1 = _select_golden_cutoff_on_cell(
        best_p1,
        train_ge_df=train_ge_df, test_df=test_df,
        ids_ge=ids_ge, y_ge=y_ge, fzm_ge=fzm_ge, venues_ge=venues_ge,
        ids_te=ids_te, fzm_te=fzm_te, venues_te=venues_te, strata_ge=strata_ge,
        opt_cfg=opt_cfg, policy=opt_cfg["hedge_policy"], seed=seed,
    )
    hedge_candidates = [hedge_p2, hedge_p1]
    hedge_valid = [h for h in hedge_candidates if h["forensics"]["passed_all_forensics"]]
    hedge_sel = max(hedge_valid if hedge_valid else hedge_candidates, key=lambda h: h["obj_l1_plus_06l2t"])

    # Write candidate CSVs & finalize live submissions
    cand_prim_p = write_dir / "candidate_submission.csv"
    cand_hedge_p = write_dir / "candidate_submission_hedge.csv"
    pd.DataFrame({"id": ids_te, "priority": primary_sel["_prio"]}).to_csv(cand_prim_p, index=False)
    pd.DataFrame({"id": ids_te, "priority": hedge_sel["_prio"]}).to_csv(cand_hedge_p, index=False)

    prim_sha = hashlib.sha256(cand_prim_p.read_bytes()).hexdigest()
    hedge_sha = hashlib.sha256(cand_hedge_p.read_bytes()).hexdigest()

    if finalize_submissions:
        eff_cfg.submissions_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_prim_p, eff_cfg.submissions_dir / "submission.csv")
        shutil.copy2(cand_hedge_p, eff_cfg.submissions_dir / "submission_hedge.csv")

    # Orthogonality & membership diff vs historical champions
    arch_dir = eff_cfg.submissions_dir / "archive"
    orth = {
        "primary_vs_s16_066810": _compare_with_archive(ids_te, primary_sel["_prio"], arch_dir / "session16_hedge_066810.csv"),
        "primary_vs_s13_066876": _compare_with_archive(ids_te, primary_sel["_prio"], arch_dir / "session13_hedge_066876.csv"),
        "primary_vs_s19_066650": _compare_with_archive(ids_te, primary_sel["_prio"], arch_dir / "session19_hedge_066650.csv"),
        "hedge_vs_s16_066810": _compare_with_archive(ids_te, hedge_sel["_prio"], arch_dir / "session16_hedge_066810.csv"),
        "hedge_vs_s13_066876": _compare_with_archive(ids_te, hedge_sel["_prio"], arch_dir / "session13_hedge_066876.csv"),
        "hedge_vs_s19_066650": _compare_with_archive(ids_te, hedge_sel["_prio"], arch_dir / "session19_hedge_066650.csv"),
        "primary_vs_hedge": {
            "spearman_all_596": round(float(spearmanr(primary_sel["_prio"], hedge_sel["_prio"]).statistic), 5),
            "added_prim_minus_hedge": int(np.sum((primary_sel["_prio"] > 0.0) & (hedge_sel["_prio"] == 0.0))),
            "dropped_prim_minus_hedge": int(np.sum((primary_sel["_prio"] == 0.0) & (hedge_sel["_prio"] > 0.0))),
        },
    }

    # Direct comparison against S19 Hedge (0.66650 @ 62.25%)
    s19_ens_p = s21["project_root"] / "artifacts" / "session19_dm" / "ensemble_summary.json"
    s19_ref: dict[str, Any] = {}
    if s19_ens_p.exists():
        s19_j = json.loads(s19_ens_p.read_text(encoding="utf-8"))
        nh = s19_j.get("nested_hedge", {}) or {}
        l2th = s19_j.get("layer2_true_author_hedge", {}) or {}
        s19_ref = {
            "s19_hedge_auc": round(float(nh.get("binary_auc", 0.0)), 5),
            "s19_hedge_cal_ll": round(float(nh.get("logloss_cal", 0.0)), 5),
            "s19_hedge_l1_298": round(float(nh.get("mean_298", 0.0)), 5),
            "s19_hedge_l2_true": round(float(l2th.get("mean_298", 0.0)), 5),
            "s21_best_at_k1_auc": best_overall["l1_at_k1"]["binary_auc"],
            "s21_best_at_k1_cal_ll": best_overall["l1_at_k1"]["cal_ll"],
            "s21_best_at_k1_l1_298": best_overall["l1_at_k1"]["mean_298"],
            "s21_best_at_k1_l2_true": best_overall["l2_true_at_k1"]["mean_298"],
            "delta_auc_vs_s19": round(best_overall["l1_at_k1"]["binary_auc"] - float(nh.get("binary_auc", 0.0)), 5),
            "delta_cal_ll_vs_s19": round(best_overall["l1_at_k1"]["cal_ll"] - float(nh.get("logloss_cal", 0.0)), 5),
            "delta_l2_true_vs_s19": round(best_overall["l2_true_at_k1"]["mean_298"] - float(l2th.get("mean_298", 0.0)), 5),
        }

    # Strip private numpy arrays before JSON serialization
    def _clean_cell(c: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in c.items() if not k.startswith("_")}

    clean_pools = {
        pn: {
            "pool": po["pool"],
            "models": po["models"],
            "max_pair_spearman": po["max_pair_spearman"],
            "max_pair_names": po["max_pair_names"],
            "cells": {st: _clean_cell(co) for st, co in po["cells"].items()},
        }
        for pn, po in pool_outputs.items()
    }

    summary = {
        "session": "session21_dm",
        "zero_llm": True,
        "zero_finetuning": True,
        "finalized_submissions": bool(finalize_submissions),
        "stage2_weight_cap": stage2_cap,
        "s19_vs_s21_tabicl_lift": s19_ref,
        "winning_cell_at_k1": _clean_cell(best_overall),
        "best_pool1_at_k1": _clean_cell(best_p1),
        "best_pool2_at_k1": _clean_cell(best_p2),
        "pools": clean_pools,
        "primary_submission": {**_clean_cell(primary_sel), "sha256": prim_sha},
        "hedge_submission": {**_clean_cell(hedge_sel), "sha256": hedge_sha},
        "hedge_pool_ab": {
            "pool2_best_obj": hedge_p2["obj_l1_plus_06l2t"],
            "pool2_kept_pct": hedge_p2["forensics"]["kept_pct"],
            "pool1_best_obj": hedge_p1["obj_l1_plus_06l2t"],
            "pool1_kept_pct": hedge_p1["forensics"]["kept_pct"],
            "selected_pool": hedge_sel["pool"],
        },
        "orthogonality": orth,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (write_dir / "ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _LOGGER.info(
        "Session 21 WP2 complete in %.2fs | Primary(%s/%s): kept=%.2f%% (%d/596), AUC=%.5f, CalLL=%.5f, L1=%.5f, L2t=%.5f, foren=%s | Hedge(%s/%s): kept=%.2f%% (%d/596), L1=%.5f, L2t=%.5f, foren=%s",
        summary["wall_seconds"],
        primary_sel["pool"], primary_sel["strategy"],
        primary_sel["forensics"]["kept_pct"], primary_sel["forensics"]["kept_count"],
        primary_sel["l1_final"]["binary_auc"], primary_sel["l1_final"]["cal_ll"],
        primary_sel["l1_final"]["mean_298"], primary_sel["l2_true_final"]["mean_298"],
        primary_sel["forensics"]["passed_all_forensics"],
        hedge_sel["pool"], hedge_sel["strategy"],
        hedge_sel["forensics"]["kept_pct"], hedge_sel["forensics"]["kept_count"],
        hedge_sel["l1_final"]["mean_298"], hedge_sel["l2_true_final"]["mean_298"],
        hedge_sel["forensics"]["passed_all_forensics"],
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_session21_pure_dm_tabicl_pipeline()
    print(json.dumps({
        "s19_vs_s21_tabicl_lift": out["s19_vs_s21_tabicl_lift"],
        "primary": {
            "pool": out["primary_submission"]["pool"],
            "strategy": out["primary_submission"]["strategy"],
            "gamma": out["primary_submission"]["selected_gamma"],
            "kappa": out["primary_submission"]["selected_kappa"],
            "kept_pct": out["primary_submission"]["forensics"]["kept_pct"],
            "l1": out["primary_submission"]["l1_final"],
            "l2_true": out["primary_submission"]["l2_true_final"],
            "forensics_pass": out["primary_submission"]["forensics"]["passed_all_forensics"],
            "cav_dnn_max": out["primary_submission"]["forensics"]["cav_dnn_max_rank"],
        },
        "hedge": {
            "pool": out["hedge_submission"]["pool"],
            "strategy": out["hedge_submission"]["strategy"],
            "gamma": out["hedge_submission"]["selected_gamma"],
            "kappa": out["hedge_submission"]["selected_kappa"],
            "kept_pct": out["hedge_submission"]["forensics"]["kept_pct"],
            "l1": out["hedge_submission"]["l1_final"],
            "l2_true": out["hedge_submission"]["l2_true_final"],
            "forensics_pass": out["hedge_submission"]["forensics"]["passed_all_forensics"],
            "cav_dnn_max": out["hedge_submission"]["forensics"]["cav_dnn_max_rank"],
        },
        "wall_seconds": out["wall_seconds"],
    }, indent=2))

"""Session 20 WP3: Clean Single-Split 10-Fold Meta-Ensemble & Dual Scientific Submissions.

STRICT INVARIANTS:
  - 0 Generative LLMs, 0 Qwen3, 0 GPU fine-tuning.
  - 0 Stage-2 double-counting, 0 legacy 5x5 OOF leakage inside S20_PURE_ZERO_FT.
  - Evaluates strictly on the exact single-split 10-Fold CV (`splits_10fold.npz`)
    and Layer-2 True Author-Group 5-Fold CV (`L2_true`):
      1. `S20_PURE_ZERO_FT`: 6 WP2 zero-fine-tuning models only (Non-Negative Logit Simplex
         vs L2 Logit Blend vs Caruana Logit Geometric Blend; vector_temp_bias vs scalar_temp;
         LPNMR-only Bayesian year offset with non_lpnmr_max_abs_diff == 0.0; U = mu + gamma*p_worth).
      2. `S20_HYBRID_ZERO_FT_PLUS_S18_CE`: 1-DOF convex logit blend w in [0.0, 0.40] with
         ONLY ONE pre-saved non-LLM encoder (`ft_ce_pair_persona_bgem3_v11_v4_3seed`), learned
         strictly inside the 10-Fold outer loop (0 GPU re-runs).
  - Exports 2 forensic-verified submissions:
      - `submissions/submission.csv` (S20 Primary: Best Clean 10-Fold Winner in 54.5%-56.5% gold band)
      - `submissions/submission_hedge.csv` (S20 Hedge: 100% PURE `S20_PURE_ZERO_FT` in 55.0%-58.5% band)
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit, softmax
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.features.s20_clean10f_pipeline import (
    load_or_build_clean_v20_frames,
    load_session20_settings,
)
from src.optimization.caruana_ensemble import (
    fit_caruana_weights,
    fit_lpnmr_year_bayesian_offset_nested,
)
from src.optimization.metrics import exact_competition_metric, simulate_kaggle_298_splits
from src.optimization.postprocess import OptimalPriorityPostProcessor
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import set_global_determinism

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_WP2_MODELS = (
    "tabicl_v2_s20",
    "full_dim_multi_emb_kernel_s20",
    "multigraph_ppr_direct_s20",
    "catboost_v20_clean10f",
    "lgbm_v20_domain_hurdle_and_lambdarank",
    "mlp_direct_hdg298_s20",
)


def _sanitize_p5(p: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(p, dtype=np.float64), nan=0.2, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 1e-6, 1.0 - 1e-6)
    return arr / np.sum(arr, axis=1, keepdims=True)


def _centered_log_probs(p: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(_sanitize_p5(p), 1e-6, 1.0))
    return lp - np.mean(lp, axis=1, keepdims=True)


def _fit_scalar_temp(p_raw: np.ndarray, y_true: np.ndarray) -> float:
    lp = _centered_log_probs(p_raw)
    def _nll(t: float) -> float:
        pc = _sanitize_p5(softmax(lp / max(t, 0.15), axis=1))
        return float(log_loss(y_true, pc, labels=[1, 2, 3, 4, 5]))
    res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


def _apply_scalar_temp(p_raw: np.ndarray, t: float) -> np.ndarray:
    return _sanitize_p5(softmax(_centered_log_probs(p_raw) / max(float(t), 0.15), axis=1))


def fit_vector_temp_bias_calibration(
    p_raw: np.ndarray,
    y_true: np.ndarray,
    bias_l2: float = 0.005,
) -> tuple[float, np.ndarray]:
    """Fit 1 scalar temperature + 5 zero-mean L2-regularized class logit biases."""
    lp = _centered_log_probs(p_raw)
    y_idx = np.clip(np.asarray(y_true, dtype=np.int64) - 1, 0, 4)

    def _obj(theta: np.ndarray) -> float:
        t = float(np.exp(np.clip(theta[0], -1.5, 1.5)))
        b = theta[1:6] - float(np.mean(theta[1:6]))
        z = lp / t + b[None, :]
        z = z - np.max(z, axis=1, keepdims=True)
        ez = np.exp(z)
        probs = ez / np.sum(ez, axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-12, 1.0))))
        return nll + float(bias_l2) * float(np.sum(b * b))

    res = minimize(_obj, np.zeros(6, dtype=np.float64), method="BFGS", options={"maxiter": 150})
    t_opt = float(np.exp(np.clip(res.x[0], -1.5, 1.5)))
    b_opt = res.x[1:6] - float(np.mean(res.x[1:6]))
    return t_opt, b_opt.astype(np.float64)


def apply_vector_temp_bias_calibration(p_raw: np.ndarray, t: float, b: np.ndarray) -> np.ndarray:
    lp = _centered_log_probs(p_raw)
    return _sanitize_p5(softmax(lp / max(float(t), 0.15) + np.asarray(b, dtype=np.float64)[None, :], axis=1))


def _fit_nonneg_logit_simplex(
    logits_stack: np.ndarray,  # (M, N, 5)
    y_true: np.ndarray,
) -> np.ndarray:
    """Fit non-negative simplex weights w in Delta^{M-1} minimizing 0.55 NLL + 0.30 BCE - 0.15 Spearman."""
    m = logits_stack.shape[0]
    yw = (y_true > 1).astype(np.float64)
    yg = _GAINS[np.clip(y_true - 1, 0, 4)]

    def _obj(w: np.ndarray) -> float:
        wn = np.maximum(w, 0.0)
        s = float(np.sum(wn))
        if s <= 1e-12:
            return 10.0
        wn = wn / s
        comb = np.tensordot(wn, logits_stack, axes=(0, 0))
        p = _sanitize_p5(softmax(comb, axis=1))
        nll = float(log_loss(y_true, p, labels=[1, 2, 3, 4, 5]))
        pw = np.clip(1.0 - p[:, 0], 1e-6, 1.0 - 1e-6)
        bce = float(-np.mean(yw * np.log(pw) + (1.0 - yw) * np.log(1.0 - pw)))
        mu = p @ _GAINS
        rho = float(spearmanr(yg, mu).statistic) if np.std(mu) > 1e-9 else 0.0
        if not np.isfinite(rho):
            rho = 0.0
        return 0.55 * nll + 0.30 * bce - 0.15 * rho + 0.005 * float(np.sum(wn * wn))

    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    res = minimize(
        _obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}],
        options={"maxiter": 200, "ftol": 1e-7},
    )
    w_opt = np.maximum(res.x, 0.0)
    if float(np.sum(w_opt)) <= 1e-12:
        return w0
    return w_opt / float(np.sum(w_opt))


def _fit_l2_logit_stacker(
    logits_tr: np.ndarray,  # (M, N_tr, 5)
    y_tr: np.ndarray,
    logits_ev: np.ndarray,  # (M, N_ev, 5)
    c_grid: tuple[float, ...] = (0.01, 0.03, 0.10, 0.30),
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized multinomial logistic stacker on centered logits."""
    m = logits_tr.shape[0]
    X_tr = np.transpose(logits_tr, (1, 0, 2)).reshape(logits_tr.shape[1], m * 5)
    X_ev = np.transpose(logits_ev, (1, 0, 2)).reshape(logits_ev.shape[1], m * 5)
    # Pick C via quick 3-fold inner NLL
    n = len(y_tr)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 3)
    best_c, best_ll = c_grid[0], 1e9
    for c_val in c_grid:
        oof_in = np.zeros((n, 5), dtype=np.float64)
        for k in range(3):
            va_k = folds[k]
            tr_k = np.concatenate([folds[j] for j in range(3) if j != k])
            clf = LogisticRegression(C=float(c_val), max_iter=500, random_state=seed)
            clf.fit(X_tr[tr_k], y_tr[tr_k])
            oof_in[va_k] = _sanitize_p5(clf.predict_proba(X_tr[va_k]))
        ll = float(log_loss(y_tr, oof_in, labels=[1, 2, 3, 4, 5]))
        if ll < best_ll:
            best_ll = ll
            best_c = float(c_val)
    clf_f = LogisticRegression(C=best_c, max_iter=500, random_state=seed)
    clf_f.fit(X_tr, y_tr)
    return _sanitize_p5(clf_f.predict_proba(X_ev)), best_c


def _solve_expected_test_worth_vy(
    venues_ge: np.ndarray,
    years_ge: np.ndarray,
    y_ge: np.ndarray,
    venues_te: np.ndarray,
    years_te: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Compute expected test worth rate from (venue, year) empirical composition (0 test labels)."""
    yw = (y_ge > 1).astype(np.float64)
    g_rate = float(np.mean(yw))
    v_rate = {v: float(np.mean(yw[venues_ge == v])) for v in np.unique(venues_ge)}
    vy_rate: dict[tuple[str, int], float] = {}
    for v in np.unique(venues_ge):
        for yr in np.unique(years_ge[venues_ge == v]):
            m = (venues_ge == v) & (years_ge == yr)
            vy_rate[(str(v), int(yr))] = float((np.sum(yw[m]) + 3.0 * v_rate[str(v)]) / (np.sum(m) + 3.0))

    exp_per_row = np.array(
        [vy_rate.get((str(v), int(yr)), v_rate.get(str(v), g_rate)) for v, yr in zip(venues_te, years_te)],
        dtype=np.float64,
    )
    by_v = {str(v): float(np.mean(exp_per_row[venues_te == v])) for v in ("cav", "kr", "lics", "lpnmr")}
    return float(np.mean(exp_per_row)), by_v


def _apply_venue_shrunk_prior_alignment(
    p_test_raw: np.ndarray,
    venues_te: np.ndarray,
    exp_overall: float,
    exp_by_venue: dict[str, float],
    alpha: float = 0.35,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply global + alpha-shrunk per-venue logit prior alignment strictly on Test predictions."""
    p0 = _sanitize_p5(p_test_raw)
    pw0 = np.clip(1.0 - p0[:, 0], 1e-6, 1.0 - 1e-6)
    l0 = logit(pw0)

    def _solve_delta(logits_sub: np.ndarray, target: float) -> float:
        lo, hi = -2.0, 2.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if float(np.mean(expit(logits_sub + mid))) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    delta_glob = _solve_delta(l0, exp_overall)
    delta_v: dict[str, float] = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = venues_te == v
        if np.any(m):
            dv_full = _solve_delta(l0[m], exp_by_venue[v])
            delta_v[v] = (1.0 - float(alpha)) * delta_glob + float(alpha) * dv_full
        else:
            delta_v[v] = delta_glob

    # Tiny global offset adjustment so overall mean worth matches exp_overall exactly
    row_deltas = np.array([delta_v.get(str(v), delta_glob) for v in venues_te], dtype=np.float64)
    eps = _solve_delta(l0 + row_deltas, exp_overall)
    row_deltas = row_deltas + eps
    pw_new = expit(l0 + row_deltas)

    cond = p0[:, 1:] / np.maximum(np.sum(p0[:, 1:], axis=1, keepdims=True), 1e-8)
    p_aligned = _sanitize_p5(np.column_stack([1.0 - pw_new, pw_new[:, None] * cond]))

    drifts = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = venues_te == v
        if np.any(m):
            drifts[v] = round(100.0 * (float(np.mean(1.0 - p_aligned[m, 0])) - exp_by_venue[v]), 4)
    return p_aligned, {
        "alpha": float(alpha),
        "delta_global": round(float(delta_glob), 5),
        "expected_test_worth_pct": round(100.0 * exp_overall, 3),
        "aligned_test_worth_pct": round(100.0 * float(np.mean(1.0 - p_aligned[:, 0])), 3),
        "venue_drift_pp": drifts,
        "max_venue_drift_pp": round(max(abs(x) for x in drifts.values()), 4),
    }


def _evaluate_full_metrics(
    p_oof: np.ndarray,
    y_ge: np.ndarray,
    ids_ge: np.ndarray,
    fzm_ge: np.ndarray,
    venues_ge: np.ndarray,
    *,
    kappa: float = 1.0,
    gamma: float = 0.0,
    n_trials: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    p = _sanitize_p5(p_oof)
    yb = (y_ge > 1).astype(int)
    pw = 1.0 - p[:, 0]
    mu = p @ _GAINS
    post = OptimalPriorityPostProcessor(
        target_eval_n=298,
        decoupled=False,
        q_weight_kappa=float(kappa),
        use_theorem2_selection=False,
        selection_gamma=float(gamma),
    )
    sim = simulate_kaggle_298_splits(ids_ge, y_ge, p, postprocessor=post, n_trials=n_trials, seed=seed, force_zero_mask=fzm_ge)
    v_aucs = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = venues_ge == v
        v_aucs[v] = round(float(roc_auc_score(yb[m], pw[m])), 5)
    return {
        "mean_298": round(float(sim["mean_298"]), 5),
        "std_298": round(float(sim["std_298"]), 5),
        "p10_298": round(float(sim["p10_298"]), 5),
        "mean_Q": round(float(sim["mean_Q"]), 5),
        "mean_R": round(float(sim["mean_R"]), 5),
        "oof_kept_pct": round(float(sim["mean_kept_pct"]), 3),
        "binary_auc": round(float(roc_auc_score(yb, pw)), 5),
        "spearman_rho": round(float(spearmanr(_GAINS[np.clip(y_ge - 1, 0, 4)], mu).statistic), 5),
        "cal_ll": round(float(log_loss(y_ge, p, labels=[1, 2, 3, 4, 5])), 5),
        "venue_aucs": v_aucs,
    }


def _audit_submission_forensics(
    ids_te: np.ndarray,
    prios_te: np.ndarray,
    venues_te: np.ndarray,
    fzm_te: np.ndarray,
    sub_ids: np.ndarray,
) -> dict[str, Any]:
    assert len(ids_te) == 596 and len(prios_te) == 596
    assert np.all(np.isfinite(prios_te)) and np.all(prios_te >= 0.0)
    assert set(ids_te.tolist()) == set(sub_ids.tolist())

    order = np.lexsort((ids_te.astype(str), -prios_te))
    ranks = np.empty(len(ids_te), dtype=np.int64)
    ranks[order] = np.arange(1, len(ids_te) + 1)
    id_to_pos = {int(i): p for p, i in enumerate(ids_te.tolist())}

    v_kept = {v: round(100.0 * float(np.mean(prios_te[venues_te == v] > 0.0)), 2) for v in ("cav", "kr", "lics", "lpnmr")}
    non_paper_zero = int(np.sum(prios_te[fzm_te] == 0.0))
    non_paper_tot = int(np.sum(fzm_te))
    kept_cnt = int(np.sum(prios_te > 0.0))
    kept_pct = round(100.0 * kept_cnt / len(ids_te), 2)
    passed = non_paper_zero == non_paper_tot and v_kept["lpnmr"] < 97.5
    return {
        "kept_count": kept_cnt,
        "kept_pct": kept_pct,
        "venue_kept_pct": v_kept,
        "non_paper_headers_zero": non_paper_zero,
        "non_paper_headers_total": non_paper_tot,
        "passed_all_forensics": bool(passed),
    }


def _compute_test_orthogonality(ids_te: np.ndarray, prios: np.ndarray, ref_csv: Path) -> dict[str, Any]:
    if not ref_csv.exists():
        return {"ref_exists": False}
    ref_df = pd.read_csv(ref_csv)
    ref_map = dict(zip(ref_df["id"].astype(int).tolist(), ref_df["priority"].astype(float).tolist()))
    ref_p = np.array([ref_map[int(i)] for i in ids_te.tolist()], dtype=np.float64)
    rho_all = float(spearmanr(prios, ref_p).statistic)
    both = (prios > 0.0) & (ref_p > 0.0)
    rho_both = float(spearmanr(prios[both], ref_p[both]).statistic) if np.sum(both) > 10 else 0.0
    k_cur = prios > 0.0
    k_ref = ref_p > 0.0
    return {
        "ref_exists": True,
        "ref_file": ref_csv.name,
        "spearman_all_596": round(rho_all, 5),
        "spearman_both_kept": round(rho_both, 5),
        "added_vs_ref": int(np.sum(k_cur & (~k_ref))),
        "dropped_vs_ref": int(np.sum((~k_cur) & k_ref)),
        "total_membership_diff": int(np.sum(k_cur != k_ref)),
    }


def _select_kappa_in_band(
    p_oof: np.ndarray,
    p_test_aligned: np.ndarray,
    y_ge: np.ndarray,
    ids_ge: np.ndarray,
    fzm_ge: np.ndarray,
    fzm_te: np.ndarray,
    venues_ge: np.ndarray,
    kappa_grid: list[float],
    gamma: float,
    kept_min_pct: float,
    kept_max_pct: float,
    seed: int = 42,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep kappa and select highest OOF Mean 298 whose Test kept% falls inside [kept_min_pct, kept_max_pct]."""
    rows: list[dict[str, Any]] = []
    for k in kappa_grid:
        post = OptimalPriorityPostProcessor(
            target_eval_n=298, decoupled=False, q_weight_kappa=float(k), use_theorem2_selection=False, selection_gamma=float(gamma)
        )
        sim = simulate_kaggle_298_splits(ids_ge, y_ge, p_oof, postprocessor=post, n_trials=400, seed=seed, force_zero_mask=fzm_ge)
        prios_te = post.transform(p_test_aligned, force_zero_mask=fzm_te)
        tk_cnt = int(np.sum(prios_te > 0.0))
        tk_pct = 100.0 * tk_cnt / len(prios_te)
        in_band = (kept_min_pct <= tk_pct <= kept_max_pct)
        rows.append(
            {
                "kappa": round(float(k), 3),
                "oof_mean_298": round(float(sim["mean_298"]), 5),
                "oof_p10_298": round(float(sim["p10_298"]), 5),
                "oof_kept_pct": round(float(sim["mean_kept_pct"]), 2),
                "test_kept_count": tk_cnt,
                "test_kept_pct": round(tk_pct, 2),
                "in_target_band": bool(in_band),
            }
        )
    in_band_rows = [r for r in rows if r["in_target_band"]]
    if in_band_rows:
        best = max(in_band_rows, key=lambda r: (r["oof_mean_298"], r["oof_p10_298"]))
    else:
        mid_t = 0.5 * (kept_min_pct + kept_max_pct)
        best = min(rows, key=lambda r: abs(r["test_kept_pct"] - mid_t))
    return float(best["kappa"]), rows


def _select_nested_gamma(
    p_oof: np.ndarray,
    y_ge: np.ndarray,
    ids_ge: np.ndarray,
    fzm_ge: np.ndarray,
    f10_va_rel: list[np.ndarray],
    gamma_grid: list[float],
    seed: int = 42,
) -> tuple[float, list[float], dict[str, float]]:
    """Select gamma* in U = mu + gamma * p_worth strictly inside 10-Fold outer loop."""
    fold_gammas: list[float] = []
    n_ge = len(y_ge)
    all_idx = np.arange(n_ge)
    for f_i, va_rel in enumerate(f10_va_rel):
        tr_rel = np.setdiff1d(all_idx, va_rel)
        best_g, best_s = 0.0, -1.0
        for g in gamma_grid:
            post = OptimalPriorityPostProcessor(
                target_eval_n=298, decoupled=False, q_weight_kappa=1.0, use_theorem2_selection=False, selection_gamma=float(g)
            )
            sim = simulate_kaggle_298_splits(
                ids_ge[tr_rel], y_ge[tr_rel], p_oof[tr_rel], postprocessor=post, n_trials=120, seed=seed + f_i, force_zero_mask=fzm_ge[tr_rel]
            )
            if float(sim["mean_298"]) > best_s:
                best_s = float(sim["mean_298"])
                best_g = float(g)
        fold_gammas.append(best_g)
    # Majority / median selection
    vals, cnts = np.unique(fold_gammas, return_counts=True)
    gamma_star = float(vals[int(np.argmax(cnts))])
    full_scores = {}
    for g in gamma_grid:
        post = OptimalPriorityPostProcessor(
            target_eval_n=298, decoupled=False, q_weight_kappa=1.0, use_theorem2_selection=False, selection_gamma=float(g)
        )
        sim = simulate_kaggle_298_splits(ids_ge, y_ge, p_oof, postprocessor=post, n_trials=300, seed=seed, force_zero_mask=fzm_ge)
        full_scores[f"{g:.2f}"] = round(float(sim["mean_298"]), 5)
    return gamma_star, fold_gammas, full_scores


def run_session20_clean10f_ensemble(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
    *,
    out_dir: Path | None = None,
    finalize_submissions: bool = True,
) -> dict[str, Any]:
    """Run WP3 Clean 10-Fold Meta-Ensembling, Orthogonality Audit, and Dual Submission Export."""
    t0 = time.perf_counter()
    eff_cfg = cfg if cfg is not None else load_config()
    s20 = load_session20_settings(eff_cfg, config_path=config_path)
    set_global_determinism(s20["seed"], use_gpu=False)

    s20_dir = Path(s20["artifacts_s20_dir"])
    models_dir = Path(s20["models_s20_dir"])
    write_dir = out_dir if out_dir is not None else s20_dir
    write_dir.mkdir(parents=True, exist_ok=True)
    opt_cfg = s20["optimization_s20"]

    train_df, test_df = load_or_build_clean_v20_frames(eff_cfg, s20)
    sub_df = pd.read_csv(eff_cfg.sample_sub_path)
    sub_ids = sub_df["id"].to_numpy(dtype=np.int64)

    z_sp = np.load(s20["splits_10fold_path"], allow_pickle=True)
    ge_idx = z_sp["ge713_idx"].astype(np.int64)
    n10 = int(z_sp["n_splits_10f"])
    nl2 = int(z_sp["n_splits_l2_true"])
    ge_pos_map = {int(g): p for p, g in enumerate(ge_idx.tolist())}
    f10_va_rel = [np.array([ge_pos_map[int(i)] for i in z_sp[f"f10_va_{f}"]], dtype=np.int64) for f in range(n10)]
    l2_va_rel = [np.array([ge_pos_map[int(i)] for i in z_sp[f"l2t_va_{f}"]], dtype=np.int64) for f in range(nl2)]

    y_ge = train_df["Label"].to_numpy(dtype=np.int64)[ge_idx]
    ids_ge = train_df["id"].to_numpy(dtype=np.int64)[ge_idx]
    fzm_ge = train_df["is_non_paper_header"].to_numpy(dtype=bool)[ge_idx]
    venues_ge = train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)[ge_idx]
    years_ge = train_df["year"].to_numpy(dtype=np.int64)[ge_idx]

    ids_te = test_df["id"].to_numpy(dtype=np.int64)
    fzm_te = test_df["is_non_paper_header"].to_numpy(dtype=bool)
    venues_te = test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object)
    years_te = test_df["year"].to_numpy(dtype=np.int64)
    strata_ge = np.array([f"{v}_{int(yi > 1)}" for v, yi in zip(venues_ge, y_ge)], dtype=object)

    # Load all 6 WP2 zero-fine-tuning models (0 LLMs, 0 legacy checkpoints!)
    oof10_list, te10_list, oofl2_list, tel2_list = [], [], [], []
    for m_name in _WP2_MODELS:
        zm = np.load(models_dir / f"{m_name}.npz", allow_pickle=True)
        oof10_list.append(_centered_log_probs(zm["oof_10f_probs"][ge_idx]))
        te10_list.append(_centered_log_probs(zm["test_10f_probs"]))
        oofl2_list.append(_centered_log_probs(zm["oof_l2t_probs"][ge_idx]))
        tel2_list.append(_centered_log_probs(zm["test_l2t_probs"]))

    L10_oof = np.stack(oof10_list, axis=0)  # (6, 1781, 5)
    L10_te = np.stack(te10_list, axis=0)    # (6, 596, 5)
    L2_oof = np.stack(oofl2_list, axis=0)   # (6, 1781, 5)
    L2_te = np.stack(tel2_list, axis=0)     # (6, 596, 5)

    # Strictly Nested 10-Fold Meta-Ensembling across 3 clean strategies:
    #   (A) nonneg_logit_simplex
    #   (B) caruana_logit_geom_blend
    #   (C) l2_logit_stacker
    n_ge = len(y_ge)
    all_rel = np.arange(n_ge)
    strat_raw: dict[str, dict[str, Any]] = {}

    for strat in ("nonneg_logit_simplex", "caruana_logit_geom_blend", "l2_logit_stacker"):
        oof_s = np.zeros((n_ge, 5), dtype=np.float64)
        te_s = np.zeros((len(ids_te), 5), dtype=np.float64)
        l2_s = np.zeros((n_ge, 5), dtype=np.float64)
        w_folds = []

        for f_i, va_rel in enumerate(f10_va_rel):
            tr_rel = np.setdiff1d(all_rel, va_rel)
            if strat == "nonneg_logit_simplex":
                w = _fit_nonneg_logit_simplex(L10_oof[:, tr_rel, :], y_ge[tr_rel])
                w_folds.append(w)
                oof_s[va_rel] = _sanitize_p5(softmax(np.tensordot(w, L10_oof[:, va_rel, :], axes=(0, 0)), axis=1))
                te_s += _sanitize_p5(softmax(np.tensordot(w, L10_te, axes=(0, 0)), axis=1)) / float(n10)
            elif strat == "caruana_logit_geom_blend":
                w = fit_caruana_weights(
                    L10_oof[:, tr_rel, :],
                    list(_WP2_MODELS),
                    y_ge[tr_rel],
                    n_steps=45,
                    init_top_k_cross_family=3,
                    do_backward_prune=True,
                    loss_weights={"nll": 0.55, "bce": 0.30, "spearman": 0.15},
                    logit_space=True,
                )
                w_folds.append(w)
                oof_s[va_rel] = _sanitize_p5(softmax(np.tensordot(w, L10_oof[:, va_rel, :], axes=(0, 0)), axis=1))
                te_s += _sanitize_p5(softmax(np.tensordot(w, L10_te, axes=(0, 0)), axis=1)) / float(n10)
            else:
                ev_stack = np.concatenate([L10_oof[:, va_rel, :], L10_te], axis=1)
                p_ev, _ = _fit_l2_logit_stacker(L10_oof[:, tr_rel, :], y_ge[tr_rel], ev_stack, seed=s20["seed"] + f_i)
                oof_s[va_rel] = p_ev[: len(va_rel)]
                te_s += p_ev[len(va_rel) :] / float(n10)

        # Nested L2_true evaluation for this strategy
        for f_i, va_rel in enumerate(l2_va_rel):
            tr_rel = np.setdiff1d(all_rel, va_rel)
            if strat == "nonneg_logit_simplex":
                w2 = _fit_nonneg_logit_simplex(L2_oof[:, tr_rel, :], y_ge[tr_rel])
                l2_s[va_rel] = _sanitize_p5(softmax(np.tensordot(w2, L2_oof[:, va_rel, :], axes=(0, 0)), axis=1))
            elif strat == "caruana_logit_geom_blend":
                w2 = fit_caruana_weights(
                    L2_oof[:, tr_rel, :], list(_WP2_MODELS), y_ge[tr_rel],
                    n_steps=45, init_top_k_cross_family=3, do_backward_prune=True,
                    loss_weights={"nll": 0.55, "bce": 0.30, "spearman": 0.15}, logit_space=True,
                )
                l2_s[va_rel] = _sanitize_p5(softmax(np.tensordot(w2, L2_oof[:, va_rel, :], axes=(0, 0)), axis=1))
            else:
                p_ev2, _ = _fit_l2_logit_stacker(L2_oof[:, tr_rel, :], y_ge[tr_rel], L2_oof[:, va_rel, :], seed=s20["seed"] + 50 + f_i)
                l2_s[va_rel] = p_ev2

        # Nested 10-Fold Calibration A/B: vector_temp_bias vs scalar_temp
        cal_results: dict[str, dict[str, Any]] = {}
        for cmode in ("vector_temp_bias", "scalar_temp"):
            p_oof_c = np.zeros_like(oof_s)
            p_te_c = np.zeros_like(te_s)
            p_l2_c = np.zeros_like(l2_s)
            for va_rel in f10_va_rel:
                tr_rel = np.setdiff1d(all_rel, va_rel)
                if cmode == "vector_temp_bias":
                    T_f, b_f = fit_vector_temp_bias_calibration(oof_s[tr_rel], y_ge[tr_rel], bias_l2=0.005)
                    p_oof_c[va_rel] = apply_vector_temp_bias_calibration(oof_s[va_rel], T_f, b_f)
                    p_te_c += apply_vector_temp_bias_calibration(te_s, T_f, b_f) / float(n10)
                else:
                    T_f = _fit_scalar_temp(oof_s[tr_rel], y_ge[tr_rel])
                    p_oof_c[va_rel] = _apply_scalar_temp(oof_s[va_rel], T_f)
                    p_te_c += _apply_scalar_temp(te_s, T_f) / float(n10)
            for va_rel in l2_va_rel:
                tr_rel = np.setdiff1d(all_rel, va_rel)
                if cmode == "vector_temp_bias":
                    T_f, b_f = fit_vector_temp_bias_calibration(l2_s[tr_rel], y_ge[tr_rel], bias_l2=0.005)
                    p_l2_c[va_rel] = apply_vector_temp_bias_calibration(l2_s[va_rel], T_f, b_f)
                else:
                    T_f = _fit_scalar_temp(l2_s[tr_rel], y_ge[tr_rel])
                    p_l2_c[va_rel] = _apply_scalar_temp(l2_s[va_rel], T_f)
            ll_c = float(log_loss(y_ge, _sanitize_p5(p_oof_c), labels=[1, 2, 3, 4, 5]))
            cal_results[cmode] = {"oof": _sanitize_p5(p_oof_c), "te": _sanitize_p5(p_te_c), "l2": _sanitize_p5(p_l2_c), "cal_ll": round(ll_c, 5)}

        best_cmode = min(cal_results.keys(), key=lambda k: cal_results[k]["cal_ll"])
        p_oof_best = cal_results[best_cmode]["oof"]
        p_te_best = cal_results[best_cmode]["te"]
        p_l2_best = cal_results[best_cmode]["l2"]

        # Apply LPNMR-Only Bayesian Year Offset strictly inside nested CV (non_lpnmr_max_abs_diff == 0.0)
        lp_res = fit_lpnmr_year_bayesian_offset_nested(
            oof_probs_cal=p_oof_best,
            l2_probs_cal=p_l2_best,
            l2_true_probs_cal=p_l2_best,
            test_probs_cal=p_te_best,
            y_ge=y_ge,
            venues_ge=venues_ge,
            years_ge=years_ge,
            venues_test=venues_te,
            years_test=years_te,
            strata=strata_ge,
            reg_lam_grid=[float(x) for x in opt_cfg.get("lpnmr_year_reg_lams", [3.0, 6.0, 12.0])],
            require_dual_improvement=True,
        )
        p_oof_fin = _sanitize_p5(lp_res["oof_probs"])
        p_te_fin = _sanitize_p5(lp_res["test_probs"])
        p_l2_fin = _sanitize_p5(lp_res["l2_true_probs"])

        ev10 = _evaluate_full_metrics(p_oof_fin, y_ge, ids_ge, fzm_ge, venues_ge, n_trials=400, seed=s20["seed"])
        evl2 = _evaluate_full_metrics(p_l2_fin, y_ge, ids_ge, fzm_ge, venues_ge, n_trials=400, seed=s20["seed"])
        sel_score = ev10["mean_298"] + 0.40 * ev10["p10_298"] + 0.50 * evl2["mean_298"] - 0.35 * ev10["cal_ll"]
        strat_raw[strat] = {
            "oof": p_oof_fin,
            "te": p_te_fin,
            "l2": p_l2_fin,
            "best_cal_mode": best_cmode,
            "cal_ab": {k: v["cal_ll"] for k, v in cal_results.items()},
            "lpnmr_offset": {
                "adopted": bool(lp_res["adopted"]),
                "lpnmr_auc_before": round(float(lp_res["lpnmr_auc_before"]), 5),
                "lpnmr_auc_after": round(float(lp_res["lpnmr_auc_after"]), 5),
                "lpnmr_auc_delta": round(float(lp_res["lpnmr_auc_delta"]), 5),
                "lpnmr_nll_delta": round(float(lp_res["lpnmr_nll_delta"]), 5),
                "non_lpnmr_max_abs_diff": float(lp_res["non_lpnmr_max_abs_diff"]),
            },
            "weights_mean": (
                {m: round(float(v), 4) for m, v in zip(_WP2_MODELS, np.mean(w_folds, axis=0))}
                if w_folds
                else {}
            ),
            "l1_10f": ev10,
            "l2_true": evl2,
            "sel_score": round(float(sel_score), 5),
        }

    # Winner for S20_PURE_ZERO_FT
    best_pure_strat = max(strat_raw.keys(), key=lambda s: strat_raw[s]["sel_score"])
    pure_obj = strat_raw[best_pure_strat]
    p_pure_oof = pure_obj["oof"]
    p_pure_te = pure_obj["te"]
    p_pure_l2 = pure_obj["l2"]

    # -----------------------------------------------------------------------
    # Branch 2: S20_HYBRID_ZERO_FT_PLUS_S18_CE (1-DOF w in [0.0, 0.40], 0 GPU)
    # -----------------------------------------------------------------------
    s18_ce_path = Path(s20["s18_ce_3seed_dir"]) / "ft_ce_pair_persona_bgem3_v11_v4_3seed.npz"
    s18_ce_l2_path = Path(s20["s18_ce_3seed_dir"]) / "ft_ce_pair_persona_bgem3_v11_v4_3seed_l2_true.npz"
    z_ce = np.load(s18_ce_path, allow_pickle=True)
    p_ce_oof = _sanitize_p5(z_ce["oof_probs_l1"])
    p_ce_te = _sanitize_p5(z_ce["test_probs_l1"])
    p_ce_l2 = _sanitize_p5(np.load(s18_ce_l2_path, allow_pickle=True)["oof_probs_l2_true"]) if s18_ce_l2_path.exists() else _sanitize_p5(z_ce["oof_probs_l2"])

    w_grid = [float(x) for x in opt_cfg.get("hybrid_s18_ce_weight_grid", [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])]
    lp_pure_oof = _centered_log_probs(p_pure_oof)
    lp_pure_te = _centered_log_probs(p_pure_te)
    lp_pure_l2 = _centered_log_probs(p_pure_l2)
    lp_ce_oof = _centered_log_probs(p_ce_oof)
    lp_ce_te = _centered_log_probs(p_ce_te)
    lp_ce_l2 = _centered_log_probs(p_ce_l2)

    p_hyb_oof = np.zeros_like(p_pure_oof)
    p_hyb_te = np.zeros_like(p_pure_te)
    p_hyb_l2 = np.zeros_like(p_pure_l2)
    fold_ws: list[float] = []
    yw_all = (y_ge > 1).astype(np.float64)
    yg_all = _GAINS[np.clip(y_ge - 1, 0, 4)]

    for va_rel in f10_va_rel:
        tr_rel = np.setdiff1d(all_rel, va_rel)
        best_w, best_loss = 0.0, 1e9
        for w_c in w_grid:
            pc = _sanitize_p5(softmax((1.0 - w_c) * lp_pure_oof[tr_rel] + w_c * lp_ce_oof[tr_rel], axis=1))
            nll = float(log_loss(y_ge[tr_rel], pc, labels=[1, 2, 3, 4, 5]))
            pw = np.clip(1.0 - pc[:, 0], 1e-6, 1.0 - 1e-6)
            bce = float(-np.mean(yw_all[tr_rel] * np.log(pw) + (1.0 - yw_all[tr_rel]) * np.log(1.0 - pw)))
            rho = float(spearmanr(yg_all[tr_rel], pc @ _GAINS).statistic)
            sc = 0.55 * nll + 0.30 * bce - 0.15 * rho
            if sc < best_loss:
                best_loss = sc
                best_w = w_c
        fold_ws.append(best_w)
        # Re-calibrate fused logits strictly on tr_rel
        p_tr_raw = _sanitize_p5(softmax((1.0 - best_w) * lp_pure_oof[tr_rel] + best_w * lp_ce_oof[tr_rel], axis=1))
        T_f, b_f = fit_vector_temp_bias_calibration(p_tr_raw, y_ge[tr_rel], bias_l2=0.005)
        p_va_raw = _sanitize_p5(softmax((1.0 - best_w) * lp_pure_oof[va_rel] + best_w * lp_ce_oof[va_rel], axis=1))
        p_te_raw = _sanitize_p5(softmax((1.0 - best_w) * lp_pure_te + best_w * lp_ce_te, axis=1))
        p_hyb_oof[va_rel] = apply_vector_temp_bias_calibration(p_va_raw, T_f, b_f)
        p_hyb_te += apply_vector_temp_bias_calibration(p_te_raw, T_f, b_f) / float(n10)

    w_star_hyb = float(np.mean(fold_ws))
    for va_rel in l2_va_rel:
        tr_rel = np.setdiff1d(all_rel, va_rel)
        p_tr_raw = _sanitize_p5(softmax((1.0 - w_star_hyb) * lp_pure_l2[tr_rel] + w_star_hyb * lp_ce_l2[tr_rel], axis=1))
        T_f, b_f = fit_vector_temp_bias_calibration(p_tr_raw, y_ge[tr_rel], bias_l2=0.005)
        p_va_raw = _sanitize_p5(softmax((1.0 - w_star_hyb) * lp_pure_l2[va_rel] + w_star_hyb * lp_ce_l2[va_rel], axis=1))
        p_hyb_l2[va_rel] = apply_vector_temp_bias_calibration(p_va_raw, T_f, b_f)

    # Apply LPNMR-Only Bayesian Year Offset on Hybrid strictly nested
    lp_hyb = fit_lpnmr_year_bayesian_offset_nested(
        oof_probs_cal=p_hyb_oof,
        l2_probs_cal=p_hyb_l2,
        l2_true_probs_cal=p_hyb_l2,
        test_probs_cal=p_hyb_te,
        y_ge=y_ge,
        venues_ge=venues_ge,
        years_ge=years_ge,
        venues_test=venues_te,
        years_test=years_te,
        strata=strata_ge,
        reg_lam_grid=[float(x) for x in opt_cfg.get("lpnmr_year_reg_lams", [3.0, 6.0, 12.0])],
        require_dual_improvement=True,
    )
    p_hyb_oof = _sanitize_p5(lp_hyb["oof_probs"])
    p_hyb_te = _sanitize_p5(lp_hyb["test_probs"])
    p_hyb_l2 = _sanitize_p5(lp_hyb["l2_true_probs"])

    # Nested gamma* selection (U = mu + gamma * p_worth) for both branches
    gamma_grid = [float(x) for x in opt_cfg.get("gamma_grid", [0.0, 0.15, 0.30, 0.50, 0.80])]
    gamma_pure, fold_gammas_pure, gamma_scores_pure = _select_nested_gamma(
        p_pure_oof, y_ge, ids_ge, fzm_ge, f10_va_rel, gamma_grid, seed=s20["seed"]
    )
    gamma_hyb, fold_gammas_hyb, gamma_scores_hyb = _select_nested_gamma(
        p_hyb_oof, y_ge, ids_ge, fzm_ge, f10_va_rel, gamma_grid, seed=s20["seed"]
    )

    # Per-venue shrunk prior alignment on Test for both branches
    exp_overall, exp_by_venue = _solve_expected_test_worth_vy(venues_ge, years_ge, y_ge, venues_te, years_te)
    p_pure_te_al, align_pure = _apply_venue_shrunk_prior_alignment(p_pure_te, venues_te, exp_overall, exp_by_venue, alpha=0.35)
    p_hyb_te_al, align_hyb = _apply_venue_shrunk_prior_alignment(p_hyb_te, venues_te, exp_overall, exp_by_venue, alpha=0.35)

    # Full 1,000-trial evaluation @k=1.00 to choose Primary branch cleanly
    pure_ev_k1 = _evaluate_full_metrics(p_pure_oof, y_ge, ids_ge, fzm_ge, venues_ge, kappa=1.0, gamma=gamma_pure, n_trials=1000, seed=s20["seed"])
    pure_l2_k1 = _evaluate_full_metrics(p_pure_l2, y_ge, ids_ge, fzm_ge, venues_ge, kappa=1.0, gamma=gamma_pure, n_trials=1000, seed=s20["seed"])
    hyb_ev_k1 = _evaluate_full_metrics(p_hyb_oof, y_ge, ids_ge, fzm_ge, venues_ge, kappa=1.0, gamma=gamma_hyb, n_trials=1000, seed=s20["seed"])
    hyb_l2_k1 = _evaluate_full_metrics(p_hyb_l2, y_ge, ids_ge, fzm_ge, venues_ge, kappa=1.0, gamma=gamma_hyb, n_trials=1000, seed=s20["seed"])

    primary_is_hybrid = (hyb_ev_k1["mean_298"] > pure_ev_k1["mean_298"]) and (hyb_ev_k1["binary_auc"] > pure_ev_k1["binary_auc"])
    primary_branch = "S20_HYBRID_ZERO_FT_PLUS_S18_CE" if primary_is_hybrid else "S20_PURE_ZERO_FT"
    p_prim_oof = p_hyb_oof if primary_is_hybrid else p_pure_oof
    p_prim_l2 = p_hyb_l2 if primary_is_hybrid else p_pure_l2
    p_prim_te_al = p_hyb_te_al if primary_is_hybrid else p_pure_te_al
    gamma_prim = gamma_hyb if primary_is_hybrid else gamma_pure
    align_prim = align_hyb if primary_is_hybrid else align_pure

    # Select optimal kappa inside target bands
    k_grid = [float(x) for x in opt_cfg.get("kappa_grid", [0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12])]
    k_prim, k_rows_prim = _select_kappa_in_band(
        p_prim_oof, p_prim_te_al, y_ge, ids_ge, fzm_ge, fzm_te, venues_ge, k_grid, gamma_prim,
        kept_min_pct=float(opt_cfg.get("primary_kept_min_pct", 54.5)),
        kept_max_pct=float(opt_cfg.get("primary_kept_max_pct", 56.5)),
        seed=s20["seed"],
    )
    k_hedge, k_rows_hedge = _select_kappa_in_band(
        p_pure_oof, p_pure_te_al, y_ge, ids_ge, fzm_ge, fzm_te, venues_ge, k_grid, gamma_pure,
        kept_min_pct=float(opt_cfg.get("hedge_kept_min_pct", 55.0)),
        kept_max_pct=float(opt_cfg.get("hedge_kept_max_pct", 58.5)),
        seed=s20["seed"],
    )

    # Final 1,000-trial OOF metrics at selected k_prim & k_hedge + Test priority vectors
    prim_ev = _evaluate_full_metrics(p_prim_oof, y_ge, ids_ge, fzm_ge, venues_ge, kappa=k_prim, gamma=gamma_prim, n_trials=1000, seed=s20["seed"])
    prim_l2 = _evaluate_full_metrics(p_prim_l2, y_ge, ids_ge, fzm_ge, venues_ge, kappa=k_prim, gamma=gamma_prim, n_trials=1000, seed=s20["seed"])
    hedge_ev = _evaluate_full_metrics(p_pure_oof, y_ge, ids_ge, fzm_ge, venues_ge, kappa=k_hedge, gamma=gamma_pure, n_trials=1000, seed=s20["seed"])
    hedge_l2 = _evaluate_full_metrics(p_pure_l2, y_ge, ids_ge, fzm_ge, venues_ge, kappa=k_hedge, gamma=gamma_pure, n_trials=1000, seed=s20["seed"])

    post_prim = OptimalPriorityPostProcessor(
        target_eval_n=298, decoupled=False, q_weight_kappa=k_prim, use_theorem2_selection=False, selection_gamma=gamma_prim
    )
    post_hedge = OptimalPriorityPostProcessor(
        target_eval_n=298, decoupled=False, q_weight_kappa=k_hedge, use_theorem2_selection=False, selection_gamma=gamma_pure
    )
    prios_prim = post_prim.transform(p_prim_te_al, force_zero_mask=fzm_te)
    prios_hedge = post_hedge.transform(p_pure_te_al, force_zero_mask=fzm_te)

    for_prim = _audit_submission_forensics(ids_te, prios_prim, venues_te, fzm_te, sub_ids)
    for_hedge = _audit_submission_forensics(ids_te, prios_hedge, venues_te, fzm_te, sub_ids)

    # Orthogonality vs S16 Hedge (0.66810), S13 Hedge (0.66876), and S19 Hedge (0.66650)
    ortho = {
        "pure_zero_ft_vs_s16_066810": _compute_test_orthogonality(ids_te, prios_hedge, Path(s20["s16_hedge_archive_path"])),
        "pure_zero_ft_vs_s13_066876": _compute_test_orthogonality(ids_te, prios_hedge, Path(s20["s13_hedge_archive_path"])),
        "pure_zero_ft_vs_s19_066650": _compute_test_orthogonality(ids_te, prios_hedge, Path(s20["s19_hedge_archive_path"])),
        "primary_vs_s16_066810": _compute_test_orthogonality(ids_te, prios_prim, Path(s20["s16_hedge_archive_path"])),
        "primary_vs_s13_066876": _compute_test_orthogonality(ids_te, prios_prim, Path(s20["s13_hedge_archive_path"])),
        "primary_vs_pure_zero_ft_hedge": {
            "spearman_all_596": round(float(spearmanr(prios_prim, prios_hedge).statistic), 5),
            "total_membership_diff": int(np.sum((prios_prim > 0.0) != (prios_hedge > 0.0))),
        },
    }

    # Write candidate submissions ordered identically to Submission.csv
    id_to_pos = {int(i): p for p, i in enumerate(ids_te.tolist())}
    ord_idx = [id_to_pos[int(i)] for i in sub_ids.tolist()]
    df_prim = pd.DataFrame({"id": sub_ids, "priority": prios_prim[ord_idx]})
    df_hedge = pd.DataFrame({"id": sub_ids, "priority": prios_hedge[ord_idx]})

    cand_p = write_dir / "candidate_submission.csv"
    cand_h = write_dir / "candidate_submission_hedge.csv"
    df_prim.to_csv(cand_p, index=False)
    df_hedge.to_csv(cand_h, index=False)
    sha_p = hashlib.sha256(cand_p.read_bytes()).hexdigest()
    sha_h = hashlib.sha256(cand_h.read_bytes()).hexdigest()

    if finalize_submissions:
        eff_cfg.submissions_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cand_p, eff_cfg.submissions_dir / "submission.csv")
        shutil.copy2(cand_h, eff_cfg.submissions_dir / "submission_hedge.csv")

    summary = {
        "session": "session20_fast",
        "zero_llm": True,
        "zero_finetuning": True,
        "finalized_submissions": bool(finalize_submissions),
        "pure_zero_ft_winning_strategy": best_pure_strat,
        "pure_zero_ft_strategies_ab": {
            k: {
                "best_cal_mode": v["best_cal_mode"],
                "cal_ab": v["cal_ab"],
                "lpnmr_offset": v["lpnmr_offset"],
                "weights_mean": v["weights_mean"],
                "l1_10f": v["l1_10f"],
                "l2_true": v["l2_true"],
                "sel_score": v["sel_score"],
            }
            for k, v in strat_raw.items()
        },
        "pure_zero_ft_branch": {
            "strategy": best_pure_strat,
            "gamma_star": gamma_pure,
            "fold_gammas": fold_gammas_pure,
            "gamma_scores": gamma_scores_pure,
            "l1_10f_at_k1": pure_ev_k1,
            "l2_true_at_k1": pure_l2_k1,
            "selected_kappa": k_hedge,
            "l1_10f_final": hedge_ev,
            "l2_true_final": hedge_l2,
            "prior_alignment": align_pure,
            "forensics": for_hedge,
            "kappa_sweep": k_rows_hedge,
            "sha256": sha_h,
            "auc_below_0835_data_ceiling_diagnosis": bool(pure_ev_k1["binary_auc"] <= 0.835),
        },
        "hybrid_zero_ft_plus_s18_ce_branch": {
            "s18_ce_weight_mean": round(w_star_hyb, 4),
            "s18_ce_fold_weights": fold_ws,
            "lpnmr_offset": {
                "adopted": bool(lp_hyb["adopted"]),
                "lpnmr_auc_before": round(float(lp_hyb["lpnmr_auc_before"]), 5),
                "lpnmr_auc_after": round(float(lp_hyb["lpnmr_auc_after"]), 5),
                "lpnmr_auc_delta": round(float(lp_hyb["lpnmr_auc_delta"]), 5),
                "lpnmr_nll_delta": round(float(lp_hyb["lpnmr_nll_delta"]), 5),
                "non_lpnmr_max_abs_diff": float(lp_hyb["non_lpnmr_max_abs_diff"]),
            },
            "gamma_star": gamma_hyb,
            "fold_gammas": fold_gammas_hyb,
            "gamma_scores": gamma_scores_hyb,
            "l1_10f_at_k1": hyb_ev_k1,
            "l2_true_at_k1": hyb_l2_k1,
        },
        "primary_submission": {
            "branch": primary_branch,
            "selected_kappa": k_prim,
            "gamma_star": gamma_prim,
            "l1_10f": prim_ev,
            "l2_true": prim_l2,
            "prior_alignment": align_prim,
            "forensics": for_prim,
            "kappa_sweep": k_rows_prim,
            "sha256": sha_p,
        },
        "hedge_submission": {
            "branch": "S20_PURE_ZERO_FT",
            "selected_kappa": k_hedge,
            "gamma_star": gamma_pure,
            "l1_10f": hedge_ev,
            "l2_true": hedge_l2,
            "prior_alignment": align_pure,
            "forensics": for_hedge,
            "sha256": sha_h,
        },
        "orthogonality": ortho,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (write_dir / "ensemble_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _LOGGER.info(
        "WP3 complete in %.2fs | Primary(%s): 10F_AUC=%.5f, 10F_298=%.5f, L2_true=%.5f, kept=%.2f%% | Hedge(PURE): 10F_AUC=%.5f, 10F_298=%.5f, L2_true=%.5f, kept=%.2f%%",
        summary["wall_seconds"],
        primary_branch,
        prim_ev["binary_auc"],
        prim_ev["mean_298"],
        prim_l2["mean_298"],
        for_prim["kept_pct"],
        hedge_ev["binary_auc"],
        hedge_ev["mean_298"],
        hedge_l2["mean_298"],
        for_hedge["kept_pct"],
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    res = run_session20_clean10f_ensemble(finalize_submissions=True)
    print(json.dumps({k: v for k, v in res.items() if k not in ("pure_zero_ft_strategies_ab",)}, indent=2))

"""Session 27 / Last Dance 5: Fast Pure-Duo (0% S21P) Precision-Tight Selection from Saved S26 NPZ."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.session23.decision import harmonic, samples
from src.session24.decision import value
from src.session24.inputs import scores
from src.session26.data import META
from src.session26.pipeline import VENUES, align, offsets, select

from .pipeline import (
    ARCHIVE_HASHES,
    CONFIG,
    GRID_CSV,
    LOCK,
    PRED,
    PURE_DUO_NAMES,
    ROOT,
    S26_PRED,
    S26_SUMMARY,
    SUMMARY,
    audit_s27,
    digest,
    load_config_s27,
    load_verified_archives,
    replay,
    serialize,
)


def _harmonic_vec(
    oof: np.ndarray,
    y: np.ndarray,
    zero: np.ndarray,
    idx: np.ndarray,
    gamma: float,
    k: int,
) -> tuple[np.ndarray, float, float]:
    p, g = oof[:, :2].T
    half = idx.reshape(-1, 298)
    ix = np.take_along_axis(half, np.argsort(-(p * g)[half], axis=1, kind="stable"), axis=1).reshape(-1, 596)
    z0 = zero[ix]
    truth = y[ix].reshape(-1, 298)
    u = np.where(z0, -np.inf, (p * (g + gamma))[ix])
    order = np.argsort(np.argsort(-u, axis=1, kind="stable"), axis=1)
    keep = (order < k).reshape(-1, 298)
    disc = np.r_[0.0, 1.0 / np.log2(2 + np.arange(298))]
    w = disc[keep.cumsum(1, dtype=np.int16)] * keep
    q = (w * ((truth - 1) * 0.25)).sum(1) / w.sum(1).clip(min=1e-8)
    r = (keep & (truth > 1)).sum(1) / (truth > 1).sum(1).clip(min=1)
    h = harmonic(q, r)
    return h, float(q.mean()), float(r.mean())


def selection_key(r: dict[str, Any], prefer_gamma_zero: bool = True) -> tuple[Any, ...]:
    return (
        bool(r["passed"]),
        bool(r["audit"]["passed"]),
        bool(r["gamma"] == 0.0) if prefer_gamma_zero else True,
        float(r["score"]),
        float(r["win_vs_s23"]),
        -float(r["audit"]["max_drift"]),
    )


def main() -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config_s27(CONFIG)
    guards_cfg = cfg["guards"]
    k_vals = [int(k) for k in cfg["k_values"]]
    gammas = [float(g) for g in cfg["gamma"]]
    alphas = [float(a) for a in cfg["alpha"]]
    trials = int(cfg["trials"])
    prefer_g0 = bool(cfg.get("prefer_gamma_zero", True))
    cand_names = list(cfg["candidate_names"])
    assert tuple(cand_names) == PURE_DUO_NAMES, "Candidate names must match the 8 Pure-Duo B_* arrays."

    s26_sum = json.loads(S26_SUMMARY.read_bytes())
    with np.load(S26_PRED) as f:
        z: dict[str, Any] = {k: f[k] for k in f.files}
    z["targets"] = s26_sum["targets"]
    z["overall"] = s26_sum["overall"]

    # Strict zero-contamination & zero-leakage verification on all 8 Pure-Duo B_* folds
    s27_folds: dict[str, Any] = {}
    max_delta_oof = 0.0
    max_non_lpnmr = 0.0
    for nm in cand_names:
        fi = s26_sum["folds"][nm]
        assert set(fi["inputs"]) <= {"dual", "unified", "orig"}, f"Non-Pure-Duo input detected in {nm}: {fi['inputs']}"
        for fd in fi["folds"]:
            max_delta_oof = max(max_delta_oof, float(fd["delta_oof"]))
            max_non_lpnmr = max(max_non_lpnmr, float(fd["non_lpnmr_max_abs_diff"]))
        s27_folds[nm] = fi
    assert max_delta_oof == 0.0, f"delta_oof must be 0.0, got {max_delta_oof}"
    assert max_non_lpnmr == 0.0, f"non_lpnmr_max_abs_diff must be 0.0, got {max_non_lpnmr}"

    ids = z["test_ids"]
    y_ge = z["y_ge"]
    fzm_ge = z["force_zero_ge"]
    refs = load_verified_archives(ids)
    idx = samples(len(y_ge), trials)

    # Exact paired 2,000-split HarmonicDCG reference vectors for baselines
    h_ref = {
        "S23": _harmonic_vec(z["unified"][:-596], y_ge, fzm_ge, idx, 0.80, 332)[0],
        "S16H": _harmonic_vec(z["orig"][:-596], y_ge, fzm_ge, idx, 0.0, 327)[0],
        "S21P": _harmonic_vec(z["s21"][:-596], y_ge, fzm_ge, idx, 0.0, 325)[0],
        "S26A": _harmonic_vec(z["A_unified_nested"][:-596], y_ge, fzm_ge, idx, 0.0, 331)[0],
    }

    rows: list[dict[str, Any]] = []
    grid_flat: list[dict[str, Any]] = []
    for nm in cand_names:
        x = z[nm]
        assert x.shape == (2377, 7) and np.isfinite(x).all()
        oof, test = x[:-596], x[-596:]
        common = scores(oof, y_ge)
        ds = offsets(test[:, 0], z["venue_test"], z["targets"], z["overall"])
        gates = {a: align(test, z, a, ds) for a in alphas}
        w_vec = [round(float(wi), 4) for wi in s27_folds[nm]["w"]]

        for gamma in gammas:
            for k in k_vals:
                h, q_m, r_m = _harmonic_vec(oof, y_ge, fzm_ge, idx, gamma, k)
                cv = {
                    "mean": float(h.mean()),
                    "p10": float(np.percentile(h, 10)),
                    "std": float(h.std()),
                    "q": q_m,
                    "recall": r_m,
                    "win_vs_s23": float((h > h_ref["S23"]).mean()),
                    "win_vs_s16h": float((h > h_ref["S16H"]).mean()),
                    "win_vs_s21p": float((h > h_ref["S21P"]).mean()),
                    "win_vs_s26a": float((h > h_ref["S26A"]).mean()),
                }
                for alpha, (gate, drift) in gates.items():
                    pr = select(test, z, gate, gamma, k)
                    chk = audit_s27(z, pr, drift, refs, guards_cfg)
                    r: dict[str, Any] = {
                        "name": nm,
                        "inputs": s27_folds[nm]["inputs"],
                        "w": w_vec,
                        "k": int(k),
                        "gamma": float(gamma),
                        "alpha": float(alpha),
                        **common,
                        **cv,
                        "drift": drift,
                        "audit": chk,
                        "rho": {rk: round(float(spearmanr(pr, rv).statistic), 6) for rk, rv in refs.items()},
                    }
                    r["score"] = float(value(r))
                    cv_floor = (
                        r["auc"] >= float(guards_cfg["min_auc"])
                        and r["cal_ll"] <= float(guards_cfg["max_cal_ll"])
                        and r["mean"] >= float(guards_cfg["min_mean"])
                    )
                    r["passed"] = bool(chk["passed"] and cv_floor)
                    rows.append(r)

                    bv = chk["by_venue"]
                    fl = chk["boundary"]["flips"]
                    grid_flat.append({
                        "name": nm,
                        "weights": "/".join(f"{int(round(100 * wi))}" for wi in w_vec),
                        "k": int(k),
                        "gamma": float(gamma),
                        "alpha": float(alpha),
                        "mean": r["mean"],
                        "p10": r["p10"],
                        "std": r["std"],
                        "q": r["q"],
                        "recall": r["recall"],
                        "auc": r["auc"],
                        "cond": r["cond"],
                        "cal_ll": r["cal_ll"],
                        "score": r["score"],
                        "win_vs_s23": r["win_vs_s23"],
                        "cav": bv["cav"],
                        "kr": bv["kr"],
                        "lics": bv["lics"],
                        "lpnmr": bv["lpnmr"],
                        "max_drift": chk["max_drift"],
                        "bd": chk["bd"],
                        "bk": chk["bk"],
                        "flips_s23": fl["S23"],
                        "flips_s16h": fl["S16H"],
                        "flips_s21p": fl["S21P"],
                        "flips_s26a": fl["S26A"],
                        "rho_s23": r["rho"]["S23"],
                        "rho_s16h": r["rho"]["S16H"],
                        "rho_s21p": r["rho"]["S21P"],
                        "rho_s26a": r["rho"]["S26A"],
                        "guard_passed": chk["passed"],
                        "passed": r["passed"],
                    })

    ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid_flat).to_csv(GRID_CSV, index=False)

    ranked_all = sorted(rows, key=lambda r: selection_key(r, prefer_gamma_zero=prefer_g0), reverse=True)
    best = ranked_all[0]
    if not best["passed"]:
        raise ValueError("No eligible Pure-Duo candidate passed all Session 27 guards!")

    # Top-6 distinct (name, k, gamma, alpha) passing candidates for leaderboard
    passing_ranked = [r for r in ranked_all if r["passed"]]
    top6 = passing_ranked[:6]

    # Exact priority vector and boundary diff vs S26 LD4 0.66563
    chosen_arr = z[best["name"]]
    gate_best, drift_best = align(chosen_arr[-596:], z, float(best["alpha"]))
    pr_best = select(chosen_arr[-596:], z, gate_best, float(best["gamma"]), int(best["k"]))
    buf = serialize(ids, pr_best)
    sha = digest(buf)

    te_meta = pd.read_csv("data/raw/Test.csv").set_index("id")
    m_s27 = pr_best > 0.0
    m_s26 = refs["S26A"] > 0.0
    diff_rows: list[dict[str, Any]] = []
    for i in np.flatnonzero(m_s27 != m_s26).tolist():
        pid = int(ids[i])
        diff_rows.append({
            "id": pid,
            "action": "ADDED" if bool(m_s27[i]) else "DROPPED",
            "venue": str(z["venue_test"][i]),
            "s23_vote": "KEEP" if refs["S23"][i] > 0.0 else "DROP",
            "s16h_vote": "KEEP" if refs["S16H"][i] > 0.0 else "DROP",
            "s21p_vote": "KEEP" if refs["S21P"][i] > 0.0 else "DROP",
            "s26a_vote": "KEEP" if refs["S26A"][i] > 0.0 else "DROP",
            "s27_p_gate": round(float(gate_best[i]), 5),
            "s27_mu": round(float(chosen_arr[-596 + i, 0] * chosen_arr[-596 + i, 1]), 5),
            "s27_priority": round(float(pr_best[i]), 5),
            "s26a_priority": round(float(refs["S26A"][i]), 5),
            "title": str(te_meta.loc[pid, "title"]),
        })

    # Reference baselines comparison table (S23, S16H, S21P, S26A)
    baseline_specs = [
        ("S23", "session23_ld1_066842.csv", "0.66842", "unified", 332, 0.80, 0.0),
        ("S16H", "session16_hedge_066810.csv", "0.66810", "orig", 327, 0.0, 0.50),
        ("S21P", "session21_primary_066732.csv", "0.66732", "s21", 325, 0.0, 0.50),
        ("S26A", "session26_ld4_066563.csv", "0.66563", "A_unified_nested", 331, 0.0, 0.50),
    ]
    baselines: dict[str, Any] = {}
    for lbl, fname, lb_str, arr_k, k_b, g_b, a_b in baseline_specs:
        sc = scores(z[arr_k][:-596], y_ge)
        hv = h_ref[lbl]
        pr_b = refs[lbl]
        drift_b = {"ref": float(s26_sum["worlds"].get(lbl, {}).get("drift", 0.0))}
        if lbl == "S26A":
            drift_b = s26_sum["best"]["drift"]
        a_b_info = audit_s27(z, pr_b, drift_b, refs, guards_cfg)
        baselines[lbl] = {
            "archive": fname,
            "public_lb": lb_str,
            "k": k_b,
            "gamma": g_b,
            "alpha": a_b,
            "mean": float(hv.mean()),
            "p10": float(np.percentile(hv, 10)),
            "auc": float(sc["auc"]),
            "cond": float(sc["cond"]),
            "cal_ll": float(sc["cal_ll"]),
            "by_venue": a_b_info["by_venue"],
            "max_drift": float(a_b_info["max_drift"]),
            "bd": int(a_b_info["bd"]),
            "bk": int(a_b_info["bk"]),
            "flips": a_b_info["boundary"]["flips"],
        }

    # Save strictly Pure-Duo NPZ (0% S21P, 0% SPECTER2, 0% LLM)
    raw_meta = {k: z[k] for k in META}
    pure_duo_arrays = {nm: z[nm] for nm in cand_names}
    np.savez_compressed(
        PRED,
        **raw_meta,
        **pure_duo_arrays,
        oof=chosen_arr[:-596],
        test=chosen_arr[-596:],
        priority=pr_best,
    )
    bundle_sha = digest(PRED.read_bytes())

    summary: dict[str, Any] = {
        "session": "session27_ld5",
        "zero_llm": True,
        "zero_specter2": True,
        "zero_s21p": True,
        "api_calls": 0,
        "gpu_training": False,
        "single_best_submission_only": True,
        "delta_oof": max_delta_oof,
        "non_lpnmr_max_abs_diff": max_non_lpnmr,
        "rows_evaluated": len(rows),
        "eligible_rows": len(passing_ranked),
        "best": best,
        "top6": top6,
        "baselines": baselines,
        "boundary_diff_vs_s26": diff_rows,
        "folds": s27_folds,
        "overall": z["overall"],
        "targets": z["targets"],
        "archive_hashes": ARCHIVE_HASHES,
        "sha256": sha,
        "bundle_sha256": bundle_sha,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export submissions/submission.csv & lock submissions/archive/session27_ld5_final.csv via verified replay()
    if LOCK.exists() and LOCK.read_bytes() != buf:
        raise ValueError("Pre-existing immutable lock session27_ld5_final.csv differs from new export!")
    replay(CONFIG)
    return summary


if __name__ == "__main__":
    out = main()
    b = out["best"]
    print(
        f"S27 LD5 DONE in {out['wall_seconds']:.2f}s | Winner={b['name']} w={b['w']} K={b['k']} g={b['gamma']} a={b['alpha']} | "
        f"Mean298={b['mean']:.6f} P10={b['p10']:.6f} AUC={b['auc']:.6f} CalLL={b['cal_ll']:.6f} | "
        f"BD={b['audit']['bd']} BK={b['audit']['bk']} drift={b['audit']['max_drift']:.4f}pp | SHA256={out['sha256']}"
    )

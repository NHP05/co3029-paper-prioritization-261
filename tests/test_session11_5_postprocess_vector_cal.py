"""Session 11.5 tests: decoupled prob_derived Theorem-2, vector calibration, Q-gap, and offline parity."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.optimization.caruana_ensemble import load_session11_5_settings
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature,
    _apply_temperature_and_bias,
    fit_vector_calibration,
)
from src.utils.config import load_config

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prob_derived_theorem2_selection_ignores_overrides_and_beats_mu_prefix() -> None:
    """decoupled=False + use_theorem2_selection=True must ignore overrides and achieve >= mu-prefix expected score."""
    rng = np.random.default_rng(11501)
    n = 596
    logits = rng.normal(loc=0.0, scale=1.2, size=(n, 5))
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    p_evil = rng.uniform(0.0, 1.0, size=n)
    mu_evil = rng.uniform(0.0, 1.0, size=n)

    post_t2 = OptimalPriorityPostProcessor(
        target_eval_n=298, decoupled=False, use_theorem2_selection=True
    )
    post_t2_ovr = OptimalPriorityPostProcessor(
        target_eval_n=298, decoupled=False, use_theorem2_selection=True
    )
    post_mu = OptimalPriorityPostProcessor(
        target_eval_n=298, decoupled=False, use_theorem2_selection=False
    )

    prio_t2 = post_t2.transform(probs)
    prio_t2_ovr = post_t2_ovr.transform(
        probs, p_worth_override=p_evil, mu_gain_override=mu_evil
    )
    assert np.allclose(prio_t2, prio_t2_ovr, atol=1e-12), "decoupled=False must ignore overrides"

    prio_mu = post_mu.transform(probs)

    mu = probs @ _GAINS
    p = 1.0 - probs[:, 0]
    total_p = float(np.sum(p))
    order = np.lexsort((np.arange(n), -p, -mu))
    mu_s, p_s = mu[order], p[order]
    scale = min(1.0, 298.0 / float(n))
    w_all = 1.0 / np.log2(1.0 + np.arange(n + 1, dtype=np.float64) * scale + 1.0)
    w_cum = np.cumsum(w_all)

    sel_t2 = prio_t2[order] > 0.0
    sel_mu = prio_mu[order] > 0.0
    sc_t2 = post_t2._expected_score(sel_t2, mu_s, p_s, w_all, w_cum, total_p)
    sc_mu = post_mu._expected_score(sel_mu, mu_s, p_s, w_all, w_cum, total_p)
    assert sc_t2 >= sc_mu - 1e-12


def test_vector_calibration_zero_sum_nll_and_cutoff_q_gap() -> None:
    """fit_vector_calibration enforces sum(bias)==0, lowers NLL, and cuts Expected_Q gap >50%."""
    rng = np.random.default_rng(11502)
    n = 1200
    true_y = rng.integers(1, 6, size=n, dtype=np.int64)
    logits = rng.normal(scale=0.8, size=(n, 5))
    logits[np.arange(n), true_y - 1] += 1.1
    # Inject systematic class-level distortion on uncalibrated probs
    logits[:, 0] -= 0.45
    logits[:, 3] += 0.40
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    t_opt, b_opt = fit_vector_calibration(probs, true_y, bias_l2=0.005)
    assert b_opt.shape == (5,)
    assert abs(float(np.sum(b_opt))) < 1e-10

    row_idx = np.arange(n)
    y_idx = true_y - 1
    raw_nll = float(-np.mean(np.log(np.clip(probs[row_idx, y_idx], 1e-12, 1.0))))
    cal_probs = _apply_temperature_and_bias(probs, t_opt, b_opt)
    vec_nll = float(-np.mean(np.log(np.clip(cal_probs[row_idx, y_idx], 1e-12, 1.0))))
    assert vec_nll < raw_nll

    # Compare against pure scalar temperature NLL on the skewed predictions
    post_sc = OptimalPriorityPostProcessor(decoupled=False).fit_temperature(probs, true_y)
    sc_probs = _apply_temperature(probs, post_sc.temperature_)
    sc_nll = float(-np.mean(np.log(np.clip(sc_probs[row_idx, y_idx], 1e-12, 1.0))))
    assert vec_nll < sc_nll

    # Verify actual Session 11.5 artifact Q-gap at kept=100%
    cfg = load_config("configs/session11_5.yaml")
    s11_5 = load_session11_5_settings(cfg, config_path="configs/session11_5.yaml")
    art_dir = Path(s11_5["artifacts_s11_5_dir"])
    cutoff_df = pd.read_csv(art_dir / "cutoff_tradeoff.csv")
    row_100 = cutoff_df.loc[np.isclose(cutoff_df["target_kept_frac"], 1.0)].iloc[0]
    q_gap_vec = abs(float(row_100["expected_Q"]) - float(row_100["Q"]))
    assert q_gap_vec < 0.0040, f"Expected |expected_Q - Q| < 0.0040, got {q_gap_vec:.6f}"

    ab_df = pd.read_csv(art_dir / "ablation_2x2.csv")
    es = json.loads((art_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    win_sc = ab_df.loc[
        (ab_df["pool_mode"] == es["winning_pool_mode"])
        & (ab_df["strategy"] == es["winning_strategy"])
        & (ab_df["arm"] == "scalar_temp_theorem2")
    ].iloc[0]
    assert q_gap_vec < 0.50 * float(win_sc["abs_q_gap_at_100"])


def test_session11_5_offline_laptop_evaluate_reproduces_live_sha256_zero_leakage() -> None:
    """Offline laptop evaluate reproduces exact SHA-256 of live submissions with zero leakage and 0 LLMs."""
    cfg = load_config("configs/session11_5.yaml")
    s11_5 = load_session11_5_settings(cfg, config_path="configs/session11_5.yaml")
    art_dir = Path(s11_5["artifacts_s11_5_dir"])

    es = json.loads((art_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert es["gate_passed"] is True
    assert es["finalized_submissions"] is True
    assert es["calibration_source"] == "nested_oof_raw"
    assert es["calibration_mode"] == "vector_temp_bias"
    assert es["use_theorem2_selection"] is True
    assert es["inner_oof_temp_used"] is True
    assert es["decoupled"] is False
    assert es["override_decoupled"] is False
    assert es["delta_oof"] == 0.0
    assert abs(float(sum(es["class_bias"]))) < 1e-10
    assert all("llm_" not in str(m["name"]).lower() for m in es["admitted_models"])

    prim_path = Path(s11_5["primary_sub_path"])
    hedge_path = Path(s11_5["hedge_sub_path"])
    assert prim_path.exists() and hedge_path.exists()
    sha_prim_before = _sha256(prim_path)
    sha_hedge_before = _sha256(hedge_path)

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(cfg.project_root / "main.py"),
            "--mode",
            "evaluate",
            "--config",
            "configs/session11_5.yaml",
            "--profile",
            "laptop",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "calibration_mode=vector_temp_bias" in proc.stdout
    assert "theorem2=True" in proc.stdout
    assert "gate_passed=True" in proc.stdout
    assert _sha256(prim_path) == sha_prim_before
    assert _sha256(hedge_path) == sha_hedge_before

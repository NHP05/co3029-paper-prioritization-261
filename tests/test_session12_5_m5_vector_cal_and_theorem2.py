"""Method-5 / Session 12.5 tests: Vector Calibration zero-leakage, Prob-Derived Theorem-2, Q-gap & offline parity."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.optimization.caruana_ensemble import _fit_calibration_inner_oof
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature_and_bias,
    compute_cutoff_tradeoff_curve,
    fit_vector_calibration,
)
from src.utils.config import load_config


def test_vector_temp_bias_inner_oof_zero_leakage_and_sum_zero() -> None:
    """Verify fit_vector_calibration enforces sum(b)=0 and validation-label perturbation invariance."""
    rng = np.random.default_rng(1251)
    n_tot = 240
    logits = rng.normal(0.0, 1.2, size=(n_tot, 5))
    logits[:, 0] += 0.45
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    y_all = rng.choice(np.array([1, 2, 3, 4, 5], dtype=np.int64), size=n_tot, p=[0.40, 0.25, 0.15, 0.12, 0.08])

    tr_idx = np.arange(0, 180, dtype=np.int64)
    va_idx = np.arange(180, n_tot, dtype=np.int64)

    t1, b1, l2_1 = _fit_calibration_inner_oof(
        probs[tr_idx],
        y_all[tr_idx],
        calibration_mode="vector_temp_bias",
        bias_l2_grid=(0.001, 0.005, 0.02),
        seed=42,
    )
    # Perturb outer validation labels arbitrarily -> inner-OOF fit must remain bit-identical
    y_perm = y_all.copy()
    y_perm[va_idx] = 6 - y_perm[va_idx]
    t2, b2, l2_2 = _fit_calibration_inner_oof(
        probs[tr_idx],
        y_perm[tr_idx],
        calibration_mode="vector_temp_bias",
        bias_l2_grid=(0.001, 0.005, 0.02),
        seed=42,
    )

    assert abs(float(np.sum(b1))) < 1e-10
    assert l2_1 == l2_2
    assert abs(t1 - t2) < 1e-12
    assert np.allclose(b1, b2, atol=1e-12)

    cal_va = _apply_temperature_and_bias(probs[va_idx], t1, b1)
    assert np.allclose(np.sum(cal_va, axis=1), 1.0, atol=1e-9)

    t_dir, b_dir = fit_vector_calibration(probs[tr_idx], y_all[tr_idx], bias_l2=0.005)
    assert 0.25 <= t_dir <= 4.0
    assert abs(float(np.sum(b_dir))) < 1e-10


def test_decoupled_false_theorem2_true_preserves_prob_derived_and_matches_or_beats_mu_prefix() -> None:
    """Verify decoupled=False + use_theorem2_selection=True ignores overrides and >= mu-prefix expected score."""
    rng = np.random.default_rng(1252)
    probs = rng.dirichlet([1.3, 1.0, 0.8, 0.6, 0.5], size=298)
    fake_p_ovr = rng.uniform(0.0, 1.0, size=298)
    fake_mu_ovr = rng.uniform(0.0, 1.0, size=298)

    post_t2 = OptimalPriorityPostProcessor(decoupled=False, use_theorem2_selection=True, q_weight_kappa=1.02)
    post_t2_ovr = OptimalPriorityPostProcessor(decoupled=False, use_theorem2_selection=True, q_weight_kappa=1.02)
    post_mu = OptimalPriorityPostProcessor(decoupled=False, use_theorem2_selection=False, q_weight_kappa=1.02)

    prio_t2 = post_t2.transform(probs)
    prio_t2_ovr = post_t2_ovr.transform(probs, p_worth_override=fake_p_ovr, mu_gain_override=fake_mu_ovr)
    prio_mu = post_mu.transform(probs)

    # Strict prob_derived invariant: decoupled=False ignores arbitrary overrides completely
    assert np.allclose(prio_t2, prio_t2_ovr, atol=1e-12)

    # Expected score of Theorem-2 selection >= exact mu-prefix optimum
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    mu = probs @ gains
    p = np.clip(1.0 - probs[:, 0], 0.0, 1.0)
    total_p = float(np.sum(p))
    w_all = 1.0 / np.log2(np.arange(1, 299, dtype=np.float64) + 1.0)

    def _exp_score(prios: np.ndarray) -> float:
        sel = prios > 0.0
        idx = np.flatnonzero(sel)
        idx = idx[np.argsort(-mu[idx], kind="mergesort")]
        m = len(idx)
        q_hat = float(np.dot(w_all[:m], mu[idx]) / np.sum(w_all[:m]))
        r_hat = float(np.sum(p[idx]) / total_p)
        return float(post_t2._score_from_qr(q_hat, r_hat))

    assert _exp_score(prio_t2) >= _exp_score(prio_mu) - 1e-12


def test_session12_5_m5_cutoff_tradeoff_exp_actual_q_gap_under_threshold() -> None:
    """Verify Session 12.5 vector calibration drives |expected_Q - actual_Q| at kept=100% below 0.0025."""
    cfg = load_config("configs/session12_5_m5.yaml")
    cut_path = cfg.project_root / "artifacts" / "session12_5_m5" / "cutoff_tradeoff.csv"
    assert cut_path.exists(), f"Missing {cut_path}"
    df = pd.read_csv(cut_path)
    row_100 = df.loc[df["target_kept_frac"].idxmax()]
    gap = abs(float(row_100["expected_Q"]) - float(row_100["Q"]))
    assert gap < 0.0025, f"|expected_Q - actual_Q| at kept=100% = {gap:.6f} >= 0.0025"


def test_session12_5_m5_offline_laptop_parity_without_llmmodels(tmp_path: Path) -> None:
    """Verify HF_HUB_OFFLINE=1 + missing external llmmodels dir reproduces archived S12.5 SHA-256 checksums."""
    cfg = load_config("configs/session12_5_m5.yaml")
    root = cfg.project_root
    prim_arch = root / "submissions" / "archive" / "session12_5_primary_066117.csv"
    hedge_arch = root / "submissions" / "archive" / "session12_5_hedge_066293.csv"
    assert prim_arch.exists() and hedge_arch.exists()

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["EXTERNAL_LLM_DIR"] = str(tmp_path / "nonexistent_llmmodels")

    out_eval = tmp_path / "s12_5_eval"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.optimization.caruana_ensemble",
            "--config",
            "configs/session12_5_m5.yaml",
            "--eval-only",
            "--out-dir",
            str(out_eval),
            "--profile",
            "laptop",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "Gate M5-12.5" in proc.stdout
    assert _sha256(out_eval / "candidate_submission.csv") == _sha256(prim_arch)
    assert _sha256(out_eval / "candidate_submission_hedge.csv") == _sha256(hedge_arch)

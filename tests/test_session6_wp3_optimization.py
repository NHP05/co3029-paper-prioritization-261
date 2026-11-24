"""Unit and contract tests for Session 6 WP3 blending, rank calibration, and optimization artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.optimization.blending import (
    DirichletSimplexBlender,
    RankCalibratedBlender,
    evaluate_layer2_ensemble,
    evaluate_nested_meta_cv,
)
from src.utils.config import load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets


@dataclass
class _DummyResult:
    name: str
    family: str
    oof_probs_l1: np.ndarray
    oof_p_worth_l1: np.ndarray
    oof_mu_gain_l1: np.ndarray
    oof_probs_l2: np.ndarray
    oof_p_worth_l2: np.ndarray
    oof_mu_gain_l2: np.ndarray


def _make_synthetic_models(n: int = 630, seed: int = 101):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    latent = 1.4 * x1 + 1.1 * x2
    y_true = np.clip(np.digitize(latent, [-1.0, -0.2, 0.5, 1.2]) + 1, 1, 5).astype(np.int64)
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)

    def _mk(sig: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits = np.column_stack([-0.9 * sig, -0.3 * sig, np.zeros(n), 0.35 * sig, 0.85 * sig]) * scale
        logits -= logits.max(axis=1, keepdims=True)
        p5 = np.exp(logits)
        p5 /= p5.sum(axis=1, keepdims=True)
        return p5, np.clip(1.0 - p5[:, 0], 1e-4, 1.0 - 1e-4), np.clip(p5 @ gains, 0.0, 1.0)

    p1, pw1, mu1 = _mk(x1 + 0.3 * rng.normal(size=n), scale=1.3)
    p2, pw2, mu2 = _mk(x2 + 0.3 * rng.normal(size=n), scale=0.8)
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    fzm = np.zeros(n, dtype=bool)
    m1 = _DummyResult("m1", "f1", p1, pw1, mu1, p1, pw1, mu1)
    m2 = _DummyResult("m2", "f2", p2, pw2, mu2, p2, pw2, mu2)
    return ids, y_true, fzm, [m1, m2]


def test_direct_dcg_surrogate_and_rank_calibrated_blend() -> None:
    """Verify direct_dcg_surrogate mu_loss, RankCalibratedBlender, allowed_strategies, and force_decoupled."""
    ids, y_true, fzm, models = _make_synthetic_models(n=630, seed=77)
    blender = DirichletSimplexBlender(reg_lambda=0.012)
    wp, wmu = blender.fit_decoupled_channel_weights(
        [m.oof_p_worth_l1 for m in models],
        [m.oof_mu_gain_l1 for m in models],
        y_true,
        mu_loss="direct_dcg_surrogate",
    )
    assert wp.shape == (2,) and wmu.shape == (2,)
    assert np.isclose(wp.sum(), 1.0) and np.isclose(wmu.sum(), 1.0)
    assert np.all(wp >= 0.0) and np.all(wmu >= 0.0)

    meta = evaluate_nested_meta_cv(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=models,
        reg_lambda=0.012,
        n_meta_folds=3,
        n_trials=15,
        seed=42,
        mu_loss="direct_dcg_surrogate",
        strict_nested_calibration=True,
        allowed_strategies=["rank_calibrated_blend"],
        force_decoupled=False,
    )
    assert meta["calibration_source"] == "nested_oof_raw"
    assert meta["meta_strategy"] == "rank_calibrated_blend"
    assert meta["winning_channel_mode"] == "prob_derived"
    assert isinstance(meta["rank_blender"], RankCalibratedBlender)
    assert set(meta["meta_strategy_comparison"].keys()) == {"rank_calibrated_blend"}

    l2 = evaluate_layer2_ensemble(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=models,
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=meta["use_overrides"],
        n_trials=15,
        seed=42,
        postprocessor=meta["post_primary"],
        meta_strategy=meta["meta_strategy"],
        rank_blender=meta["rank_blender"],
    )
    assert 0.5 < l2["mean_298"] < 1.0


def test_session6_wp3_artifacts_and_anti_drift_contracts() -> None:
    """Verify all Session 6 WP3 audit artifacts, calibration_source, and Anti-Drift Gate bounds."""
    cfg = load_config("configs/session6.yaml")
    s6_dir = cfg.project_root / "artifacts" / "session6"
    req = (
        "ensemble_summary.json",
        "optimization_log.json",
        "leaderboard_session6.csv",
        "correlation_matrix_mu.csv",
        "correlation_matrix_mu_spearman.csv",
        "correlation_matrix_p.csv",
        "correlation_matrix_p_spearman.csv",
        "prior_shift_audit.csv",
        "calibration_curve.csv",
        "cutoff_tradeoff.csv",
        "oof_error_analysis.csv",
        "oof_and_test_predictions.npz",
    )
    for fn in req:
        p = s6_dir / fn
        assert p.exists(), f"Missing Session 6 WP3 artifact: {p}"

    es = json.loads((s6_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert es["calibration_source"] == "nested_oof_raw"
    assert es["strict_nested_calibration"] is True
    assert float(es["nested_primary"]["mean_298"]) > 0.620
    assert float(es["layer2_ensemble"]["mean_298"]) > 0.615

    for key in ("anti_drift_primary", "anti_drift_hedge"):
        ad = es[key]
        assert ad["passed"] is True
        assert 52.0 <= float(ad["test_kept_pct"]) <= 62.0
        assert float(ad["venue_kept_pct"]["lpnmr"]) < 99.0
        assert float(ad["auth_missing_1_kept_rate"]) < float(ad["auth_missing_0_kept_rate"])
        assert float(ad["auth_missing_1_mean_prio"]) < 2.80

    # Hedge must be strictly tighter than Primary
    assert float(es["anti_drift_hedge"]["test_kept_pct"]) < float(es["anti_drift_primary"]["test_kept_pct"])

    lb = pd.read_csv(s6_dir / "leaderboard_session6.csv")
    assert len(lb) == 22

    # Check raw data immutability & archived S4 submissions untouched
    _, test_raw, _ = load_raw_datasets(cfg)
    test_clean = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    assert len(test_clean) == 596
    for arch in ("session4_primary_064299.csv", "session4_hedge_064702.csv"):
        ap = cfg.submissions_dir / "archive" / arch
        assert ap.exists() and len(pd.read_csv(ap)) == 596

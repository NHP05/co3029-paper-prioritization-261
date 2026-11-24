"""Tests for strict nested OOF calibration (no in-sample fitting) and risk-averse cutoff."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from src.optimization.blending import LogitSpaceStacker, evaluate_nested_meta_cv
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    fit_risk_averse_cutoff,
)


@dataclass
class _DummyModelResult:
    name: str
    family: str
    oof_probs_l1: np.ndarray
    oof_p_worth_l1: np.ndarray
    oof_mu_gain_l1: np.ndarray
    oof_probs_l2: np.ndarray
    oof_p_worth_l2: np.ndarray
    oof_mu_gain_l2: np.ndarray


def _make_synthetic_ensemble_inputs(
    n: int = 660, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[_DummyModelResult]]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=1.3, size=(n, 5))
    logits[:, 0] += 0.30
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs1 = exp_l / exp_l.sum(axis=1, keepdims=True)
    y_true = np.array([rng.choice([1, 2, 3, 4, 5], p=p) for p in probs1], dtype=np.int64)

    # Make raw probs slightly overconfident and second model noisy
    overconf = np.exp((logits * 1.8) - np.max(logits * 1.8, axis=1, keepdims=True))
    probs1_raw = overconf / overconf.sum(axis=1, keepdims=True)
    probs2_raw = np.clip(
        probs1_raw * 0.75 + rng.uniform(0.01, 0.08, size=probs1_raw.shape),
        1e-5,
        1.0,
    )
    probs2_raw /= probs2_raw.sum(axis=1, keepdims=True)

    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    m1 = _DummyModelResult(
        "m1",
        "f1",
        probs1_raw,
        1.0 - probs1_raw[:, 0],
        probs1_raw @ gains,
        probs1_raw,
        1.0 - probs1_raw[:, 0],
        probs1_raw @ gains,
    )
    m2 = _DummyModelResult(
        "m2",
        "f2",
        probs2_raw,
        1.0 - probs2_raw[:, 0],
        probs2_raw @ gains,
        probs2_raw,
        1.0 - probs2_raw[:, 0],
        probs2_raw @ gains,
    )
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    fzm = np.zeros(n, dtype=bool)
    return ids, y_true, fzm, [m1, m2]


def test_calibration_source_is_nested_oof_raw_and_invariant_to_insample_full_raw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """strict_nested_calibration=True fits calibration on nested OOF raw, invariant to full_*_raw."""
    ids, y_true, fzm, models = _make_synthetic_ensemble_inputs(n=660, seed=17)
    n_total = len(y_true)

    # Force LogitSpaceStacker / meta_hybrid_50_50 selection by verifying baseline vs perturbed full-fit
    orig_fit = LogitSpaceStacker.fit
    orig_predict = LogitSpaceStacker.predict

    def _run_with_full_perturbation(
        *, strict_nested: bool, perturb_full: bool
    ) -> dict:
        def _patched_fit(self: LogitSpaceStacker, probs_list, p_list, mu_list, y_arr):
            self._is_full_fit_test = len(y_arr) == n_total
            return orig_fit(self, probs_list, p_list, mu_list, y_arr)

        def _patched_predict(self: LogitSpaceStacker, probs_list, p_list, mu_list):
            p5, pw, mu = orig_predict(self, probs_list, p_list, mu_list)
            if perturb_full and getattr(self, "_is_full_fit_test", False):
                # Extreme in-sample overconfidence + shift on full fit only
                sharp = np.power(np.clip(p5, 1e-6, 1.0), 3.0)
                sharp /= np.sum(sharp, axis=1, keepdims=True)
                pw_pert = np.clip(pw * 0.4 + 0.5, 1e-5, 1.0 - 1e-5)
                mu_pert = np.clip(mu * 0.4 + 0.45, 0.0, 1.0)
                return sharp, pw_pert, mu_pert
            return p5, pw, mu

        monkeypatch.setattr(LogitSpaceStacker, "fit", _patched_fit)
        monkeypatch.setattr(LogitSpaceStacker, "predict", _patched_predict)

        # Ensure meta_strategy != l1_simplex by patching _select or checking regardless:
        # even if l1_simplex wins, let's check both normal & forced non-l1 path
        return evaluate_nested_meta_cv(
            ids_ge=ids,
            y_ge=y_true,
            force_zero_ge=fzm,
            results=models,
            n_meta_folds=3,
            n_trials=10,
            seed=42,
            try_logit_stacking=True,
            strict_nested_calibration=strict_nested,
        )

    # First verify default returns calibration_source == "nested_oof_raw"
    res_clean = _run_with_full_perturbation(strict_nested=True, perturb_full=False)
    assert res_clean["calibration_source"] == "nested_oof_raw"
    assert res_clean["strict_nested_calibration"] is True

    # Now guarantee full_fit path exercises LogitSpaceStacker by making l2 beat l1 on nested CV:
    # Craft 2 complementary models where LogitSpaceStacker beats simplex
    rng = np.random.default_rng(99)
    n = 660
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    latent = 1.6 * x1 - 1.4 * x2
    y_craft = np.clip(np.digitize(latent, [-1.0, -0.2, 0.5, 1.2]) + 1, 1, 5).astype(np.int64)
    # Model A only sees x1, Model B only sees x2 (noisy probs, strong signal in logits)
    p_a = np.column_stack([
        np.exp(-0.8 * x1), np.exp(-0.3 * x1), np.ones(n), np.exp(0.3 * x1), np.exp(0.8 * x1)
    ])
    p_a /= p_a.sum(axis=1, keepdims=True)
    p_b = np.column_stack([
        np.exp(0.8 * x2), np.exp(0.3 * x2), np.ones(n), np.exp(-0.3 * x2), np.exp(-0.8 * x2)
    ])
    p_b /= p_b.sum(axis=1, keepdims=True)
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    ids_c = np.arange(2000, 2000 + n, dtype=np.int64)
    fzm_c = np.zeros(n, dtype=bool)
    models_c = [
        _DummyModelResult("a", "fa", p_a, 1.0 - p_a[:, 0], p_a @ gains, p_a, 1.0 - p_a[:, 0], p_a @ gains),
        _DummyModelResult("b", "fb", p_b, 1.0 - p_b[:, 0], p_b @ gains, p_b, 1.0 - p_b[:, 0], p_b @ gains),
    ]

    def _run_craft(*, strict_nested: bool, perturb_full: bool) -> dict:
        def _patched_fit(self: LogitSpaceStacker, probs_list, p_list, mu_list, y_arr):
            self._is_full_fit_test = len(y_arr) == n
            return orig_fit(self, probs_list, p_list, mu_list, y_arr)

        def _patched_predict(self: LogitSpaceStacker, probs_list, p_list, mu_list):
            p5, pw, mu = orig_predict(self, probs_list, p_list, mu_list)
            if perturb_full and getattr(self, "_is_full_fit_test", False):
                sharp = np.power(np.clip(p5, 1e-6, 1.0), 4.0)
                sharp /= np.sum(sharp, axis=1, keepdims=True)
                pw_pert = np.clip(pw * 0.3 + 0.6, 1e-5, 1.0 - 1e-5)
                mu_pert = np.clip(mu * 0.3 + 0.5, 0.0, 1.0)
                return sharp, pw_pert, mu_pert
            return p5, pw, mu

        monkeypatch.setattr(LogitSpaceStacker, "fit", _patched_fit)
        monkeypatch.setattr(LogitSpaceStacker, "predict", _patched_predict)
        return evaluate_nested_meta_cv(
            ids_ge=ids_c,
            y_ge=y_craft,
            force_zero_ge=fzm_c,
            results=models_c,
            n_meta_folds=3,
            n_trials=15,
            seed=42,
            try_logit_stacking=True,
            strict_nested_calibration=strict_nested,
        )

    strict_base = _run_craft(strict_nested=True, perturb_full=False)
    strict_pert = _run_craft(strict_nested=True, perturb_full=True)
    insample_base = _run_craft(strict_nested=False, perturb_full=False)
    insample_pert = _run_craft(strict_nested=False, perturb_full=True)

    assert strict_base["meta_strategy"] != "l1_simplex"
    assert strict_base["calibration_source"] == "nested_oof_raw"
    assert insample_base["calibration_source"] == "in_sample_full_raw"

    # Full-fit OOF probs WERE altered in strict_pert, proving perturbation took effect
    assert not np.allclose(
        strict_base["predictions"]["full_oof_probs_raw"],
        strict_pert["predictions"]["full_oof_probs_raw"],
    )

    # Strict nested calibration is 100% invariant to full_oof_*_raw perturbation
    assert strict_base["temperature"] == pytest.approx(strict_pert["temperature"], abs=1e-12)
    assert strict_base["platt_p"]["a"] == pytest.approx(strict_pert["platt_p"]["a"], abs=1e-12)
    assert strict_base["platt_p"]["b"] == pytest.approx(strict_pert["platt_p"]["b"], abs=1e-12)
    assert strict_base["affine_mu"]["a"] == pytest.approx(strict_pert["affine_mu"]["a"], abs=1e-12)
    assert strict_base["affine_mu"]["b"] == pytest.approx(strict_pert["affine_mu"]["b"], abs=1e-12)

    # By contrast, legacy in_sample_full_raw calibration changes when full_oof_*_raw changes
    assert (
        abs(insample_base["temperature"] - insample_pert["temperature"]) > 1e-2
        or abs(insample_base["platt_p"]["a"] - insample_pert["platt_p"]["a"]) > 1e-2
        or abs(insample_base["affine_mu"]["b"] - insample_pert["affine_mu"]["b"]) > 1e-2
    )


def test_risk_averse_postprocessor_backward_parity_and_conservatism() -> None:
    """Default (1.0, 1.0) preserves exact parity; (1.1, 0.9) reduces kept fraction."""
    rng = np.random.default_rng(2026)
    n = 596
    logits = rng.normal(scale=1.1, size=(n, 5))
    logits[:, 0] += 0.9
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    p_ovr = np.clip(1.0 - probs[:, 0], 1e-4, 1.0 - 1e-4)
    mu_ovr = np.clip(probs @ gains, 0.0, 1.0)

    for decoupled in (True, False):
        post_default = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=decoupled)
        post_explicit_one = OptimalPriorityPostProcessor(
            target_eval_n=298, decoupled=decoupled, q_weight_kappa=1.0, gamma_scale=1.0
        )
        prios_default = post_default.transform(
            probs, p_worth_override=p_ovr if decoupled else None, mu_gain_override=mu_ovr if decoupled else None
        )
        prios_one = post_explicit_one.transform(
            probs, p_worth_override=p_ovr if decoupled else None, mu_gain_override=mu_ovr if decoupled else None
        )
        assert np.allclose(prios_default, prios_one, atol=1e-12, rtol=0.0)

        post_cons = OptimalPriorityPostProcessor(
            target_eval_n=298, decoupled=decoupled, q_weight_kappa=1.1, gamma_scale=0.9
        )
        prios_cons = post_cons.transform(
            probs, p_worth_override=p_ovr if decoupled else None, mu_gain_override=mu_ovr if decoupled else None
        )
        kept_default = float(np.mean(prios_default > 0.0))
        kept_cons = float(np.mean(prios_cons > 0.0))
        assert kept_cons < kept_default


def test_fit_risk_averse_cutoff_and_evaluate_nested_integration() -> None:
    """fit_risk_averse_cutoff enforces mean_298 > & p10_298 >= gate and integrates with evaluate_nested_meta_cv."""
    ids, y_true, fzm, models = _make_synthetic_ensemble_inputs(n=640, seed=55)
    probs_raw = models[0].oof_probs_l1
    p_ovr = models[0].oof_p_worth_l1
    mu_ovr = models[0].oof_mu_gain_l1

    audit = fit_risk_averse_cutoff(
        ids_ge=ids,
        y_ge=y_true,
        oof_probs_raw=probs_raw,
        p_worth_override=p_ovr,
        mu_gain_override=mu_ovr,
        force_zero_mask=fzm,
        decoupled=True,
        kappa_grid=(0.95, 1.0, 1.15),
        gamma_scale_grid=(0.90, 1.0, 1.10),
        n_meta_folds=3,
        n_trials=15,
        seed=42,
    )
    assert "q_weight_kappa" in audit and "gamma_scale" in audit
    assert "accepted" in audit and "baseline_stats" in audit and "best_stats" in audit
    assert len(audit["candidates"]) == 9
    if audit["accepted"]:
        assert audit["best_stats"]["mean_298"] > audit["baseline_stats"]["mean_298"]
        assert audit["best_stats"]["p10_298"] >= audit["baseline_stats"]["p10_298"] - 1e-12
    else:
        assert audit["q_weight_kappa"] == 1.0
        assert audit["gamma_scale"] == 1.0

    meta = evaluate_nested_meta_cv(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=models,
        n_meta_folds=3,
        n_trials=12,
        seed=42,
        optimize_risk_aversion=True,
        q_weight_kappa_grid=(1.0, 1.10),
        gamma_scale_grid=(0.90, 1.0),
    )
    assert meta["optimize_risk_aversion"] is True
    assert meta["calibration_source"] == "nested_oof_raw"
    assert meta["post_primary"].q_weight_kappa == pytest.approx(meta["q_weight_kappa"])
    assert meta["post_primary"].gamma_scale == pytest.approx(meta["gamma_scale"])

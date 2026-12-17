"""Tests for post-processing calibration (Platt + affine + logit-T fallback), Pure mu-prefix Hedge mode, prior shift audit, blending, and Session 3 sparse blocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.metrics import log_loss

from src.models.sparse_linear import (
    build_session3_sparse_matrices,
    build_weighted_sparse_blocks,
)
from src.optimization.blending import evaluate_layer2_ensemble, evaluate_nested_meta_cv
from src.optimization.postprocess import (
    OptimalPriorityPostProcessor,
    _apply_temperature,
    compute_train_test_prior_shift_audit,
)
from src.utils.config import load_config


def _make_synthetic_probs_and_labels(n: int = 800, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=1.5, size=(n, 5))
    logits[:, 0] += 0.35
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs_true = exp_l / exp_l.sum(axis=1, keepdims=True)
    y_true = np.array([rng.choice([1, 2, 3, 4, 5], p=p) for p in probs_true], dtype=np.int64)
    # Overconfident uncalibrated probs (effective T=2.2 needed)
    overconf = np.exp((logits * 2.2) - np.max(logits * 2.2, axis=1, keepdims=True))
    probs_raw = overconf / overconf.sum(axis=1, keepdims=True)
    return probs_raw, y_true


def test_fit_calibration_recovers_p_worth_and_mu_gain() -> None:
    """fit_calibration must fix severely shifted/flattened p_worth and scaled mu_gain."""
    probs_raw, y_true = _make_synthetic_probs_and_labels(n=900, seed=11)
    y_worth = (y_true > 1).astype(np.int64)
    g_true = (y_true.astype(np.float64) - 1.0) / 4.0

    # Base calibrated signal
    post_base = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    post_base.fit_temperature(probs_raw, y_true)
    probs_cal = _apply_temperature(probs_raw, post_base.temperature_)
    p_good = np.clip(1.0 - probs_cal[:, 0], 1e-4, 1.0 - 1e-4)
    mu_good = probs_cal @ np.array([0.0, 0.25, 0.50, 0.75, 1.0])

    # Severely uncalibrated p_ovr: flattened + positive bias shift (+0.25)
    p_bad = np.clip(0.55 * p_good + 0.25, 1e-4, 1.0 - 1e-4)
    # Severely uncalibrated mu_ovr: compressed and shifted (recoverable within bounds a in [0.25,3], b in [-0.5,0.5])
    mu_bad = np.clip(0.45 * mu_good + 0.02, 0.0, 1.0)

    ll_before = log_loss(y_worth, p_bad)
    mse_before = float(np.mean((mu_bad - g_true) ** 2))
    mse_good = float(np.mean((mu_good - g_true) ** 2))

    post = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    post.fit_calibration(
        probs_raw,
        y_true,
        p_worth_override=p_bad,
        mu_gain_override=mu_bad,
    )

    assert post.has_p_calibration_ is True
    assert post.has_mu_calibration_ is True
    assert post.temperature_ == pytest.approx(post.temperature_probs_, abs=1e-12)
    assert 0.15 <= post.platt_a_p_ <= 6.0
    assert -3.0 <= post.platt_b_p_ <= 3.0
    assert 0.25 <= post.affine_a_mu_ <= 3.0
    assert -0.5 <= post.affine_b_mu_ <= 0.5

    p_cal = post.calibrate_p_worth(p_bad)
    mu_cal = post.calibrate_mu_gain(mu_bad)
    ll_after = log_loss(y_worth, p_cal)
    mse_after = float(np.mean((mu_cal - g_true) ** 2))

    assert ll_after < ll_before - 0.05
    assert mse_after < mse_before - 0.02
    assert mse_after <= mse_good + 1e-3

    # Strict monotonicity of positive-slope affine mu scaling (Theorem 1 ranking preserved)
    order = np.argsort(mu_bad)
    assert np.all(np.diff(mu_cal[order]) >= -1e-12)


def test_decoupled_transform_never_bypasses_calibration_with_fit_temperature_only() -> None:
    """When only fit_temperature is called, transform(..., p_worth_override=...) applies logit-T fallback."""
    probs_raw, y_true = _make_synthetic_probs_and_labels(n=600, seed=19)
    post = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    post.fit_temperature(probs_raw, y_true)
    assert post.has_p_calibration_ is False
    assert post.temperature_ > 1.3  # raw probs were overconfident by 2.2x

    # Extreme p_ovr that would cause over-selection if uncalibrated
    p_ovr = np.full(len(y_true), 0.92, dtype=np.float64)
    p_ovr[:120] = 0.20

    # Manually compute logit-temperature fallback expected p_worth
    p_fallback = np.asarray(
        expit(logit(np.clip(p_ovr, 1e-6, 1.0 - 1e-6)) / post.temperature_),
        dtype=np.float64,
    )
    assert np.allclose(post.calibrate_p_worth(p_ovr), p_fallback, atol=1e-12)

    # Confirm transform uses fallback p_fallback (not raw p_ovr)
    post_t1 = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=True)
    post_t1.temperature_ = 1.0
    post_t1.temperature_probs_ = 1.0
    probs_cal = _apply_temperature(probs_raw, post.temperature_)
    prios_via_fallback = post.transform(probs_raw, p_worth_override=p_ovr)
    prios_via_explicit = post_t1.transform(probs_cal, p_worth_override=p_fallback)
    assert np.allclose(prios_via_fallback, prios_via_explicit, atol=1e-12)


def test_hedge_mode_is_pure_mu_prefix_without_theorem2_rescues() -> None:
    """decoupled=False must select a true prefix in descending mu (no high-p/low-mu rescue flips)."""
    rng = np.random.default_rng(123)
    n = 600
    probs = np.zeros((n, 5), dtype=np.float64)
    # Create items where some low-mu items have high p_worth (e.g. high P(y=2), zero P(y=5))
    # which Theorem 2 (U = mu + gamma * p) could rescue, whereas Pure mu-prefix must NOT.
    for i in range(n):
        if i < 200:
            probs[i] = [0.10, 0.05, 0.10, 0.30, 0.45]  # high mu, high p
        elif i < 380:
            probs[i] = [0.05, 0.85, 0.05, 0.03, 0.02]  # low mu (~0.28), very high p=0.95!
        else:
            probs[i] = [0.65, 0.05, 0.05, 0.10, 0.15]  # medium-low mu (~0.2625), low p=0.35
    probs += rng.uniform(0.0, 0.01, size=(n, 5))
    probs /= probs.sum(axis=1, keepdims=True)

    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    post_hedge = OptimalPriorityPostProcessor(target_eval_n=298, decoupled=False)
    post_hedge.temperature_ = 1.0

    # Pass bogus overrides to also verify decoupled=False ignores overrides cleanly
    bogus_p = rng.uniform(0.0, 1.0, size=n)
    bogus_mu = rng.uniform(0.0, 1.0, size=n)
    prios = post_hedge.transform(probs, p_worth_override=bogus_p, mu_gain_override=bogus_mu)
    prios_clean = post_hedge.transform(probs)
    assert np.allclose(prios, prios_clean, atol=1e-12)

    mu = probs @ gains
    kept = prios > 0.0
    rejected = ~kept
    assert np.any(kept) and np.any(rejected)
    # Every kept item must have mu >= max(mu[rejected]) - 1e-12
    assert float(np.min(mu[kept])) >= float(np.max(mu[rejected])) - 1e-12


def test_compute_train_test_prior_shift_audit_schema_and_values() -> None:
    """Verify per-venue + ALL prior shift audit DataFrame schema and exact percentages."""
    train_ge_df = pd.DataFrame(
        {
            "venue": ["cav", "cav", "kr", "lics", "lpnmr", "lpnmr"],
            "Label": [5, 1, 4, 1, 3, 2],
        }
    )
    test_df = pd.DataFrame(
        {
            "venue": ["cav", "kr", "kr", "lics", "lpnmr"],
        }
    )
    oof_p = np.array([0.9, 0.2, 0.8, 0.3, 0.6, 0.7])
    test_p = np.array([0.7, 0.6, 0.4, 0.2, 0.8])
    oof_prios = np.array([8.0, 0.0, 7.0, 0.0, 5.0, 4.0])
    test_prios = np.array([6.0, 5.0, 0.0, 0.0, 7.0])

    audit = compute_train_test_prior_shift_audit(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_p_worth=oof_p,
        test_p_worth=test_p,
        oof_prios=oof_prios,
        test_prios=test_prios,
    )

    expected_cols = [
        "venue",
        "n_oof",
        "oof_true_worth_pct",
        "oof_pred_worth_pct",
        "oof_kept_pct",
        "n_test",
        "test_pred_worth_pct",
        "test_kept_pct",
        "pred_worth_shift_pp",
        "kept_shift_pp",
    ]
    assert list(audit.columns) == expected_cols
    assert list(audit["venue"]) == ["cav", "kr", "lics", "lpnmr", "ALL"]

    cav_row = audit.loc[audit["venue"] == "cav"].iloc[0]
    assert cav_row["n_oof"] == 2
    assert cav_row["oof_true_worth_pct"] == pytest.approx(50.0)
    assert cav_row["oof_pred_worth_pct"] == pytest.approx(55.0)
    assert cav_row["oof_kept_pct"] == pytest.approx(50.0)
    assert cav_row["n_test"] == 1
    assert cav_row["test_pred_worth_pct"] == pytest.approx(70.0)
    assert cav_row["test_kept_pct"] == pytest.approx(100.0)
    assert cav_row["pred_worth_shift_pp"] == pytest.approx(15.0)
    assert cav_row["kept_shift_pp"] == pytest.approx(50.0)

    all_row = audit.loc[audit["venue"] == "ALL"].iloc[0]
    assert all_row["n_oof"] == 6
    assert all_row["n_test"] == 5
    assert all_row["oof_kept_pct"] == pytest.approx(400.0 / 6.0)
    assert all_row["test_kept_pct"] == pytest.approx(60.0)


@dataclass
class _DummyModelResult:
    name: str
    oof_probs_l1: np.ndarray
    oof_p_worth_l1: np.ndarray
    oof_mu_gain_l1: np.ndarray
    oof_probs_l2: np.ndarray
    oof_p_worth_l2: np.ndarray
    oof_mu_gain_l2: np.ndarray


def test_blending_calibration_and_layer2_smoke() -> None:
    """evaluate_nested_meta_cv & evaluate_layer2_ensemble return platt_p, affine_mu, post_primary, binary_logloss."""
    probs_raw, y_true = _make_synthetic_probs_and_labels(n=640, seed=7)
    n = len(y_true)
    ids = np.arange(1000, 1000 + n)
    fzm = np.zeros(n, dtype=bool)

    # Mis-calibrated decoupled override channels (shifted up)
    p_base = np.clip(1.0 - probs_raw[:, 0], 1e-4, 1.0 - 1e-4)
    mu_base = probs_raw @ np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    p_bad = np.clip(0.5 * p_base + 0.25, 1e-4, 1.0 - 1e-4)
    mu_bad = np.clip(0.5 * mu_base + 0.25, 0.0, 1.0)

    m1 = _DummyModelResult("m1", probs_raw, p_bad, mu_bad, probs_raw, p_bad, mu_bad)
    m2 = _DummyModelResult("m2", probs_raw, p_bad, mu_bad, probs_raw, p_bad, mu_bad)

    meta = evaluate_nested_meta_cv(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=[m1, m2],
        n_meta_folds=3,
        n_trials=10,
        seed=42,
    )
    assert "platt_p" in meta and "affine_mu" in meta and "post_primary" in meta
    assert "binary_logloss" in meta["nested_override_decoupled"]
    assert "binary_logloss" in meta["nested_hedge"]
    assert isinstance(meta["post_primary"], OptimalPriorityPostProcessor)

    l2 = evaluate_layer2_ensemble(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=[m1, m2],
        weights_probs=meta["weights_probs_vec"],
        weights_p=meta["weights_p_vec"],
        weights_mu=meta["weights_mu_vec"],
        temperature=meta["temperature"],
        use_overrides=True,
        n_trials=10,
        seed=42,
        postprocessor=meta["post_primary"],
    )
    assert "binary_logloss" in l2
    assert 0.0 < l2["mean_298"] <= 1.0


def test_session3_sparse_blocks_weighted_smoke() -> None:
    """Verify build_weighted_sparse_blocks and build_session3_sparse_matrices with synthetic enrichment."""
    cfg = load_config("configs/session23_ld1.yaml")
    train_df = pd.DataFrame(
        {
            "id": [713, 714, 715, 716],
            "venue": ["cav", "kr", "lics", "lpnmr"],
            "clean_title": [
                "neural verification of safety",
                "knowledge graphs and llm reasoning",
                "lambda calculus and parity games",
                "answer set programming benchmark",
            ],
            "canonical_authors": [["a one"], [], ["b two"], ["c three"]],
            "is_author_missing": [0, 1, 0, 0],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [9001, 9002],
            "venue": ["cav", "kr"],
            "clean_title": ["neurosymbolic verification", "causal knowledge graphs"],
            "canonical_authors": [["a one"], ["d four"]],
            "is_author_missing": [0, 0],
        }
    )
    doi_tr = pd.DataFrame(
        {
            "sub_venue": ["cav_main", "kr_main", "lics_main", "lpnmr_main"],
            "doi_prefix": ["10.1007", "10.24963", "10.1145", "10.1007"],
            "springer_isbn": ["123", "none", "none", "456"],
        }
    )
    doi_te = pd.DataFrame(
        {
            "sub_venue": ["cav_main", "kr_main"],
            "doi_prefix": ["10.1007", "10.24963"],
            "springer_isbn": ["123", "none"],
        }
    )
    enr_df = pd.DataFrame(
        {
            "split": ["train", "train", "train", "train", "test", "test"],
            "row_idx": [0, 1, 2, 3, 0, 1],
            "id": [713, 714, 715, 716, 9001, 9002],
            "abstract": [
                "we verify neural networks using symbolic safety bounds",
                "reasoning over knowledge graphs with language models",
                "bisimulation and parity games on infinite trees",
                "answer set solving for combinatorial benchmarks",
                "neurosymbolic verification for safe neural controllers",
                "causal discovery on enterprise knowledge graphs",
            ],
            "tldr": ["", "", "", "", "", ""],
            "canonical_refs_json": [
                '["DOI:10.1/a", "OA:W1"]',
                '["DOI:10.1/a", "OA:W2"]',
                '["OA:W3"]',
                '["DOI:10.1/b"]',
                '["DOI:10.1/a"]',
                '["OA:W2"]',
            ],
            "topics_json": [
                '["formal verification"]',
                '["knowledge graph"]',
                '["automata theory"]',
                '["logic programming"]',
                '["formal verification"]',
                '["knowledge graph"]',
            ],
            "institutions_json": [
                '["mit"]',
                '["stanford"]',
                '["oxford"]',
                '["tu wien"]',
                '["mit"]',
                '["stanford"]',
            ],
            "recovered_authors_json": ["[]", '["e five"]', "[]", "[]", "[]", "[]"],
            "work_type": ["article"] * 6,
            "has_abstract": [1] * 6,
        }
    )

    x_tr, x_te, meta = build_session3_sparse_matrices(
        train_df, test_df, doi_tr, doi_te, enr_df, cfg=cfg
    )
    assert x_tr.shape[0] == 4
    assert x_te.shape[0] == 2
    assert x_tr.shape[1] == x_te.shape[1] == meta["n_sparse_cols"]
    assert meta["block_dims"]["abstract_tfidf"] > 0
    assert meta["block_dims"]["refs_tfidf"] > 0
    assert meta["block_dims"]["topics_inst"] > 0
    assert np.all(x_tr.data >= 0.0)
    assert np.all(x_te.data >= 0.0)

    # Zeroing out a block via build_weighted_sparse_blocks drops its columns
    b_tr = {"a": x_tr[:, :3], "b": x_tr[:, 3:]}
    b_te = {"a": x_te[:, :3], "b": x_te[:, 3:]}
    w_tr, w_te = build_weighted_sparse_blocks(b_tr, b_te, {"a": 2.0, "b": 0.0})
    assert w_tr.shape == (4, 3)
    assert w_te.shape == (2, 3)

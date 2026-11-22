"""Unit tests for Session 4 blending, zero-leakage learners, and offline laptop cache reuse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.base import ModelResult, save_model_result
from src.optimization.blending import (
    LogitSpaceStacker,
    _select_channel_mode,
    evaluate_nested_meta_cv,
)
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile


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


def _make_synthetic_probs_and_labels(
    n: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=1.3, size=(n, 5))
    logits[:, 0] += 0.25
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    y_true = np.array([rng.choice([1, 2, 3, 4, 5], p=p) for p in probs], dtype=np.int64)
    return probs, y_true


def test_logit_space_stacker_fit_predict() -> None:
    """LogitSpaceStacker fits centered log-prob + logit meta-features and outputs valid predictions."""
    probs1, y_true = _make_synthetic_probs_and_labels(n=360, seed=11)
    rng = np.random.default_rng(17)
    probs2 = np.clip(probs1 * 0.7 + rng.uniform(0.01, 0.08, size=probs1.shape), 1e-5, 1.0)
    probs2 /= probs2.sum(axis=1, keepdims=True)

    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    p_list = [1.0 - probs1[:, 0], 1.0 - probs2[:, 0]]
    mu_list = [probs1 @ gains, probs2 @ gains]

    stacker = LogitSpaceStacker(c_grid=(0.02, 0.05), alpha_grid=(10.0, 50.0), seed=42)
    stacker.fit([probs1, probs2], p_list, mu_list, y_true)
    probs_out, p_out, mu_out = stacker.predict([probs1, probs2], p_list, mu_list)

    assert probs_out.shape == (360, 5)
    assert p_out.shape == (360,)
    assert mu_out.shape == (360,)
    assert np.all(np.isfinite(probs_out))
    assert np.all(np.isfinite(p_out))
    assert np.all(np.isfinite(mu_out))
    assert np.allclose(probs_out.sum(axis=1), 1.0, atol=1e-6)
    assert np.all((p_out >= 0.0) & (p_out <= 1.0))
    assert np.all((mu_out >= 0.0) & (mu_out <= 1.0))


def test_require_both_mean_and_p10_selection_gate() -> None:
    """require_both_mean_and_p10 demands both mean_298 > and p10_298 >= to choose override_decoupled."""
    prob_stats = {"mean_298": 0.6300, "p10_298": 0.6050}
    ovr_higher_mean_lower_p10 = {"mean_298": 0.6310, "p10_298": 0.6040}
    ovr_both_better = {"mean_298": 0.6310, "p10_298": 0.6050}

    assert _select_channel_mode(prob_stats, ovr_higher_mean_lower_p10, False) == "override_decoupled"
    assert _select_channel_mode(prob_stats, ovr_higher_mean_lower_p10, True) == "prob_derived"
    assert _select_channel_mode(prob_stats, ovr_both_better, True) == "override_decoupled"

    probs, y_true = _make_synthetic_probs_and_labels(n=620, seed=23)
    ids = np.arange(1000, 1000 + len(y_true))
    fzm = np.zeros(len(y_true), dtype=bool)
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    p_base = 1.0 - probs[:, 0]
    mu_base = probs @ gains

    m1 = _DummyModelResult("m1", "f1", probs, p_base, mu_base, probs, p_base, mu_base)
    m2 = _DummyModelResult("m2", "f2", probs, p_base, mu_base, probs, p_base, mu_base)
    meta = evaluate_nested_meta_cv(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=[m1, m2],
        n_meta_folds=3,
        n_trials=10,
        seed=42,
        require_both_mean_and_p10=True,
    )
    assert meta["winning_channel_mode"] in {"prob_derived", "override_decoupled"}


def test_graph_lp_v2_4layer_zero_leakage() -> None:
    """Perturbing outer validation labels must have 0.0 effect on graph_lp_v2_4layer val & test probs."""
    from scipy.sparse import csr_matrix
    from src.models.graph_lp_model import _combine_4layer_transition, _propagate_fold_list, _row_norm

    rng = np.random.default_rng(99)
    n_train, n_test = 120, 30
    n_total = n_train + n_test

    def _rand_graph() -> csr_matrix:
        m = (rng.uniform(0.0, 1.0, size=(n_total, n_total)) > 0.88).astype(np.float64)
        m = 0.5 * (m + m.T)
        return _row_norm(csr_matrix(m))

    layers = {
        "A_cite": _rand_graph(),
        "A_specter": _rand_graph(),
        "A_coauth": _rand_graph(),
        "A_block": _rand_graph(),
    }
    A_comb = _combine_4layer_transition(layers, 0.35, 0.30, 0.20, 0.15)

    tr_idx = np.arange(0, 90, dtype=np.int64)
    va_idx = np.arange(90, 120, dtype=np.int64)
    w_tr = np.ones(len(tr_idx), dtype=np.float64)

    y_orig = rng.integers(1, 6, size=n_train, dtype=np.int64)
    y_pert = y_orig.copy()
    y_pert[va_idx] = 6 - y_pert[va_idx]

    _, va_p1, te_p1 = _propagate_fold_list(
        A_comb, [(tr_idx, va_idx, w_tr)], y_orig, n_train, n_test, alpha=0.65, n_iters=10
    )
    _, va_p2, te_p2 = _propagate_fold_list(
        A_comb, [(tr_idx, va_idx, w_tr)], y_pert, n_train, n_test, alpha=0.65, n_iters=10
    )

    assert np.all(np.isfinite(va_p1[0])) and np.all(np.isfinite(te_p1[0]))
    assert np.allclose(va_p1[0], va_p2[0], atol=1e-12, rtol=0.0)
    assert np.allclose(te_p1[0], te_p2[0], atol=1e-12, rtol=0.0)


def test_embedding_learners_fold_centering_zero_leakage() -> None:
    """Fold centering mu_sp must depend strictly on tr_idx, with zero leakage from va_idx or test."""
    from src.models.embedding_learners import _build_fold_embedding_matrices

    rng = np.random.default_rng(7)
    n_tr, n_te = 80, 20

    def _make_ctx(sp_va_shift: float, sp_te_shift: float) -> dict:
        sp_tr = rng.normal(size=(n_tr, 16)).astype(np.float32)
        sp_tr[60:] += np.float32(sp_va_shift)
        sp_te = (rng.normal(size=(n_te, 16)) + sp_te_shift).astype(np.float32)
        bge_tr = rng.normal(size=(n_tr, 12)).astype(np.float32)
        bge_te = rng.normal(size=(n_te, 12)).astype(np.float32)
        sci_tr = rng.normal(size=(n_tr, 8)).astype(np.float32)
        sci_te = rng.normal(size=(n_te, 8)).astype(np.float32)
        cit_tr = rng.normal(size=(n_tr, 6)).astype(np.float32)
        cit_te = rng.normal(size=(n_te, 6)).astype(np.float32)
        cat_tr = pd.DataFrame(
            {
                "venue": ["cav"] * 40 + ["lics"] * 40,
                "sub_venue": ["cav_main"] * 40 + ["lics_main"] * 40,
                "doi_prefix": ["10.1007"] * 80,
                "is_author_missing": ["0"] * 80,
            }
        )
        cat_te = pd.DataFrame(
            {
                "venue": ["cav"] * 10 + ["lics"] * 10,
                "sub_venue": ["cav_main"] * 10 + ["lics_main"] * 10,
                "doi_prefix": ["10.1007"] * 20,
                "is_author_missing": ["0"] * 20,
            }
        )
        return {
            "sp_tr": sp_tr,
            "sp_te": sp_te,
            "bge_tr": bge_tr,
            "bge_te": bge_te,
            "sci_tr": sci_tr,
            "sci_te": sci_te,
            "cit_tr": cit_tr,
            "cit_te": cit_te,
            "cat_tr_df": cat_tr,
            "cat_te_df": cat_te,
        }

    # Fix RNG before each call by reusing exact base arrays and perturbing only va/test embeddings
    base_ctx = _make_ctx(0.0, 0.0)
    pert_ctx = {
        k: (v.copy() if isinstance(v, (np.ndarray, pd.DataFrame)) else v)
        for k, v in base_ctx.items()
    }
    tr_idx = np.arange(0, 60, dtype=np.int64)
    va_idx = np.arange(60, 80, dtype=np.int64)
    pert_ctx["sp_tr"][va_idx] += np.float32(50.0)
    pert_ctx["sp_te"] += np.float32(-50.0)

    X_tr_1, _, _ = _build_fold_embedding_matrices(base_ctx, tr_idx, va_idx, include_test=True)
    X_tr_2, _, _ = _build_fold_embedding_matrices(pert_ctx, tr_idx, va_idx, include_test=True)

    assert np.all(np.isfinite(X_tr_1))
    assert np.allclose(X_tr_1, X_tr_2, atol=1e-7, rtol=0.0)


def test_finetuned_encoder_offline_laptop_cache_load(tmp_path: Path) -> None:
    """On CPU/laptop profile, run_session4_finetuned_encoder loads cached artifacts without GPU or network."""
    from src.models.finetuned_encoder import run_session4_finetuned_encoder

    cfg = load_config("configs/session4.yaml")
    cpu_profile = detect_hardware_profile(force_cpu=True)

    dummy_probs_l1 = np.full((1781, 5), 0.2, dtype=np.float64)
    dummy_probs_te = np.full((596, 5), 0.2, dtype=np.float64)
    dummy_vec_l1 = np.full(1781, 0.5, dtype=np.float64)
    dummy_vec_te = np.full(596, 0.5, dtype=np.float64)

    cached = ModelResult(
        name="ft_scibert_coral",
        family="finetuned_encoder",
        formulation="scibert_coral_4layer_bf16",
        oof_probs_l1=dummy_probs_l1,
        oof_p_worth_l1=dummy_vec_l1,
        oof_mu_gain_l1=dummy_vec_l1,
        test_probs_l1=dummy_probs_te,
        test_p_worth_l1=dummy_vec_te,
        test_mu_gain_l1=dummy_vec_te,
        oof_probs_l2=dummy_probs_l1,
        oof_p_worth_l2=dummy_vec_l1,
        oof_mu_gain_l2=dummy_vec_l1,
        metrics_l1={"mean_298": 0.6100},
        metrics_l2={"mean_298": 0.6050},
    )
    save_model_result(cached, tmp_path)

    loaded = run_session4_finetuned_encoder(
        cfg=cfg,
        profile=cpu_profile,
        out_dir=tmp_path,
        force_rebuild=False,
    )
    assert loaded.name == "ft_scibert_coral"
    assert loaded.family == "finetuned_encoder"
    assert loaded.oof_probs_l1.shape == (1781, 5)
    assert loaded.test_probs_l1.shape == (596, 5)
    assert np.allclose(loaded.oof_probs_l1, dummy_probs_l1)


def test_dense_v2_ord_fold_local_zero_leakage() -> None:
    """Dense ordinal fold imputer/scaler/LogReg must fit strictly on X_tr with 0 leakage from eval batches."""
    from src.models.sparse_linear import _fit_predict_dense_ordinal_fold

    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(90, 24)).astype(np.float64)
    X_tr[0, 0] = np.nan
    y_tr = rng.integers(1, 6, size=90, dtype=np.int64)
    w_tr = np.ones(90, dtype=np.float64)

    X_va = rng.normal(size=(30, 24)).astype(np.float64)
    X_te_1 = rng.normal(size=(20, 24)).astype(np.float64)
    X_te_2 = (rng.normal(size=(20, 24)) + 100.0).astype(np.float64)
    X_te_2[0, :] = np.nan

    va_1, _ = _fit_predict_dense_ordinal_fold(
        X_tr, y_tr, w_tr, [X_va, X_te_1], C=0.015, max_iter=300, seed=42
    )
    va_2, te_2 = _fit_predict_dense_ordinal_fold(
        X_tr, y_tr, w_tr, [X_va, X_te_2], C=0.015, max_iter=300, seed=42
    )

    assert np.all(np.isfinite(va_1)) and np.all(np.isfinite(te_2))
    assert np.allclose(va_1.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(va_1, va_2, atol=1e-12, rtol=0.0)


def test_hedge_strategy_selection_in_nested_meta_cv() -> None:
    """evaluate_nested_meta_cv must populate hedge_strategy consistently across channel modes."""
    probs1, y_true = _make_synthetic_probs_and_labels(n=620, seed=31)
    rng = np.random.default_rng(37)
    probs2 = np.clip(probs1 * 0.8 + rng.uniform(0.01, 0.05, size=probs1.shape), 1e-5, 1.0)
    probs2 /= probs2.sum(axis=1, keepdims=True)
    ids = np.arange(1000, 1000 + len(y_true))
    fzm = np.zeros(len(y_true), dtype=bool)
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0])

    m1 = _DummyModelResult("m1", "f1", probs1, 1.0 - probs1[:, 0], probs1 @ gains, probs1, 1.0 - probs1[:, 0], probs1 @ gains)
    m2 = _DummyModelResult("m2", "f2", probs2, 1.0 - probs2[:, 0], probs2 @ gains, probs2, 1.0 - probs2[:, 0], probs2 @ gains)

    meta = evaluate_nested_meta_cv(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=[m1, m2],
        n_meta_folds=3,
        n_trials=10,
        seed=42,
        require_both_mean_and_p10=True,
        try_logit_stacking=True,
    )
    assert "hedge_strategy" in meta
    assert meta["hedge_strategy"] in {"l1_simplex", "l2_logit_stacker", "meta_hybrid_50_50"}
    if meta["meta_strategy"] != "l1_simplex" and meta["winning_channel_mode"] == "prob_derived":
        assert meta["hedge_strategy"] == "l1_simplex"
    else:
        assert meta["hedge_strategy"] == meta["meta_strategy"]
        expected_hedge_ch = (
            "prob_derived"
            if meta["winning_channel_mode"] == "override_decoupled"
            else "override_decoupled"
        )
        assert meta["hedge_channel_mode"] == expected_hedge_ch

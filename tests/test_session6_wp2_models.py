"""Unit, zero-leakage, and offline-contract tests for Session 6 WP2 models."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
from src.features.stage2_stack_features import load_session6_settings
from src.models.base import load_model_result
from src.models.embedding_learners import (
    _build_v3_fold_embedding_matrices,
    _fit_predict_v3_logreg_ridge_fold,
    _resolve_v3_embedding_context,
)
from src.models.graph_lp_model import (
    _combine_5layer_transition,
    _propagate_fold_list_v3,
    build_5layer_transition_components,
)
from src.models.harmonic_dcg_net import (
    compute_differentiable_harmonic_dcg_loss,
    run_session6_harmonic_dcg_net,
)
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_WP2_MODEL_NAMES: tuple[str, ...] = (
    "harmonic_dcg_net_v3",
    "sparse_v3_ordinal_logreg",
    "sparse_v3_ridge_nbsvm",
    "graph_lp_v3_5layer",
    "emb_v3_dual_view_logreg_ridge",
)


def test_compute_differentiable_harmonic_dcg_loss_gradients_and_bounds() -> None:
    """Loss is finite, surrogate Harmonic-DCG is in [0, 1], and all 5 inputs get non-zero finite grads."""
    torch.manual_seed(42)
    bsz = 64
    ce_logits = torch.randn(bsz, 5, dtype=torch.float32, requires_grad=True)
    ord_logits = torch.randn(bsz, 4, dtype=torch.float32, requires_grad=True)
    s_rank = torch.randn(bsz, dtype=torch.float32, requires_grad=True)
    s_worth = torch.randn(bsz, dtype=torch.float32, requires_grad=True)
    tau = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    y = torch.randint(1, 6, (bsz,), dtype=torch.long)

    loss, info = compute_differentiable_harmonic_dcg_loss(
        ce_logits=ce_logits,
        ord_logits=ord_logits,
        s_rank=s_rank,
        s_worth=s_worth,
        y=y,
        tau=tau,
        beta=0.25,
        tau_s=0.15,
    )

    assert torch.isfinite(loss)
    h_dcg = float(info["harmonic_dcg"].item())
    assert 0.0 <= h_dcg <= 1.0

    loss.backward()
    for name, tensor in (
        ("ce_logits", ce_logits),
        ("ord_logits", ord_logits),
        ("s_rank", s_rank),
        ("s_worth", s_worth),
        ("tau", tau),
    ):
        assert tensor.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(tensor.grad)), f"Non-finite gradient on {name}"
        assert float(tensor.grad.abs().sum().item()) > 0.0, f"Zero gradient on {name}"


def test_graph_lp_v3_and_emb_v3_label_perturbation_invariance() -> None:
    """Perturbing validation labels on L1 fold 0 must produce 0.0 delta in val and test predictions."""
    cfg = load_config("configs/session6.yaml")
    s6 = load_session6_settings(cfg, config_path="configs/session6.yaml")
    prof = detect_hardware_profile(force_cpu=True)

    s1_dir = Path(s6["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    enr_df = pd.read_parquet(Path(s6["external_enrichment_path"]))

    cache_l1 = build_or_load_session3_nested_oof_cache(
        cfg, prof, w_lt713=float(s6["w_lt713"]), dup_weight=float(s6["dup_weight"]), layer="layer1"
    )
    sp0 = cache_l1["splits"][0]
    tr_idx = np.asarray(sp0.train_idx, dtype=np.int64)
    va_idx = np.asarray(sp0.val_idx, dtype=np.int64)
    w_tr = np.asarray(sp0.train_weights, dtype=np.float64)

    y_orig = train_df["Label"].to_numpy(dtype=np.int64)
    y_pert = y_orig.copy()
    y_pert[va_idx] = 6 - y_pert[va_idx]

    # 1) Graph LP v3 zero-leakage check
    raw_cfg = s6.get("raw", {}) or {}
    emb_dir = Path(s6["project_root"]) / str(raw_cfg.get("embeddings_s5_dir", "artifacts/session5/embeddings"))
    dv_embs: list[np.ndarray] = []
    for enc_name in s6["dual_view_embeddings"]["encoders"]:
        for view in s6["dual_view_embeddings"]["views"]:
            with np.load(emb_dir / f"{enc_name}__{view}.npz", allow_pickle=False) as zf:
                dv_embs.append(np.vstack([zf["X_train"], zf["X_test"]]).astype(np.float32))

    lp_cfg = dict(s6["models_s6"]["graph_lp_v3"])
    layers = build_5layer_transition_components(
        train_df=train_df,
        test_df=test_df,
        enrichment_df=enr_df,
        dual_view_embeddings=dv_embs,
        cfg=cfg,
        top_k_semantic=int(lp_cfg["top_k_semantic"]),
        top_k_topics=int(lp_cfg["top_k_topics"]),
        top_k_block=int(lp_cfg["top_k_block"]),
    )
    A_comb = _combine_5layer_transition(
        layers,
        {
            "w_coauthor": float(lp_cfg["w_coauthor"]),
            "w_semantic_knn": float(lp_cfg["w_semantic_knn"]),
            "w_citation": float(lp_cfg["w_citation"]),
            "w_institution_topics": float(lp_cfg["w_institution_topics"]),
            "w_block": float(lp_cfg["w_block"]),
        },
    )
    _, va_lp_1, te_lp_1 = _propagate_fold_list_v3(
        A_comb,
        [(tr_idx, va_idx, w_tr.astype(np.float32))],
        y_orig,
        len(train_df),
        len(test_df),
        alpha=float(lp_cfg["alpha"]),
        n_iters=int(lp_cfg["n_iters"]),
    )
    _, va_lp_2, te_lp_2 = _propagate_fold_list_v3(
        A_comb,
        [(tr_idx, va_idx, w_tr.astype(np.float32))],
        y_pert,
        len(train_df),
        len(test_df),
        alpha=float(lp_cfg["alpha"]),
        n_iters=int(lp_cfg["n_iters"]),
    )
    assert float(np.max(np.abs(va_lp_1[0] - va_lp_2[0]))) == 0.0
    assert float(np.max(np.abs(te_lp_1[0] - te_lp_2[0]))) == 0.0

    # 2) Emb v3 Dual-View zero-leakage check
    ctx = _resolve_v3_embedding_context(
        cfg, s6, cache_l1, train_df=train_df, test_df=test_df, enrichment_df=enr_df
    )
    X_tr, X_va, X_te = _build_v3_fold_embedding_matrices(ctx, tr_idx, va_idx, w_tr, include_test=True)
    va_e1, pw_e1, mu_e1, te_e1, _, _ = _fit_predict_v3_logreg_ridge_fold(
        X_tr, y_orig[tr_idx], w_tr, X_va, X_te, C=0.15, ridge_alphas=(10.0, 30.0, 100.0), seed=42
    )
    va_e2, pw_e2, mu_e2, te_e2, _, _ = _fit_predict_v3_logreg_ridge_fold(
        X_tr, y_pert[tr_idx], w_tr, X_va, X_te, C=0.15, ridge_alphas=(10.0, 30.0, 100.0), seed=42
    )
    assert float(np.max(np.abs(va_e1 - va_e2))) == 0.0
    assert float(np.max(np.abs(pw_e1 - pw_e2))) == 0.0
    assert float(np.max(np.abs(mu_e1 - mu_e2))) == 0.0
    assert te_e1 is not None and te_e2 is not None
    assert float(np.max(np.abs(te_e1 - te_e2))) == 0.0


def test_harmonic_dcg_net_offline_cpu_reload_under_2s(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline CPU profile loads cached harmonic_dcg_net_v3 in < 2s with HF_HUB_OFFLINE=1."""
    cfg = load_config("configs/session6.yaml")
    s6 = load_session6_settings(cfg, config_path="configs/session6.yaml")
    models_dir = Path(s6["models_s6_dir"])
    if not (models_dir / "harmonic_dcg_net_v3.json").exists():
        pytest.skip("harmonic_dcg_net_v3 not yet cached.")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    prof_cpu = detect_hardware_profile(force_cpu=True)
    assert not prof_cpu.use_gpu

    t0 = time.perf_counter()
    res = run_session6_harmonic_dcg_net(
        cfg=cfg, profile=prof_cpu, config_path="configs/session6.yaml", force_rebuild=False
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Offline CPU reload took {elapsed:.3f}s (>= 2.0s)"
    assert res.name == "harmonic_dcg_net_v3"
    assert res.oof_probs_l1.shape == (1781, 5)


def test_wp2_all_5_cached_models_contract_and_shapes() -> None:
    """Verify all 5 WP2 models exist in artifacts/session6/models/ with valid shapes & finite probs."""
    cfg = load_config("configs/session6.yaml")
    s6 = load_session6_settings(cfg, config_path="configs/session6.yaml")
    models_dir = Path(s6["models_s6_dir"])

    for mname in _WP2_MODEL_NAMES:
        json_p = models_dir / f"{mname}.json"
        npz_p = models_dir / f"{mname}.npz"
        if not json_p.exists() or not npz_p.exists():
            pytest.skip(f"WP2 model {mname} not yet cached in {models_dir}")
        res = load_model_result(mname, models_dir)
        assert res.oof_probs_l1.shape == (1781, 5)
        assert res.oof_probs_l2.shape == (1781, 5)
        assert res.test_probs_l1.shape == (596, 5)
        for arr in (
            res.oof_probs_l1,
            res.oof_p_worth_l1,
            res.oof_mu_gain_l1,
            res.test_probs_l1,
            res.test_p_worth_l1,
            res.test_mu_gain_l1,
            res.oof_probs_l2,
            res.oof_p_worth_l2,
            res.oof_mu_gain_l2,
        ):
            assert np.all(np.isfinite(arr))
        assert np.allclose(res.oof_probs_l1.sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(res.oof_probs_l2.sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(res.test_probs_l1.sum(axis=1), 1.0, atol=1e-5)
        assert 0.5 < float(res.metrics_l1["mean_298"]) < 0.9
        assert 0.5 < float(res.metrics_l2["mean_298"]) < 0.9

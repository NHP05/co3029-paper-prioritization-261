"""Session 11 tests: Cross-Encoder zero-leakage, Bridge v6, Venue-Gated & Tri-Meta, Gate 11, and offline parity."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.pure_tabular_v5 import compute_deep_v3_text_svd_and_probes_fold_block
from src.features.stage2_full2494_bridge_v6 import load_stage2_v6_settings
from src.models import deberta_encoders as de_mod
from src.models.base import load_model_result
from src.models.deberta_encoders import (
    _tokenize_text_pairs,
    build_fold_venue_persona_queries,
    build_fold_venue_rag_queries,
)
from src.optimization import caruana_ensemble as ce_mod
from src.optimization.caruana_ensemble import (
    evaluate_caruana_strategies_nested_cv,
    fit_venue_gated_logit_stacker,
    load_session11_settings,
    run_session11_caruana_pipeline,
)
from src.optimization.cv_splitter import _extract_canonical_authors
from src.optimization.postprocess import OptimalPriorityPostProcessor
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids

_STAGE2_V6_MODELS: tuple[str, ...] = (
    "lgbm_v6_residual_bc_clean",
    "catboost_v6_multiclass_clean",
    "xgb_v6_multiclass_clean",
    "venue_specialist_routed_v6",
)


@dataclass
class _SynthModelRes:
    name: str
    family: str
    formulation: str
    oof_probs_l1: np.ndarray
    oof_p_worth_l1: np.ndarray
    oof_mu_gain_l1: np.ndarray
    test_probs_l1: np.ndarray
    test_p_worth_l1: np.ndarray
    test_mu_gain_l1: np.ndarray
    oof_probs_l2: np.ndarray
    oof_p_worth_l2: np.ndarray
    oof_mu_gain_l2: np.ndarray
    metrics_l1: dict
    metrics_l2: dict


def test_venue_persona_and_rag_queries_outer_val_invariance_and_only_second_truncation() -> None:
    """Verify outer-val label perturbation yields 0.0 diff and tokenizer preserves query via truncation='only_second'."""
    rng = np.random.default_rng(1101)
    n_total = 120
    tr_idx = np.arange(0, 90, dtype=np.int64)
    va_idx = np.arange(90, 120, dtype=np.int64)

    venues_cycle = ["cav", "kr", "lics", "lpnmr"]
    venues_all = np.array([venues_cycle[i % 4] for i in range(n_total)], dtype=object)
    y_orig = np.array([5 if i % 3 == 0 else (4 if i % 3 == 1 else 1) for i in range(n_total)], dtype=np.int64)

    pos_words = ["verification", "reachability", "invariant", "synthesis"]
    neg_words = ["syntax", "algebra", "category", "parser"]
    titles = []
    topics = []
    citing = []
    for i in range(n_total):
        vocab = pos_words if y_orig[i] >= 4 else neg_words
        w1 = vocab[i % len(vocab)]
        w2 = vocab[(i + 1) % len(vocab)]
        titles.append(f"Paper {i} on {w1} and {w2} for {venues_all[i]}")
        topics.append(f"{w1}; {w2}")
        citing.append(venues_all[i].upper())

    df = pd.DataFrame(
        {
            "id": np.arange(1000, 1000 + n_total),
            "venue": venues_all,
            "clean_title": titles,
        }
    )
    deep_v3_df = pd.DataFrame(
        {
            "id": np.arange(1000, 1000 + n_total),
            "author_career_topics_summary": topics,
            "citing_venues_top5": citing,
        }
    )
    emb_tr = rng.normal(size=(n_total, 16)).astype(np.float32)
    emb_tr /= np.linalg.norm(emb_tr, axis=1, keepdims=True)
    dup_groups = np.arange(n_total, dtype=np.int64)

    vq_orig = build_fold_venue_persona_queries(df, deep_v3_df, y_orig, tr_idx, min_df=1)
    rag_orig = build_fold_venue_rag_queries(
        venue_persona_queries=vq_orig,
        venues_query=venues_all[va_idx],
        emb_tr=emb_tr,
        emb_te=None,
        pool_idx=tr_idx,
        query_idx=va_idx,
        is_test_query=False,
        y_all=y_orig,
        venues_all=venues_all,
        titles_all=titles,
        dup_groups=dup_groups,
        top_k_l5=2,
        top_k_l1=2,
    )

    y_flipped = y_orig.copy()
    y_flipped[va_idx] = 6 - y_flipped[va_idx]
    vq_flip = build_fold_venue_persona_queries(df, deep_v3_df, y_flipped, tr_idx, min_df=1)
    rag_flip = build_fold_venue_rag_queries(
        venue_persona_queries=vq_flip,
        venues_query=venues_all[va_idx],
        emb_tr=emb_tr,
        emb_te=None,
        pool_idx=tr_idx,
        query_idx=va_idx,
        is_test_query=False,
        y_all=y_flipped,
        venues_all=venues_all,
        titles_all=titles,
        dup_groups=dup_groups,
        top_k_l5=2,
        top_k_l1=2,
    )

    y_shuf = y_orig.copy()
    y_shuf[va_idx] = rng.permutation(y_shuf[va_idx])
    vq_shuf = build_fold_venue_persona_queries(df, deep_v3_df, y_shuf, tr_idx, min_df=1)
    rag_shuf = build_fold_venue_rag_queries(
        venue_persona_queries=vq_shuf,
        venues_query=venues_all[va_idx],
        emb_tr=emb_tr,
        emb_te=None,
        pool_idx=tr_idx,
        query_idx=va_idx,
        is_test_query=False,
        y_all=y_shuf,
        venues_all=venues_all,
        titles_all=titles,
        dup_groups=dup_groups,
        top_k_l5=2,
        top_k_l1=2,
    )

    assert vq_orig == vq_flip == vq_shuf
    assert rag_orig == rag_flip == rag_shuf

    # Verify source & runtime contract of _tokenize_text_pairs(..., truncation="only_second")
    src = inspect.getsource(de_mod._tokenize_text_pairs)
    assert 'truncation="only_second"' in src

    import torch

    captured: dict = {}

    class _DummyTokenizer:
        def __call__(self, first, second, **kwargs):
            captured["first"] = first
            captured["second"] = second
            captured["kwargs"] = kwargs
            return {
                "input_ids": torch.ones((len(first), 12), dtype=torch.long),
                "attention_mask": torch.ones((len(first), 12), dtype=torch.long),
            }

    _tokenize_text_pairs(_DummyTokenizer(), [vq_orig["cav"]], ["Long paper text"], max_length=12)
    assert captured["kwargs"]["truncation"] == "only_second"
    assert captured["first"] == [vq_orig["cav"]]
    assert captured["second"] == ["Long paper text"]


def test_stage2_v6_bridge_audit_zero_overlap_label_invariance_and_4_models() -> None:
    """Verify Bridge v6 (<=210 cols, 0 enc <0.785, 0% L2 overlap, 0.0 delta) and all 4 Stage-2 v6 models."""
    cfg = load_config("configs/session11.yaml")
    s11 = load_stage2_v6_settings(cfg, config_path="configs/session11.yaml")
    s11_dir = Path(s11["artifacts_s11_dir"])
    s1_dir = Path(s11["artifacts_dir"])
    models_s11_dir = Path(s11["models_s11_dir"])

    audit_path = s11_dir / "stage2_full2494_v6_audit.json"
    assert audit_path.exists(), f"Missing {audit_path}"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert int(audit["n_total_cols"]) <= 210
    assert int(audit["n_block_a_cols"]) <= 48
    assert audit["zero_weak_encoders_lt_0785"] is True
    assert all(float(e["l1_binary_auc"]) >= 0.785 for e in audit["selected_encoders"])

    train_clean = pd.read_parquet(s1_dir / "train_clean.parquet")
    dup_groups = build_duplicate_group_ids(train_clean)
    authors_list = _extract_canonical_authors(train_clean)

    for suffix in ("l1", "l2"):
        p = s11_dir / f"stage2_full2494_v6_{suffix}.npz"
        assert p.exists(), f"Missing {p}"
        with np.load(p, allow_pickle=False) as z:
            feats = [str(c) for c in z["feature_names"].tolist()]
            assert len(feats) <= 210
            assert np.all(np.asarray(z["selected_encoder_aucs"], dtype=float) >= 0.785)
            n_folds = int(np.asarray(z["n_folds"]).item())
            assert n_folds == 5
            for k in range(n_folds):
                tr_idx = np.asarray(z[f"train_idx_{k}"], dtype=np.int64)
                va_idx = np.asarray(z[f"val_idx_{k}"], dtype=np.int64)
                assert len(np.intersect1d(tr_idx, va_idx)) == 0
                assert len(set(dup_groups[tr_idx].tolist()) & set(dup_groups[va_idx].tolist())) == 0
                if suffix == "l2":
                    tr_auth = {a for idx in tr_idx for a in (authors_list[int(idx)][:1] + authors_list[int(idx)][-1:]) if a}
                    va_auth = {a for idx in va_idx for a in (authors_list[int(idx)][:1] + authors_list[int(idx)][-1:]) if a}
                    assert len(tr_auth & va_auth) == 0, f"L2 fold {k} author overlap != 0"

    # Outer-val label perturbation invariance (0.0 diff) on fold-local probe/SVD features
    n_rows = 100
    tr_i = np.arange(0, 80, dtype=np.int64)
    va_i = np.arange(80, 100, dtype=np.int64)
    oa_tr = [f"abstract paper {i} neural verification solver logic" for i in range(n_rows)]
    auth_tr = [f"verification logic {i}" for i in range(n_rows)]
    oa_te = [f"test paper {i} solver verification" for i in range(15)]
    auth_te = [f"solver {i}" for i in range(15)]
    y_vec = np.array([5 if i % 2 == 0 else 1 for i in range(n_rows)], dtype=np.int64)
    w_tr = np.ones(len(tr_i), dtype=np.float64)
    inner_groups = np.arange(n_rows, dtype=np.int64)
    inner_strata = np.array([f"cav_{y}" for y in y_vec], dtype=object)

    _, x_va_orig, x_te_orig, _ = compute_deep_v3_text_svd_and_probes_fold_block(
        fit_idx=tr_i,
        val_idx=va_i,
        fit_weights=w_tr,
        oa_intro_tr=oa_tr,
        oa_intro_te=oa_te,
        auth_topics_tr=auth_tr,
        auth_topics_te=auth_te,
        y_all=y_vec,
        inner_groups=inner_groups,
        inner_strata=inner_strata,
        svd_dim=6,
        max_features=200,
        inner_cv_folds=3,
        seed=42,
    )
    y_flip = y_vec.copy()
    y_flip[va_i] = 6 - y_flip[va_i]
    _, x_va_flip, x_te_flip, _ = compute_deep_v3_text_svd_and_probes_fold_block(
        fit_idx=tr_i,
        val_idx=va_i,
        fit_weights=w_tr,
        oa_intro_tr=oa_tr,
        oa_intro_te=oa_te,
        auth_topics_tr=auth_tr,
        auth_topics_te=auth_te,
        y_all=y_flip,
        inner_groups=inner_groups,
        inner_strata=inner_strata,
        svd_dim=6,
        max_features=200,
        inner_cv_folds=3,
        seed=42,
    )
    assert np.max(np.abs(x_va_orig - x_va_flip)) == 0.0
    assert np.max(np.abs(x_te_orig - x_te_flip)) == 0.0

    # Verify all 4 Stage-2 v6 models meet L1 >= 0.618, L2 >= 0.618, 0 NaN/Inf
    for m_name in _STAGE2_V6_MODELS:
        res = load_model_result(m_name, models_s11_dir)
        assert float(res.metrics_l1["mean_298"]) >= 0.618, f"{m_name} L1 < 0.618"
        assert float(res.metrics_l2["mean_298"]) >= 0.618, f"{m_name} L2 < 0.618"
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
            assert np.all(np.isfinite(arr)), f"Non-finite array in {m_name}"


def test_venue_gated_and_tri_meta_strict_nested_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fit_venue_gated_logit_stacker & tri_meta_calibrated_blend enforce inner_oof_temp=True, decoupled=False, delta_oof=0.0."""
    rng = np.random.default_rng(1103)
    n_train = 640
    n_test = 30
    venues_tr = np.array(["cav", "kr", "lics", "lpnmr"] * (n_train // 4))
    y_tr = np.tile(np.array([1, 2, 3, 4, 5], dtype=np.int64), n_train // 5)
    rng.shuffle(y_tr)
    train_ge_df = pd.DataFrame(
        {
            "id": np.arange(1000, 1000 + n_train),
            "venue": venues_tr,
            "is_non_paper_header": np.zeros(n_train, dtype=int),
            "Label": y_tr,
        }
    )
    test_df = pd.DataFrame(
        {
            "id": np.arange(5000, 5000 + n_test),
            "venue": np.array(["cav", "kr", "lics", "lpnmr", "cav"] * (n_test // 5)),
            "is_non_paper_header": np.zeros(n_test, dtype=int),
        }
    )

    def _mk_probs(n: int, y_ref: np.ndarray | None, scale: float) -> np.ndarray:
        lg = rng.normal(scale=0.5, size=(n, 5))
        if y_ref is not None:
            lg[np.arange(n), y_ref - 1] += scale
        ex = np.exp(lg - lg.max(axis=1, keepdims=True))
        return ex / ex.sum(axis=1, keepdims=True)

    models = []
    for idx, (mname, fam) in enumerate(
        (
            ("ft_ce_synth", "finetuned_encoder_s11"),
            ("ft_bi_synth", "finetuned_encoder_s10"),
            ("lgbm_synth", "lgbm_v6"),
        )
    ):
        p_l1 = _mk_probs(n_train, y_tr, 1.4 - 0.15 * idx)
        p_l2 = _mk_probs(n_train, y_tr, 1.3 - 0.15 * idx)
        p_te = _mk_probs(n_test, None, 0.0)
        models.append(
            _SynthModelRes(
                name=mname,
                family=fam,
                formulation="synth",
                oof_probs_l1=p_l1,
                oof_p_worth_l1=1.0 - p_l1[:, 0],
                oof_mu_gain_l1=p_l1 @ np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
                test_probs_l1=p_te,
                test_p_worth_l1=1.0 - p_te[:, 0],
                test_mu_gain_l1=p_te @ np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
                oof_probs_l2=p_l2,
                oof_p_worth_l2=1.0 - p_l2[:, 0],
                oof_mu_gain_l2=p_l2 @ np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
                metrics_l1={"mean_298": 0.61, "binary_auc": 0.81},
                metrics_l2={"mean_298": 0.60, "binary_auc": 0.80},
            )
        )

    # Direct check of fit_venue_gated_logit_stacker contract
    logits_stack = np.stack([ce_mod._probs_to_centered_logits(m.oof_probs_l1) for m in models], axis=0)
    bundle, best_c0, best_cv, oof_in = fit_venue_gated_logit_stacker(
        logits_stack,
        y_tr,
        venues_tr,
        [m.name for m in models],
        c0_grid=[0.003, 0.01],
        c_venue_grid=[0.0, 0.001],
        cross_encoder_models=["ft_ce_synth"],
        bi_encoder_models=["ft_bi_synth"],
        seed=42,
    )
    assert best_c0 in (0.003, 0.01)
    assert best_cv in (0.0, 0.001)
    assert oof_in.shape == (n_train, 5)
    assert np.allclose(oof_in.sum(axis=1), 1.0, atol=1e-6)
    assert "W" in bundle and "clf_global" in bundle

    captured_temp_inputs: list[np.ndarray] = []
    orig_fit_temp = OptimalPriorityPostProcessor.fit_temperature

    def _spy_fit_temp(self, probs, y_true):
        captured_temp_inputs.append(np.asarray(probs, dtype=np.float64).copy())
        return orig_fit_temp(self, probs, y_true)

    monkeypatch.setattr(OptimalPriorityPostProcessor, "fit_temperature", _spy_fit_temp)

    opt_cfg = {
        "n_meta_folds": 3,
        "use_inner_oof_temp": True,
        "caruana": {
            "n_steps": 6,
            "init_top_k_cross_family": 2,
            "do_backward_prune": True,
            "loss_weights": {"nll": 0.55, "bce": 0.30, "spearman": 0.15},
        },
        "logit_stacker_probs_only": {"C_grid": [0.003, 0.01]},
        "ordinal_logit_meta_stacker": {"C_grid": [0.003, 0.01], "venues": ["cav", "kr", "lics", "lpnmr"]},
        "venue_gated_logit_stacker": {"C0_grid": [0.003, 0.01], "C_venue_grid": [0.0, 0.001], "venues": ["cav", "kr", "lics", "lpnmr"]},
        "cross_encoder_models": ["ft_ce_synth"],
        "bi_encoder_models": ["ft_bi_synth"],
        "strategies": ["venue_gated_logit_stacker", "tri_meta_calibrated_blend"],
        "benchmark_gate": {"min_l1_mean_298": 0.50, "max_cal_logloss": 1.60, "min_l2_mean_298": 0.50},
    }

    cv_out = evaluate_caruana_strategies_nested_cv(
        train_ge_df=train_ge_df,
        admitted_results=models,
        opt_cfg=opt_cfg,
        seed=42,
        n_trials=10,
        target_eval_n=298,
        test_df=test_df,
    )
    assert len(captured_temp_inputs) > 0
    for st_name in ("venue_gated_logit_stacker", "tri_meta_calibrated_blend"):
        rec = cv_out["strategy_results"][st_name]
        assert rec["inner_oof_temp_used"] is True
        assert rec["decoupled"] is False
        assert rec["calibration_source"] == "nested_oof_raw"
        assert rec["delta_oof"] == 0.0


def test_session11_gate11_and_strict_improvement_over_s10_hedge() -> None:
    """Verify Gate 11 passed, 0 NaN/Inf in predictions, and S11 Primary strictly beats S10 Hedge on L1, CalLL, and L2."""
    cfg = load_config("configs/session11.yaml")
    s11 = load_session11_settings(cfg, config_path="configs/session11.yaml")
    s11_dir = Path(s11["artifacts_s11_dir"])
    s10_dir = Path(s11["artifacts_s10_dir"])

    s11_es = json.loads((s11_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    s10_es = json.loads((s10_dir / "ensemble_summary.json").read_text(encoding="utf-8"))

    assert s11_es["gate_passed"] is True
    assert s11_es["finalized_submissions"] is True
    assert s11_es["calibration_source"] == "nested_oof_raw"
    assert s11_es["inner_oof_temp_used"] is True
    assert s11_es["decoupled"] is False
    assert s11_es["override_decoupled"] is False
    assert s11_es["delta_oof"] == 0.0
    assert s11_es["use_overrides"] is False
    assert int(s11_es["benchmark_gate"]["primary_cav_dnn_max_rank"]) <= 65

    # Strict 3-axis Pareto dominance over S10 Hedge (0.66528 LB)
    assert float(s11_es["nested_primary"]["mean_298"]) > float(s10_es["nested_hedge"]["mean_298"])
    assert float(s11_es["nested_primary"]["logloss_cal"]) < float(s10_es["nested_hedge"]["logloss_cal"])
    assert float(s11_es["layer2_ensemble"]["mean_298"]) > float(s10_es["layer2_hedge"]["mean_298"])

    # 0 NaN/Inf in oof_and_test_predictions.npz
    with np.load(s11_dir / "oof_and_test_predictions.npz", allow_pickle=False) as z:
        for k in z.files:
            arr = np.asarray(z[k])
            if np.issubdtype(arr.dtype, np.floating):
                assert np.all(np.isfinite(arr)), f"Non-finite values in oof_and_test_predictions.npz[{k}]"


def test_session11_offline_laptop_parity_matches_live_submissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline CPU (--profile laptop, HF_HUB_OFFLINE=1) reproduces exact SHA-256 of live S11 submissions."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = load_config("configs/session11.yaml")
    s11 = load_session11_settings(cfg, config_path="configs/session11.yaml")
    prof_cpu = detect_hardware_profile(force_cpu=True)
    assert prof_cpu.use_gpu is False

    src_opt_log = Path(s11["artifacts_s11_dir"]) / "optimization_log.json"
    assert src_opt_log.exists()
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "optimization_log.json").write_text(
        src_opt_log.read_text(encoding="utf-8"), encoding="utf-8"
    )

    summary = run_session11_caruana_pipeline(
        cfg=cfg,
        profile=prof_cpu,
        config_path="configs/session11.yaml",
        out_dir=tmp_path,
        eval_only=True,
    )
    assert summary["calibration_source"] == "nested_oof_raw"
    assert summary["gate_passed"] is True

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    arch_prim = Path(cfg.submissions_dir) / "archive" / "session11_primary_066420.csv"
    arch_hedge = Path(cfg.submissions_dir) / "archive" / "session11_hedge_066183.csv"
    tmp_prim = tmp_path / "submission.csv"
    tmp_hedge = tmp_path / "submission_hedge.csv"

    assert arch_prim.exists() and arch_hedge.exists()
    assert tmp_prim.exists() and tmp_hedge.exists()
    assert _sha256(tmp_prim) == _sha256(arch_prim)
    assert _sha256(tmp_hedge) == _sha256(arch_hedge)

"""Direction B ceiling, zero-leakage, inner-OOF temperature, and offline parity tests for Session 10."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.base import load_model_result
from src.models.deberta_encoders import build_fold_persona_query
from src.optimization import caruana_ensemble as ce_mod
from src.optimization.caruana_ensemble import (
    evaluate_caruana_strategies_nested_cv,
    load_session10_settings,
    run_session10_caruana_pipeline,
)
from src.optimization.postprocess import OptimalPriorityPostProcessor
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile

_PURE_TABULAR_V5_MODELS: tuple[str, ...] = (
    "dense_v5_ord_compact_deepv3",
    "catboost_v5_ordinal_deepv3",
    "lgbm_v5_ordinal_deepv3",
    "lgbm_v5_hurdle_deepv3",
    "xgb_v5_ordinal_deepv3",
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


def test_pure_tabular_v5_zero_block_a_and_fold_counts() -> None:
    """Verify all 5 Pure-Tabular v5 models have 0 Block A cols in pure_tabular_v5_{l1,l2}.npz and 25 L1 / 5 L2 folds."""
    cfg = load_config("configs/session10.yaml")
    s10 = load_session10_settings(cfg, config_path="configs/session10.yaml")
    s10_dir = Path(s10["artifacts_s10_dir"])
    models_dir = Path(s10["models_s10_dir"])

    for fname, expected_folds in (("pure_tabular_v5_l1.npz", 25), ("pure_tabular_v5_l2.npz", 5)):
        p = s10_dir / fname
        assert p.exists(), f"Missing {p}"
        with np.load(p, allow_pickle=False) as z:
            feats = [str(c) for c in z["feature_names"].tolist()]
            assert len(feats) <= 240
            assert not any(c.startswith(("s2_enc_", "enc_", "ft_")) for c in feats), (
                f"Block A column leaked into {fname}"
            )
            assert int(np.asarray(z["n_folds"]).item()) == expected_folds

    wp1_comp = json.loads((s10_dir / "wp1_tabular_v5_comparison.json").read_text(encoding="utf-8"))
    assert int(wp1_comp["n_block_a_cols"]) == 0
    assert int(wp1_comp["n_l1_folds"]) == 25
    assert int(wp1_comp["n_l2_folds"]) == 5

    for m_name in _PURE_TABULAR_V5_MODELS:
        res = load_model_result(m_name, models_dir)
        assert int(res.params.get("n_block_a_cols", -1)) == 0
        assert int(res.params.get("n_dense_features", 999)) <= 240
        assert res.oof_probs_l1.shape == (1781, 5)
        assert res.oof_probs_l2.shape == (1781, 5)


def test_build_fold_persona_query_outer_val_label_perturbation_invariance() -> None:
    """Flipping/shuffling outer-val labels must yield an identical persona query (0.0 diff)."""
    rng = np.random.default_rng(77)
    n_total = 120
    tr_idx = np.arange(0, 90, dtype=np.int64)
    va_idx = np.arange(90, 120, dtype=np.int64)

    pos_words = ["verification", "neural", "safety", "reachability", "invariant"]
    neg_words = ["database", "query", "syntax", "algebra", "category"]
    y_orig = np.array([5 if i % 2 == 0 else 1 for i in range(n_total)], dtype=np.int64)
    texts = []
    for i in range(n_total):
        vocab = pos_words if y_orig[i] == 5 else neg_words
        w1 = vocab[i % len(vocab)]
        w2 = vocab[(i + 2) % len(vocab)]
        texts.append(f"Title: Paper {i} on {w1} and {w2} methods. Venue: cav.")

    q_orig = build_fold_persona_query(texts, y_orig, tr_idx, top_l5=8, top_l1=6, min_df=2)

    y_flipped = y_orig.copy()
    y_flipped[va_idx] = 6 - y_flipped[va_idx]
    q_flipped = build_fold_persona_query(texts, y_flipped, tr_idx, top_l5=8, top_l1=6, min_df=2)

    y_shuffled = y_orig.copy()
    y_shuffled[va_idx] = rng.permutation(y_shuffled[va_idx])
    q_shuffled = build_fold_persona_query(texts, y_shuffled, tr_idx, top_l5=8, top_l1=6, min_df=2)

    assert q_orig == q_flipped
    assert q_orig == q_shuffled
    assert "verification" in q_orig or "neural" in q_orig


def test_evaluate_caruana_use_inner_oof_temp_fits_on_inner_oof_not_insample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify use_inner_oof_temp=True passes inner 3-fold OOF probs to fit_temperature, never in-sample probs."""
    rng = np.random.default_rng(2026)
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
    for idx, fam in enumerate(("fam_a", "fam_b", "fam_c")):
        p_l1 = _mk_probs(n_train, y_tr, 1.4 - 0.2 * idx)
        p_l2 = _mk_probs(n_train, y_tr, 1.3 - 0.2 * idx)
        p_te = _mk_probs(n_test, None, 0.0)
        models.append(
            _SynthModelRes(
                name=f"m_{idx}",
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

    captured_inner_oof: list[np.ndarray] = []
    captured_insample: list[np.ndarray] = []
    captured_fit_temp_inputs: list[np.ndarray] = []

    orig_fit_l2 = ce_mod.fit_l2_logit_stacker_probs_only
    orig_fit_temp = OptimalPriorityPostProcessor.fit_temperature

    def _spy_fit_l2(*args, **kwargs):
        clf, best_c, inner_oof = orig_fit_l2(*args, **kwargs)
        logits_slice = args[0]
        x_tr = np.hstack([logits_slice[i] for i in range(logits_slice.shape[0])])
        in_sample_p = ce_mod._normalize_probs(clf.predict_proba(x_tr))
        captured_inner_oof.append(inner_oof.copy())
        captured_insample.append(in_sample_p.copy())
        return clf, best_c, inner_oof

    def _spy_fit_temp(self, probs, y_true):
        captured_fit_temp_inputs.append(np.asarray(probs, dtype=np.float64).copy())
        return orig_fit_temp(self, probs, y_true)

    monkeypatch.setattr(ce_mod, "fit_l2_logit_stacker_probs_only", _spy_fit_l2)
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
        "logit_stacker_probs_only": {"C_grid": [0.01, 0.1]},
        "strategies": ["l2_logit_stacker_probs_only"],
        "benchmark_gate": {"min_l1_mean_298": 0.50, "max_cal_logloss": 1.60, "min_l2_mean_298": 0.50},
    }

    evaluate_caruana_strategies_nested_cv(
        train_ge_df=train_ge_df,
        admitted_results=models,
        opt_cfg=opt_cfg,
        seed=42,
        n_trials=10,
        target_eval_n=298,
        test_df=test_df,
    )

    # 3 meta-folds -> 3 fold fit_temperature calls + 1 full-OOF fit_temperature call
    assert len(captured_inner_oof) == 3
    assert len(captured_insample) == 3
    assert len(captured_fit_temp_inputs) == 4
    for fold_idx in range(3):
        temp_in = captured_fit_temp_inputs[fold_idx]
        inner_oof = captured_inner_oof[fold_idx]
        insample = captured_insample[fold_idx]
        assert np.allclose(temp_in, inner_oof, atol=1e-12)
        assert not np.allclose(temp_in, insample, atol=1e-6)


def test_session10_ensemble_summary_contract() -> None:
    """Verify Session 10 ensemble_summary.json zero-leakage, quality-floor, and Gate 10 invariants."""
    cfg = load_config("configs/session10.yaml")
    s10 = load_session10_settings(cfg, config_path="configs/session10.yaml")
    ens_path = Path(s10["artifacts_s10_dir"]) / "ensemble_summary.json"
    assert ens_path.exists()
    ens = json.loads(ens_path.read_text(encoding="utf-8"))

    assert ens["delta_oof"] == 0.0
    assert ens["decoupled"] is False
    assert ens["override_decoupled"] is False
    assert ens["calibration_source"] == "nested_oof_raw"
    assert ens["inner_oof_temp_used"] is True
    assert ens["gate_passed"] is True
    assert ens["finalized_submissions"] is True
    assert ens["selected_alpha"] == 0.35

    admitted = list(ens["admitted_models"])
    assert len(admitted) > 0
    assert all(float(m["l1_binary_auc"]) >= 0.780 for m in admitted)

    rej_names = {str(m["name"]) for m in ens["rejected_models"]}
    assert "ft_gte_large_long1024_v5" in rej_names
    assert "ft_e5_large_v3" in rej_names


def test_session10_offline_laptop_parity_matches_live_submissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline CPU (--profile laptop, HF_HUB_OFFLINE=1) matches immutable Session 10 archive SHA-256 hashes."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = load_config("configs/session10.yaml")
    s10 = load_session10_settings(cfg, config_path="configs/session10.yaml")
    prof_cpu = detect_hardware_profile(force_cpu=True)
    assert prof_cpu.use_gpu is False

    # Seed optimization_log.json into tmp_path so eval_only=True can verify saved run deterministically
    src_opt_log = Path(s10["artifacts_s10_dir"]) / "optimization_log.json"
    assert src_opt_log.exists()
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "optimization_log.json").write_text(
        src_opt_log.read_text(encoding="utf-8"), encoding="utf-8"
    )

    summary = run_session10_caruana_pipeline(
        cfg=cfg,
        profile=prof_cpu,
        config_path="configs/session10.yaml",
        out_dir=tmp_path,
        eval_only=True,
    )
    assert summary["calibration_source"] == "nested_oof_raw"
    assert summary["gate_passed"] is True

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    arch_prim = cfg.submissions_dir / "archive" / "session10_primary_066370.csv"
    arch_hedge = cfg.submissions_dir / "archive" / "session10_hedge_066528.csv"
    tmp_prim = tmp_path / "submission.csv"
    tmp_hedge = tmp_path / "submission_hedge.csv"

    assert arch_prim.exists() and arch_hedge.exists()
    assert tmp_prim.exists() and tmp_hedge.exists()
    assert _sha256(tmp_prim) == _sha256(arch_prim)
    assert _sha256(tmp_hedge) == _sha256(arch_hedge)

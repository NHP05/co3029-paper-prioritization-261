"""Unit and integration tests for Session 9 Caruana ensemble, quality floor, and test-only prior alignment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.optimization.caruana_ensemble import (
    check_forensic_policy_bounds,
    evaluate_only,
    filter_models_by_quality_floor,
    fit_caruana_weights,
    fit_l2_logit_stacker_probs_only,
    load_session9_settings,
    run_session9_caruana_pipeline,
    solve_test_only_prior_shift_delta,
)
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile


@dataclass
class _DummyRes:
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


def test_quality_floor_admits_bge_m3_and_rejects_bge_reranker_and_excludes_weak_s7_s8() -> None:
    cfg = load_config("configs/session9.yaml")
    s9 = load_session9_settings(cfg, "configs/session9.yaml")
    opt_cfg = s9["optimization_s9"]
    s9_enc_names = list((s9["finetuned_encoders_s9"].get("models", {}) or {}).keys())
    cands = [str(x) for x in opt_cfg["candidate_models"]]

    for excluded in (
        "graph_lp_v4_6layer",
        "ft_deberta_v3_large_v3_fixed",
        "ft_modernbert_large_long",
    ):
        assert excluded not in cands

    admitted, adm_recs, rej_recs = filter_models_by_quality_floor(
        candidate_models=cands,
        search_dirs=s9["model_search_dirs"],
        quality_floor=dict(opt_cfg["quality_floor"]),
        s9_encoder_names=s9_enc_names,
    )
    adm_names = {r.name for r in admitted}
    rej_names = {r["name"] for r in rej_recs}

    assert "ft_bge_m3_long1024_v4" in adm_names
    assert "ft_bge_reranker_large_v4" in rej_names
    assert "ft_bge_reranker_large_v4" not in adm_names
    assert len(adm_recs) == len(admitted)


def test_caruana_weights_and_probs_only_stacker_synthetic() -> None:
    rng = np.random.default_rng(123)
    n = 300
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.4, 0.15, 0.15, 0.15, 0.15])
    # Model 0 strongly correlated with y, Models 1 & 2 noisy
    base_logits = np.zeros((n, 5), dtype=np.float64)
    base_logits[np.arange(n), y - 1] += 1.8
    base_logits += rng.normal(scale=0.6, size=(n, 5))
    p0 = np.exp(base_logits - base_logits.max(axis=1, keepdims=True))
    p0 /= p0.sum(axis=1, keepdims=True)
    p1 = rng.dirichlet(np.ones(5) * 2.0, size=n)
    p2 = rng.dirichlet(np.ones(5) * 2.0, size=n)
    arr = np.stack([p0, p1, p2], axis=0)

    w = fit_caruana_weights(
        arr,
        ["f0", "f1", "f2"],
        y,
        n_steps=20,
        init_top_k_cross_family=2,
        do_backward_prune=True,
        loss_weights={"nll": 0.55, "bce": 0.30, "spearman": 0.15},
        logit_space=False,
    )
    assert w.shape == (3,)
    assert np.isclose(np.sum(w), 1.0)
    assert w[0] > w[1] and w[0] > w[2]

    lp = np.log(np.clip(arr, 1e-7, 1.0))
    lp -= np.mean(lp, axis=2, keepdims=True)
    clf, best_c = fit_l2_logit_stacker_probs_only(lp, y, c_grid=[0.001, 0.01, 0.05], seed=42)
    assert best_c in (0.001, 0.01, 0.05)
    assert clf.predict_proba(np.hstack([lp[0], lp[1], lp[2]])).shape == (n, 5)


def test_solve_test_only_prior_shift_delta_keeps_oof_zero_and_matches_vy_expected() -> None:
    n_oof = 200
    n_test = 100
    train_ge_df = pd.DataFrame(
        {
            "id": np.arange(1000, 1000 + n_oof),
            "venue": ["lics"] * 100 + ["cav"] * 100,
            "year": [2022] * 200,
            "Label": ([1] * 70 + [3] * 30) + ([1] * 30 + [4] * 70),
        }
    )
    # Test has more lics (worth rate 0.30) -> expected worth rate = 0.8*0.30 + 0.2*0.70 = 0.38
    test_df = pd.DataFrame(
        {
            "id": np.arange(2000, 2000 + n_test),
            "venue": ["lics"] * 80 + ["cav"] * 20,
            "year": [2022] * 100,
        }
    )
    oof_probs_cal = np.tile(np.array([0.50, 0.125, 0.125, 0.125, 0.125]), (n_oof, 1))
    # Unshifted test has overly optimistic 0.55 worth rate (> 0.38)
    test_probs_cal = np.tile(np.array([0.45, 0.1375, 0.1375, 0.1375, 0.1375]), (n_test, 1))

    res = solve_test_only_prior_shift_delta(
        train_ge_df=train_ge_df,
        test_df=test_df,
        oof_probs_cal=oof_probs_cal,
        test_probs_cal=test_probs_cal,
        bisection_lo=-1.5,
        bisection_hi=0.5,
        bisection_iters=60,
        tolerance_pp=0.15,
    )
    assert res["delta_oof"] == 0.0
    assert res["delta_test_align"] < 0.0
    assert abs(res["residual_pp"]) <= 0.15
    assert res["aligned_test_worth_pct"] == pytest.approx(38.0, abs=0.15)


def test_forensic_policy_bounds_rejects_header_leak_or_missing_ids() -> None:
    rng = np.random.default_rng(7)
    n = 596
    ids = np.arange(1000, 1000 + n)
    ids[20] = 1372
    ids[21] = 1626
    fzm = np.zeros(n, dtype=int)
    fzm[:16] = 1
    venues = np.array(["cav"] * 200 + ["kr"] * 150 + ["lics"] * 150 + ["lpnmr"] * 96)
    auth_miss = np.zeros(n, dtype=int)
    auth_miss[300:340] = 1
    test_df = pd.DataFrame(
        {"id": ids, "is_non_paper_header": fzm, "venue": venues, "is_author_missing": auth_miss}
    )
    prios = np.zeros(n, dtype=np.float64)
    prios[16:400] = rng.uniform(0.5, 4.0, size=384)
    # Keep lpnmr < 97.5% and auth_missing_1 < auth_missing_0; 384 - 40 = 344 kept (57.72%)
    prios[auth_miss == 1] = 0.0
    prios[20] = 5.0
    prios[21] = 5.0

    policy_cfg = {
        "kept_min_pct": 56.0,
        "kept_max_pct": 59.5,
        "max_lpnmr_pct": 97.5,
        "max_mean_prio": 2.80,
    }
    ok, _, _ = check_forensic_policy_bounds(test_df, prios, policy_cfg, mode="primary")
    assert ok is True

    bad_prios = prios.copy()
    bad_prios[0] = 1.0  # non-paper header nonzero
    ok_bad, msg_bad, _ = check_forensic_policy_bounds(test_df, bad_prios, policy_cfg, mode="primary")
    assert ok_bad is False
    assert "non_paper_header_nonzero" in msg_bad

    bad_id = prios.copy()
    bad_id[20] = 0.0  # ID 1372 == 0
    ok_id, msg_id, _ = check_forensic_policy_bounds(test_df, bad_id, policy_cfg, mode="primary")
    assert ok_id is False
    assert "ID_1372_not_positive" in msg_id


def test_session9_caruana_pipeline_and_eval_only_determinism(tmp_path: Path) -> None:
    cfg = load_config("configs/session9.yaml")
    prof_cpu = detect_hardware_profile(force_cpu=True)

    run_dir_1 = tmp_path / "run1"
    run_dir_2 = tmp_path / "run2"

    s1 = run_session9_caruana_pipeline(
        cfg=cfg,
        profile=prof_cpu,
        config_path="configs/session9.yaml",
        eval_only=False,
        out_dir=run_dir_1,
    )
    # Write optimization_log to run_dir_2 so evaluate_only can load it cleanly
    run_dir_2.mkdir(parents=True, exist_ok=True)
    (run_dir_2 / "optimization_log.json").write_text(
        (run_dir_1 / "optimization_log.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    s2 = evaluate_only(
        cfg=cfg,
        profile=prof_cpu,
        config_path="configs/session9.yaml",
        out_dir=run_dir_2,
    )

    assert s1["calibration_source"] == "nested_oof_raw"
    assert s1["delta_oof"] == 0.0
    assert s1["decoupled"] is False
    assert s1["override_decoupled"] is False
    assert s1["winning_channel_mode"] == "prob_derived"
    assert s1["hedge_channel_mode"] == "prob_derived"
    assert s1["use_overrides"] is False
    assert s1["hedge_use_overrides"] is False
    assert s1["gate_passed"] is True
    assert s1["finalized_submissions"] is True
    assert s1["delta_test_align"] <= 0.0
    assert s1["prior_alignment"]["within_tolerance"] is True
    assert set(s1["pool_modes_evaluated"].keys()) == {
        "full_quality_filtered",
        "anti_dc_11",
        "anti_dc_9_tight",
    }
    assert len(s1["pool_strategy_comparison"]) == 12

    # Determinism across runs
    assert s1["nested_primary"]["mean_298"] == pytest.approx(s2["nested_primary"]["mean_298"], abs=1e-12)
    assert s1["nested_hedge"]["mean_298"] == pytest.approx(s2["nested_hedge"]["mean_298"], abs=1e-12)
    assert s1["delta_test_align"] == pytest.approx(s2["delta_test_align"], abs=1e-12)

    with np.load(run_dir_1 / "oof_and_test_predictions.npz") as z1, np.load(
        run_dir_2 / "oof_and_test_predictions.npz"
    ) as z2:
        assert np.allclose(z1["nested_oof_probs_cal"], z2["nested_oof_probs_cal"], atol=1e-12)
        assert np.allclose(z1["test_prios_primary"], z2["test_prios_primary"], atol=1e-12)
        assert np.allclose(z1["test_prios_hedge"], z2["test_prios_hedge"], atol=1e-12)

    for fname in (
        "ensemble_summary.json",
        "optimization_log.json",
        "leaderboard_session9.csv",
        "prior_shift_audit.csv",
        "oof_and_test_predictions.npz",
        "oof_error_analysis.csv",
        "correlation_matrix_mu.csv",
        "correlation_matrix_mu_spearman.csv",
        "cutoff_tradeoff.csv",
        "calibration_curve.csv",
        "submission.csv",
        "submission_hedge.csv",
    ):
        assert (run_dir_1 / fname).exists(), f"Missing {fname}"

    cav = s1["cav_dnn_rank_comparison"]
    assert cav["monitor_ids"] == [1747, 1925, 1627, 1837, 1710, 1648, 751]
    assert "S9_Primary" in cav["by_submission"]
    assert "S9_Hedge" in cav["by_submission"]
    assert len(cav["table"]) == 7


def test_finalized_session9_artifacts_submissions_and_archive_integrity() -> None:
    """Verify persisted artifacts/session9/ensemble_summary.json, finalized submissions, and untouched archives."""
    summary_path = Path("artifacts/session9/ensemble_summary.json")
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["calibration_source"] == "nested_oof_raw"
    assert summary["strict_nested_calibration"] is True
    assert summary["decoupled"] is False
    assert summary["override_decoupled"] is False
    assert summary["delta_oof"] == 0.0
    assert summary["delta_test_align"] <= 0.0
    assert summary["gate_passed"] is True
    assert summary["finalized_submissions"] is True
    assert set(summary["pool_modes_evaluated"].keys()) == {
        "full_quality_filtered",
        "anti_dc_11",
        "anti_dc_9_tight",
    }
    assert len(summary["pool_strategy_comparison"]) == 12
    assert summary["benchmark_gate"]["gate_passed"] is True

    test_df = pd.read_parquet("artifacts/session1/test_clean.parquet")
    sample_sub = pd.read_csv("data/raw/Submission.csv")
    fzm_test = (test_df["is_non_paper_header"].to_numpy() == 1)

    for sub_path in (Path("submissions/submission.csv"), Path("submissions/submission_hedge.csv")):
        assert sub_path.exists()
        df = pd.read_csv(sub_path)
        assert list(df.columns) == ["id", "priority"]
        assert len(df) == 596
        assert np.array_equal(df["id"].to_numpy(), sample_sub["id"].to_numpy())
        prio = df["priority"].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(prio))
        assert np.all((prio >= 0.0) & (prio <= 10.0))
        assert np.all(prio[fzm_test] == 0.0)

    # Zero contamination of submissions/archive/*
    s8_prim = pd.read_csv("submissions/archive/session8_primary_064504.csv")
    s8_hdg = pd.read_csv("submissions/archive/session8_hedge_065108.csv")
    s9_prim = pd.read_csv("submissions/submission.csv")
    assert len(s8_prim) == 596 and len(s8_hdg) == 596
    assert not np.allclose(s9_prim["priority"].to_numpy(), s8_prim["priority"].to_numpy())

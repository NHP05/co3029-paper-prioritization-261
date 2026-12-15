"""Unit and contract tests for Session 8 WP3 blending, prior-shift guard, and artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from src.features.stage2_full2494_bridge import load_session8_settings
from src.optimization.blending import (
    LogitSpaceStacker,
    apply_prior_shift_logit_adjustment,
    evaluate_nested_meta_cv,
    venue_aware_meta_blend,
)
from src.optimization.iterative_search import _decompose_test_prior_shift
from src.utils.config import load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets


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


def _make_synthetic_venue_models(n: int = 660, seed: int = 123):
    rng = np.random.default_rng(seed)
    venues = rng.choice(["lics", "cav", "kr", "lpnmr"], size=n, p=[0.34, 0.36, 0.22, 0.08])
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    v_shift = np.where(venues == "lpnmr", 0.7, np.where(venues == "kr", 0.4, -0.15))
    latent = 1.3 * x1 + 1.0 * x2 + v_shift
    y_true = np.clip(np.digitize(latent, [-1.0, -0.2, 0.5, 1.2]) + 1, 1, 5).astype(np.int64)
    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)

    def _mk(sig: np.ndarray, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits = np.column_stack([-0.9 * sig, -0.3 * sig, np.zeros(n), 0.35 * sig, 0.85 * sig]) * scale
        logits -= logits.max(axis=1, keepdims=True)
        p5 = np.exp(logits)
        p5 /= p5.sum(axis=1, keepdims=True)
        return p5, np.clip(1.0 - p5[:, 0], 1e-4, 1.0 - 1e-4), np.clip(p5 @ gains, 0.0, 1.0)

    p1, pw1, mu1 = _mk(x1 + 0.25 * v_shift + 0.25 * rng.normal(size=n), scale=1.4)
    p2, pw2, mu2 = _mk(x2 + 0.20 * v_shift + 0.25 * rng.normal(size=n), scale=0.9)
    ids = np.arange(1000, 1000 + n, dtype=np.int64)
    fzm = np.zeros(n, dtype=bool)
    m1 = _DummyModelResult("m1", "f1", p1, pw1, mu1, p1, pw1, mu1)
    m2 = _DummyModelResult("m2", "f2", p2, pw2, mu2, p2, pw2, mu2)
    return ids, y_true, fzm, venues, [m1, m2]


def test_apply_prior_shift_logit_adjustment_properties() -> None:
    """Verify sum=1, identity at delta=0.0, monotonic p_worth reduction, and preserved worth ratios."""
    rng = np.random.default_rng(7)
    raw = rng.dirichlet([2.0, 1.5, 1.2, 1.0, 0.8], size=120)

    p0 = apply_prior_shift_logit_adjustment(raw, 0.0)
    assert p0.dtype == np.float64
    assert np.allclose(p0.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(p0, raw / raw.sum(axis=1, keepdims=True), atol=1e-12)

    prev_worth = 1.0 - p0[:, 0]
    base_ratios = p0[:, 2:] / np.maximum(p0[:, 1:2], 1e-12)
    for delta in (-0.05, -0.10, -0.20, -0.35):
        p_adj = apply_prior_shift_logit_adjustment(raw, delta)
        assert np.allclose(p_adj.sum(axis=1), 1.0, atol=1e-12)
        assert np.all(p_adj > 0.0)
        cur_worth = 1.0 - p_adj[:, 0]
        assert np.all(cur_worth < prev_worth)
        cur_ratios = p_adj[:, 2:] / np.maximum(p_adj[:, 1:2], 1e-12)
        assert np.allclose(cur_ratios, base_ratios, atol=1e-7)
        prev_worth = cur_worth


def test_venue_aware_meta_blend_and_nested_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify venue_aware_meta_blend and invariance of nested calibration to full_raw perturbations."""
    ids, y_true, fzm, venues, models = _make_synthetic_venue_models(n=660, seed=55)

    vb = venue_aware_meta_blend(
        ids_ge=ids,
        y_ge=y_true,
        force_zero_ge=fzm,
        results=models,
        venue_labels=venues,
        reg_lambda=0.012,
        n_meta_folds=3,
        n_trials=15,
        seed=42,
        shrinkage_grid=(0.15, 0.30, 0.50),
    )
    assert vb["calibration_source"] == "nested_oof_raw"
    assert vb["best_shrinkage"] in {0.15, 0.30, 0.50}
    assert set(vb["shrinkage_comparison"].keys()) == {0.15, 0.30, 0.50}

    orig_fit = LogitSpaceStacker.fit
    orig_predict = LogitSpaceStacker.predict

    def _run_meta(perturb_full: bool) -> dict:
        def _patched_fit(self: LogitSpaceStacker, probs_list, p_list, mu_list, y_arr):
            self._is_full_fit_s8 = len(y_arr) == len(y_true)
            return orig_fit(self, probs_list, p_list, mu_list, y_arr)

        def _patched_predict(self: LogitSpaceStacker, probs_list, p_list, mu_list):
            p5, pw, mu = orig_predict(self, probs_list, p_list, mu_list)
            if perturb_full and getattr(self, "_is_full_fit_s8", False):
                sharp = np.power(np.clip(p5, 1e-6, 1.0), 3.0)
                sharp /= np.sum(sharp, axis=1, keepdims=True)
                return sharp, np.clip(pw * 0.4 + 0.5, 1e-5, 1.0 - 1e-5), np.clip(mu * 0.4 + 0.4, 0.0, 1.0)
            return p5, pw, mu

        monkeypatch.setattr(LogitSpaceStacker, "fit", _patched_fit)
        monkeypatch.setattr(LogitSpaceStacker, "predict", _patched_predict)
        return evaluate_nested_meta_cv(
            ids_ge=ids,
            y_ge=y_true,
            force_zero_ge=fzm,
            results=models,
            reg_lambda=0.012,
            n_meta_folds=3,
            n_trials=12,
            seed=42,
            venue_labels=venues,
            strict_nested_calibration=True,
            allowed_strategies=["l1_simplex", "l2_logit_stacker", "venue_aware_meta_blend"],
            venue_blend_shrinkage_grid=(0.15, 0.30, 0.50),
        )

    res_a = _run_meta(perturb_full=False)
    res_b = _run_meta(perturb_full=True)
    assert res_a["calibration_source"] == "nested_oof_raw"
    assert res_a["strict_nested_calibration"] is True
    assert res_a["temperature"] == pytest.approx(res_b["temperature"], abs=1e-12)
    assert res_a["platt_p"]["a"] == pytest.approx(res_b["platt_p"]["a"], abs=1e-12)
    assert res_a["platt_p"]["b"] == pytest.approx(res_b["platt_p"]["b"], abs=1e-12)


def test_decompose_test_prior_shift_exact_math() -> None:
    """Verify exact (venue, year) composition shift + spurious drift decomposition."""
    train_ge_df = pd.DataFrame(
        {
            "venue": ["cav", "cav", "lics", "lics", "kr", "lpnmr"],
            "year": [2020, 2020, 2021, 2021, 2022, 2022],
            "Label": [1, 3, 1, 1, 5, 5],  # cav=0.5, lics=0.0, kr=1.0, lpnmr=1.0 -> mean=3/6=50.0%
        }
    )
    test_df = pd.DataFrame(
        {
            "venue": ["cav", "kr", "lpnmr", "lics"],
            "year": [2020, 2022, 2022, 2021],
        }
    )
    # expected_test_worth_vy = (0.5 + 1.0 + 1.0 + 0.0) / 4 = 62.5%
    oof_p = np.full(6, 0.65)
    test_p = np.full(4, 0.68)
    oof_pr = np.ones(6)
    test_pr = np.ones(4)

    df, summary = _decompose_test_prior_shift(train_ge_df, test_df, oof_p, test_p, oof_pr, test_pr)
    all_row = df[df["venue"] == "ALL"].iloc[0]
    assert all_row["expected_test_worth_vy"] == pytest.approx(62.5, abs=1e-6)
    assert all_row["true_composition_shift_pp"] == pytest.approx(62.5 - 50.0, abs=1e-6)
    assert all_row["total_pred_shift_pp"] == pytest.approx(3.0, abs=1e-6)
    assert all_row["spurious_drift_pp"] == pytest.approx(
        all_row["total_pred_shift_pp"] - all_row["true_composition_shift_pp"], abs=1e-6
    )
    assert "overall" in summary and "by_venue" in summary


def test_session8_wp3_artifacts_and_anti_drift_contracts() -> None:
    """Verify all Session 8 WP3 artifacts, nested calibration, subvenue AUCs, and Anti-Drift bounds."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    s8_dir = cfg.project_root / "artifacts" / "session8"

    req = (
        "ensemble_summary.json",
        "optimization_log.json",
        "leaderboard_session8.csv",
        "prior_shift_audit.csv",
        "oof_and_test_predictions.npz",
        "oof_error_analysis.csv",
        "correlation_matrix_mu.csv",
        "correlation_matrix_mu_spearman.csv",
        "cutoff_tradeoff.csv",
        "calibration_curve.csv",
    )
    for fn in req:
        p = s8_dir / fn
        assert p.exists(), f"Missing Session 8 WP3 artifact: {p}"

    es = json.loads((s8_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    assert es["session"] == "session8"
    assert es["calibration_source"] == "nested_oof_raw"
    assert es["strict_nested_calibration"] is True

    # Prior-shift decomposition present in both summary & CSV
    decomp = es["prior_shift_decomposition"]["primary_shifted"]["overall"]
    for key in ("expected_test_worth_vy", "true_composition_shift_pp", "total_pred_shift_pp", "spurious_drift_pp"):
        assert key in decomp and np.isfinite(float(decomp[key]))
    ps_df = pd.read_csv(s8_dir / "prior_shift_audit.csv")
    assert {"expected_test_worth_vy", "true_composition_shift_pp", "total_pred_shift_pp", "spurious_drift_pp"}.issubset(
        set(ps_df.columns)
    )

    # Canonical subvenue AUCs present in summary and leaderboard
    for mode_k in ("primary", "hedge"):
        sv_map = es["canonical_subvenue_aucs"][mode_k]
        for sv in ("overall", "lics_main", "cav_main", "kr_main", "lpnmr_main"):
            assert 0.5 < float(sv_map[sv]) <= 1.0

    lb = pd.read_csv(s8_dir / "leaderboard_session8.csv")
    assert len(lb) >= 25  # >= 23 base models + Primary + Hedge rows
    assert {"lics_main", "cav_main", "kr_main", "lpnmr_main"}.issubset(set(lb.columns))

    # Anti-Drift bounds read dynamically from configs/session8.yaml
    opt_cfg = s8["optimization_s8"]
    prim_cfg = opt_cfg["primary_anti_drift"]
    hdg_cfg = opt_cfg["hedge_anti_drift"]

    ad_p = es["anti_drift_primary"]
    assert ad_p["passed"] is True
    assert float(prim_cfg["kept_min_pct"]) <= float(ad_p["test_kept_pct"]) <= float(prim_cfg["kept_max_pct"])
    assert float(prim_cfg["lics_min_pct"]) <= float(ad_p["venue_kept_pct"]["lics"]) <= float(prim_cfg["lics_max_pct"])
    assert float(ad_p["venue_kept_pct"]["lpnmr"]) < float(prim_cfg["max_lpnmr_pct"])
    assert float(ad_p["auth_missing_1_kept_rate"]) < float(ad_p["auth_missing_0_kept_rate"])
    assert float(ad_p["auth_missing_1_mean_prio"]) < float(prim_cfg["max_mean_prio"])
    assert float(ad_p["overall_mean_prio"]) < float(prim_cfg["max_mean_prio"])
    assert int(ad_p["non_paper_headers_zero"]) == 16
    assert float(ad_p["id_1372_prio"]) > 0.0 and float(ad_p["id_1626_prio"]) > 0.0

    ad_h = es["anti_drift_hedge"]
    assert ad_h["passed"] is True
    assert float(hdg_cfg["kept_min_pct"]) <= float(ad_h["test_kept_pct"]) <= float(hdg_cfg["kept_max_pct"])
    assert float(ad_h["venue_kept_pct"]["lpnmr"]) < float(hdg_cfg["max_lpnmr_pct"])
    assert float(ad_h["auth_missing_1_kept_rate"]) < float(ad_h["auth_missing_0_kept_rate"])
    assert float(ad_h["auth_missing_1_mean_prio"]) < float(hdg_cfg["max_mean_prio"])
    assert float(ad_h["overall_mean_prio"]) < float(hdg_cfg["max_mean_prio"])
    assert int(ad_h["non_paper_headers_zero"]) == 16
    assert float(ad_h["id_1372_prio"]) > 0.0 and float(ad_h["id_1626_prio"]) > 0.0

    delta_pp = float(ad_p["test_kept_pct"]) - float(ad_h["test_kept_pct"])
    assert float(hdg_cfg["delta_below_primary_min_pp"]) - 1e-6 <= delta_pp <= float(hdg_cfg["delta_below_primary_max_pp"]) + 1e-6

    # Verify submission CSVs directly against cleaned Test.csv
    _, test_raw, _ = load_raw_datasets(cfg)
    test_clean = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    assert len(test_clean) == 596
    fzm = test_clean["is_non_paper_header"].to_numpy() == 1
    ids = test_clean["id"].to_numpy(dtype=np.int64)

    for archive in ("session8_primary_064504.csv", "session8_hedge_065108.csv"):
        sub_df = pd.read_csv(cfg.submissions_dir / "archive" / archive)
        assert list(sub_df.columns) == ["id", "priority"]
        assert len(sub_df) == 596
        assert np.array_equal(sub_df["id"].to_numpy(dtype=np.int64), ids)
        prios = sub_df["priority"].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(prios)) and np.all(prios >= 0.0)
        assert np.all(prios[fzm] == 0.0)
        assert float(prios[ids == 1372][0]) > 0.0
        assert float(prios[ids == 1626][0]) > 0.0

    # Archived Session 6 submissions remain intact
    for arch in ("session6_primary_064975.csv", "session6_hedge_065023.csv"):
        ap = cfg.submissions_dir / "archive" / arch
        assert ap.exists() and len(pd.read_csv(ap)) == 596

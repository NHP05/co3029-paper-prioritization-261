"""Unit and integration test suite for Milestone M5:

High-SNR Feature Distillation, Model Calibration, and Direct MC-298 Meta-Stacker.
Implements the 10 canonical test specifications defined in PROJECT.md and spec_miner_m5.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.features.feature_distillation import DISTILLED_60_FEATURE_NAMES, FeatureDistiller
from src.features.feature_pipeline import FoldDataset
from src.metrics.competition_metric import CompetitionMetric
from src.models.calibrator import (
    CrossVennAbersOrdinalCalibrator,
    cumulative_to_outputs,
    enforce_cumulative_monotonicity,
    pava_nonincreasing_1d,
)
from src.models.common import FoldModelResult
from src.models.meta_stacker import ConvexNonNegativeMetaStacker


def _make_dummy_fold_dataset(
    n_train: int = 80,
    n_val: int = 20,
    n_test: int = 30,
    n_features: int = 120,
    include_canonical_features: bool = True,
    seed: int = 42,
) -> FoldDataset:
    """Creates a deterministic FoldDataset fixture for distillation testing."""
    rng = np.random.RandomState(seed)

    if include_canonical_features:
        extra_names = [f"extra_feature_{i}" for i in range(n_features - len(DISTILLED_60_FEATURE_NAMES))]
        feature_names = list(DISTILLED_60_FEATURE_NAMES) + extra_names
    else:
        feature_names = [f"synth_feature_{i}" for i in range(n_features)]

    n_f = len(feature_names)
    X_tr = rng.randn(n_train, n_f).astype(np.float32)
    y_tr = rng.randint(1, 6, size=n_train)
    X_va = rng.randn(n_val, n_f).astype(np.float32)
    y_va = rng.randint(1, 6, size=n_val)
    X_te = rng.randn(n_test, n_f).astype(np.float32)

    return FoldDataset(
        fold=0,
        X_train_fold=X_tr,
        y_train_fold=y_tr,
        X_val_fold=X_va,
        y_val_fold=y_va,
        X_test_fold_k=X_te,
        train_ids=np.arange(n_train),
        val_ids=np.arange(n_train, n_train + n_val),
        test_ids=np.arange(1000, 1000 + n_test),
        train_idx=np.arange(n_train),
        val_idx=np.arange(n_train, n_train + n_val),
        feature_names=feature_names,
        feature_groups={},
        train_meta=[{"venue": "cav", "is_frontmatter": False, "is_target_domain": True} for _ in range(n_train)],
        val_meta=[{"venue": "cav", "is_frontmatter": False, "is_target_domain": True} for _ in range(n_val)],
        test_meta=[{"venue": "cav", "is_frontmatter": False, "is_target_domain": True} for _ in range(n_test)],
    )


# 1. Feature Distillation Dimension and Finite Contract
def test_feature_distillation_dimension_and_finite_contract() -> None:
    """Verifies distilled matrix column count is strictly in [45, 65], dense, and free of NaNs/Infs."""
    fd = _make_dummy_fold_dataset(n_features=120, include_canonical_features=True)
    distiller = FeatureDistiller(target_dim=60)
    distilled_fd = distiller.distill_fold(fd)

    assert 45 <= distilled_fd.X_train_fold.shape[1] <= 65
    assert distilled_fd.X_train_fold.shape[1] == 60
    assert distilled_fd.X_train_fold.shape[1] == distilled_fd.X_val_fold.shape[1] == distilled_fd.X_test_fold_k.shape[1]
    assert len(distilled_fd.feature_names) == distilled_fd.X_train_fold.shape[1]
    assert np.all(np.isfinite(distilled_fd.X_train_fold))
    assert np.all(np.isfinite(distilled_fd.X_val_fold))
    assert np.all(np.isfinite(distilled_fd.X_test_fold_k))


# 2. Feature Distillation Category Budget Representation
def test_feature_distillation_category_budget_representation() -> None:
    """Verifies that all 5 semantic categories are adequately represented in distilled outputs."""
    fd = _make_dummy_fold_dataset(n_features=120, include_canonical_features=True)
    distiller = FeatureDistiller(target_dim=60)
    distilled_fd = distiller.distill_fold(fd)

    distilled_groups = distiller.get_category_groups(distilled_fd.feature_names)

    assert len(distilled_groups["probes"]) >= 4
    assert len(distilled_groups["cross_encoder"]) >= 4
    assert len(distilled_groups["author_graph"]) >= 4
    assert len(distilled_groups["geometry_patterns"]) >= 4
    assert len(distilled_groups["domain_scholarly"]) >= 4
    assert sum(len(v) for v in distilled_groups.values()) == distilled_fd.X_train_fold.shape[1]


# 3. Feature Distillation Zero Leakage Across Folds
def test_feature_distillation_zero_leakage_across_folds() -> None:
    """Verifies that distillation feature selection uses only feature schema without validation/test leakage."""
    fd_orig = _make_dummy_fold_dataset(n_features=100, seed=123)
    distiller = FeatureDistiller(target_dim=60)
    dist_orig = distiller.distill_fold(fd_orig)

    # Mutate validation and test features and validation labels arbitrarily
    rng = np.random.RandomState(999)
    fd_corrupted = _make_dummy_fold_dataset(n_features=100, seed=123)
    fd_corrupted.X_val_fold += rng.randn(*fd_corrupted.X_val_fold.shape).astype(np.float32) * 50.0
    fd_corrupted.y_val_fold = rng.permutation(fd_corrupted.y_val_fold)
    fd_corrupted.X_test_fold_k *= -3.0

    dist_corrupted = distiller.distill_fold(fd_corrupted)

    assert dist_orig.feature_names == dist_corrupted.feature_names
    assert np.array_equal(dist_orig.X_train_fold, dist_corrupted.X_train_fold)


# 4. PAVA Monotonicity Known Pathological Vectors
def test_pava_monotonicity_known_pathological_vectors() -> None:
    """Verifies exact mathematical behavior of PAVA on known non-monotonic and boundary inputs."""
    # 1. Strictly inverted vector -> pools to uniform block equal to their mean 0.5
    v_inv = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float64)
    p_inv = pava_nonincreasing_1d(v_inv)
    assert np.allclose(p_inv, [0.5, 0.5, 0.5, 0.5])

    # 2. Already monotonic -> unchanged
    v_mono = np.array([0.8, 0.6, 0.4, 0.2], dtype=np.float64)
    p_mono = pava_nonincreasing_1d(v_mono)
    assert np.allclose(p_mono, [0.8, 0.6, 0.4, 0.2])

    # 3. Out of bounds elements -> monotonic and strictly clipped to [0.0, 1.0]
    v_bound = np.array([-0.2, 0.9, 0.3, 1.4], dtype=np.float64)
    p_bound = pava_nonincreasing_1d(v_bound)
    assert np.all(np.diff(p_bound) <= 1e-12)
    assert np.all((p_bound >= 0.0) & (p_bound <= 1.0))

    # 4. Single violator in middle: [0.8, 0.2, 0.5, 0.1] -> [0.8, 0.35, 0.35, 0.1]
    v_mid = np.array([0.8, 0.2, 0.5, 0.1], dtype=np.float64)
    p_mid = pava_nonincreasing_1d(v_mid)
    assert np.allclose(p_mid, [0.8, 0.35, 0.35, 0.1])


# 5. Calibrator Target-1781 Strict Isolation
def test_calibrator_target_1781_strict_isolation() -> None:
    """Verifies that Hist-713 (id < 713) rows have zero mathematical impact on Target-1781 calibrated outputs."""
    rng = np.random.RandomState(42)
    n_train = 200
    n_folds = 4
    n_test = 40

    is_target = np.array([True] * 100 + [False] * 100)
    is_fm = np.zeros(n_train, dtype=bool)
    folds = rng.randint(0, n_folds, size=n_train)
    y_clean = rng.randint(1, 6, size=n_train)

    raw_oof = np.column_stack([
        np.clip((y_clean >= c).astype(float) * 0.7 + rng.uniform(0.05, 0.25, size=n_train), 0.01, 0.99)
        for c in (2, 3, 4, 5)
    ])
    raw_test = np.tile(np.linspace(0.8, 0.2, 4), (n_folds, n_test, 1))

    calibrator_1 = CrossVennAbersOrdinalCalibrator(method="hybrid_venn_abers")
    oof_1 = calibrator_1.fit_transform_oof(raw_oof, y_clean, folds, is_target, is_fm)
    test_1 = calibrator_1.predict(raw_test, is_frontmatter=np.zeros(n_test, dtype=bool))

    # Invert Hist-713 labels entirely (y <- 6 - y for is_target=False)
    y_inv = y_clean.copy()
    y_inv[~is_target] = 6 - y_inv[~is_target]

    calibrator_2 = CrossVennAbersOrdinalCalibrator(method="hybrid_venn_abers")
    oof_2 = calibrator_2.fit_transform_oof(raw_oof, y_inv, folds, is_target, is_fm)
    test_2 = calibrator_2.predict(raw_test, is_frontmatter=np.zeros(n_test, dtype=bool))

    # Assert exactly 0.0 deviation on Target-1781 rows and Test predictions
    assert np.allclose(oof_1["cum_probs"][is_target], oof_2["cum_probs"][is_target], atol=1e-12)
    assert np.allclose(oof_1["g_hat"][is_target], oof_2["g_hat"][is_target], atol=1e-12)
    assert np.allclose(oof_1["r_hat"][is_target], oof_2["r_hat"][is_target], atol=1e-12)
    assert np.allclose(test_1["g_hat"], test_2["g_hat"], atol=1e-12)


# 6. Calibrator 5-Class Simplex Contract
def test_calibrator_5class_simplex_contract() -> None:
    """Verifies that calibrated cumulative probabilities map to a valid 5-class PMF satisfying simplex axioms."""
    P_raw = np.array([
        [0.9, 0.7, 0.4, 0.1],
        [0.85, 0.60, 0.35, 0.05],
        [0.50, 0.50, 0.20, 0.00],
        [0.80, 0.80, 0.80, 0.80],
    ], dtype=np.float64)
    P_mono = enforce_cumulative_monotonicity(P_raw)
    r_hat, g_hat, probs_5class = cumulative_to_outputs(P_mono)

    assert probs_5class.shape == (4, 5)
    assert np.all(probs_5class >= -1e-12)
    assert np.allclose(np.sum(probs_5class, axis=1), 1.0, atol=1e-12)

    # Check expectation matches g_hat
    weights_expectation = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    expected_gain_check = np.sum(probs_5class * weights_expectation, axis=1)
    assert np.allclose(g_hat, expected_gain_check, atol=1e-12)

    # Check survival matches r_hat = P(y >= 2)
    assert np.allclose(r_hat, np.sum(probs_5class[:, 1:], axis=1), atol=1e-12)


# 7. Calibrator Frontmatter Quarantine
def test_calibrator_frontmatter_quarantine() -> None:
    """Verifies that frontmatter records are quarantined and assigned strictly 0.0 probability."""
    N_tr = 40
    fm_mask_tr = np.array([False, True, False, True] * 10)
    folds = np.repeat([0, 1], 20)
    is_target = np.ones(N_tr, dtype=bool)
    y_tr = np.random.choice([1, 2, 3, 4, 5], size=N_tr)
    raw_cum_tr = np.tile([0.8, 0.6, 0.4, 0.2], (N_tr, 1))

    calibrator = CrossVennAbersOrdinalCalibrator(method="hybrid_venn_abers")
    oof_pred = calibrator.fit_transform_oof(
        raw_cum_oof=raw_cum_tr,
        y=y_tr,
        folds=folds,
        is_target_domain=is_target,
        is_frontmatter=fm_mask_tr,
    )

    # Verify OOF frontmatter quarantine
    assert np.all(oof_pred["cum_probs"][fm_mask_tr] == 0.0)
    assert np.all(oof_pred["r_hat"][fm_mask_tr] == 0.0)
    assert np.all(oof_pred["g_hat"][fm_mask_tr] == 0.0)
    assert np.allclose(oof_pred["probs_5class"][fm_mask_tr], [1.0, 0.0, 0.0, 0.0, 0.0])

    # Verify Test predict frontmatter quarantine
    N_te = 10
    fm_mask_te = np.array([False, True, False, True, False, False, True, False, False, False])
    raw_cum_te = np.tile([0.8, 0.6, 0.4, 0.2], (2, N_te, 1))  # 2 folds

    test_pred = calibrator.predict(raw_cum_te, is_frontmatter=fm_mask_te)
    assert np.all(test_pred["cum_probs"][fm_mask_te] == 0.0)
    assert np.all(test_pred["r_hat"][fm_mask_te] == 0.0)
    assert np.all(test_pred["g_hat"][fm_mask_te] == 0.0)
    assert np.allclose(test_pred["probs_5class"][fm_mask_te], [1.0, 0.0, 0.0, 0.0, 0.0])


# 8. Meta-Stacker Simplex Constraint
def test_meta_stacker_simplex_constraint() -> None:
    """Verifies that meta-stacker weights satisfy the convex simplex constraint w_i >= 0, sum w_i = 1."""
    rng = np.random.RandomState(42)
    X = rng.uniform(0.1, 0.9, size=(120, 5))
    z = rng.randint(0, 2, size=120)

    stacker = ConvexNonNegativeMetaStacker()
    w = stacker._fit_simplex_weights(X, z)

    assert len(w) == 5
    assert np.all(w >= -1e-15)
    assert np.isclose(np.sum(w), 1.0, atol=1e-12)


# 9. Direct MC-298 Meta-Stacker Optimization Gain
def test_direct_mc298_meta_stacker_optimization_gain() -> None:
    """Verifies that direct MC-298 meta-stacker achieves equal or higher score than equal-weight and warm-start baselines."""
    rng = np.random.RandomState(42)
    n = 100
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.3, 0.3, 0.2, 0.1, 0.1])
    ids = np.arange(n)

    # Base model 1: strong correlation with y
    m1 = np.clip((y - 1) / 4.0 + rng.uniform(-0.15, 0.15, size=n), 0.05, 0.95)
    # Base model 2: noisy correlation
    m2 = np.clip((y >= 2).astype(float) * 0.5 + rng.uniform(0.1, 0.4, size=n), 0.05, 0.95)
    # Base model 3: weak/uninformative
    m3 = rng.uniform(0.2, 0.8, size=n)

    X = np.column_stack([m1, m2, m3])
    stacker = ConvexNonNegativeMetaStacker()

    w_warm = stacker._fit_simplex_weights(X, (y >= 2).astype(int))
    w_opt = stacker._optimize_mc298_weights(X=X, y=y, ids=ids, w_warm=w_warm)
    w_unif = np.full(3, 1.0 / 3.0)

    score_opt = CompetitionMetric.compute_scale_aligned_metrics(X @ w_opt, y, ids)["Score"]
    score_warm = CompetitionMetric.compute_scale_aligned_metrics(X @ w_warm, y, ids)["Score"]
    score_unif = CompetitionMetric.compute_scale_aligned_metrics(X @ w_unif, y, ids)["Score"]

    assert score_opt >= score_warm - 1e-12
    assert score_opt >= score_unif - 1e-12
    assert np.all(w_opt >= -1e-15)
    assert np.isclose(np.sum(w_opt), 1.0, atol=1e-12)


# 10. Meta-Stacker Degenerate and Edge Cases
def test_meta_stacker_degenerate_and_edge_cases() -> None:
    """Verifies stability under degenerate inputs (M=1, all-zero, constant labels)."""
    stacker = ConvexNonNegativeMetaStacker()

    # 1. Single model (M=1) -> weight is [1.0]
    X_single = np.random.rand(40, 1)
    z_single = np.random.randint(0, 2, size=40)
    w_single = stacker._fit_simplex_weights(X_single, z_single)
    assert np.allclose(w_single, [1.0])

    # 2. All-zero predictions -> uniform weights
    X_zeros = np.zeros((40, 3))
    z_zeros = np.random.randint(0, 2, size=40)
    w_zeros = stacker._fit_simplex_weights(X_zeros, z_zeros)
    assert np.allclose(w_zeros, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    # 3. Constant labels (all 0 or all 1) -> uniform weights gracefully
    X_rand = np.random.rand(40, 3)
    z_const = np.zeros(40, dtype=int)
    w_const = stacker._fit_simplex_weights(X_rand, z_const)
    assert np.allclose(w_const, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    # 4. Direct MC-298 on constant labels -> gracefully returns warm start without crashing
    w_opt_const = stacker._optimize_mc298_weights(X_rand, y=np.ones(40, dtype=int), ids=np.arange(40), w_warm=w_const)
    assert np.allclose(w_opt_const, w_const)

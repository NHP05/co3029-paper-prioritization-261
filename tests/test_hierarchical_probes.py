"""Unit tests for Milestone M4: Embedding Space Expansion & Hierarchical Multi-Task Probes."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from src.features._utils import l2_normalize
from src.features.feature_pipeline import build_all_folds
from src.features.prototype_and_text_miner import (
    TARGET_VENUES,
    PrototypeAndTextMiner,
    compute_fused_embedding,
)


def _create_synthetic_dataset(
    n_samples: int = 60,
    n_dim: int = 16,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Generates synthetic dataset for hierarchical probe testing."""
    rng = np.random.default_rng(seed)
    venues = ["cav", "lics", "kr", "lpnmr"]

    rows = []
    for i in range(n_samples):
        pid = 700 + i
        v = venues[i % len(venues)]
        # Bias labels by venue: cav/lics higher, kr/lpnmr lower
        if v in ("cav", "lics"):
            label = float(rng.choice([3.0, 4.0, 5.0], p=[0.2, 0.4, 0.4]))
        else:
            label = float(rng.choice([1.0, 2.0, 3.0], p=[0.5, 0.3, 0.2]))

        rows.append({
            "id": pid,
            "title": f"Formal Analysis and Verification Study Case {i}",
            "venue": v,
            "year": 2021 + (i % 4),
            "authors": f"Author_{i % 7}, Author_{i % 5}",
            "doi": f"10.1000/probe_test_{i}",
            "paper_role": "THEORY_ALGO",
            "is_frontmatter": False,
            "is_target_domain": pid >= 713,
            "concepts": "formal_verification;model_checking;sat_smt_solving",
            "abstract_or_tldr": f"We investigate automated verification and decision procedures in case {i}.",
            "Label": label,
        })
    df = pd.DataFrame(rows)

    # Synthetic embeddings
    raw_emb = rng.normal(size=(n_samples, n_dim)).astype(np.float32)
    embs = {"sciembed_149m": l2_normalize(raw_emb)}
    return df, embs


def test_canonical_probe_columns_registered_and_bounded() -> None:
    """Verifies that all 4 canonical probe columns are registered and strictly bounded in [0.0, 1.0]."""
    train_df, train_embs = _create_synthetic_dataset(n_samples=60, seed=101)
    val_df, val_embs = _create_synthetic_dataset(n_samples=20, seed=202)

    miner = PrototypeAndTextMiner(svd_dim=16, seed=42)
    miner.fit(train_df, train_embeddings=train_embs)

    fnames, groups = miner.feature_names_and_groups()

    canonical_cols = [
        "probe_joint_target_w_pos",
        "probe_joint_target_w_grade",
        "probe_venue_interact_pos",
        "probe_venue_interact_grade",
    ]

    # 1. Presence in feature names and in joint_probes group
    for col in canonical_cols:
        assert col in fnames, f"Expected canonical column '{col}' to be in feature_names."
        col_idx = fnames.index(col)
        assert col_idx in groups.get("joint_probes", []), (
            f"Expected '{col}' (idx {col_idx}) to be registered in 'joint_probes' group."
        )

    # 2. Extract train OOF and val features
    x_tr_oof = miner.transform_train_oof()
    x_val = miner.transform(val_df, val_embs)

    assert x_tr_oof.shape[0] == len(train_df)
    assert x_tr_oof.shape[1] == len(fnames)
    assert x_val.shape[0] == len(val_df)
    assert x_val.shape[1] == len(fnames)

    # 3. Check for zero NaNs and zero Infs
    assert not np.isnan(x_tr_oof).any(), "x_tr_oof contains NaNs."
    assert not np.isinf(x_tr_oof).any(), "x_tr_oof contains Infs."
    assert not np.isnan(x_val).any(), "x_val contains NaNs."
    assert not np.isinf(x_val).any(), "x_val contains Infs."

    # 4. Strict boundedness in [0.0, 1.0] for canonical columns
    for col in canonical_cols:
        c_idx = fnames.index(col)
        tr_vals = x_tr_oof[:, c_idx]
        val_vals = x_val[:, c_idx]
        assert np.all(tr_vals >= 0.0) and np.all(tr_vals <= 1.0), (
            f"Train OOF column '{col}' out of bounds [0.0, 1.0]: min={tr_vals.min()}, max={tr_vals.max()}"
        )
        assert np.all(val_vals >= 0.0) and np.all(val_vals <= 1.0), (
            f"Val column '{col}' out of bounds [0.0, 1.0]: min={val_vals.min()}, max={val_vals.max()}"
        )


def test_venue_interaction_differentiation_for_identical_text() -> None:
    """Verifies that candidates with identical text/embeddings but different venues receive distinct probe scores."""
    train_df, train_embs = _create_synthetic_dataset(n_samples=80, seed=303)

    miner = PrototypeAndTextMiner(svd_dim=16, seed=42)
    miner.fit(train_df, train_embeddings=train_embs)

    fnames, _ = miner.feature_names_and_groups()
    pos_idx = fnames.index("probe_venue_interact_pos")
    grade_idx = fnames.index("probe_venue_interact_grade")

    # Create 4 candidates with IDENTICAL text, title, abstract, concepts, and embeddings
    # but different target venues ('cav', 'lics', 'kr', 'lpnmr')
    identical_title = "Automated SMT Solving for Neural Network Verification"
    identical_abstract = "We present a comprehensive framework for formal verification using SMT solvers."
    identical_concepts = "formal_verification;neural_verification;sat_smt_solving"

    query_rows = []
    target_venues = ["cav", "lics", "kr", "lpnmr"]
    for i, v in enumerate(target_venues):
        query_rows.append({
            "id": 9000 + i,
            "title": identical_title,
            "venue": v,
            "year": 2024,
            "authors": "Alice Smith, Bob Jones",
            "doi": f"10.1000/identical_{i}",
            "paper_role": "THEORY_ALGO",
            "is_frontmatter": False,
            "is_target_domain": True,
            "concepts": identical_concepts,
            "abstract_or_tldr": identical_abstract,
        })
    q_df = pd.DataFrame(query_rows)

    # Identical embedding vector replicated across all 4 candidates
    base_vec = np.ones((1, 16), dtype=np.float32)
    base_vec = l2_normalize(base_vec)
    q_embs = {"sciembed_149m": np.repeat(base_vec, len(target_venues), axis=0)}

    x_q = miner.transform(q_df, q_embs)

    pos_scores = x_q[:, pos_idx]
    grade_scores = x_q[:, grade_idx]

    # Check that scores are not all identical (venue differentiation occurs)
    pos_diff = np.max(pos_scores) - np.min(pos_scores)
    grade_diff = np.max(grade_scores) - np.min(grade_scores)

    assert pos_diff > 1e-4 or grade_diff > 1e-4, (
        f"Expected venue interaction probes to differentiate identical papers across venues. "
        f"pos_scores={pos_scores}, grade_scores={grade_scores}"
    )


def test_unknown_venue_graceful_fallback() -> None:
    """Verifies that unlisted/unknown venues fall back cleanly to global hyperplane without error or NaNs."""
    train_df, train_embs = _create_synthetic_dataset(n_samples=50, seed=404)

    miner = PrototypeAndTextMiner(svd_dim=16, seed=42)
    miner.fit(train_df, train_embeddings=train_embs)

    fnames, _ = miner.feature_names_and_groups()
    pos_idx = fnames.index("probe_venue_interact_pos")
    grade_idx = fnames.index("probe_venue_interact_grade")

    # Helper method unit check: unlisted venue has zero deviation blocks
    Z_test = np.ones((2, 8), dtype=np.float32)
    v_test = ["unknown_conf_1", "unknown_conf_2"]
    mat = miner._build_venue_interact_matrix(Z_test, v_test, target_venues=TARGET_VENUES)
    assert mat.shape == (2, 8 * (1 + len(TARGET_VENUES)))
    # Global block is preserved
    assert np.allclose(mat[:, :8], Z_test)
    # Venue interaction blocks are all 0.0
    assert np.allclose(mat[:, 8:], 0.0)

    # Query DataFrame with various unknown/unlisted venues
    unknown_venues = ["sat", "iccad", "unknown_venue", ""]
    q_rows = []
    for i, v in enumerate(unknown_venues):
        q_rows.append({
            "id": 9500 + i,
            "title": f"Deciding Bit-Vector Arithmetic in Verification Case {i}",
            "venue": v,
            "year": 2023,
            "authors": f"Researcher_{i}",
            "doi": f"10.1000/unknown_venue_{i}",
            "paper_role": "THEORY_ALGO",
            "is_frontmatter": False,
            "is_target_domain": True,
            "concepts": "formal_verification;sat_smt_solving",
            "abstract_or_tldr": "Satisfiability modulo theories solver evaluation.",
        })
    q_df = pd.DataFrame(q_rows)

    rng = np.random.default_rng(999)
    q_embs = {"sciembed_149m": l2_normalize(rng.normal(size=(len(unknown_venues), 16)).astype(np.float32))}

    x_q = miner.transform(q_df, q_embs)

    # Must produce valid numbers with zero NaNs and zero Infs
    assert not np.isnan(x_q[:, pos_idx]).any()
    assert not np.isinf(x_q[:, pos_idx]).any()
    assert not np.isnan(x_q[:, grade_idx]).any()
    assert not np.isinf(x_q[:, grade_idx]).any()

    # Bounded strictly in [0.0, 1.0]
    assert np.all((x_q[:, pos_idx] >= 0.0) & (x_q[:, pos_idx] <= 1.0))
    assert np.all((x_q[:, grade_idx] >= 0.0) & (x_q[:, grade_idx] <= 1.0))


def test_internal_oof_leakage_isolation() -> None:
    """Verifies that mutating internal fold labels does not leak into the paper's own OOF prediction."""
    train_df, train_embs = _create_synthetic_dataset(n_samples=50, seed=505)

    miner1 = PrototypeAndTextMiner(svd_dim=16, seed=42)
    miner1.fit(train_df, train_embeddings=train_embs)
    oof1 = miner1.transform_train_oof()

    fnames, _ = miner1.feature_names_and_groups()
    pos_idx = fnames.index("probe_venue_interact_pos")
    grade_idx = fnames.index("probe_venue_interact_grade")

    # Pick a sample in inner validation fold 0
    in_tr_0, in_va_0 = miner1._inner_folds[0]
    target_sample_idx = int(in_va_0[0])
    orig_label = float(train_df.loc[target_sample_idx, "Label"])

    # Mutate the target sample's label drastically (e.g. 1.0 -> 5.0 or vice versa)
    new_label = 5.0 if orig_label <= 2.0 else 1.0
    mut_df = train_df.copy()
    mut_df.loc[target_sample_idx, "Label"] = new_label

    miner2 = PrototypeAndTextMiner(svd_dim=16, seed=42)
    miner2.fit(mut_df, train_embeddings=train_embs)
    oof2 = miner2.transform_train_oof()

    # In fold 0, target_sample_idx is held out in in_va_0.
    # The models that predict on in_va_0 are trained strictly on in_tr_0.
    # Therefore, mutating target_sample_idx's label MUST NOT change its OOF prediction!
    assert np.isclose(oof1[target_sample_idx, pos_idx], oof2[target_sample_idx, pos_idx], atol=1e-6), (
        f"Leakage detected! probe_venue_interact_pos for held-out index {target_sample_idx} "
        f"changed from {oof1[target_sample_idx, pos_idx]} to {oof2[target_sample_idx, pos_idx]}."
    )
    assert np.isclose(oof1[target_sample_idx, grade_idx], oof2[target_sample_idx, grade_idx], atol=1e-6), (
        f"Leakage detected! probe_venue_interact_grade for held-out index {target_sample_idx} "
        f"changed from {oof1[target_sample_idx, grade_idx]} to {oof2[target_sample_idx, grade_idx]}."
    )


def test_compatibility_with_existing_test_fixtures(tmp_path: Path) -> None:
    """Verifies that the updated pipeline runs end-to-end on synthetic data with new schema version."""
    from tests.test_cpu_cache_portability import _make_replay_fixture

    train_df, test_df, folds_df = _make_replay_fixture(tmp_path)

    fold_datasets = build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cache_dir=tmp_path,
        cpu_replay=True,
        include_reranker=True,
        model_keys=["sciembed_149m"],
        seed=42,
    )

    canonical_cols = [
        "probe_joint_target_w_pos",
        "probe_joint_target_w_grade",
        "probe_venue_interact_pos",
        "probe_venue_interact_grade",
    ]

    assert len(fold_datasets) == 4
    for fd in fold_datasets:
        for col in canonical_cols:
            assert col in fd.feature_names, f"Expected canonical column '{col}' in fd.feature_names."
            assert "joint_probes" in fd.feature_groups, "Expected 'joint_probes' in fd.feature_groups."
            col_idx = fd.feature_names.index(col)
            assert col_idx in fd.feature_groups["joint_probes"], (
                f"Expected column index {col_idx} for '{col}' in fold_groups['joint_probes']."
            )

        assert fd.X_train_fold.shape[1] == len(fd.feature_names)
        assert fd.X_val_fold.shape[1] == len(fd.feature_names)
        assert fd.X_test_fold_k.shape[1] == len(fd.feature_names)
        assert not np.isnan(fd.X_train_fold).any()
        assert not np.isnan(fd.X_val_fold).any()
        assert not np.isnan(fd.X_test_fold_k).any()
        assert not np.isinf(fd.X_train_fold).any()
        assert not np.isinf(fd.X_val_fold).any()
        assert not np.isinf(fd.X_test_fold_k).any()

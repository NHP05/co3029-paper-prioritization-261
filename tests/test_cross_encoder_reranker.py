"""Unit tests for Milestone M3: Dynamic Per-Candidate k-NN Anchors Cross-Encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from src.features.cross_encoder_reranker import (
    CrossEncoderReranker,
    FoldAnchorPlan,
    _select_prioritized_positive_anchors,
    _select_topk_anchors,
    reranker_feature_names,
)
from src.features._utils import l2_normalize


def test_elite_anchor_prioritization_over_regular_positives() -> None:
    """Verifies elite positive papers (y >= 4) take precedence over regular positive papers (2 <= y < 4).

    Even when regular positive anchors have higher cosine similarity, all available elite
    anchors must populate the Top-5 slots first before any backfill occurs.
    """
    n_dim = 16
    rng = np.random.default_rng(42)

    # Candidate query
    cand_emb = rng.normal(size=(1, n_dim)).astype(np.float32)
    cand_ids = np.array([501], dtype=np.int64)
    cand_groups = np.array([1], dtype=np.int64)

    # Construct anchor pool:
    # 2 regular positive papers (labels 2.5, 3.0) with very high alignment
    # 6 elite positive papers (labels 4.0, 5.0) with moderate alignment
    # 2 hard negative papers (label 1.0)
    pool_size = 10
    pool_emb = np.zeros((pool_size, n_dim), dtype=np.float32)

    # Anchor 0, 1: Regular positive, highly aligned with candidate
    pool_emb[0] = cand_emb[0] * 0.99 + rng.normal(0, 0.01, size=n_dim)
    pool_emb[1] = cand_emb[0] * 0.95 + rng.normal(0, 0.01, size=n_dim)

    # Anchors 2..7: Elite positive, moderately aligned
    for idx in range(2, 8):
        pool_emb[idx] = cand_emb[0] * (0.80 - 0.02 * (idx - 2)) + rng.normal(0, 0.01, size=n_dim)

    # Anchors 8, 9: Hard negatives
    pool_emb[8] = -cand_emb[0] * 0.5 + rng.normal(0, 0.01, size=n_dim)
    pool_emb[9] = -cand_emb[0] * 0.8 + rng.normal(0, 0.01, size=n_dim)

    pool_labels = np.array([3.0, 2.5, 5.0, 4.0, 4.5, 5.0, 4.0, 4.0, 1.0, 1.0], dtype=np.float32)
    pool_ids = np.arange(101, 101 + pool_size, dtype=np.int64)
    pool_groups = np.arange(10, 10 + pool_size, dtype=np.int64)
    pool_global_idx = np.arange(pool_size, dtype=np.int64)

    # Only consider positive pool (y >= 2.0)
    pos_mask = pool_labels >= 2.0
    p_emb = pool_emb[pos_mask]
    p_idx = pool_global_idx[pos_mask]
    p_ids = pool_ids[pos_mask]
    p_grps = pool_groups[pos_mask]
    p_lbls = pool_labels[pos_mask]

    out_idx, out_sim = _select_prioritized_positive_anchors(
        cand_emb=cand_emb,
        cand_ids=cand_ids,
        cand_groups=cand_groups,
        pool_emb=p_emb,
        pool_global_idx=p_idx,
        pool_ids=p_ids,
        pool_groups=p_grps,
        pool_labels=p_lbls,
        top_k=5,
        exclude_self_group=False,
    )

    chosen_indices = out_idx[0].tolist()
    assert len(chosen_indices) == 5

    # All 5 slots must be elite anchors (global index 2..7, labels >= 4.0)
    for g_idx in chosen_indices:
        assert g_idx >= 0
        assert pool_labels[g_idx] >= 4.0, f"Expected elite anchor (y >= 4), got label {pool_labels[g_idx]}"

    # Neither regular positive anchor (index 0 or 1) should be selected, despite higher cosine similarity
    assert 0 not in chosen_indices
    assert 1 not in chosen_indices


def test_positive_anchor_backfill_when_elite_count_insufficient() -> None:
    """Verifies that when fewer than 5 elite anchors exist, regular positive anchors backfill remaining slots."""
    n_dim = 8
    # Candidate along first dimension
    cand_emb = np.zeros((1, n_dim), dtype=np.float32)
    cand_emb[0, 0] = 1.0

    cand_ids = np.array([601], dtype=np.int64)
    cand_groups = np.array([2], dtype=np.int64)

    # 2 elite anchors (indices 0, 1) and 4 regular positive anchors (indices 2, 3, 4, 5)
    pool_labels = np.array([5.0, 4.0, 3.0, 3.5, 2.0, 2.5], dtype=np.float32)
    pool_size = len(pool_labels)
    pool_ids = np.arange(201, 201 + pool_size, dtype=np.int64)
    pool_groups = np.arange(20, 20 + pool_size, dtype=np.int64)
    pool_global_idx = np.arange(pool_size, dtype=np.int64)

    # Construct vectors with distinct angles to candidate [1, 0, 0, ...]
    # Elite anchors:
    # Anchor 0: sim ~ 0.8
    # Anchor 1: sim ~ 0.6
    # Regular anchors:
    # Anchor 2 (label 3.0): sim ~ 0.95 (highest overall sim!)
    # Anchor 3 (label 3.5): sim ~ 0.90
    # Anchor 4 (label 2.0): sim ~ 0.85
    # Anchor 5 (label 2.5): sim ~ 0.50
    pool_emb = np.zeros((pool_size, n_dim), dtype=np.float32)
    pool_emb[0] = [0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # sim = 0.8
    pool_emb[1] = [0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]   # sim = 0.6
    pool_emb[2] = [0.95, 0.31, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # sim ~ 0.95
    pool_emb[3] = [0.90, 0.43, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # sim ~ 0.90
    pool_emb[4] = [0.85, 0.52, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # sim ~ 0.85
    pool_emb[5] = [0.50, 0.86, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # sim ~ 0.50

    out_idx, out_sim = _select_prioritized_positive_anchors(
        cand_emb=cand_emb,
        cand_ids=cand_ids,
        cand_groups=cand_groups,
        pool_emb=pool_emb,
        pool_global_idx=pool_global_idx,
        pool_ids=pool_ids,
        pool_groups=pool_groups,
        pool_labels=pool_labels,
        top_k=5,
        exclude_self_group=False,
    )

    chosen = out_idx[0].tolist()
    assert len(chosen) == 5

    # First 2 slots must be the 2 elite anchors (indices 0 and 1) despite regular anchors having higher sim
    assert chosen[0] == 0  # elite anchor 0 (sim 0.8)
    assert chosen[1] == 1  # elite anchor 1 (sim 0.6)

    # Remaining 3 slots must be backfilled from regular positives sorted by sim descending (indices 2, 3, 4)
    assert chosen[2] == 2  # regular anchor 2 (sim ~0.95)
    assert chosen[3] == 3  # regular anchor 3 (sim ~0.90)
    assert chosen[4] == 4  # regular anchor 4 (sim ~0.85)
    assert 5 not in chosen # regular anchor 5 (sim ~0.50) is excluded because top-5 is saturated


def test_hard_negative_anchor_selection() -> None:
    """Verifies Top-5 hard negative anchors strictly select y = 1 anchors nearest by cosine similarity."""
    n_dim = 8
    cand_emb = np.zeros((1, n_dim), dtype=np.float32)
    cand_emb[0, 0] = 1.0
    cand_ids = np.array([701], dtype=np.int64)
    cand_groups = np.array([3], dtype=np.int64)

    pool_labels = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.5], dtype=np.float32)
    pool_size = len(pool_labels)
    pool_ids = np.arange(301, 301 + pool_size, dtype=np.int64)
    pool_groups = np.arange(30, 30 + pool_size, dtype=np.int64)
    pool_global_idx = np.arange(pool_size, dtype=np.int64)

    # Set up pool embeddings with strictly descending cosine similarities along dimension 0
    pool_emb = np.zeros((pool_size, n_dim), dtype=np.float32)
    for k in range(pool_size):
        sim = 0.95 - 0.08 * k
        pool_emb[k, 0] = float(sim)
        pool_emb[k, 1] = float(np.sqrt(max(0.0, 1.0 - sim * sim)))

    neg_mask = pool_labels == 1.0
    out_idx, out_sim = _select_topk_anchors(
        cand_emb=cand_emb,
        cand_ids=cand_ids,
        cand_groups=cand_groups,
        pool_emb=pool_emb[neg_mask],
        pool_global_idx=pool_global_idx[neg_mask],
        pool_ids=pool_ids[neg_mask],
        pool_groups=pool_groups[neg_mask],
        top_k=5,
        exclude_self_group=False,
    )

    chosen = out_idx[0].tolist()
    sims = out_sim[0].tolist()
    assert len(chosen) == 5
    for idx_slot, g in enumerate(chosen):
        assert g >= 0
        assert pool_labels[g] == 1.0, f"Expected hard negative (y == 1.0), got {pool_labels[g]}"
        if idx_slot > 0:
            assert sims[idx_slot] <= sims[idx_slot - 1] + 1e-6, "Negatives must be sorted descending by similarity"


def test_zero_pairwise_duplicate_recomputation() -> None:
    """Verifies that deduplicate_pairs outputs strictly zero duplicate pairs across folds."""
    # Synthetic 2-fold setup
    n_train = 8
    n_test = 4
    train_ids = np.arange(1, 1 + n_train, dtype=np.int64)
    test_ids = np.arange(101, 101 + n_test, dtype=np.int64)
    fold_arr = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)

    # Create dummy plans where some pairs overlap across folds
    plans: Dict[int, FoldAnchorPlan] = {}
    for k in (0, 1):
        tr_len = np.sum(fold_arr != k)
        va_len = np.sum(fold_arr == k)
        plans[k] = FoldAnchorPlan(
            fold=k,
            train_pos_idx=np.zeros((tr_len, 5), dtype=np.int64),
            train_pos_sim=np.ones((tr_len, 5), dtype=np.float32),
            train_neg_idx=np.ones((tr_len, 5), dtype=np.int64),
            train_neg_sim=np.ones((tr_len, 5), dtype=np.float32),
            val_pos_idx=np.zeros((va_len, 5), dtype=np.int64),
            val_pos_sim=np.ones((va_len, 5), dtype=np.float32),
            val_neg_idx=np.ones((va_len, 5), dtype=np.int64),
            val_neg_sim=np.ones((va_len, 5), dtype=np.float32),
            test_pos_idx=np.zeros((n_test, 5), dtype=np.int64),
            test_pos_sim=np.ones((n_test, 5), dtype=np.float32),
            test_neg_idx=np.ones((n_test, 5), dtype=np.int64),
            test_neg_sim=np.ones((n_test, 5), dtype=np.float32),
        )

    deduped = CrossEncoderReranker.deduplicate_pairs(plans, fold_arr, train_ids, test_ids)
    assert len(deduped) > 0
    assert len(deduped) == len(set(deduped)), "Found duplicate pairs in deduplicate_pairs output!"

    # Also verify existing artifacts/rerank_pair_cache.parquet has zero duplicates
    cache_path = Path("artifacts/rerank_pair_cache.parquet")
    if cache_path.exists():
        df = pd.read_parquet(cache_path)
        dup_count = df.duplicated(subset=["cand_split", "cand_id", "anchor_id"]).sum()
        assert dup_count == 0, f"Found {dup_count} duplicate pairs in {cache_path}!"


def test_canonical_interface_columns_and_rerank_aliases_present_and_valid() -> None:
    """Verifies that all canonical interface contract columns and rerank_* aliases exist, are non-empty, and finite."""
    required_canonical = [
        "ce_pos_max",
        "ce_pos_top3_mean",
        "ce_neg_max",
        "ce_neg_top3_mean",
        "ce_margin",
        "ce_sim_weighted_grade",
    ]
    required_aliases = [
        "rerank_pos_max",
        "rerank_pos_top3_mean",
        "rerank_neg_max",
        "rerank_neg_top3_mean",
        "rerank_margin",
        "rerank_sim_weighted_grade",
        "rerank_weighted_labels",
    ]

    names = reranker_feature_names()
    for col in required_canonical:
        assert col in names, f"Required canonical column '{col}' missing from reranker_feature_names()"
    for col in required_aliases:
        assert col in names, f"Required alias '{col}' missing from reranker_feature_names()"

    # Execute _aggregate_subset on synthetic candidate
    cand_ids = np.array([401, 402], dtype=np.int64)
    pos_idx = np.array([[0, 1, 2, 3, 4], [0, 1, -1, -1, -1]], dtype=np.int64)
    pos_sim = np.array([[0.9, 0.85, 0.8, 0.75, 0.7], [0.95, 0.8, 0.0, 0.0, 0.0]], dtype=np.float32)
    neg_idx = np.array([[5, 6, 7, 8, 9], [5, 6, -1, -1, -1]], dtype=np.int64)
    neg_sim = np.array([[0.6, 0.55, 0.5, 0.45, 0.4], [0.65, 0.5, 0.0, 0.0, 0.0]], dtype=np.float32)

    train_ids = np.arange(10, dtype=np.int64)
    train_labels = np.array([5.0, 4.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    pair_map: Dict[Tuple[str, int, int], Tuple[float, float, float, float]] = {}
    for cid in (401, 402):
        for aid in range(10):
            # (zerank2_logit, zerank2_prob, qwen3_margin, qwen3_prob)
            z_prob = 0.8 if aid < 5 else 0.2
            q_prob = 0.85 if aid < 5 else 0.15
            pair_map[("train", cid, aid)] = (2.0 if aid < 5 else -2.0, z_prob, 1.5 if aid < 5 else -1.5, q_prob)

    mat = CrossEncoderReranker._aggregate_subset(
        cand_split="train",
        cand_ids=cand_ids,
        pos_idx=pos_idx,
        pos_sim=pos_sim,
        neg_idx=neg_idx,
        neg_sim=neg_sim,
        train_ids=train_ids,
        train_labels=train_labels,
        pair_map=pair_map,
        prior_grade=2.5,
    )

    assert mat.shape == (2, len(names))
    assert not np.isnan(mat).any(), "Found NaN in aggregated feature matrix!"
    assert not np.isinf(mat).any(), "Found Inf in aggregated feature matrix!"

    df_feats = pd.DataFrame(mat, columns=names)

    # Verify canonical contract properties for candidate 0
    ce_pos_max = df_feats.loc[0, "ce_pos_max"]
    ce_pos_top3 = df_feats.loc[0, "ce_pos_top3_mean"]
    ce_neg_max = df_feats.loc[0, "ce_neg_max"]
    ce_neg_top3 = df_feats.loc[0, "ce_neg_top3_mean"]
    ce_margin = df_feats.loc[0, "ce_margin"]
    ce_grade = df_feats.loc[0, "ce_sim_weighted_grade"]

    assert ce_pos_top3 <= ce_pos_max + 1e-5, "Top-3 mean cannot exceed maximum"
    assert ce_neg_top3 <= ce_neg_max + 1e-5, "Top-3 mean cannot exceed maximum"
    assert abs(ce_margin - (ce_pos_max - ce_neg_max)) < 1e-5, "ce_margin must equal ce_pos_max - ce_neg_max"
    assert 1.0 <= ce_grade <= 5.0, "ce_sim_weighted_grade must be bounded in [1.0, 5.0]"

    # Verify exact alias parity
    assert df_feats.loc[0, "rerank_pos_max"] == ce_pos_max
    assert df_feats.loc[0, "rerank_pos_top3_mean"] == ce_pos_top3
    assert df_feats.loc[0, "rerank_neg_max"] == ce_neg_max
    assert df_feats.loc[0, "rerank_neg_top3_mean"] == ce_neg_top3
    assert df_feats.loc[0, "rerank_margin"] == ce_margin
    assert df_feats.loc[0, "rerank_sim_weighted_grade"] == ce_grade
    assert df_feats.loc[0, "rerank_weighted_labels"] == ce_grade

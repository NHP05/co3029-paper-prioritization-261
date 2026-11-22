"""Unit tests for CV splitters, 0% author overlap, and zero-leakage invariance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.coauthor_graph import build_coauthor_graph_features
from src.features.doi_forensics import build_doi_forensic_features
from src.features.oof_text_meta import build_oof_text_meta_features
from src.features.text_mining import build_transductive_text_features
from src.models.baseline_linear import SparseOrdinalLinearBaseline
from src.optimization.cv_splitter import (
    FoldSplit,
    build_layer1_splits,
    build_layer2_author_group_splits,
    build_lt713_internal_splits,
)
from src.utils.config import load_config
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets


def _load_cleaned_real_data():
    cfg = load_config()
    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    tr = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold)
    te = clean_dataframe(te_raw, is_train=False, id_threshold=cfg.id_threshold)
    return cfg, tr, te


def test_layer1_and_lt713_splits_integrity() -> None:
    """Verify Layer 1 split sizes, weights, duplicate isolation, and lt713 isolation."""
    cfg, tr, _ = _load_cleaned_real_data()
    splits = build_layer1_splits(
        tr,
        n_splits=cfg.n_splits,
        n_repeats=cfg.n_repeats,
        seed=cfg.seed,
        w_lt713=cfg.w_lt713,
        id_threshold=cfg.id_threshold,
    )
    assert len(splits) == cfg.n_splits * cfg.n_repeats

    ids = tr["id"].to_numpy()
    dup_groups = build_duplicate_group_ids(tr)
    lt713_count = int(np.sum(ids < cfg.id_threshold))

    for sp in splits:
        assert np.all(ids[sp.val_idx] >= cfg.id_threshold)
        assert len(set(sp.train_idx.tolist()) & set(sp.val_idx.tolist())) == 0
        # First lt713_count entries are lt713 with weight w_lt713, rest have weight 1.0
        assert np.all(ids[sp.train_idx[:lt713_count]] < cfg.id_threshold)
        assert np.allclose(sp.train_weights[:lt713_count], cfg.w_lt713)
        assert np.allclose(sp.train_weights[lt713_count:], 1.0)
        # No duplicate group leakage between ge713 train and val
        tr_ge = sp.train_idx[lt713_count:]
        assert len(set(dup_groups[tr_ge].tolist()) & set(dup_groups[sp.val_idx].tolist())) == 0

    lt_splits = build_lt713_internal_splits(
        tr, n_splits=cfg.n_splits, seed=cfg.seed, id_threshold=cfg.id_threshold
    )
    assert len(lt_splits) == cfg.n_splits
    for tr_idx, va_idx in lt_splits:
        assert np.all(ids[tr_idx] < cfg.id_threshold)
        assert np.all(ids[va_idx] < cfg.id_threshold)
        assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0


def test_layer2_zero_first_last_author_overlap() -> None:
    """Layer 2 CV must guarantee 0% canonical first/last author overlap train vs val."""
    cfg, tr, _ = _load_cleaned_real_data()
    splits = build_layer2_author_group_splits(
        tr,
        n_splits=cfg.n_splits,
        seed=cfg.seed,
        w_lt713=cfg.w_lt713,
        id_threshold=cfg.id_threshold,
    )
    assert len(splits) == cfg.n_splits

    auth_lists = tr["canonical_authors"].tolist()
    for sp in splits:
        train_endpoints: set[str] = set()
        for idx in sp.train_idx:
            auths = auth_lists[idx]
            if auths:
                train_endpoints.add(auths[0])
                train_endpoints.add(auths[-1])

        val_endpoints: set[str] = set()
        for idx in sp.val_idx:
            auths = auth_lists[idx]
            if auths:
                val_endpoints.add(auths[0])
                val_endpoints.add(auths[-1])

        overlap = train_endpoints & val_endpoints
        assert len(overlap) == 0, f"Fold {sp.fold_idx} leaked endpoints: {overlap}"


def test_layer2_cross_process_determinism() -> None:
    """Layer 2 splits must be bit-for-bit identical across different PYTHONHASHSEEDs."""
    import os
    import subprocess
    import sys

    code = (
        "import json; "
        "from src.utils.config import load_config; "
        "from src.utils.io_cleaner import load_raw_datasets, clean_dataframe; "
        "from src.optimization.cv_splitter import build_layer2_author_group_splits; "
        "cfg = load_config(); tr_raw, _, _ = load_raw_datasets(cfg); "
        "tr = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold); "
        "splits = build_layer2_author_group_splits(tr, n_splits=cfg.n_splits, seed=cfg.seed, "
        "w_lt713=cfg.w_lt713, id_threshold=cfg.id_threshold); "
        "print(json.dumps([[sp.train_idx.tolist(), sp.val_idx.tolist()] for sp in splits]))"
    )
    outputs = []
    for hash_seed in ("1", "99999"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = hash_seed
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        outputs.append(res.stdout.strip())
    assert outputs[0] == outputs[1]


def test_label_perturbation_invariance() -> None:
    """Perturbing val_idx labels (and ge713 labels for lt713) has 0.0 effect on OOF features."""
    cfg, tr_full, te_full = _load_cleaned_real_data()

    # Use a deterministic stratified subset (100 lt713 + 200 ge713) for fast exact testing
    lt_sub = tr_full[tr_full["id"] < cfg.id_threshold].head(100)
    ge_sub = tr_full[tr_full["id"] >= cfg.id_threshold].head(200)
    tr_sub = pd.concat([lt_sub, ge_sub], ignore_index=True)
    te_sub = te_full.head(40).copy()

    splits_all = build_layer1_splits(
        tr_sub, n_splits=5, n_repeats=1, seed=cfg.seed, w_lt713=cfg.w_lt713, id_threshold=cfg.id_threshold
    )
    lt_splits = build_lt713_internal_splits(
        tr_sub, n_splits=5, seed=cfg.seed, id_threshold=cfg.id_threshold
    )
    # Isolate single fold sp0 so val_idx never appears in another fold's train_idx
    sp0: FoldSplit = splits_all[0]

    text_art = build_transductive_text_features(tr_sub, te_sub, cfg)
    doi_tr, doi_te = build_doi_forensic_features(tr_sub, te_sub, cfg)

    oof_tr_1, oof_te_1 = build_oof_text_meta_features(
        tr_sub, te_sub, text_art, doi_tr, doi_te, [sp0], lt_splits, cfg
    )
    graph_tr_1, graph_te_1, _ = build_coauthor_graph_features(
        tr_sub, te_sub, [sp0], lt_splits, cfg
    )

    # Perturb labels ONLY on sp0.val_idx (which is strictly in id >= 713)
    tr_perturbed = tr_sub.copy()
    tr_perturbed.loc[sp0.val_idx, "Label"] = 6 - tr_perturbed.loc[sp0.val_idx, "Label"]

    oof_tr_2, oof_te_2 = build_oof_text_meta_features(
        tr_perturbed, te_sub, text_art, doi_tr, doi_te, [sp0], lt_splits, cfg
    )
    graph_tr_2, graph_te_2, _ = build_coauthor_graph_features(
        tr_perturbed, te_sub, [sp0], lt_splits, cfg
    )

    # 1) OOF features on sp0.val_idx and test_df must be 100% invariant (0.0 diff)
    assert np.allclose(
        oof_tr_1.iloc[sp0.val_idx].to_numpy(),
        oof_tr_2.iloc[sp0.val_idx].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    assert np.allclose(oof_te_1.to_numpy(), oof_te_2.to_numpy(), atol=0.0, rtol=0.0)
    assert np.allclose(
        graph_tr_1.iloc[sp0.val_idx].to_numpy(),
        graph_tr_2.iloc[sp0.val_idx].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    assert np.allclose(graph_te_1.to_numpy(), graph_te_2.to_numpy(), atol=0.0, rtol=0.0)

    # 2) All lt713 rows must be 100% invariant to perturbing ALL ge713 labels
    tr_ge_perturbed = tr_sub.copy()
    ge_mask = tr_ge_perturbed["id"] >= cfg.id_threshold
    tr_ge_perturbed.loc[ge_mask, "Label"] = 6 - tr_ge_perturbed.loc[ge_mask, "Label"]

    oof_tr_3, _ = build_oof_text_meta_features(
        tr_ge_perturbed, te_sub, text_art, doi_tr, doi_te, [sp0], lt_splits, cfg
    )
    graph_tr_3, _, _ = build_coauthor_graph_features(
        tr_ge_perturbed, te_sub, [sp0], lt_splits, cfg
    )
    lt_pos = np.flatnonzero(~ge_mask.to_numpy())
    assert np.allclose(
        oof_tr_1.iloc[lt_pos].to_numpy(),
        oof_tr_3.iloc[lt_pos].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )
    assert np.allclose(
        graph_tr_1.iloc[lt_pos].to_numpy(),
        graph_tr_3.iloc[lt_pos].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )

    # 3) Baseline linear model predictions on sp0.val_idx are invariant to sp0.val_idx labels
    x_sp = text_art["X_train_sparse"]
    m1 = SparseOrdinalLinearBaseline(C=1.0, seed=cfg.seed).fit(
        x_sp[sp0.train_idx],
        tr_sub["Label"].to_numpy()[sp0.train_idx],
        sample_weight=sp0.train_weights,
    )
    m2 = SparseOrdinalLinearBaseline(C=1.0, seed=cfg.seed).fit(
        x_sp[sp0.train_idx],
        tr_perturbed["Label"].to_numpy()[sp0.train_idx],
        sample_weight=sp0.train_weights,
    )
    assert np.allclose(
        m1.predict_proba(x_sp[sp0.val_idx]),
        m2.predict_proba(x_sp[sp0.val_idx]),
        atol=0.0,
        rtol=0.0,
    )

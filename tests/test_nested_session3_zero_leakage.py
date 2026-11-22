"""Tests for Session 3 zero-leakage label perturbation invariance across Pillars 7-9 and 682-col caches."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.abstract_mining import (
    compute_abstract_mining_oof_block,
    prepare_abstract_mining_context,
)
from src.features.citation_graph import (
    compute_citation_graph_oof_block,
    prepare_citation_graph_context,
)
from src.features.scientific_embeddings import (
    compute_scientific_embeddings_oof_block,
    prepare_scientific_embeddings_context,
)
from src.optimization.cv_splitter import build_layer1_splits
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets


def test_session3_pillars_7_8_9_label_perturbation_invariance_on_real_data() -> None:
    """Perturbing validation labels must have 0.0 (atol=1e-6) effect on Pillars 7, 8, and 9 OOF features."""
    cfg = load_config("configs/session3.yaml")
    profile = detect_hardware_profile(force_cpu=True)

    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_df = clean_dataframe(te_raw, is_train=False, id_threshold=cfg.id_threshold)
    enr_df = pd.read_parquet(cfg.project_root / "data" / "external" / "scholarly_enrichment.parquet")

    splits = build_layer1_splits(
        train_df,
        n_splits=5,
        n_repeats=1,
        seed=cfg.seed,
        w_lt713=0.75,
        id_threshold=cfg.id_threshold,
    )
    sp0 = splits[0]
    fit_idx = sp0.train_idx
    fit_w = sp0.train_weights
    val_idx = sp0.val_idx
    test_idx = np.arange(len(test_df), dtype=np.int64)

    # Build contexts for Pillars 7, 8, and 9
    _, _, _, _, cit_ctx = prepare_citation_graph_context(train_df, test_df, enr_df, cfg)
    _, _, _, _, abs_ctx = prepare_abstract_mining_context(train_df, test_df, enr_df, cfg)
    _, _, emb_ctx = prepare_scientific_embeddings_context(
        train_df, test_df, cfg, profile=profile, enrichment_df=enr_df
    )

    y_orig = train_df["Label"].to_numpy(dtype=np.int64)
    y_pert = y_orig.copy()
    y_pert[val_idx] = 6 - y_pert[val_idx]

    def _inject_labels(ctx: dict, y_arr: np.ndarray) -> dict:
        c = dict(ctx)
        c["y_all"] = y_arr.astype(np.int64)
        c["y_all_i64"] = y_arr.astype(np.int64)
        c["g_train_all"] = (y_arr.astype(np.float64) - 1.0) / 4.0
        c["wo_train_all"] = (y_arr > 1).astype(np.float64)
        return c

    for fn, ctx in (
        (compute_citation_graph_oof_block, cit_ctx),
        (compute_abstract_mining_oof_block, abs_ctx),
        (compute_scientific_embeddings_oof_block, emb_ctx),
    ):
        out_1, cols_1 = fn(
            fit_idx=fit_idx,
            fit_weights=fit_w,
            eval_idx_batches=[val_idx, test_idx],
            is_test_batch=[False, True],
            ctx=_inject_labels(ctx, y_orig),
        )
        out_2, cols_2 = fn(
            fit_idx=fit_idx,
            fit_weights=fit_w,
            eval_idx_batches=[val_idx, test_idx],
            is_test_batch=[False, True],
            ctx=_inject_labels(ctx, y_pert),
        )
        assert cols_1 == cols_2
        assert np.all(np.isfinite(out_1[0])) and np.all(np.isfinite(out_1[1]))
        assert np.allclose(out_1[0], out_2[0], atol=1e-6, rtol=0.0)
        assert np.allclose(out_1[1], out_2[1], atol=1e-6, rtol=0.0)


def test_session3_nested_oof_cache_and_feature_views_integrity() -> None:
    """Verify nested_oof_s3_layer{1,2}_w0.75_d0.5.npz and feature_views.json have 682 finite cols."""
    cfg = load_config("configs/session3.yaml")
    s3_dir = cfg.project_root / "artifacts" / "session3"
    views_path = s3_dir / "feature_views.json"
    assert views_path.exists()
    views = json.loads(views_path.read_text(encoding="utf-8"))

    assert len(views["view_all_dense"]) == 682
    assert views["counts"]["view_all_dense"] == 682
    assert (
        views["counts"]["view_metadata_graph"]
        + views["counts"]["view_abstract_text"]
        + views["counts"]["view_citations"]
        + views["counts"]["view_embeddings_oof"]
        == 682
    )

    for layer, expected_folds in (("layer1", 25), ("layer2", 5)):
        npz_path = s3_dir / f"nested_oof_s3_{layer}_w0.75_d0.5.npz"
        assert npz_path.exists(), f"Missing {npz_path}"
        with np.load(npz_path, allow_pickle=False) as zf:
            assert int(zf["n_folds"][0]) == expected_folds
            unlab_cols = [str(c) for c in zf["unlabeled_cols"].tolist()]
            oof_cols = [str(c) for c in zf["oof_cols"].tolist()]
            assert len(unlab_cols) + len(oof_cols) == 682
            assert unlab_cols + oof_cols == views["view_all_dense"]
            assert np.all(np.isfinite(zf["X_unlabeled_tr"]))
            assert np.all(np.isfinite(zf["X_unlabeled_te"]))
            for k in range(expected_folds):
                assert np.all(np.isfinite(zf[f"X_tr_oof_{k}"]))
                assert np.all(np.isfinite(zf[f"X_va_oof_{k}"]))
                assert np.all(np.isfinite(zf[f"X_te_oof_{k}"]))

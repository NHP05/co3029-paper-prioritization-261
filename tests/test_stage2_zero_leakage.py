"""Unit & contract tests for WP1 Stage-2 zero-leakage feature bridge, 298-LTR groups, and cached v3 models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.citation_graph import (
    WITHIN_VENUE_CITATION_COLS,
    compute_within_venue_citation_features,
)
from src.features.scientific_embeddings import compute_dual_view_oof_block
from src.features.stage2_stack_features import (
    apply_encoder_logit_jitter,
    assemble_stage2_fold_from_components,
    build_or_load_stage2_cache,
    build_stratified_298_groups,
    get_stage2_fold_views,
    load_session6_settings,
)
from src.models.base import load_model_result
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_WP1_MODEL_NAMES: tuple[str, ...] = (
    "lgbm_v3_ordinal_stack",
    "lgbm_v3_hurdle_298rank",
    "lgbm_v3_residual_boost",
    "xgb_v3_ordinal_stack",
    "xgb_v3_multiclass_stack",
    "xgb_v3_298rank_ndcg",
    "catboost_v3_ordinal_stack",
    "catboost_v3_multiclass_stack",
)


def test_apply_encoder_logit_jitter_only_affects_block_a() -> None:
    """Gaussian jitter must touch ONLY Block A (`enc_*`) columns and preserve Block B+C bit-for-bit."""
    rng = np.random.default_rng(7)
    col_names = ["enc_m1_logit_0", "enc_m1_mu_gain", "oof_dv_specter2_view_t_diff_proto_L5_L1", "cit_pctl_in_vy"]
    X = rng.normal(size=(50, 4)).astype(np.float32)

    X_jit = apply_encoder_logit_jitter(X, col_names, std=0.04, seed=42)
    assert X_jit.shape == X.shape
    assert not np.allclose(X_jit[:, :2], X[:, :2])
    assert np.array_equal(X_jit[:, 2:], X[:, 2:])


def test_build_stratified_298_groups_mixes_all_venues() -> None:
    """build_stratified_298_groups produces ~298-sized groups mixing all 4 venues across 3 permutations."""
    rng = np.random.default_rng(123)
    n = 1192  # 4 * 298
    venues = np.array(["cav", "kr", "lics", "lpnmr"] * (n // 4), dtype=object)
    y_labels = rng.integers(1, 6, size=n, dtype=np.int64)
    row_weights = rng.uniform(0.5, 1.0, size=n).astype(np.float32)

    idx_aug, y_aug, w_aug, grp_counts = build_stratified_298_groups(
        venues=venues,
        y_labels=y_labels,
        row_weights=row_weights,
        group_size=298,
        n_perms=3,
        seed=42,
    )
    assert len(idx_aug) == 3 * n
    assert len(y_aug) == 3 * n
    assert len(w_aug) == 3 * n
    assert sum(grp_counts) == 3 * n
    assert all(280 <= g <= 320 for g in grp_counts)

    pos = 0
    for g in grp_counts:
        g_venues = set(venues[idx_aug[pos : pos + g]].tolist())
        assert g_venues == {"cav", "kr", "lics", "lpnmr"}
        pos += g


def test_stage2_label_perturbation_invariance_zero_leakage() -> None:
    """Perturbing validation labels must have 0.0 effect on Stage-2 train/val/test feature matrices."""
    rng = np.random.default_rng(99)
    n_lt = 20
    n_ge = 80
    n_train = n_lt + n_ge
    n_test = 25

    ids_all = np.concatenate([np.arange(1, n_lt + 1), np.arange(713, 713 + n_ge)]).astype(np.int64)
    y_orig = rng.integers(1, 6, size=n_train, dtype=np.int64)
    tr_idx_full = np.arange(0, 80, dtype=np.int64)
    va_idx_full = np.arange(80, 100, dtype=np.int64)  # all id >= 713
    tr_w_full = np.where(ids_all[tr_idx_full] < 713, 0.75, 1.0).astype(np.float32)

    y_pert = y_orig.copy()
    y_pert[va_idx_full] = 6 - y_pert[va_idx_full]

    def _norm(m: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(m, axis=1, keepdims=True)
        return (m / np.maximum(nrm, 1e-8)).astype(np.float32)

    emb_store = {
        ("specter2", "view_t"): {
            "tr": _norm(rng.normal(size=(n_train, 16))),
            "te": _norm(rng.normal(size=(n_test, 16))),
        },
        ("specter2", "view_f"): {
            "tr": _norm(rng.normal(size=(n_train, 16))),
            "te": _norm(rng.normal(size=(n_test, 16))),
        },
    }

    # Unlabeled within-venue citation features must be invariant to any label perturbation
    df_tr = pd.DataFrame(
        {
            "id": ids_all,
            "venue": ["cav" if i % 2 == 0 else "lics" for i in range(n_train)],
            "year": [2022 + (i % 3) for i in range(n_train)],
            "Label": y_orig,
        }
    )
    df_tr_pert = df_tr.copy()
    df_tr_pert["Label"] = y_pert
    df_te = pd.DataFrame(
        {
            "id": np.arange(9000, 9000 + n_test),
            "venue": ["cav" if i % 2 == 0 else "lics" for i in range(n_test)],
            "year": [2023 for _ in range(n_test)],
        }
    )
    enr_tr = pd.DataFrame(
        {
            "cited_by_count": rng.integers(0, 50, size=n_train),
            "influential_citation_count": rng.integers(0, 10, size=n_train),
            "n_canonical_refs": rng.integers(5, 40, size=n_train),
            "biblio_pages": rng.integers(8, 25, size=n_train),
            "counts_by_year_json": ['{"2024": 2}'] * n_train,
            "cited_ai_ml_ratio": rng.uniform(0.0, 1.0, size=n_train),
        }
    )
    enr_te = pd.DataFrame(
        {
            "cited_by_count": rng.integers(0, 50, size=n_test),
            "influential_citation_count": rng.integers(0, 10, size=n_test),
            "n_canonical_refs": rng.integers(5, 40, size=n_test),
            "biblio_pages": rng.integers(8, 25, size=n_test),
            "counts_by_year_json": ['{"2024": 1}'] * n_test,
            "cited_ai_ml_ratio": rng.uniform(0.0, 1.0, size=n_test),
        }
    )

    wv1_tr, wv1_te = compute_within_venue_citation_features(df_tr, df_te, enr_tr, enr_te)
    wv2_tr, wv2_te = compute_within_venue_citation_features(df_tr_pert, df_te, enr_tr, enr_te)
    assert float(np.max(np.abs(wv1_tr.to_numpy() - wv2_tr.to_numpy()))) == 0.0
    assert float(np.max(np.abs(wv1_te.to_numpy() - wv2_te.to_numpy()))) == 0.0

    def _build_fold_with_y(y_vec: np.ndarray) -> dict:
        ctx = {
            "n_train": n_train,
            "n_test": n_test,
            "seed": 42,
            "embeddings": emb_store,
            "encoders": ["specter2"],
            "views": ["view_t", "view_f"],
            "dual_view_cfg": {
                "fold_center_all": True,
                "prototype_k_l5": 2,
                "prototype_k_l1": 2,
                "top_m_proto": 2,
                "ridge_alphas": [1.5, 5.0],
                "logreg_c": 2.0,
            },
            "y_all": y_vec.astype(np.int32),
            "g_train_all": (y_vec.astype(np.float64) - 1.0) / 4.0,
        }
        # Inner OOF for tr_idx_full (2 splits inside tr_idx_full so never in-sample)
        mid = len(tr_idx_full) // 2
        b_tr_a, dv_cols = compute_dual_view_oof_block(
            tr_idx_full[:mid], tr_w_full[:mid], [tr_idx_full[mid:]], [False], ctx
        )
        b_tr_b, _ = compute_dual_view_oof_block(
            tr_idx_full[mid:], tr_w_full[mid:], [tr_idx_full[:mid]], [False], ctx
        )
        X_tr_b_full = np.vstack([b_tr_b[0], b_tr_a[0]]).astype(np.float32)
        b_out, _ = compute_dual_view_oof_block(
            tr_idx_full, tr_w_full, [va_idx_full, np.arange(n_test, dtype=np.int64)], [False, True], ctx
        )
        ge_idx = np.flatnonzero(ids_all >= 713)
        g2ge = np.full(n_train, -1, dtype=np.int64)
        g2ge[ge_idx] = np.arange(n_ge, dtype=np.int64)

        return assemble_stage2_fold_from_components(
            fold_k=0,
            tr_idx_full=tr_idx_full,
            va_idx_full=va_idx_full,
            tr_w_full=tr_w_full,
            ids_all=ids_all,
            id_threshold=713,
            global_to_ge=g2ge,
            block_a_oof=np.zeros((n_ge, 2), dtype=np.float32),
            block_a_test=np.zeros((n_test, 2), dtype=np.float32),
            block_a_cols=["enc_dummy_0", "enc_dummy_1"],
            base_p_oof=np.full(n_ge, 0.5, dtype=np.float64),
            base_mu_oof=np.full(n_ge, 0.5, dtype=np.float64),
            base_probs_oof=np.full((n_ge, 5), 0.2, dtype=np.float64),
            base_p_test=np.full(n_test, 0.5, dtype=np.float64),
            base_mu_test=np.full(n_test, 0.5, dtype=np.float64),
            base_probs_test=np.full((n_test, 5), 0.2, dtype=np.float64),
            X_tr_b_full=X_tr_b_full,
            X_va_b=b_out[0],
            X_te_b=b_out[1],
            block_b_cols=dv_cols,
            X_tr_c_full=wv1_tr.to_numpy(dtype=np.float32)[tr_idx_full],
            X_va_c=wv1_tr.to_numpy(dtype=np.float32)[va_idx_full],
            X_te_c=wv1_te.to_numpy(dtype=np.float32),
            block_c_cols=list(WITHIN_VENUE_CITATION_COLS),
        )

    f1 = _build_fold_with_y(y_orig)
    f2 = _build_fold_with_y(y_pert)

    assert float(np.max(np.abs(f1["X_tr"] - f2["X_tr"]))) == 0.0
    assert float(np.max(np.abs(f1["X_va"] - f2["X_va"]))) == 0.0
    assert float(np.max(np.abs(f1["X_te"] - f2["X_te"]))) == 0.0


def test_stage2_disk_caches_schema_alignment_and_residual_view() -> None:
    """Verify built L1 & L2 Stage-2 caches have <=220 cols, exact 1781 alignment, and 0 Block A in Residual."""
    cfg = load_config("configs/session6.yaml")
    s6 = load_session6_settings(cfg, config_path="configs/session6.yaml")
    prof = detect_hardware_profile()

    s6_dir = Path(s6["artifacts_s6_dir"])
    if not (s6_dir / "stage2_features_l1.npz").exists():
        pytest.skip("Stage-2 cache not yet built.")

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=int(s6["id_threshold"]))
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    expected_ge = np.flatnonzero(ids_all >= int(s6["id_threshold"]))
    assert len(expected_ge) == 1781

    s3_l1_npz = Path(s6["artifacts_s3_dir"]) / "nested_oof_s3_layer1_w0.75_d0.5.npz"
    s3_l2_npz = Path(s6["artifacts_s3_dir"]) / "nested_oof_s3_layer2_w0.75_d0.5.npz"

    for layer, s3_npz in (("layer1", s3_l1_npz), ("layer2", s3_l2_npz)):
        c = build_or_load_stage2_cache(cfg=cfg, profile=prof, layer=layer, config_path="configs/session6.yaml")
        fnames = c["feature_names"]
        rnames = c["residual_feature_names"]

        assert len(fnames) <= int(s6["stage2_features"]["max_total_cols"])
        assert len(c["block_b_cols"]) <= int(s6["stage2_features"]["max_block_b_cols"])
        assert len(c["block_c_cols"]) <= int(s6["stage2_features"]["max_block_c_cols"])
        assert not any(col.startswith("enc_") for col in rnames)

        # Check all 4 Stage-1 encoders, Dual-View, CARs, and within-venue citations are present
        for enc_name in s6["stage2_features"]["stage1_encoders"]:
            assert any(enc_name in col for col in c["block_a_cols"])
        for dv_enc in s6["dual_view_embeddings"]["encoders"]:
            assert any(dv_enc in col for col in c["block_b_cols"])
        for car_col in s6["stage2_features"]["car_cols"]:
            assert car_col in c["block_c_cols"]
        for cit_col in WITHIN_VENUE_CITATION_COLS:
            assert cit_col in c["block_c_cols"]

        assert c["n_folds"] == 5
        all_va: list[np.ndarray] = []
        with np.load(s3_npz, allow_pickle=False) as z3:
            for k in range(5):
                fold = c["folds"][k]
                tr_idx = fold["train_idx"]
                va_idx = fold["val_idx"]
                # Strict restriction to id >= 713 and 1-to-1 alignment with Repeat-0 L1 / L2
                assert np.all(ids_all[tr_idx] >= int(s6["id_threshold"]))
                assert np.all(ids_all[va_idx] >= int(s6["id_threshold"]))
                assert len(np.intersect1d(tr_idx, va_idx)) == 0
                assert np.array_equal(va_idx, z3[f"val_idx_{k}"])
                all_va.append(va_idx)

                x_tr, x_va, x_te, cols_f = get_stage2_fold_views(c, k, view="full")
                xr_tr, xr_va, xr_te, cols_r = get_stage2_fold_views(c, k, view="residual")
                assert cols_f == fnames
                assert cols_r == rnames
                assert x_tr.dtype == np.float32
                assert xr_tr.shape[1] == len(rnames)
                assert np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_va)) and np.all(np.isfinite(x_te))
                assert np.all(np.isfinite(xr_tr)) and np.all(np.isfinite(xr_va)) and np.all(np.isfinite(xr_te))

        covered = np.sort(np.concatenate(all_va))
        assert np.array_equal(covered, expected_ge)


def test_offline_load_cached_wp1_v3_models() -> None:
    """Smoke offline load and contract validation of all 8 WP1 cached ModelResult artifacts."""
    cfg = load_config("configs/session6.yaml")
    s6 = load_session6_settings(cfg, config_path="configs/session6.yaml")
    models_dir = Path(s6["models_s6_dir"])

    for mname in _WP1_MODEL_NAMES:
        json_p = models_dir / f"{mname}.json"
        npz_p = models_dir / f"{mname}.npz"
        if not json_p.exists() or not npz_p.exists():
            pytest.skip(f"WP1 model {mname} not yet cached in {models_dir}")
        res = load_model_result(mname, models_dir)
        assert res.oof_probs_l1.shape == (1781, 5)
        assert res.oof_probs_l2.shape == (1781, 5)
        assert res.test_probs_l1.shape == (596, 5)
        assert np.all(np.isfinite(res.oof_probs_l1))
        assert np.all(np.isfinite(res.oof_probs_l2))
        assert np.all(np.isfinite(res.test_probs_l1))
        assert np.allclose(res.oof_probs_l1.sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(res.test_probs_l1.sum(axis=1), 1.0, atol=1e-5)
        assert 0.5 < float(res.metrics_l1["mean_298"]) < 0.9
        assert 0.5 < float(res.metrics_l2["mean_298"]) < 0.9

"""Unit & contract tests for Session 8 WP1 Full-2494 Stage-2 Bridge and 7 GBDT v4 models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.features.citation_graph import compute_within_venue_citation_features
from src.features.dual_view_clean import compute_clean_dual_view_block
from src.features.nested_oof_cache import _compute_author_component_ids
from src.features.stage2_full2494_bridge import (
    _tokenize_comma_field,
    build_or_load_stage2_full2494_cache,
    compute_deep_v3_te_fold_block,
    compute_upgraded_cars_fold_block,
    get_stage2_v4_fold_data,
    load_session8_settings,
)
from src.features.stage2_stack_features import apply_encoder_logit_jitter
from src.models.base import load_model_result
from src.utils.config import load_config
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_WP1_S8_MODEL_NAMES: tuple[str, ...] = (
    "lgbm_v4_ordinal_full2494",
    "lgbm_v4_hurdle_full2494",
    "lgbm_v4_residual_bc",
    "xgb_v4_ordinal_full2494",
    "xgb_v4_multiclass_full2494",
    "catboost_v4_ordinal_full2494",
    "catboost_v4_multiclass_full2494",
)


def test_apply_encoder_logit_jitter_v4_only_affects_block_a() -> None:
    """Jitter must touch ONLY Block A (s2_enc_*) columns and preserve Block B+C bit-for-bit."""
    rng = np.random.default_rng(17)
    col_names = [
        "s2_enc_ft_bge_large_v3_logit_c1",
        "s2_enc_mu_mean",
        "dv_specter2_ord_mu_c02",
        "dv3_te_citing_topics_top5_gain",
        "car_net_score",
    ]
    X = rng.normal(size=(60, 5)).astype(np.float32)
    X_jit = apply_encoder_logit_jitter(X, col_names, std=0.04, seed=42)
    assert X_jit.shape == X.shape
    assert not np.allclose(X_jit[:, :2], X[:, :2])
    assert np.array_equal(X_jit[:, 2:], X[:, 2:])


def test_stage2_full2494_label_perturbation_invariance_zero_leakage() -> None:
    """Flipping y_all[val_idx_0] must leave fold-0 X_tr_0, X_va_0, X_te_0 bit-identical."""
    rng = np.random.default_rng(99)
    n_lt = 20
    n_ge = 80
    n_train = n_lt + n_ge
    n_test = 25

    ids_all = np.concatenate([np.arange(1, n_lt + 1), np.arange(713, 713 + n_ge)]).astype(np.int64)
    y_orig = rng.integers(1, 6, size=n_train, dtype=np.int64)
    tr_idx_0 = np.arange(0, 80, dtype=np.int64)
    va_idx_0 = np.arange(80, 100, dtype=np.int64)
    tr_w_0 = np.where(ids_all[tr_idx_0] < 713, 0.75, 1.0).astype(np.float32)

    y_pert = y_orig.copy()
    y_pert[va_idx_0] = 6 - y_pert[va_idx_0]

    def _norm(m: np.ndarray) -> np.ndarray:
        nrm = np.linalg.norm(m, axis=1, keepdims=True)
        return (m / np.maximum(nrm, 1e-8)).astype(np.float32)

    emb_store = {
        "specter2": {
            "view_t": {"tr": _norm(rng.normal(size=(n_train, 16))), "te": _norm(rng.normal(size=(n_test, 16)))},
            "view_f": {"tr": _norm(rng.normal(size=(n_train, 16))), "te": _norm(rng.normal(size=(n_test, 16)))},
        }
    }

    topics_pool = ["machine learning", "formal verification", "logic programming", "graph theory"]
    venues_pool = ["ICML", "CAV", "LICS", "KR"]
    tr_tokens = {
        "citing_topics_top5": [
            _tokenize_comma_field(f"{topics_pool[i % 4]}, {topics_pool[(i + 1) % 4]}") for i in range(n_train)
        ],
        "cited_venues_top5": [
            _tokenize_comma_field(f"{venues_pool[i % 4]}, {venues_pool[(i + 2) % 4]}") for i in range(n_train)
        ],
    }
    te_tokens = {
        "citing_topics_top5": [
            _tokenize_comma_field(f"{topics_pool[i % 4]}") for i in range(n_test)
        ],
        "cited_venues_top5": [
            _tokenize_comma_field(f"{venues_pool[i % 4]}") for i in range(n_test)
        ],
    }

    struct_names = [f"VENUE={v}" for v in ("cav", "lics", "kr", "lpnmr")] + [
        "AUTHOR_AREA=AI_ML",
        "AUTHOR_AREA=THEORY",
        "CITING_VENUE_GROUP=AI_ML",
        "CITING_VENUE_GROUP=VERIF_FM",
    ]
    struct_tr = (rng.uniform(size=(n_train, len(struct_names))) > 0.55).astype(bool)
    struct_te = (rng.uniform(size=(n_test, len(struct_names))) > 0.55).astype(bool)
    tok_names = np.array([f"TERM=tok{j}" for j in range(12)], dtype=object)
    tok_tr = csr_matrix((rng.uniform(size=(n_train, 12)) > 0.7).astype(np.uint8))
    tok_te = csr_matrix((rng.uniform(size=(n_test, 12)) > 0.7).astype(np.uint8))

    inner_groups = np.arange(n_train, dtype=np.int64)
    inner_strata = np.array([f"{'cav' if i % 2 == 0 else 'lics'}_{int(y_orig[i])}" for i in range(n_train)])

    df_tr = pd.DataFrame(
        {
            "id": ids_all,
            "venue": ["cav" if i % 2 == 0 else "lics" for i in range(n_train)],
            "year": [2022 + (i % 3) for i in range(n_train)],
            "Label": y_orig,
        }
    )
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

    def _build_fold(y_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        df_cur = df_tr.copy()
        df_cur["Label"] = y_vec
        wv_tr, wv_te = compute_within_venue_citation_features(df_cur, df_te, enr_tr, enr_te)

        x_tr_te, [x_va_te, x_te_te], _ = compute_deep_v3_te_fold_block(
            fit_idx=tr_idx_0,
            fit_weights=tr_w_0,
            eval_batches=[va_idx_0, np.arange(n_test, dtype=np.int64)],
            is_test_batch=[False, True],
            tr_tokens=tr_tokens,
            te_tokens=te_tokens,
            te_cols=["citing_topics_top5", "cited_venues_top5"],
            y_all=y_vec,
            inner_groups=inner_groups,
            inner_strata=inner_strata,
            te_m_smooth=10.0,
            inner_cv_folds=5,
            seed=42,
        )

        x_tr_car, x_va_car, x_te_car = compute_upgraded_cars_fold_block(
            fit_idx=tr_idx_0,
            val_idx=va_idx_0,
            struct_tr=struct_tr,
            struct_te=struct_te,
            tok_tr=tok_tr,
            tok_te=tok_te,
            struct_names=struct_names,
            tok_names=tok_names,
            y_all=y_vec,
            inner_groups=inner_groups,
            inner_strata=inner_strata,
            min_support=0.05,
            min_lift=1.1,
            max_len=2,
            top_terms=10,
            inner_cv_folds=5,
            seed=42,
        )

        dv_ctx = {
            "n_train": n_train,
            "n_test": n_test,
            "seed": 42,
            "embeddings": emb_store,
            "encoders": ["specter2"],
            "views": ["view_t", "view_f"],
            "y_all": y_vec,
            "g_train_all": (y_vec.astype(np.float64) - 1.0) / 4.0,
            "dup_groups": inner_groups,
            "strata_all": inner_strata,
            "dual_view_clean_cfg": {
                "max_cols": 24,
                "logreg_C": 0.2,
                "ridge_alpha": 20.0,
                "inner_cv_folds": 5,
                "prototype_k_l5": 2,
                "prototype_k_l1": 2,
                "top_m_proto": 2,
            },
        }
        [x_tr_dv, x_va_dv, x_te_dv], _ = compute_clean_dual_view_block(
            fit_idx=tr_idx_0,
            fit_weights=tr_w_0,
            eval_idx_batches=[tr_idx_0, va_idx_0, np.arange(n_test, dtype=np.int64)],
            is_test_batch=[False, False, True],
            ctx=dv_ctx,
        )

        X_tr_0 = np.hstack([wv_tr.to_numpy(dtype=np.float32)[tr_idx_0], x_tr_te, x_tr_car, x_tr_dv])
        X_va_0 = np.hstack([wv_tr.to_numpy(dtype=np.float32)[va_idx_0], x_va_te, x_va_car, x_va_dv])
        X_te_0 = np.hstack([wv_te.to_numpy(dtype=np.float32), x_te_te, x_te_car, x_te_dv])
        return X_tr_0, X_va_0, X_te_0

    X_tr_a, X_va_a, X_te_a = _build_fold(y_orig)
    X_tr_b, X_va_b, X_te_b = _build_fold(y_pert)

    assert float(np.max(np.abs(X_tr_a - X_tr_b))) == 0.0
    assert float(np.max(np.abs(X_va_a - X_va_b))) == 0.0
    assert float(np.max(np.abs(X_te_a - X_te_b))) == 0.0


def test_stage2_full2494_caches_schema_and_zero_leakage() -> None:
    """Verify stage2_full2494_l{1,2}.npz contracts, <=210 cols, ~2138 L1 rows, and 0% dup/author overlap."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    max_cols = int(s8["stage2_v4"]["max_total_cols"])
    id_thresh = int(s8["id_threshold"])

    l1_path = Path(s8["artifacts_s8_dir"]) / "stage2_full2494_l1.npz"
    l2_path = Path(s8["artifacts_s8_dir"]) / "stage2_full2494_l2.npz"
    if not (l1_path.exists() and l2_path.exists()):
        pytest.skip("Stage-2 v4 caches not yet built.")

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=id_thresh)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)
    author_comps = _compute_author_component_ids(train_df)

    c1 = build_or_load_stage2_full2494_cache(cfg=cfg, layer="layer1", config_path="configs/session8.yaml")
    c2 = build_or_load_stage2_full2494_cache(cfg=cfg, layer="layer2", config_path="configs/session8.yaml")

    for tag, cache in (("l1", c1), ("l2", c2)):
        n_cols = len(cache["feature_names"])
        assert n_cols <= max_cols, f"{tag} total_cols={n_cols} > {max_cols}"

        ma = cache["block_a_mask"]
        mb = cache["block_b_mask"]
        mc = cache["block_c_mask"]
        assert ma.shape == (n_cols,)
        assert np.all((ma.astype(int) + mb.astype(int) + mc.astype(int)) == 1)

        res_names = cache["residual_feature_names"]
        assert not any(str(c).startswith(("enc_", "s2_enc_")) for c in res_names)
        assert len(res_names) == int(np.sum(mb) + np.sum(mc))

        assert cache["cat_tr"].shape == (2494, 5)
        assert cache["cat_te"].shape == (596, 5)
        assert cache["text_tr"].shape == (2494, 3)
        assert cache["text_te"].shape == (596, 3)
        assert all(str(v).strip() != "" for v in cache["text_tr"].ravel().tolist())
        assert all(str(v).strip() != "" for v in cache["text_te"].ravel().tolist())

        for k in range(int(cache["n_folds"])):
            fd_full = get_stage2_v4_fold_data(cache, k, view="full")
            fd_res = get_stage2_v4_fold_data(cache, k, view="residual")

            for mat in (fd_full["X_tr"], fd_full["X_va"], fd_full["X_te"], fd_res["X_tr"]):
                assert np.all(np.isfinite(mat))

            tr_idx = cache["folds"][k]["train_idx"]
            va_idx = cache["folds"][k]["val_idx"]
            assert (set(dup_groups[tr_idx].tolist()) & set(dup_groups[va_idx].tolist())) == set()

            if tag == "l1":
                assert 2130 <= len(fd_full["train_idx"]) <= 2140
                assert np.any(ids_all[fd_full["train_idx"]] < id_thresh)
                assert np.any(ids_all[fd_full["train_idx"]] >= id_thresh)
            else:
                # L2 View Full restricts strictly to ge713, while View Residual keeps full sp.train_idx
                assert np.all(ids_all[fd_full["train_idx"]] >= id_thresh)
                assert len(fd_res["train_idx"]) > len(fd_full["train_idx"])
                assert (set(author_comps[tr_idx].tolist()) & set(author_comps[va_idx].tolist())) == set()


def test_session8_wp1_7_gbdt_v4_models_persisted_and_valid() -> None:
    """Verify all 7 GBDT v4 models are persisted with valid shapes, probabilities, and finite values."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    models_dir = Path(s8["models_s8_dir"])

    missing = [m for m in _WP1_S8_MODEL_NAMES if not (models_dir / f"{m}.npz").exists()]
    if missing:
        pytest.skip(f"Missing Session 8 WP1 models (not trained yet): {missing}")

    for m_name in _WP1_S8_MODEL_NAMES:
        res = load_model_result(m_name, models_dir)
        assert res.oof_probs_l1.shape == (1781, 5)
        assert res.test_probs_l1.shape == (596, 5)
        assert res.oof_probs_l2.shape == (1781, 5)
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
            assert np.all(np.isfinite(arr)), f"{m_name} contains NaN/Inf"
        assert np.allclose(res.oof_probs_l1.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(res.test_probs_l1.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(res.oof_probs_l2.sum(axis=1), 1.0, atol=1e-4)
        assert float(res.metrics_l1["mean_298"]) > 0.58
        assert float(res.metrics_l2["mean_298"]) > 0.58

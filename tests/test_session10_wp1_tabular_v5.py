"""Unit, zero-leakage, offline-CPU, and artifact contract tests for Session 10 WP1 Pure-Tabular v5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.features.citation_graph import compute_within_venue_citation_features
from src.features.dual_view_clean import compute_clean_dual_view_block
from src.features.nested_oof_cache import _compute_author_component_ids
from src.features.pure_tabular_v5 import (
    build_or_load_pure_tabular_v5_cache,
    compute_deep_v3_text_svd_and_probes_fold_block,
    get_pure_tabular_v5_fold_data,
    load_pure_tabular_v5_settings,
)
from src.features.stage2_full2494_bridge import (
    _tokenize_comma_field,
    compute_deep_v3_te_fold_block,
    compute_upgraded_cars_fold_block,
)
from src.models.base import evaluate_model_predictions, load_model_result, probs_to_p_worth_and_mu
from src.models.sparse_linear import _fit_predict_dense_ordinal_fold
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_WP1_V5_MODELS: tuple[str, ...] = (
    "dense_v5_ord_compact_deepv3",
    "catboost_v5_ordinal_deepv3",
    "lgbm_v5_ordinal_deepv3",
    "lgbm_v5_hurdle_deepv3",
    "xgb_v5_ordinal_deepv3",
)


def test_pure_tabular_v5_label_perturbation_invariance_zero_leakage() -> None:
    """Flipping outer-val labels must produce 0.0 delta in X_tr, X_va, X_te and val/test predictions."""
    rng = np.random.default_rng(123)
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
    oa_intro_tr = [
        f"We study {topics_pool[i % 4]} and {topics_pool[(i + 1) % 4]} for {venues_pool[i % 4]} paper {i}."
        for i in range(n_train)
    ]
    oa_intro_te = [
        f"We study {topics_pool[i % 4]} for {venues_pool[i % 4]} test {i}."
        for i in range(n_test)
    ]
    auth_topics_tr = [f"{topics_pool[i % 4]}, {topics_pool[(i + 2) % 4]}" for i in range(n_train)]
    auth_topics_te = [f"{topics_pool[i % 4]}" for i in range(n_test)]

    tr_tokens = {
        "citing_topics_top5": [_tokenize_comma_field(auth_topics_tr[i]) for i in range(n_train)],
        "cited_venues_top5": [_tokenize_comma_field(f"{venues_pool[i % 4]}, {venues_pool[(i + 2) % 4]}") for i in range(n_train)],
    }
    te_tokens = {
        "citing_topics_top5": [_tokenize_comma_field(auth_topics_te[i]) for i in range(n_test)],
        "cited_venues_top5": [_tokenize_comma_field(venues_pool[i % 4]) for i in range(n_test)],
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

    def _run_slice(y_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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

        x_tr_sp, x_va_sp, x_te_sp, _ = compute_deep_v3_text_svd_and_probes_fold_block(
            fit_idx=tr_idx_0,
            val_idx=va_idx_0,
            fit_weights=tr_w_0,
            oa_intro_tr=oa_intro_tr,
            oa_intro_te=oa_intro_te,
            auth_topics_tr=auth_topics_tr,
            auth_topics_te=auth_topics_te,
            y_all=y_vec,
            inner_groups=inner_groups,
            inner_strata=inner_strata,
            svd_dim=12,
            ridge_alpha=15.0,
            logreg_c=0.25,
            max_features=4000,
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

        X_tr_0 = np.hstack([wv_tr.to_numpy(dtype=np.float32)[tr_idx_0], x_tr_te, x_tr_sp, x_tr_car, x_tr_dv])
        X_va_0 = np.hstack([wv_tr.to_numpy(dtype=np.float32)[va_idx_0], x_va_te, x_va_sp, x_va_car, x_va_dv])
        X_te_0 = np.hstack([wv_te.to_numpy(dtype=np.float32), x_te_te, x_te_sp, x_te_car, x_te_dv])

        va_p, te_p = _fit_predict_dense_ordinal_fold(
            X_tr_0, y_vec[tr_idx_0], tr_w_0, [X_va_0, X_te_0], C=0.015, max_iter=300, seed=42
        )
        return X_tr_0, X_va_0, X_te_0, va_p, te_p

    X_tr_a, X_va_a, X_te_a, va_p_a, te_p_a = _run_slice(y_orig)
    X_tr_b, X_va_b, X_te_b, va_p_b, te_p_b = _run_slice(y_pert)

    assert float(np.max(np.abs(X_tr_a - X_tr_b))) == 0.0
    assert float(np.max(np.abs(X_va_a - X_va_b))) == 0.0
    assert float(np.max(np.abs(X_te_a - X_te_b))) == 0.0
    assert float(np.max(np.abs(va_p_a - va_p_b))) == 0.0
    assert float(np.max(np.abs(te_p_a - te_p_b))) == 0.0


def test_pure_tabular_v5_caches_contract_and_force_cpu_reload() -> None:
    """Verify <=240 cols, 0 Block A cols, 25 L1 / 5 L2 folds, 0% overlap, and --force-cpu parity."""
    cfg = load_config("configs/session10.yaml")
    s10 = load_pure_tabular_v5_settings(cfg, config_path="configs/session10.yaml")
    max_cols = int(s10["pure_tabular_v5"]["max_total_cols"])
    l1_path = Path(s10["artifacts_s10_dir"]) / "pure_tabular_v5_l1.npz"
    l2_path = Path(s10["artifacts_s10_dir"]) / "pure_tabular_v5_l2.npz"
    if not (l1_path.exists() and l2_path.exists()):
        pytest.skip("Pure-Tabular v5 caches not yet built.")

    prof_cpu = detect_hardware_profile(force_cpu=True)
    assert prof_cpu.use_gpu is False

    c1 = build_or_load_pure_tabular_v5_cache(cfg=cfg, profile=prof_cpu, layer="layer1", config_path="configs/session10.yaml")
    c2 = build_or_load_pure_tabular_v5_cache(cfg=cfg, profile=prof_cpu, layer="layer2", config_path="configs/session10.yaml")

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=int(s10["id_threshold"]))
    dup_groups = build_duplicate_group_ids(train_df)
    author_comps = _compute_author_component_ids(train_df)

    assert int(c1["n_folds"]) == 25
    assert int(c2["n_folds"]) == 5
    assert c1["feature_names"] == c2["feature_names"]

    for tag, cache in (("l1", c1), ("l2", c2)):
        feats = list(cache["feature_names"])
        assert len(feats) <= max_cols
        assert not any(str(c).startswith(("s2_enc_", "enc_", "ft_")) for c in feats)
        assert cache["cat_tr"].shape == (2494, 5)
        assert cache["cat_te"].shape == (596, 5)
        assert cache["text_tr"].shape == (2494, 3)
        assert cache["text_te"].shape == (596, 3)
        for k in range(int(cache["n_folds"])):
            fd = get_pure_tabular_v5_fold_data(cache, k)
            assert np.all(np.isfinite(fd["X_tr"]))
            assert np.all(np.isfinite(fd["X_va"]))
            assert np.all(np.isfinite(fd["X_te"]))
            assert (set(dup_groups[fd["train_idx"]].tolist()) & set(dup_groups[fd["val_idx"]].tolist())) == set()
            if tag == "l2":
                assert (set(author_comps[fd["train_idx"]].tolist()) & set(author_comps[fd["val_idx"]].tolist())) == set()


def test_pure_tabular_v5_models_persisted_and_comparison_valid() -> None:
    """Verify all 5 Pure-Tabular v5 models and wp1_tabular_v5_comparison.json."""
    cfg = load_config("configs/session10.yaml")
    s10 = load_pure_tabular_v5_settings(cfg, config_path="configs/session10.yaml")
    models_dir = Path(s10["models_s10_dir"])
    comp_path = Path(s10["artifacts_s10_dir"]) / "wp1_tabular_v5_comparison.json"

    if not comp_path.exists() or any(not (models_dir / f"{m}.npz").exists() for m in _WP1_V5_MODELS):
        pytest.skip("Pure-Tabular v5 models not yet trained.")

    train_raw, _, _ = load_raw_datasets(cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=int(s10["id_threshold"]))
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(s10["id_threshold"])
    ids_ge = train_df["id"].to_numpy(dtype=np.int64)[ge_mask]
    y_ge = train_df["Label"].to_numpy(dtype=np.int64)[ge_mask]
    fzm_ge = train_df["is_non_paper_header"].to_numpy(dtype=int)[ge_mask] == 1

    for m_name in _WP1_V5_MODELS:
        res = load_model_result(m_name, models_dir)
        assert res.oof_probs_l1.shape == (1781, 5)
        assert res.test_probs_l1.shape == (596, 5)
        assert res.oof_probs_l2.shape == (1781, 5)
        assert int(res.params.get("n_block_a_cols", -1)) == 0
        assert int(res.params.get("n_dense_features", 999)) <= 240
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
            assert np.all(np.isfinite(arr))
        assert np.allclose(res.oof_probs_l1.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(res.test_probs_l1.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(res.oof_probs_l2.sum(axis=1), 1.0, atol=1e-4)

        # Verify stored metrics match strict prob_derived (use_overrides=False)
        pw_der, mu_der = probs_to_p_worth_and_mu(res.oof_probs_l1)
        assert np.allclose(res.oof_p_worth_l1, pw_der, atol=1e-6)
        assert np.allclose(res.oof_mu_gain_l1, mu_der, atol=1e-6)
        re_l1 = evaluate_model_predictions(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=fzm_ge,
            probs=res.oof_probs_l1,
            n_trials=int(s10["n_sim_trials"]),
            seed=int(s10["seed"]),
            use_overrides=False,
            target_eval_n=int(s10["target_eval_n"]),
        )
        assert abs(float(res.metrics_l1["mean_298"]) - float(re_l1["mean_298"])) < 1e-6

    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    assert comp["n_block_a_cols"] == 0
    assert comp["n_cols"] <= 240
    assert comp["n_l1_folds"] == 25
    assert comp["n_l2_folds"] == 5
    assert comp["use_overrides"] is False
    assert len(comp["comparisons"]) == 5

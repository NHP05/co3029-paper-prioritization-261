"""Unit, zero-leakage, offline-CPU, and artifact contract tests for Session 8 WP2 models."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.doi_forensics import build_doi_forensic_features
from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
from src.features.stage2_full2494_bridge import (
    build_or_load_stage2_full2494_cache,
    get_stage2_v4_fold_data,
    load_session8_settings,
)
from src.models.base import load_model_result
from src.models.graph_lp_model import (
    _combine_6layer_transition,
    _propagate_fold_list_v3,
    _strip_dup_overlap_folds,
    build_6layer_transition_components,
)
from src.models.harmonic_dcg_net import run_session8_harmonic_dcg_net_v4
from src.models.sparse_linear import (
    _build_deep_v3_sparse_blocks,
    _build_nonneg_citation_bin_block,
    _fit_predict_ordinal_logreg,
    _fit_predict_ridge_nbsvm,
    _strip_dup_overlap_from_foldsplits,
    build_session3_sparse_blocks,
    build_weighted_sparse_blocks,
)
from src.models.venue_specialists import (
    _fit_lgb_binary_weighted,
    compute_specialist_sample_weights,
    route_venue_to_specialist_group,
)
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids

_WP1_S8_MODEL_NAMES: tuple[str, ...] = (
    "lgbm_v4_ordinal_full2494",
    "lgbm_v4_hurdle_full2494",
    "lgbm_v4_residual_bc",
    "xgb_v4_ordinal_full2494",
    "xgb_v4_multiclass_full2494",
    "catboost_v4_ordinal_full2494",
    "catboost_v4_multiclass_full2494",
)

_WP2_S8_MODEL_NAMES: tuple[str, ...] = (
    "venue_specialist_routed_v4",
    "harmonic_dcg_net_v4",
    "graph_lp_v4_6layer",
    "sparse_v4_ordinal_logreg",
    "sparse_v4_ridge_nbsvm",
)

_ALL_12_S8_MODEL_NAMES: tuple[str, ...] = (*_WP1_S8_MODEL_NAMES, *_WP2_S8_MODEL_NAMES)


def test_graph_lp_v4_and_sparse_v4_label_perturbation_invariance() -> None:
    """Perturbing validation labels on L1 fold 0 produces 0.0 delta in val and test predictions."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    prof = detect_hardware_profile(force_cpu=True)

    s1_dir = Path(s8["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    doi_tr = pd.read_parquet(s1_dir / "doi_forensics_train.parquet")
    doi_te = pd.read_parquet(s1_dir / "doi_forensics_test.parquet")
    enr_df = pd.read_parquet(Path(s8["external_enrichment_path"]))
    deep_v3_df = pd.read_parquet(Path(s8["deep_enrichment_v3_path"]))

    cache_l1 = build_or_load_session3_nested_oof_cache(
        cfg, prof, w_lt713=float(s8["w_lt713"]), dup_weight=float(s8["dup_weight"]), layer="layer1"
    )
    dup_groups = build_duplicate_group_ids(train_df)
    clean_splits = _strip_dup_overlap_from_foldsplits(list(cache_l1["splits"]), dup_groups)
    sp0 = clean_splits[0]
    tr_idx = np.asarray(sp0.train_idx, dtype=np.int64)
    va_idx = np.asarray(sp0.val_idx, dtype=np.int64)
    w_tr = np.asarray(sp0.train_weights, dtype=np.float64)

    y_orig = train_df["Label"].to_numpy(dtype=np.int64)
    y_pert = y_orig.copy()
    y_pert[va_idx] = 6 - y_pert[va_idx]

    # 1) Graph LP v4 6-layer zero-leakage check
    raw_cfg = s8.get("raw", {}) or {}
    emb_dir = Path(s8["project_root"]) / str(
        raw_cfg.get("embeddings_s5_dir", "artifacts/session5/embeddings")
    )
    sem_embs: list[np.ndarray] = []
    for enc_key in ("bge_large__view_f", "e5_large_v2__view_f"):
        with np.load(emb_dir / f"{enc_key}.npz", allow_pickle=False) as zf:
            sem_embs.append(np.vstack([zf["X_train"], zf["X_test"]]).astype(np.float32))

    lp_cfg = dict(s8["models_s8"]["graph_lp_v4"])
    layers = build_6layer_transition_components(
        train_df=train_df,
        test_df=test_df,
        enrichment_df=enr_df,
        deep_v3_df=deep_v3_df,
        semantic_embeddings=sem_embs,
        cfg=cfg,
        top_k_semantic=int(lp_cfg["top_k_semantic"]),
        top_k_topics=int(lp_cfg["top_k_topics"]),
        top_k_venues=int(lp_cfg["top_k_venues"]),
        top_k_block=int(lp_cfg["top_k_block"]),
    )
    A_comb = _combine_6layer_transition(
        layers,
        {
            "w_coauthor": float(lp_cfg["w_coauthor"]),
            "w_author_career_topics": float(lp_cfg["w_author_career_topics"]),
            "w_citing_cited_venues": float(lp_cfg["w_citing_cited_venues"]),
            "w_semantic_knn": float(lp_cfg["w_semantic_knn"]),
            "w_direct_citation": float(lp_cfg["w_direct_citation"]),
            "w_block": float(lp_cfg["w_block"]),
        },
    )
    fold0_lp = _strip_dup_overlap_folds([(tr_idx, va_idx, w_tr.astype(np.float32))], dup_groups)
    _, va_lp_1, te_lp_1 = _propagate_fold_list_v3(
        A_comb,
        fold0_lp,
        y_orig,
        len(train_df),
        len(test_df),
        alpha=float(lp_cfg["alpha"]),
        n_iters=int(lp_cfg["n_iters"]),
    )
    _, va_lp_2, te_lp_2 = _propagate_fold_list_v3(
        A_comb,
        fold0_lp,
        y_pert,
        len(train_df),
        len(test_df),
        alpha=float(lp_cfg["alpha"]),
        n_iters=int(lp_cfg["n_iters"]),
    )
    assert float(np.max(np.abs(va_lp_1[0] - va_lp_2[0]))) == 0.0
    assert float(np.max(np.abs(te_lp_1[0] - te_lp_2[0]))) == 0.0

    # 2) Sparse v4 zero-leakage check (OrdinalLogReg & Ridge+NBSVM)
    sp_cfg = dict(s8["models_s8"]["sparse_v4"])
    fw = dict(sp_cfg["field_weights"])
    block_weights = {
        "title_word": float(fw["title"]),
        "title_char": 0.8 * float(fw["title"]),
        "title_bm25": 0.6 * float(fw["title"]),
        "abstract_tfidf": float(fw["abstract"]),
        "abstract_bm25": 0.6 * float(fw["tldr"]),
        "refs_tfidf": float(fw["keywords"]),
        "topics_inst": float(fw["keywords"]),
        "authors": float(fw["authors"]),
        "authors_x_venue": float(fw["authors"]),
        "cat_meta": float(fw["venue"]),
        "cit_bins": float(fw["cit_bins"]),
        "author_career_topics": float(fw["author_career_topics"]),
        "cited_venues": float(fw["cited_venues"]),
        "citing_venues": float(fw["citing_venues"]),
        "oa_intro": float(fw["oa_intro"]),
    }
    blocks_tr, blocks_te, _ = build_session3_sparse_blocks(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_tr,
        doi_test_df=doi_te,
        enrichment_df=enr_df,
        cfg=cfg,
    )
    cit_tr, cit_te = _build_nonneg_citation_bin_block(train_df, test_df, enr_df, cfg)
    blocks_tr["cit_bins"] = cit_tr
    blocks_te["cit_bins"] = cit_te
    v3_tr_b, v3_te_b = _build_deep_v3_sparse_blocks(train_df, test_df, deep_v3_df, cfg)
    blocks_tr.update(v3_tr_b)
    blocks_te.update(v3_te_b)
    x_tr_sp, x_te_sp = build_weighted_sparse_blocks(blocks_tr, blocks_te, block_weights)

    lr_va_1, lr_te_1 = _fit_predict_ordinal_logreg(
        x_tr_sp[tr_idx], y_orig[tr_idx], w_tr, [x_tr_sp[va_idx], x_te_sp], C=0.35, max_iter=1200, seed=42
    )
    lr_va_2, lr_te_2 = _fit_predict_ordinal_logreg(
        x_tr_sp[tr_idx], y_pert[tr_idx], w_tr, [x_tr_sp[va_idx], x_te_sp], C=0.35, max_iter=1200, seed=42
    )
    assert float(np.max(np.abs(lr_va_1 - lr_va_2))) == 0.0
    assert float(np.max(np.abs(lr_te_1 - lr_te_2))) == 0.0

    nb_p1, nb_pw1, nb_mu1 = _fit_predict_ridge_nbsvm(
        x_tr_sp[tr_idx], y_orig[tr_idx], w_tr, [x_tr_sp[va_idx], x_te_sp], nbsvm_C=0.5, ridge_alpha=6.0, seed=42
    )
    nb_p2, nb_pw2, nb_mu2 = _fit_predict_ridge_nbsvm(
        x_tr_sp[tr_idx], y_pert[tr_idx], w_tr, [x_tr_sp[va_idx], x_te_sp], nbsvm_C=0.5, ridge_alpha=6.0, seed=42
    )
    assert float(np.max(np.abs(nb_p1[0] - nb_p2[0]))) == 0.0
    assert float(np.max(np.abs(nb_p1[1] - nb_p2[1]))) == 0.0
    assert float(np.max(np.abs(nb_pw1[0] - nb_pw2[0]))) == 0.0
    assert float(np.max(np.abs(nb_mu1[0] - nb_mu2[0]))) == 0.0


def test_venue_specialists_routing_and_weighting_label_perturbation_invariance() -> None:
    """Venue specialist routing, sample weighting, and fold fit have 0.0 delta under val label flip."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    vs_cfg = dict(s8["models_s8"]["venue_specialists"])
    groups = {str(k): [str(v) for v in vals] for k, vals in vs_cfg["groups"].items()}
    other_w = float(vs_cfg["other_venue_weight"])

    s1_dir = Path(s8["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    venues_tr = train_df["venue"].fillna("unknown").astype(str).str.lower().to_numpy()
    venues_te = test_df["venue"].fillna("unknown").astype(str).str.lower().to_numpy()

    # Check routing contract including iclp fallback to kr_lpnmr
    routed_te = route_venue_to_specialist_group(venues_te, groups)
    assert set(routed_te.tolist()).issubset(set(groups.keys()))
    routed_iclp = route_venue_to_specialist_group(["iclp", "lics", "cav", "kr", "lpnmr"], groups)
    assert list(routed_iclp) == ["kr_lpnmr", "lics", "cav", "kr_lpnmr", "kr_lpnmr"]

    c1 = build_or_load_stage2_full2494_cache(cfg=cfg, layer="layer1", config_path="configs/session8.yaml")
    fd0 = get_stage2_v4_fold_data(c1, 0, view="full")
    tr_idx = fd0["train_idx"]
    va_idx = fd0["val_idx"]
    base_w = fd0["train_weights"]

    w_lics = compute_specialist_sample_weights(venues_tr[tr_idx], base_w, groups["lics"], other_w)
    assert np.allclose(w_lics[venues_tr[tr_idx] == "lics"], base_w[venues_tr[tr_idx] == "lics"])
    assert np.allclose(w_lics[venues_tr[tr_idx] != "lics"], base_w[venues_tr[tr_idx] != "lics"] * other_w)

    y_orig = train_df["Label"].to_numpy(dtype=np.int64)
    y_pert = y_orig.copy()
    y_pert[va_idx] = 6 - y_pert[va_idx]

    # Fit lightweight LGBM specialist on tr_idx with orig vs perturbed val labels -> exact 0.0 delta
    lgb_params = {
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 25,
        "learning_rate": 0.05,
        "n_estimators": 20,
        "n_jobs": 4,
        "verbose": -1,
    }
    sub_tr = tr_idx[:1500]
    sub_va = tr_idx[1500:]
    w_sub_tr = w_lics[:1500]
    w_sub_va = w_lics[1500:]

    clf_1 = _fit_lgb_binary_weighted(
        fd0["X_tr"][:1500],
        (y_orig[sub_tr] > 1).astype(np.int64),
        w_sub_tr,
        fd0["X_tr"][1500:],
        (y_orig[sub_va] > 1).astype(np.int64),
        w_sub_va,
        lgb_params,
        early_stopping_rounds=10,
        seed=42,
    )
    clf_2 = _fit_lgb_binary_weighted(
        fd0["X_tr"][:1500],
        (y_pert[sub_tr] > 1).astype(np.int64),
        w_sub_tr,
        fd0["X_tr"][1500:],
        (y_pert[sub_va] > 1).astype(np.int64),
        w_sub_va,
        lgb_params,
        early_stopping_rounds=10,
        seed=42,
    )
    p_va_1 = clf_1.predict_proba(fd0["X_va"])[:, 1]
    p_va_2 = clf_2.predict_proba(fd0["X_va"])[:, 1]
    p_te_1 = clf_1.predict_proba(fd0["X_te"])[:, 1]
    p_te_2 = clf_2.predict_proba(fd0["X_te"])[:, 1]
    assert float(np.max(np.abs(p_va_1 - p_va_2))) == 0.0
    assert float(np.max(np.abs(p_te_1 - p_te_2))) == 0.0


def test_harmonic_dcg_net_v4_offline_cpu_reload_under_2s(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline CPU profile loads cached harmonic_dcg_net_v4 in < 2s with HF_HUB_OFFLINE=1."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    models_dir = Path(s8["models_s8_dir"])
    if not (models_dir / "harmonic_dcg_net_v4.json").exists():
        pytest.skip("harmonic_dcg_net_v4 not yet cached.")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    prof_cpu = detect_hardware_profile(force_cpu=True)
    assert not prof_cpu.use_gpu

    t0 = time.perf_counter()
    res = run_session8_harmonic_dcg_net_v4(
        cfg=cfg, profile=prof_cpu, config_path="configs/session8.yaml", force_rebuild=False
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Offline CPU reload took {elapsed:.3f}s (>= 2.0s)"
    assert res.name == "harmonic_dcg_net_v4"
    assert res.oof_probs_l1.shape == (1781, 5)
    assert res.test_probs_l1.shape == (596, 5)
    assert res.oof_probs_l2.shape == (1781, 5)


def test_session8_all_12_models_contract_and_shapes() -> None:
    """Verify all 12 Session 8 models (7 WP1 + 5 WP2) exist with 0 NaN/Inf and valid shapes."""
    cfg = load_config("configs/session8.yaml")
    s8 = load_session8_settings(cfg, config_path="configs/session8.yaml")
    models_dir = Path(s8["models_s8_dir"])

    missing = [
        m
        for m in _ALL_12_S8_MODEL_NAMES
        if not ((models_dir / f"{m}.json").exists() and (models_dir / f"{m}.npz").exists())
    ]
    if missing:
        pytest.skip(f"Missing Session 8 models (not yet trained): {missing}")

    for mname in _ALL_12_S8_MODEL_NAMES:
        res = load_model_result(mname, models_dir)
        assert res.oof_probs_l1.shape == (1781, 5)
        assert res.oof_probs_l2.shape == (1781, 5)
        assert res.test_probs_l1.shape == (596, 5)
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
            assert np.all(np.isfinite(arr)), f"{mname} has NaN or Inf"
        assert np.allclose(res.oof_probs_l1.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(res.oof_probs_l2.sum(axis=1), 1.0, atol=1e-4)
        assert np.allclose(res.test_probs_l1.sum(axis=1), 1.0, atol=1e-4)
        assert 0.55 < float(res.metrics_l1["mean_298"]) < 0.90
        assert 0.55 < float(res.metrics_l2["mean_298"]) < 0.90

        if mname == "venue_specialist_routed_v4":
            for diag_key in ("lics_main", "cav_main", "kr_main", "lpnmr_main"):
                assert diag_key in res.params, f"Missing {diag_key} in {mname}.params"
                assert 0.50 <= float(res.params[diag_key]) <= 1.0

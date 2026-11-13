"""Zero-leakage group integrity and fold/domain isolation tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

from src.data.preprocessor import Preprocessor
from src.data.rtf_cleaner import RTFCleaner
from src.features.feature_pipeline import build_all_folds
from src.models.common import FoldModelResult
from src.models.meta_stacker import ConvexNonNegativeMetaStacker
from src.models.venn_abers_calibrator import CrossVennAbersOrdinalCalibrator
from src.validation.target_domain_splitter import TargetDomainSplitter

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_synthetic_dataset(seed: int = 42, n_train: int = 48, n_test: int = 12) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build synthetic processed-style train/test/folds frames and normalized embeddings."""
    rng = np.random.default_rng(seed)
    venues = ["cav", "lics", "kr", "lpnmr"]
    topics = [
        "Symbolic Model Checking for Timed Automata",
        "Answer Set Programming with Incremental Grounding",
        "Description Logic Ontology Query Answering",
        "Neural Network Reachability Verification",
    ]

    tr_rows = []
    for i in range(n_train):
        pid = 500 + i * 20  # Mixes Hist (<713) and Target (>=713)
        lbl = int((i % 5) + 1)
        t_base = topics[i % len(topics)]
        tr_rows.append({
            "id": pid,
            "title": f"{t_base} Study {i}",
            "venue": venues[i % len(venues)],
            "year": 2018 + (i % 7),
            "authors": f"Alice Alpha{i % 6}, Bob Beta{i % 5}",
            "doi": f"10.1007/synth_{i}",
            "Label": lbl,
            "is_target_domain": pid >= 713,
            "is_frontmatter": False,
            "authors_missing": False,
            "is_verified_publisher_doi": True,
            "is_placeholder_doi": False,
            "cites_within_0y": float(i % 3),
            "cites_within_1y": float((i % 5) + 1),
            "cites_within_2y": float((i % 7) + 2),
            "cites_0y_censored": False,
            "cites_1y_censored": False,
            "cites_2y_censored": False,
            "citations_missing": False,
            "abstract_missing": False,
            "abstract_or_tldr": f"Formal methods and verification experiments for {t_base.lower()} #{i}.",
            "concepts": "formal_methods verification logic",
            "reference_count": 20 + (i % 10),
            "page_count": 14,
        })
    train_df = pd.DataFrame(tr_rows)

    te_rows = []
    for j in range(n_test):
        pid = 4000 + j
        t_base = topics[j % len(topics)]
        te_rows.append({
            "id": pid,
            "title": f"{t_base} Evaluation {j}",
            "venue": venues[j % len(venues)],
            "year": 2023 + (j % 3),
            "authors": f"Alice Alpha{j % 6}, Carol Gamma{j % 4}",
            "doi": f"10.1007/synth_te_{j}",
            "is_target_domain": True,
            "is_frontmatter": j == n_test - 1,
            "authors_missing": False,
            "is_verified_publisher_doi": True,
            "is_placeholder_doi": False,
            "cites_within_0y": 1.0,
            "cites_within_1y": 2.0,
            "cites_within_2y": 0.0,
            "cites_0y_censored": False,
            "cites_1y_censored": False,
            "cites_2y_censored": True,
            "citations_missing": False,
            "abstract_missing": False,
            "abstract_or_tldr": f"Automated reasoning evaluation on {t_base.lower()} #{j}.",
            "concepts": "formal_methods reasoning",
            "reference_count": 18,
            "page_count": 12,
        })
    test_df = pd.DataFrame(te_rows)

    folds_df = pd.DataFrame({
        "id": train_df["id"].to_numpy(dtype=np.int64),
        "fold": np.arange(n_train, dtype=np.int64) % 4,
        "group_id": np.arange(n_train, dtype=np.int64),
        "is_target_domain": train_df["is_target_domain"].to_numpy(dtype=bool),
        "Label": train_df["Label"].to_numpy(dtype=np.int64),
    })

    tr_emb = rng.normal(size=(n_train, 24)).astype(np.float32)
    tr_emb /= np.linalg.norm(tr_emb, axis=1, keepdims=True) + 1e-12
    te_emb = rng.normal(size=(n_test, 24)).astype(np.float32)
    te_emb /= np.linalg.norm(te_emb, axis=1, keepdims=True) + 1e-12

    return train_df, test_df, folds_df, {"sciembed_149m": tr_emb}, {"sciembed_149m": te_emb}


def _check_folds_group_integrity(train_df: pd.DataFrame, folds_df: pd.DataFrame) -> None:
    """Assert duplicate DOIs and group IDs never span multiple CV folds."""
    required_cols = {"id", "fold", "group_id", "is_target_domain", "Label"}
    assert required_cols.issubset(set(folds_df.columns))
    assert len(folds_df) == len(train_df)
    assert set(folds_df["id"].astype(int)) == set(train_df["id"].astype(int))
    assert int(folds_df["fold"].nunique()) == 8

    # Every group_id maps to strictly one fold
    assert int(folds_df.groupby("group_id")["fold"].nunique().max()) == 1

    merged = train_df[["id", "doi", "is_placeholder_doi"]].merge(
        folds_df[["id", "fold", "group_id"]], on="id", how="inner"
    )
    valid_doi = merged[
        (~merged["is_placeholder_doi"].astype(bool))
        & (merged["doi"].fillna("").astype(str).str.strip() != "")
    ].copy()
    valid_doi["doi_norm"] = valid_doi["doi"].astype(str).str.strip().str.lower()
    if len(valid_doi) > 0:
        max_folds_per_doi = int(valid_doi.groupby("doi_norm")["fold"].nunique().max())
        assert max_folds_per_doi == 1, "Duplicate non-placeholder DOI spanned multiple folds!"


def test_folds_8_group_integrity_and_near_dup_grouping(tmp_path: Path) -> None:
    """Verify real 8-fold assignment (and artifacts/folds_8.parquet if present) preserves group integrity."""
    train_proc = Preprocessor.process_dataframe(
        RTFCleaner.clean_train_csv(os.path.join(REPO_ROOT, "data/raw/train.csv"))
    )

    real_folds_path = os.path.join(REPO_ROOT, "artifacts/folds_8.parquet")
    if os.path.exists(real_folds_path):
        folds_disk = pd.read_parquet(real_folds_path)
        _check_folds_group_integrity(train_proc, folds_disk)

    splitter = TargetDomainSplitter(n_splits=8, random_state=42, title_sim_threshold=0.85)
    folds_gen = splitter.assign_folds(train_proc, save_path=str(tmp_path / "folds_8.parquet"))
    _check_folds_group_integrity(train_proc, folds_gen)

    # Synthetic duplicate DOI + near-duplicate title test
    distinct_topics = [
        "Automata Minimization via Partition Refinement",
        "Bayesian Inference in Probabilistic Graphical Networks",
        "Constraint Satisfaction with Conflict-Driven Clauses",
        "Distributed Consensus under Byzantine Faults",
        "Equivalence Checking for Quantum Circuits",
        "Functional Reactive Synthesis from Temporal Specs",
        "Graph Neural Representations for Program Graphs",
        "Hardware Transactional Memory Verification",
        "Interactive Theorem Proving with Dependent Types",
        "Joint Embedding of Multimodal Knowledge Bases",
        "Kleene Algebra with Tests and NetKAT",
        "Linearizability Testing of Concurrent Queues",
        "Monadic Second-Order Logic on Treewidth Bounded Graphs",
        "Nonmonotonic Epistemic Reasoning in Multiagent Systems",
        "Operational Semantics for Weak Memory Models",
        "Parametric Timed Games and Controller Synthesis",
        "Quantified Boolean Formulas with Dependency Schemes",
        "Refinement Types for Rust Ownership Lifetimes",
        "Separation Logic Proofs for Pointer Manipulations",
        "Type Inference for Gradual Session Calculi",
    ]
    synth = pd.DataFrame([
        {"id": 1001, "title": "Symbolic Reachability Analysis of Hybrid Systems", "venue": "cav", "year": 2022, "doi": "10.1007/dup-a", "Label": 4, "is_target_domain": True, "is_placeholder_doi": False},
        {"id": 1002, "title": "Completely Unrelated Paper Title One", "venue": "cav", "year": 2022, "doi": "10.1007/dup-a", "Label": 4, "is_target_domain": True, "is_placeholder_doi": False},
        {"id": 1003, "title": "Incremental Grounding for Answer Set Programming", "venue": "lpnmr", "year": 2022, "doi": "10.1007/u1", "Label": 3, "is_target_domain": True, "is_placeholder_doi": False},
        {"id": 1004, "title": "Incremental Grounding for Answer Set Programming Extended", "venue": "lpnmr", "year": 2023, "doi": "10.1007/u2", "Label": 3, "is_target_domain": True, "is_placeholder_doi": False},
    ] + [
        {"id": 1100 + k, "title": distinct_topics[k], "venue": ["cav", "lics", "kr", "lpnmr"][k % 4], "year": 2020 + (k % 4), "doi": f"10.1007/d_{k}", "Label": (k % 5) + 1, "is_target_domain": True, "is_placeholder_doi": False}
        for k in range(20)
    ])
    sp_small = TargetDomainSplitter(n_splits=4, random_state=42, title_sim_threshold=0.85)
    f_small = sp_small.assign_folds(synth, save_path=str(tmp_path / "folds_small.parquet"))
    f_map = dict(zip(f_small["id"].astype(int), f_small["fold"].astype(int)))
    g_map = dict(zip(f_small["id"].astype(int), f_small["group_id"].astype(int)))

    assert g_map[1001] == g_map[1002] and f_map[1001] == f_map[1002], "Duplicate DOI spanned folds!"
    assert g_map[1003] == g_map[1004] and f_map[1003] == f_map[1004], "Near-duplicate title spanned folds!"


def test_synthetic_fold_isolation_no_val_or_test_leakage(tmp_path: Path) -> None:
    """Mutating Fold-0 Val labels or Test rows must never alter Train_Fold_0 / Val_Fold_0 features."""
    train_df, test_df, folds_df, tr_embs, te_embs = _make_synthetic_dataset(seed=7)

    folds_base = build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cache_dir=tmp_path / "base",
        use_feature_cache=False,
        include_reranker=False,
        model_keys=["sciembed_149m"],
        precomputed_embeddings=(tr_embs, te_embs),
    )

    # 1. Mutate Val_Fold_0 labels -> Fold 0 features MUST stay identical
    train_mut_val = train_df.copy()
    val0_mask = (folds_df["fold"] == 0).to_numpy()
    train_mut_val.loc[val0_mask, "Label"] = 6 - train_mut_val.loc[val0_mask, "Label"]
    folds_val_mut = folds_df.copy()
    folds_val_mut["Label"] = train_mut_val["Label"]

    folds_mut_val = build_all_folds(
        train_df=train_mut_val,
        test_df=test_df,
        folds_df=folds_val_mut,
        cache_dir=tmp_path / "mut_val",
        use_feature_cache=False,
        include_reranker=False,
        model_keys=["sciembed_149m"],
        precomputed_embeddings=(tr_embs, te_embs),
    )

    assert np.allclose(folds_base[0].X_train_fold, folds_mut_val[0].X_train_fold, atol=1e-6)
    assert np.allclose(folds_base[0].X_val_fold, folds_mut_val[0].X_val_fold, atol=1e-6)
    assert np.allclose(folds_base[0].X_test_fold_k, folds_mut_val[0].X_test_fold_k, atol=1e-6)

    # 2. Poison Test rows -> Train and Val matrices MUST stay identical across every fold
    test_poison = test_df.copy()
    test_poison["title"] = "Adversarial Poisoned Test Title Quantum Hardware"
    test_poison["authors"] = "Poisoned Author"
    te_embs_poison = {"sciembed_149m": -te_embs["sciembed_149m"]}

    folds_mut_test = build_all_folds(
        train_df=train_df,
        test_df=test_poison,
        folds_df=folds_df,
        cache_dir=tmp_path / "mut_test",
        use_feature_cache=False,
        include_reranker=False,
        model_keys=["sciembed_149m"],
        precomputed_embeddings=(tr_embs, te_embs_poison),
    )

    for k in range(4):
        assert np.allclose(folds_base[k].X_train_fold, folds_mut_test[k].X_train_fold, atol=1e-6)
        assert np.allclose(folds_base[k].X_val_fold, folds_mut_test[k].X_val_fold, atol=1e-6)


def test_meta_stacker_and_calibrator_strictly_target_1781_only() -> None:
    """Inverting Hist (<713) labels must have zero effect on MetaStacker weights and Target calibration."""
    rng = np.random.default_rng(99)
    n_train, n_test, n_folds = 120, 20, 4
    folds_all = np.arange(n_train, dtype=np.int64) % n_folds
    is_target = np.zeros(n_train, dtype=bool)
    is_target[32:] = True  # First 32 rows are Hist (<713), last 88 are Target (>=713)
    is_fm = np.zeros(n_train, dtype=bool)

    y_clean = rng.integers(1, 6, size=n_train, dtype=np.int64)
    # Build two base models with realistic monotone correlation to y_clean
    base_a_oof = np.column_stack([
        np.clip((y_clean >= c).astype(float) * 0.65 + rng.uniform(0.05, 0.30, size=n_train), 0.01, 0.99)
        for c in (2, 3, 4, 5)
    ])
    base_b_oof = np.column_stack([
        np.clip((y_clean >= c).astype(float) * 0.45 + rng.uniform(0.10, 0.40, size=n_train), 0.01, 0.99)
        for c in (2, 3, 4, 5)
    ])
    test_cum_a = np.tile(np.linspace(0.8, 0.2, 4), (n_folds, n_test, 1))
    test_cum_b = np.tile(np.linspace(0.7, 0.3, 4), (n_folds, n_test, 1))

    base_results = {
        "model_a": FoldModelResult(
            model_name="model_a",
            task_type="binary",
            oof_cum=base_a_oof,
            test_cum_per_fold=test_cum_a,
            oof_raw_score=base_a_oof.mean(axis=1),
            test_raw_score_per_fold=test_cum_a.mean(axis=2),
        ),
        "model_b": FoldModelResult(
            model_name="model_b",
            task_type="multiclass",
            oof_cum=base_b_oof,
            test_cum_per_fold=test_cum_b,
            oof_raw_score=base_b_oof.mean(axis=1),
            test_raw_score_per_fold=test_cum_b.mean(axis=2),
        ),
    }

    y_hist_inverted = y_clean.copy()
    y_hist_inverted[~is_target] = 6 - y_hist_inverted[~is_target]

    meta_1 = ConvexNonNegativeMetaStacker().fit_predict_oof_and_test(
        base_results, y_clean, folds_all, is_target, is_frontmatter=is_fm
    )
    meta_2 = ConvexNonNegativeMetaStacker().fit_predict_oof_and_test(
        base_results, y_hist_inverted, folds_all, is_target, is_frontmatter=is_fm
    )

    for thr in (2, 3, 4, 5):
        for m_name in ("model_a", "model_b"):
            assert np.isclose(
                meta_1.weights_per_threshold[thr][m_name],
                meta_2.weights_per_threshold[thr][m_name],
                atol=1e-12,
            )
    assert np.allclose(meta_1.raw_meta_oof_cum[is_target], meta_2.raw_meta_oof_cum[is_target], atol=1e-12)
    assert np.allclose(meta_1.raw_meta_test_cum_per_fold, meta_2.raw_meta_test_cum_per_fold, atol=1e-12)

    cal_1 = CrossVennAbersOrdinalCalibrator(method="venn_abers")
    oof_1 = cal_1.fit_transform_oof(meta_1.raw_meta_oof_cum, y_clean, folds_all, is_target, is_frontmatter=is_fm)
    test_1 = cal_1.predict(meta_1.raw_meta_test_cum_per_fold)

    cal_2 = CrossVennAbersOrdinalCalibrator(method="venn_abers")
    oof_2 = cal_2.fit_transform_oof(meta_2.raw_meta_oof_cum, y_hist_inverted, folds_all, is_target, is_frontmatter=is_fm)
    test_2 = cal_2.predict(meta_2.raw_meta_test_cum_per_fold)

    assert np.allclose(oof_1["r_hat"][is_target], oof_2["r_hat"][is_target], atol=1e-12)
    assert np.allclose(oof_1["g_hat"][is_target], oof_2["g_hat"][is_target], atol=1e-12)
    assert np.allclose(test_1["g_hat"], test_2["g_hat"], atol=1e-12)

    # Check PAVA cumulative monotonicity: 1 >= P(y>=2) >= P(y>=3) >= P(y>=4) >= P(y>=5) >= 0
    cum = oof_1["cum_probs"]
    assert np.all((cum >= -1e-12) & (cum <= 1.0 + 1e-12))
    assert np.all(np.diff(cum, axis=1) <= 1e-12)


def test_no_within_venue_loo_inverse_target_leakage(tmp_path: Path) -> None:
    """Verify nested 5-fold internal OOF eliminates LOO `S - y_i` residual target leakage."""
    train_df, test_df, folds_df, tr_embs, te_embs = _make_synthetic_dataset(seed=29, n_train=96, n_test=12)
    # Force all rows in Train_Fold_0 into one constant venue with unique authors so any
    # systematic separation between y==1 and y>=2 on venue_eb_* would prove LOO S - y_i leakage.
    train_df = train_df.copy()
    train_df["venue"] = "kr"
    train_df["authors"] = [f"Solo Author{i}" for i in range(len(train_df))]
    # Flip half of non-fold-0 rows cleanly between y=1 and y=5
    tr0_mask = (folds_df["fold"] != 0).to_numpy()
    tr0_idx = np.where(tr0_mask)[0]
    for pos_i, r_idx in enumerate(tr0_idx):
        train_df.iloc[r_idx, train_df.columns.get_loc("Label")] = 5 if (pos_i % 2 == 0) else 1
    folds_df["Label"] = train_df["Label"]

    folds = build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cache_dir=tmp_path / "loo_check",
        use_feature_cache=False,
        include_reranker=False,
        model_keys=["sciembed_149m"],
        precomputed_embeddings=(tr_embs, te_embs),
    )

    ds0 = folds[0]
    y_tr = ds0.y_train_fold
    pos_m = y_tr >= 2
    neg_m = y_tr == 1
    assert np.any(pos_m) and np.any(neg_m)
    col_idx = ds0.feature_names.index("venue_eb_pos")
    v_eb = ds0.X_train_fold[:, col_idx]
    # Under nested 5-fold internal OOF, venue_eb_pos depends only on external folds, never y_i:
    # distinct values <= 5 and mean(pos) vs mean(neg) must not invert into deterministic separation.
    assert len(np.unique(np.round(v_eb, 6))) <= 5
    # Verify both pos and neg share identical internal-fold values (neither class is strictly shifted)
    assert set(np.round(v_eb[pos_m], 6)) == set(np.round(v_eb[neg_m], 6))

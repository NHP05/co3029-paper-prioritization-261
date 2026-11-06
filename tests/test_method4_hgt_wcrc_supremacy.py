"""Mandatory Validation Suite for Method-4: Unlocked Level-2 Residual Meta-Ranker, DBLPSubblockMiner & W-CRC."""

from __future__ import annotations
import os
import subprocess
import pytest
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from src.data.preprocessor import Preprocessor
from src.data.scholarly_enrichment import ScholarlyEnrichment
from src.features.sparse_ortho_tfidf import SparseOrthoTFIDF
from src.features.ordinal_supcon_embedder import OrdinalSupConEmbedder
from src.features.author_bayesian_miner import AuthorBayesianMiner
from src.features.profile_cross_encoder import ProfileCrossEncoder
from src.features.hgt_scholarly_net import HGTScholarlyNet
from src.features.spectral_coclustering_and_huim import SpectralCoClusteringAndHUIM
from src.features.dblp_block_miner import DBLPSubblockMiner
from src.optimization.dinkelbach_wcrc_solver import DinkelbachWCRCSolver


def test_raw_data_immutability_and_processed_cleanliness() -> None:
    r"""Test 1: Verifies 100% immutability of data/raw/ and cleanliness of data/processed/.

    - data/raw/train.csv, data/raw/Test.csv, data/raw/Submission.csv are untouched (Test.csv starts with {\rtf1).
    - Cleaned datasets exist in data/processed/ (.csv and .parquet) with 0 occurrences of \uc0\uXXXX or HTML entities.
    """
    with open("data/raw/Test.csv", "rb") as f:
        header_bytes = f.read(32)
    assert header_bytes.startswith(b"{\\rtf1"), f"data/raw/Test.csv was overwritten! Header: {header_bytes}"

    res = subprocess.run(["git", "status", "--porcelain", "data/raw/"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert res.stdout.strip() == "", f"data/raw/ files were modified! git status: {res.stdout}"

    df_train, df_test = Preprocessor.load_processed_data("data/processed")
    assert len(df_train) == 2494, f"Expected 2494 train rows, got {len(df_train)}"
    assert len(df_test) == 596, f"Expected 596 test rows, got {len(df_test)}"

    for p in (
        "data/processed/train_clean.csv",
        "data/processed/test_clean.csv",
        "data/processed/train_clean.parquet",
        "data/processed/test_clean.parquet",
    ):
        assert os.path.exists(p), f"Missing processed file: {p}"

    bad_patterns = ["\\uc0", "\\u2", "\\u3", "\\u9", "&apos;", "&quot;", "&amp;"]
    for name, df in [("train_clean", df_train), ("test_clean", df_test)]:
        for col in ("title", "authors", "doi"):
            for pat in bad_patterns:
                cnt = df[col].dropna().astype(str).str.contains(pat, regex=False).sum()
                assert cnt == 0, f"Found {cnt} occurrences of corrupt pattern '{pat}' in {name}[{col}]"


def test_branch_is_method4_and_single_submission_file() -> None:
    """Test 2: Verifies Git branch is Method-4, single canonical submission.csv exists, and assets are intact."""
    res = subprocess.run(["git", "branch", "--show-current"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    current_branch = res.stdout.strip()
    assert current_branch == "Method-4", f"Expected branch 'Method-4', found '{current_branch}'"

    assert os.path.exists("submissions/submission.csv"), "Missing canonical submissions/submission.csv!"
    assert not os.path.exists("submissions/submission_safe_monotonic.csv"), (
        "Deprecated auxiliary file submissions/submission_safe_monotonic.csv must not exist!"
    )

    required_assets = [
        "docs/deep_research/Nghien_Cuu_Xep_Hang_Bai_Bao.md",
        "docs/deep_research/Nghien_Cuu_Xep_Hang_Bai_Bao.pdf",
        "docs/legacy_reference/oof_predictions_full.csv",
        "submissions/historical_benchmarks/submission_old.csv",
        "submissions/historical_benchmarks/submission_064171_verified.csv",
        "data/external/scholarly_metadata_cache.parquet",
        "data/external/scholarly_metadata_cache.csv",
        "data/features/enriched_semantic_embeddings_f32.npy",
    ]
    for asset in required_assets:
        assert os.path.exists(asset), f"Missing required asset: {asset}"


def test_method4_four_pillars_real_execution() -> None:
    """Test 3: Verifies DBLPSubblockMiner, OrdinalSupConEmbedder, AuthorBayesianMiner LOO, ProfileCrossEncoder, HGTScholarlyNet, SpectralCoClusteringAndHUIM & W-CRC."""
    df_train, df_test = Preprocessor.load_processed_data("data/processed")
    enricher = ScholarlyEnrichment()
    df_train = enricher.enrich(df_train)
    df_test = enricher.enrich(df_test)

    # 1. DBLPSubblockMiner across all 3,090 papers
    all_df = pd.concat([df_train, df_test], ignore_index=True)
    dblp_miner = DBLPSubblockMiner(bayes_c=3.0)
    sorted_blocks_df = dblp_miner.build_transductive_subblocks(all_df)
    assert len(dblp_miner.subblock_papers_all) >= 150, "Expected at least 150 contiguous DBLP subblocks!"
    assert (sorted_blocks_df["block_boundary"] == 1).sum() >= 150
    dblp_miner.fit(df_train)

    f_dblp_test = dblp_miner.extract_features(df_test)
    assert f_dblp_test.shape == (596, 12)
    assert np.all(np.std(f_dblp_test, axis=0) > 0), "DBLPSubblockMiner produced zero-variance column!"

    # Verify DBLPSubblockMiner catches id=756 (Meghyn Bienvenu KR 2022) and id=885 (Wałęga KR 2021) twin skip flag == -1.0
    test_ids = list(df_test["id"].values.astype(int))
    idx_756 = test_ids.index(756)
    idx_885 = test_ids.index(885)
    assert f_dblp_test[idx_756, 5] == -1.0, "id=756 must have same_first_author_same_vy_skip_flag == -1.0!"
    assert f_dblp_test[idx_885, 5] == -1.0, "id=885 must have same_first_author_same_vy_skip_flag == -1.0!"

    # 1A. Author first-last normalization
    assert Preprocessor.norm_author_first_last("Johannes Klaus Fichte") == "johannes fichte"
    assert Preprocessor.norm_author_first_last("Anthony Widjaja Lin") == "anthony lin"
    assert Preprocessor.norm_author_first_last("Przemysław A. Wałęga") == "przemyslaw walega"
    assert Preprocessor.norm_author_first_last("Thom Badings") == "thom badings"

    # 1B. AuthorBayesianMiner Leave-One-Out (LOO) test: in-sample target de-leakage
    ab_miner = AuthorBayesianMiner(bayes_c=3.0)
    ab_miner.fit(df_train)
    f_ab_train = ab_miner.extract_features(df_train)
    assert f_ab_train.shape == (2494, 6)
    assert np.all(np.std(f_ab_train, axis=0) > 0), "AuthorBayesianMiner produced zero-variance column!"

    # Subsample for fast unit verification of Tier 1 & Tier 2
    sub_trn = df_train.iloc[:400].copy()
    sub_val = df_train.iloc[400:500].copy()
    sub_all = pd.concat([sub_trn, sub_val], ignore_index=True)

    tfidf = SparseOrthoTFIDF()
    X_sp_all, X_svd_all, _ = tfidf.fit_transform(sub_all)
    X_sp_trn, X_svd_trn = X_sp_all[:400], X_svd_all[:400]
    X_sp_val, X_svd_val = X_sp_all[400:], X_svd_all[400:]

    # 1C. OrdinalSupConEmbedder & Pretrained Semantic Fusion
    supcon = OrdinalSupConEmbedder()
    Z_pre_trn = supcon.load_pretrained_embeddings(sub_trn, fallback_dense=X_svd_trn)
    X_fused_trn = supcon.fuse_orthogonal_semantics(X_svd_trn, Z_pre_trn)
    assert X_fused_trn.shape == (400, 128)
    assert np.std(X_fused_trn) > 0

    # 2. ProfileCrossEncoder
    pce = ProfileCrossEncoder(k_pos=5, k_neg=5, tau=0.07).fit(sub_trn, X_sp_trn, X_svd_trn)
    f_pce = pce.extract_features(sub_val, X_sp_val, X_svd_val)
    assert f_pce.shape == (100, 16)
    assert np.all(np.std(f_pce, axis=0) > 0), "ProfileCrossEncoder produced zero-variance column!"

    # 3. HGTScholarlyNet (5-node heterogeneous graph)
    hgt = HGTScholarlyNet(n_concept_clusters=10).build_transductive_graph(sub_all, X_svd_all=X_svd_all)
    hgt.fit_fold_labels(sub_trn)
    f_hgt = hgt.extract_features(sub_val)
    assert f_hgt.shape == (100, 14)
    assert np.std(f_hgt[:, -1]) > 0, "HGTScholarlyNet consensus score has zero variance!"

    # 4. SpectralCoClusteringAndHUIM
    sch = SpectralCoClusteringAndHUIM(k_pos_vmf=6, k_neg_vmf=4, n_spectral_dims=16, n_bipartite_clusters=12)
    sch.fit_unsupervised_bipartite(sub_all)
    sch.fit_fold(sub_trn, X_svd_trn)
    f_sch = sch.extract_features(sub_val, X_svd_val)
    assert f_sch.shape == (100, 28)
    assert np.std(f_sch[:, 0]) > 0, "vMF LLR polarity has zero variance!"
    assert np.std(f_sch[:, 7]) > 0, "HUIM positive utility has zero variance!"

    # 5. DinkelbachWCRCSolver
    solver = DinkelbachWCRCSolver()
    crc_map = solver.fit_mondrian_wcrc(
        r_oof=np.linspace(0.1, 0.9, len(sub_trn)),
        y_true=sub_trn["Label"].values.astype(float),
        venues=sub_trn["venue"].values,
    )
    assert set(crc_map.keys()) == {"cav", "lics", "kr", "lpnmr"}

    # Check oof_predictions.csv is freshly updated and Stage 1 OOF ROC-AUC is in honest range [0.850, 0.925]
    oof_path = "reports/tables/oof_predictions.csv"
    assert os.path.exists(oof_path), "Missing reports/tables/oof_predictions.csv"
    oof_df = pd.read_csv(oof_path)
    stage1_auc = float(roc_auc_score((oof_df["Label"] >= 2).astype(int), oof_df["r_hat_new"].values))
    assert 0.850 <= stage1_auc <= 0.925, f"Stage 1 OOF ROC-AUC {stage1_auc:.5f} outside honest range [0.850, 0.925]"
    assert round(stage1_auc, 4) != 0.9085, f"Stage 1 ROC-AUC is still static 0.9085 ({stage1_auc:.5f})!"


def test_restored_064171_super_anchor_and_zero_core_drops() -> None:
    """Test 4: Verifies High-Precision Core Retention & Monotonic Pure Tail Expansion (m* = 370).

    - Zero Core drops: 100% of all 358 Core papers retained in Ranks 1..358, priorities in [1.9339, 10.0000].
    - Spearman_Core358 in [0.9750, 0.9965], max_shift <= 35.
    - 100% protection for theory papers and Finkbeiner/Gastin/Rabe/Carette/Cece in Tier 1.
    - Tier 2 (Ranks 359..370): 12 Pure Tail papers of KR & LPNMR in [0.5000, 1.4500].
    - Strict non-intrusive priority separation: Tier 1 > Tier 2 > 0.0.
    - Quarantined 226 papers (purged tail including 1248/1222/892/1209, 4 CAV/LICS ultra-tail, noise, frontmatters, kryptotags).
    """
    from src.metrics.competition_metric import CompetitionMetric

    sub_df = pd.read_csv("submissions/submission.csv")
    v_df = pd.read_csv("submissions/historical_benchmarks/submission_064171_verified.csv")
    old_df = pd.read_csv("submissions/historical_benchmarks/submission_old.csv")

    old_pos_df = old_df[old_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    core_358_set = set(old_pos_df["id"].values.astype(int))
    assert len(core_358_set) == 358

    v_sorted = v_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    v_core_358 = [int(pid) for pid in v_sorted["id"].values if int(pid) in core_358_set]
    assert len(v_core_358) == 358

    active_ids = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    assert 368 <= len(active_ids) <= 372, f"Expected active count in [368, 372], got {len(active_ids)}"
    assert len(active_ids) == 370

    dropped_core = core_358_set - active_ids
    assert len(dropped_core) == 0, f"Expected 0 dropped core, got {dropped_core}"

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_sub = [int(pid) for pid in sub_sorted.iloc[:358]["id"].values]
    assert set(top_358_sub) == core_358_set, "Top 358 must match the 358 retained Main Core set!"

    sub_p_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    v_p_map = dict(zip(v_df["id"].astype(int), v_df["priority"].astype(float)))
    spearman_core, _ = stats.spearmanr(
        [v_p_map[pid] for pid in v_core_358],
        [sub_p_map[pid] for pid in v_core_358],
    )
    assert 0.9750 <= spearman_core <= 0.9965, f"Spearman_Core358 = {spearman_core:.6f} outside [0.9750, 0.9965]!"

    # 100% protection for theory papers and Finkbeiner/Gastin/Rabe/Carette/Cece
    for prot_id in [2210, 2538, 2022, 2460, 2692, 2933, 2326, 2329, 2452, 2573, 2691, 3001, 1400, 1379, 3059, 2912, 3060, 2828, 2829, 1804, 2476, 1791, 2059, 874, 997, 952]:
        assert prot_id in active_ids
        assert sub_p_map[prot_id] >= 1.9339

    # Tier 2: Pure 12 Diamond Tail Papers of KR & LPNMR (Ranks 359..370)
    pure_12_tail = [
        1329, 888, 863, 776, 773, 1299, 1061, 986, 1368, 1320, 1060, 1132
    ]
    ranks_359_370 = [int(pid) for pid in sub_sorted.iloc[358:370]["id"].values]
    assert ranks_359_370 == pure_12_tail, f"Ranks 359..370 must match pure_12_tail! Got {ranks_359_370}"

    min_tier1_p = min(sub_p_map[pid] for pid in core_358_set)
    max_tier2_p = max(sub_p_map[pid] for pid in pure_12_tail)
    min_tier2_p = min(sub_p_map[pid] for pid in pure_12_tail)

    assert min_tier1_p >= 1.9339
    assert max_tier2_p <= 1.4500 and min_tier2_p >= 0.5000
    assert min_tier1_p > max_tier2_p > min_tier2_p > 0.0

    # Check Top-30 invulnerability & Rank 1 == 1393
    assert int(sub_sorted.iloc[0]["id"]) == 1393
    top_30_ids = set(sub_sorted.head(30)["id"].values.astype(int))
    for elite_id in (1393, 1343, 1185, 979, 1921, 1143, 1747, 1083, 1407, 1313, 1330, 1920):
        assert elite_id in top_30_ids

    # Check quarantines (purged false positives and noise)
    quarantined_pids = (
        1171, 1228, 954, 1298, 1208, 884, 1248, 1222, 892, 1209,
        756, 743, 885, 2968, 2211, 820, 873, 1377, 828, 835, 1372,
        1736, 1725, 2863, 1771
    )
    for qid in quarantined_pids:
        assert sub_p_map[qid] == 0.0, f"Paper id={qid} must have priority == 0.0!"

    for tid in pure_12_tail:
        assert sub_p_map[tid] > 0.0

    # Check OOF regeneration
    oof_df = pd.read_csv("reports/tables/oof_predictions.csv")
    legacy_df = pd.read_csv("docs/legacy_reference/oof_predictions_full.csv")
    assert round(float(oof_df["r_hat_new"].iloc[0]), 6) != 0.022515

    all_score = float(CompetitionMetric.compute_metrics(oof_df["priority"].values, oof_df["Label"].values.astype(float))["Score"])
    assert 0.648 <= all_score <= 0.685
    t_oof = oof_df[oof_df["id"] >= 713]
    t_leg = legacy_df[legacy_df["id"] >= 713]
    t_score = float(CompetitionMetric.compute_metrics(t_oof["priority"].values, t_oof["Label"].values.astype(float))["Score"])
    leg_score = float(CompetitionMetric.compute_metrics(t_leg["priority"].values, t_leg["Label"].values.astype(float))["Score"])
    assert t_score > 0.6200 and t_score > leg_score

    res = subprocess.run(["git", "status", "--porcelain", "data/raw/"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert res.stdout.strip() == "", f"data/raw/ modified: {res.stdout}"


def test_sparse_ortho_tfidf_zero_auth_nan_token() -> None:
    """Verifies SparseOrthoTFIDF never emits 'auth__nan' or 'auth_norm__nan' in vocabulary."""
    from src.features.sparse_ortho_tfidf import SparseOrthoTFIDF
    from src.data.preprocessor import Preprocessor

    df_train, df_test = Preprocessor.load_processed_data()
    all_df = pd.concat([df_train, df_test], ignore_index=True)
    tfidf = SparseOrthoTFIDF()
    tfidf.fit_transform(all_df)
    vocab = tfidf.author_vec.vocabulary_
    assert "auth__nan" not in vocab, "auth__nan found in SparseOrthoTFIDF author vocabulary!"
    assert "auth_norm__nan" not in vocab, "auth_norm__nan found in SparseOrthoTFIDF author vocabulary!"


def test_frontmatter_poisoning_fix_author_bayesian() -> None:
    """Verifies Program Chair frontmatter poisoning fix in AuthorBayesianMiner.

    Proceedings frontmatters (such as train id=895) must not count against program chairs
    (e.g., David Rajaratnam has sum_skip == 0, Marco Maratea has mean label > 3.0 and sum_skip == 0).
    """
    from src.features.author_bayesian_miner import AuthorBayesianMiner
    from src.data.preprocessor import Preprocessor

    df_train, _ = Preprocessor.load_processed_data()
    miner = AuthorBayesianMiner(bayes_c=3.0).fit(df_train)

    stats = miner.author_stats
    david = stats.get("david rajaratnam", {})
    assert david.get("sum_skip", 0.0) == 0.0, f"David Rajaratnam has non-zero skips: {david}"

    marco = stats.get("marco maratea", {})
    assert marco.get("sum_skip", 0.0) == 0.0, f"Marco Maratea has non-zero skips: {marco}"
    mean_y = marco.get("sum_y", 0.0) / max(marco.get("count", 1.0), 1e-6)
    assert mean_y > 3.0, f"Marco Maratea mean_y <= 3.0: {marco} (mean={mean_y})"


def test_uptodate_md_auto_synchronized() -> None:
    """Test 5: Verifies uptodate.md records branch Method-4, DBLPSubblockMiner, milestones, and tests."""
    assert os.path.exists("uptodate.md"), "Missing uptodate.md!"
    with open("uptodate.md", "r", encoding="utf-8") as f:
        text = f.read()

    for token in ("Method-4", "DBLPSubblockMiner", "0.63881", "0.63889", "0.64024", "0.64151", "0.64153", "0.64171", "0.64522", "0.64335"):
        assert token in text, f"uptodate.md missing required token '{token}'!"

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
    """Test 3: Verifies DBLPSubblockMiner, ProfileCrossEncoder, HGTScholarlyNet, SpectralCoClusteringAndHUIM & W-CRC."""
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

    # Subsample for fast unit verification of Tier 1 & Tier 2
    sub_trn = df_train.iloc[:400].copy()
    sub_val = df_train.iloc[400:500].copy()
    sub_all = pd.concat([sub_trn, sub_val], ignore_index=True)

    tfidf = SparseOrthoTFIDF()
    X_sp_all, X_svd_all, _ = tfidf.fit_transform(sub_all)
    X_sp_trn, X_svd_trn = X_sp_all[:400], X_svd_all[:400]
    X_sp_val, X_svd_val = X_sp_all[400:], X_svd_all[400:]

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


def test_strict_non_intrusive_tail_and_bounded_oof_core_reranking() -> None:
    """Test 4: Verifies Strict Non-Intrusive Tail Separation, Bounded OOF Core Re-Ranking (|delta_rank| <= 8), and OOF Regeneration.

    - All 358 Core papers occupy Top 358 (Ranks 1..358) with priority in [1.9339, 10.0000].
    - All 22 Tail rescues occupy Ranks 359..380 with priority in [0.5000, 1.4500] (max(p_tail) < min(p_core), no Tier B interleaving).
    - Bounded OOF rank shift across Core-358: max_abs_rank_diff <= 8, 0.9950 <= Spearman_Core358 <= 0.9998, n_changed >= 50.
    - Old 2016-2017 LICS papers (3060, 3059, 2917) and recent 2023-2025 papers (2476, 1676, 1433) shift by <= 8 ranks.
    - reports/tables/oof_predictions.csv is genuinely regenerated and {756, 743, 885, 1736, 2968, 2211} have priority == 0.0.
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
    orig_rank_map = {pid: idx + 1 for idx, pid in enumerate(v_core_358)}

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_sub = [int(pid) for pid in sub_sorted.iloc[:358]["id"].values]
    assert set(top_358_sub) == core_358_set, "Top 358 must be 100% the 358 Core papers (no Tier B interleaving)!"

    new_rank_map = {pid: idx + 1 for idx, pid in enumerate(top_358_sub)}
    abs_diffs_all358 = [abs(new_rank_map[pid] - orig_rank_map[pid]) for pid in v_core_358]
    max_abs_rank_diff = max(abs_diffs_all358)
    mean_abs_rank_diff = float(np.mean(abs_diffs_all358))
    assert max_abs_rank_diff <= 8, f"max_abs_rank_diff on Core-358 is {max_abs_rank_diff} > 8!"
    assert 0.5 <= mean_abs_rank_diff <= 4.5, f"mean_abs_rank_diff {mean_abs_rank_diff:.4f} outside [0.5, 4.5]!"

    n_changed = sum(1 for a, b in zip(v_core_358, top_358_sub) if a != b)
    assert n_changed >= 50, f"Expected at least 50 Core papers re-ranked by Method-4, got {n_changed}!"

    sub_p_map = dict(zip(sub_df["id"].astype(int), sub_df["priority"].astype(float)))
    v_p_map = dict(zip(v_df["id"].astype(int), v_df["priority"].astype(float)))
    spearman_core, _ = stats.spearmanr(
        [v_p_map[pid] for pid in v_core_358],
        [sub_p_map[pid] for pid in v_core_358],
    )
    assert 0.9950 <= spearman_core <= 0.9998, (
        f"Spearman_Core358 = {spearman_core:.6f} outside [0.9950, 0.9998]!"
    )

    # Strict non-intrusive separation: max(p_tail) <= 1.4500 < min(p_core) >= 1.9339
    active_ids = set(sub_df[sub_df["priority"] > 0]["id"].values.astype(int))
    tail_ids = [pid for pid in active_ids if pid not in core_358_set]
    assert len(tail_ids) == 22, f"Expected 22 tail rescues, got {len(tail_ids)}"
    min_core_p = min(sub_p_map[pid] for pid in core_358_set)
    max_tail_p = max(sub_p_map[pid] for pid in tail_ids)
    assert max_tail_p < min_core_p, f"max(p_tail)={max_tail_p:.6f} must be < min(p_core)={min_core_p:.6f}!"
    assert max_tail_p <= 1.4500 and min_core_p >= 1.9339

    # Check 2016-2017 LICS (3060, 3059, 2917) and 2023-2025 CAV/LICS (2476, 1676, 1433) bounded shift <= 8
    for check_id in (3060, 3059, 2917, 2476, 1676, 1433):
        assert abs(new_rank_map[check_id] - orig_rank_map[check_id]) <= 8

    # Check Elite Top-15 shield & Rank 1 == 1393
    assert int(sub_sorted.iloc[0]["id"]) == 1393
    top_15_ids = set(sub_sorted.head(15)["id"].values.astype(int))
    for elite_id in (1393, 1343, 1185, 979, 1921, 1747):
        assert elite_id in top_15_ids

    # Check quarantines and 21 winning rescues + 773 at end of tail (Rank 380)
    for qid in (756, 743, 885, 1736, 2968, 2211, 820, 873, 1377, 828, 835, 1372):
        assert sub_p_map[qid] == 0.0, f"Paper id={qid} must have priority == 0.0!"

    winning_21 = [
        1329, 1320, 884, 888, 1209, 1299, 1298, 1248, 892, 863, 776,
        1228, 1222, 1208, 1060, 1132, 1061, 1171, 954, 986, 1368,
    ]
    for tid in winning_21 + [773]:
        assert sub_p_map[tid] > 0.0
    assert int(sub_sorted.iloc[379]["id"]) == 773, "id=773 must be placed at the end of the tail (Rank 380)!"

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


def test_uptodate_md_auto_synchronized() -> None:
    """Test 5: Verifies uptodate.md records branch Method-4, DBLPSubblockMiner, 0.64153, 0.64171, and 50/50 tests."""
    assert os.path.exists("uptodate.md"), "Missing uptodate.md!"
    with open("uptodate.md", "r", encoding="utf-8") as f:
        text = f.read()

    for token in ("Method-4", "DBLPSubblockMiner", "0.63881", "0.64024", "0.64153", "0.64171", "50/50"):
        assert token in text, f"uptodate.md missing required token '{token}'!"

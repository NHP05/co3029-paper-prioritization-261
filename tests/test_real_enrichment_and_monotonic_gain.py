"""Mandatory Test Suite for Real Scholarly API Enrichment, Method-4 Cleaned-064171 Super-Anchor, and Zen-4 Runtime."""

from __future__ import annotations
import ast
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from src.data.preprocessor import Preprocessor
from src.utils.hardware_runtime import HardwareRuntime
from src.metrics.competition_metric import CompetitionMetric


def test_complete_rtf_unicode_and_html_cleanliness() -> None:
    r"""Test 1: Complete RTF, Unicode \uc0\uXXXX and HTML entities cleanliness in data/processed/."""
    train_df, test_df = Preprocessor.load_processed_data("data/processed")
    cache_path = "data/external/scholarly_metadata_cache.csv"
    cache_df = pd.read_csv(cache_path) if os.path.exists(cache_path) else None

    bad_patterns = ["\\uc0", "\\u2", "\\u3", "\\u9", "&apos;", "&quot;", "&amp;"]

    for name, df in [("train_clean", train_df), ("test_clean", test_df), ("scholarly_cache", cache_df)]:
        if df is None:
            continue
        for col in ["title", "authors", "doi"]:
            if col in df.columns:
                for pat in bad_patterns:
                    cnt = df[col].dropna().astype(str).str.contains(pat, regex=False).sum()
                    assert cnt == 0, f"Found {cnt} occurrences of corrupt pattern '{pat}' in {name}[{col}]"

    test_row_1725 = test_df[test_df["id"] == 1725].iloc[0]
    assert "Vojtěch Havlena" in test_row_1725["authors"]

    test_row_885 = test_df[test_df["id"] == 885].iloc[0]
    assert "Przemysław A. Wałęga" in test_row_885["authors"]

    test_row_1736 = test_df[test_df["id"] == 1736].iloc[0]
    assert "Corina Păsăreanu" in test_row_1736["authors"]

    test_row_2828 = test_df[test_df["id"] == 2828].iloc[0]
    assert "Mikołaj Bojańczyk" in test_row_2828["authors"]

    train_authors_norm = [Preprocessor.norm_author(a) for a in " ".join(train_df["authors"].dropna().tolist()).split(",")]
    train_authors_text = " ".join(train_authors_norm)
    for auth in ["Przemysław A. Wałęga", "Corina Păsăreanu", "Mikołaj Bojańczyk", "Ondřej Lengál", "Milan Češka", "Jan Křetínský", "İsmail İlkan Ceylan"]:
        norm_key = Preprocessor.norm_author(auth.split(",")[0].strip())
        last_name = norm_key.split()[-1]
        assert last_name in train_authors_text


def test_word_boundary_concept_extraction() -> None:
    """Test 2: Word-boundary concept extraction."""
    cache_path = "data/external/scholarly_metadata_cache.csv"
    if not os.path.exists(cache_path):
        pytest.skip("scholarly_metadata_cache.csv missing.")

    cache_df = pd.read_csv(cache_path)
    row_2983 = cache_df[cache_df["id"] == 2983]
    assert len(row_2983) > 0
    concepts_str = str(row_2983["concepts"].values[0])
    tokens = concepts_str.split()
    assert "sat" not in tokens


def test_real_scholarly_enrichment_execution() -> None:
    """Test 3: Real scholarly enrichment execution."""
    cache_path = "data/external/scholarly_metadata_cache.csv"
    if not os.path.exists(cache_path):
        pytest.skip("scholarly_metadata_cache.csv missing.")

    cache_df = pd.read_csv(cache_path)
    assert len(cache_df) >= 3000

    has_real_abs = (cache_df["abstract_or_tldr"].fillna("").str.len() > 20).sum()
    has_citations = (cache_df["citation_count"] > 0).sum()
    total_rich = ((cache_df["abstract_or_tldr"].fillna("").str.len() > 20) | (cache_df["citation_count"] > 0)).sum()

    assert total_rich >= 1000
    assert has_real_abs >= 500

    pure_general = (cache_df["concepts"].fillna("") == "general_theory").sum()
    assert pure_general < len(cache_df) * 0.40


def test_laptop_ryzen_8845hs_real_training_profile() -> None:
    """Test 4: HardwareRuntime and real training execution on Laptop Ryzen 7 8845HS."""
    profile, device = HardwareRuntime.setup(force_profile="portable")
    assert profile == "PORTABLE_LAPTOP_APU"
    assert device.type == "cpu"
    n_workers = HardwareRuntime.get_num_workers()
    assert n_workers >= 8

    oof_path = "reports/tables/oof_predictions.csv"
    if os.path.exists(oof_path):
        oof_df = pd.read_csv(oof_path)
        assert len(oof_df) == 2494
        assert len(oof_df["r_hat_new"].unique()) > 100
        assert len(oof_df["g_cond_new"].unique()) > 100


def test_safe_monotonic_submission_fixes_063828_regression() -> None:
    """Test 5: Unified canonical Method-4 submission contract (m* in [372, 376], specifically m* = 374)."""
    safe_aux_path = "submissions/submission_safe_monotonic.csv"
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"

    assert not os.path.exists(safe_aux_path), f"Deprecated file {safe_aux_path} must be deleted!"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    core_358_pids = list(anc_pos_df["id"].values)
    demoted_bottom_8_core = [1804, 2476, 2951, 2656, 1791, 2933, 2692, 2059]
    retained_core_350_pids = [pid for pid in core_358_pids if pid not in set(demoted_bottom_8_core)]

    n_active = (sub_df["priority"] > 0).sum()
    assert 372 <= n_active <= 376, f"Expected active count in [372, 376], found {n_active}"
    assert n_active == 374

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    anc_map = dict(zip(anc_df["id"], anc_df["priority"]))

    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_350_sub = list(sub_sorted.iloc[:350]["id"].values)
    assert set(top_350_sub) == set(retained_core_350_pids)
    assert int(sub_sorted.iloc[0]["id"]) == 1393

    spearman_core, _ = stats.spearmanr(
        [anc_map[pid] for pid in retained_core_350_pids],
        [sub_map[pid] for pid in retained_core_350_pids]
    )
    assert spearman_core >= 0.9980

    for qid in [
        756, 885, 743, 2968, 2211, 820, 873, 1377, 828, 835,
        1736, 1725, 2863, 1771, 1171, 1228, 954, 1298, 1208, 884
    ]:
        assert sub_map[qid] == 0.0

    assert sub_map[773] > 0.0

    min_tier1_p = min(sub_map[pid] for pid in retained_core_350_pids)
    pure_16_tail = [
        1329, 1320, 888, 1209, 863, 776, 1060, 892, 773, 1061, 1248, 986, 1132, 1368, 1222, 1299
    ]
    for tid in pure_16_tail:
        assert sub_map[tid] > 0.0

    for did in demoted_bottom_8_core:
        assert sub_map[did] > 0.0

    max_tier2_p = max(sub_map[pid] for pid in pure_16_tail)
    min_tier2_p = min(sub_map[pid] for pid in pure_16_tail)
    max_tier3_p = max(sub_map[pid] for pid in demoted_bottom_8_core)
    min_tier3_p = min(sub_map[pid] for pid in demoted_bottom_8_core)

    assert min_tier1_p >= 1.9500
    assert max_tier2_p <= 1.7500 and min_tier2_p >= 0.8000
    assert max_tier3_p <= 0.5500 and min_tier3_p >= 0.2000
    assert min_tier1_p > max_tier2_p > min_tier2_p > max_tier3_p > min_tier3_p > 0.0


def test_no_synthetic_curves_in_generate_figures_and_valid_contracts() -> None:
    """Test 6: AST scan for no synthetic curves in scripts/generate_figures.py, valid contracts, and uptodate.md."""
    fig_script = "scripts/generate_figures.py"
    assert os.path.exists(fig_script)

    with open(fig_script, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "normal":
            if isinstance(node.value, ast.Attribute) and node.value.attr == "random":
                pytest.fail("Found forbidden np.random.normal call in scripts/generate_figures.py!")

    sub_path = "submissions/submission.csv"
    assert os.path.exists(sub_path)
    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596
    assert list(sub_df.columns) == ["id", "priority"]
    assert not sub_df["priority"].isna().any()
    assert (sub_df["priority"] >= 0.0).all()

    is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
    assert is_valid_tie
    assert min_delta >= 1e-4

    uptodate_path = "uptodate.md"
    assert os.path.exists(uptodate_path)
    with open(uptodate_path, "r", encoding="utf-8") as f:
        ut_content = f.read()

    assert "Method-4" in ut_content
    assert "0.64024" in ut_content and "0.63881" in ut_content and "0.64171" in ut_content and "0.64522" in ut_content and "0.64335" in ut_content
    assert "submission.csv" in ut_content

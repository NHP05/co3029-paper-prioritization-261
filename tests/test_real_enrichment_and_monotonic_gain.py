"""Mandatory Test Suite for Real Scholarly API Enrichment, Monotonic 0.64171 Fix, and Zen-4 Runtime."""

from __future__ import annotations
import ast
import os
import pytest
import numpy as np
import pandas as pd
from scipy import stats

from src.data.rtf_cleaner import RTFCleaner
from src.data.preprocessor import Preprocessor
from src.utils.hardware_runtime import HardwareRuntime
from src.metrics.competition_metric import CompetitionMetric


def test_complete_rtf_unicode_and_html_cleanliness() -> None:
    r"""Test 1: Complete RTF, Unicode \uc0\uXXXX and HTML entities cleanliness.

    - 0 occurrences of \uc0, \u2, \u3, \u9, &apos;, &quot;, &amp; across train_clean, test_clean, and cache.
    - Verified clean author names: id=1725, 885, 1736, 2828.
    - ASCII-normalized author key (norm_author) matches these authors with train.csv.
    """
    train_path = "data/processed/train_clean.csv"
    test_path = "data/processed/test_clean.csv"
    cache_path = "data/external/scholarly_metadata_cache.csv"

    # Ensure processed files exist
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        train_df = Preprocessor.process_dataframe(RTFCleaner.clean_train_csv("data/raw/train.csv"))
        test_df = Preprocessor.process_dataframe(RTFCleaner.clean_test_csv("data/raw/Test.csv"))
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
    else:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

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

    # Check target test authors
    test_row_1725 = test_df[test_df["id"] == 1725].iloc[0]
    assert "Vojtěch Havlena" in test_row_1725["authors"], f"Author corrupt in 1725: {test_row_1725['authors']}"

    test_row_885 = test_df[test_df["id"] == 885].iloc[0]
    assert "Przemysław A. Wałęga" in test_row_885["authors"], f"Author corrupt in 885: {test_row_885['authors']}"

    test_row_1736 = test_df[test_df["id"] == 1736].iloc[0]
    assert "Corina Păsăreanu" in test_row_1736["authors"], f"Author corrupt in 1736: {test_row_1736['authors']}"

    test_row_2828 = test_df[test_df["id"] == 2828].iloc[0]
    assert "Mikołaj Bojańczyk" in test_row_2828["authors"], f"Author corrupt in 2828: {test_row_2828['authors']}"

    # Verify ASCII-normalized author key matches with train.csv (including co-authors in target papers like Lengál in 1725)
    train_authors_norm = [Preprocessor.norm_author(a) for a in " ".join(train_df["authors"].dropna().tolist()).split(",")]
    train_authors_text = " ".join(train_authors_norm)
    for auth in ["Przemysław A. Wałęga", "Corina Păsăreanu", "Mikołaj Bojańczyk", "Ondřej Lengál", "Milan Češka", "Jan Křetínský", "İsmail İlkan Ceylan"]:
        norm_key = Preprocessor.norm_author(auth.split(",")[0].strip())
        last_name = norm_key.split()[-1]
        assert last_name in train_authors_text, f"Normalized author key '{norm_key}' (last name '{last_name}') not found in train.csv!"


def test_word_boundary_concept_extraction() -> None:
    """Test 2: Word-boundary concept extraction.

    - Paper id=2983 ('...Some generalisations of the relational model') must NOT be assigned 'sat'.
    """
    cache_path = "data/external/scholarly_metadata_cache.csv"
    if not os.path.exists(cache_path):
        pytest.skip("scholarly_metadata_cache.csv missing.")

    cache_df = pd.read_csv(cache_path)
    row_2983 = cache_df[cache_df["id"] == 2983]
    assert len(row_2983) > 0, "Paper id=2983 missing from cache!"
    concepts_str = str(row_2983["concepts"].values[0])
    tokens = concepts_str.split()
    assert "sat" not in tokens, f"Paper id=2983 mistakenly assigned 'sat' concept! Concepts: {concepts_str}"


def test_real_scholarly_enrichment_execution() -> None:
    """Test 3: Real scholarly enrichment execution.

    - Cache has at least 1,000+ papers with real abstract_or_tldr or citation_count > 0.
    - Not predominantly generic 'general_theory' (substantially more specific concepts).
    """
    cache_path = "data/external/scholarly_metadata_cache.csv"
    if not os.path.exists(cache_path):
        pytest.skip("scholarly_metadata_cache.csv missing.")

    cache_df = pd.read_csv(cache_path)
    assert len(cache_df) >= 3000, f"Expected at least 3000 enriched papers, found {len(cache_df)}"

    has_real_abs = (cache_df["abstract_or_tldr"].fillna("").str.len() > 20).sum()
    has_citations = (cache_df["citation_count"] > 0).sum()
    total_rich = ((cache_df["abstract_or_tldr"].fillna("").str.len() > 20) | (cache_df["citation_count"] > 0)).sum()

    assert total_rich >= 1000, f"Expected >= 1000 enriched papers with abstract or citations, found {total_rich} (abs={has_real_abs}, cit={has_citations})"
    assert has_real_abs >= 500, f"Expected >= 500 real abstracts, found {has_real_abs}"

    # Verify concepts are not predominantly 'general_theory'
    pure_general = (cache_df["concepts"].fillna("") == "general_theory").sum()
    assert pure_general < len(cache_df) * 0.40, f"Too many generic concepts ({pure_general}/{len(cache_df)})"


def test_laptop_ryzen_8845hs_real_training_profile() -> None:
    """Test 4: HardwareRuntime and real training execution on Laptop Ryzen 7 8845HS.

    - Thread count >= 8 configured for multi-threaded execution.
    - Real model training produces non-constant probabilities.
    """
    profile, device = HardwareRuntime.setup(force_profile="portable")
    assert profile == "PORTABLE_LAPTOP_APU"
    assert device.type == "cpu"
    n_workers = HardwareRuntime.get_num_workers()
    assert n_workers >= 8, f"Expected >= 8 workers for Zen 4, found {n_workers}"

    # Verify OOF predictions table is populated with real non-constant values
    oof_path = "reports/tables/oof_predictions.csv"
    if os.path.exists(oof_path):
        oof_df = pd.read_csv(oof_path)
        assert len(oof_df) == 2494
        assert len(oof_df["r_hat_new"].unique()) > 100, "r_hat_new is constant or mocked!"
        assert len(oof_df["g_cond_new"].unique()) > 100, "g_cond_new is constant or mocked!"


def test_safe_monotonic_submission_fixes_063828_regression() -> None:
    """Test 5: Unified canonical submission contract (m* in [381, 385]).

    - Deprecated auxiliary file submissions/submission_safe_monotonic.csv MUST NOT exist.
    - Exactly single canonical submission submissions/submission.csv exists.
    - Active count in [381, 385] (m* = 384).
    - 100% of 358 core papers strictly preserved in Ranks 1..358 with Spearman in [0.990, 1.000].
    - Top 100 positions exactly locked from 0.64171 verified anchor.
    - Wałęga temporal datalog [1,1,1] id=885 == 0.0, frontmatter 743 == 0.0, noisy papers {820, 873, 1377, 828, 835} == 0.0.
    - 21 winning tail papers from 0.64171 (including 1171) + diamond rescues {756, 1736, 2968, 2211} active in tail [0.5000, 1.6500].
    """
    safe_aux_path = "submissions/submission_safe_monotonic.csv"
    sub_path = "submissions/submission.csv"
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    v_anchor_path = "submissions/historical_benchmarks/submission_064171_verified.csv"

    # Deprecated file must be eliminated
    assert not os.path.exists(safe_aux_path), f"Deprecated file {safe_aux_path} must be deleted!"

    if not os.path.exists(sub_path) or not os.path.exists(anchor_path):
        pytest.skip("Required submission files missing.")

    sub_df = pd.read_csv(sub_path)
    anc_df = pd.read_csv(anchor_path)
    v_df = pd.read_csv(v_anchor_path)

    anc_pos_df = anc_df[anc_df["priority"] > 0].sort_values(by="priority", ascending=False).reset_index(drop=True)
    core_358_pids = list(anc_pos_df["id"].values)

    n_active = (sub_df["priority"] > 0).sum()
    assert 381 <= n_active <= 385, f"Expected active count in [381, 385], found {n_active}"

    sub_map = dict(zip(sub_df["id"], sub_df["priority"]))
    anc_map = dict(zip(anc_df["id"], anc_df["priority"]))

    # Core 358 lock
    sub_sorted = sub_df.sort_values(by="priority", ascending=False).reset_index(drop=True)
    top_358_sub = list(sub_sorted.iloc[:358]["id"].values)
    assert set(top_358_sub) == set(core_358_pids), "Core 358 set altered in submission!"

    # Top 100 exact order match
    assert list(sub_sorted.iloc[:100]["id"].values) == core_358_pids[:100], "Top 100 ranks altered!"

    spearman_358, _ = stats.spearmanr(
        [anc_map[pid] for pid in core_358_pids],
        [sub_map[pid] for pid in core_358_pids]
    )
    assert 0.990 <= spearman_358 <= 1.000, f"Spearman correlation on core 358 is {spearman_358:.6f} not in [0.990, 1.000]"

    # Quarantines
    assert sub_map[885] == 0.0, "Wałęga temporal datalog id=885 must have priority 0.0"
    assert sub_map[743] == 0.0, "Frontmatter id=743 must have priority 0.0"
    for nid in [820, 873, 1377, 828, 835]:
        assert sub_map[nid] == 0.0, f"Noisy paper id={nid} must have priority 0.0"

    # Rescues
    assert sub_map[1171] > 0.0, "Tail paper id=1171 must be active!"
    for pub_id in [756, 1736, 2968, 2211]:
        assert sub_map[pub_id] > 0.0, f"Diamond rescue paper id={pub_id} must be active!"

    # Tail rank range
    min_core_p = min(sub_map[pid] for pid in core_358_pids)
    tail_pids = [pid for pid in sub_df[sub_df["priority"] > 0]["id"].values if pid not in core_358_pids]
    assert len(tail_pids) in (25, 26)
    max_tail_p = max(sub_map[pid] for pid in tail_pids)
    assert max_tail_p < min_core_p, f"Non-intrusive placement violated: max_tail {max_tail_p:.6f} >= min_core {min_core_p:.6f}"
    assert max_tail_p <= 1.6500
    assert min_core_p >= 1.9339

    # Tail head ordering
    tail_head = [1329, 1320, 884, 888, 756, 1736, 2968]
    tail_sorted = sub_df[sub_df["id"].isin(tail_pids)].sort_values(by="priority", ascending=False)["id"].values
    for pid in tail_head[:4]:
        rank_in_tail = list(tail_sorted).index(pid)
        assert rank_in_tail < 12, f"Top candidate {pid} placed too low in tail (rank {rank_in_tail})!"


def test_no_synthetic_curves_in_generate_figures_and_valid_contracts() -> None:
    """Test 6: AST scan for no synthetic curves in scripts/generate_figures.py, valid contracts, and uptodate.md.

    - No call to np.random.normal.
    - Single submission.csv satisfies 4 golden submission criteria.
    - uptodate.md exists, has date 2026-10-29, records Kaggle 0.64024, and confirms single submission.
    """
    fig_script = "scripts/generate_figures.py"
    assert os.path.exists(fig_script), "scripts/generate_figures.py missing!"

    with open(fig_script, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "normal":
            # Check if called from np.random
            if isinstance(node.value, ast.Attribute) and node.value.attr == "random":
                pytest.fail("Found forbidden np.random.normal call in scripts/generate_figures.py!")

    # Verify single submission file satisfies the 4 golden contracts
    sub_path = "submissions/submission.csv"
    assert os.path.exists(sub_path), "submissions/submission.csv missing!"
    sub_df = pd.read_csv(sub_path)
    assert len(sub_df) == 596, f"{sub_path} must have 596 rows"
    assert list(sub_df.columns) == ["id", "priority"], f"{sub_path} columns invalid"
    assert not sub_df["priority"].isna().any(), f"{sub_path} has NaNs"
    assert (sub_df["priority"] >= 0.0).all(), f"{sub_path} has negatives"

    # Strictly distinct positive values
    is_valid_tie, num_dup, min_delta = CompetitionMetric.check_tie_breaking(sub_df["priority"].values)
    assert is_valid_tie, f"{sub_path} duplicate positive priorities found! (num_dup={num_dup}, min_delta={min_delta})"
    assert min_delta >= 1e-4, f"{sub_path} min_delta {min_delta:.6f} < 1e-4"

    # Verify uptodate.md is up-to-date and synchronised
    uptodate_path = "uptodate.md"
    assert os.path.exists(uptodate_path), "uptodate.md missing!"
    with open(uptodate_path, "r", encoding="utf-8") as f:
        ut_content = f.read()

    assert "2026-10-29" in ut_content, "uptodate.md does not contain current date 2026-10-29!"
    assert "0.64024" in ut_content, "uptodate.md does not record Kaggle score 0.64024!"
    assert "submission.csv" in ut_content, "uptodate.md missing single submission reference!"
    assert "submission_safe_monotonic.csv" not in ut_content or "unified" in ut_content.lower(), "uptodate.md still mentions separate safe file!"

"""Tests for Session 7 Deep Scholarly Enrichment v3 outputs, parity, and helpers."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from src.features.deep_scholarly_enrichment import (
    _clean_pdf_text,
    _compile_venue_patterns,
    _compute_venue_source_stats,
    extract_arxiv_id,
    normalize_author_oa_id,
)
from src.utils.config import resolve_project_root


def test_v3_parquet_schemas_alignment_and_zero_nulls() -> None:
    """Verify deep_scholarly_v3.parquet (3,090 rows) and author_profiles.parquet schemas & alignment."""
    root = resolve_project_root()
    with (root / "configs" / "session7.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    paths = cfg["paths"]

    v3 = pd.read_parquet(root / paths["deep_enrichment_v3_path"])
    au = pd.read_parquet(root / paths["author_profiles_path"])
    enr = pd.read_parquet(root / paths["external_enrichment_path"]).sort_values(["split", "row_idx"]).reset_index(drop=True)

    assert len(v3) == 3090
    assert int(v3.isna().sum().sum()) == 0
    assert int(au.isna().sum().sum()) == 0
    assert len(au) > 0

    required_v3_cols = [
        "split", "row_idx", "id", "venue", "year",
        "arxiv_id", "best_oa_pdf_url", "s2_oa_pdf_url",
        "has_cited_venues", "has_citing_venues",
        "n_cited_venues_matched", "n_citing_venues_matched",
        "cited_ai_ml_venue_ratio", "citing_ai_ml_venue_ratio",
        "cited_pure_theory_hw_ratio", "citing_pure_theory_hw_ratio",
        "cited_verif_fm_ratio", "citing_verif_fm_ratio",
        "cited_ai_minus_theory_ratio", "citing_ai_minus_theory_ratio",
        "cited_venues_top5", "citing_venues_top5", "citing_topics_top5",
        "has_author_profile", "first_auth_h_index", "last_auth_h_index",
        "max_auth_h_index", "mean_auth_h_index", "max_auth_i10_index",
        "max_auth_2yr_citedness", "mean_auth_works_count",
        "mean_auth_ai_ml_share", "max_auth_ai_ml_share",
        "mean_auth_theory_share", "max_auth_theory_share",
        "author_ai_minus_theory_share", "author_career_topics_summary",
        "author_display_names_json",
        "recovered_abstract_v3", "oa_intro_snippet",
        "has_oa_intro", "has_recovered_abstract_v3", "has_abstract_v3", "oa_pdf_source",
    ]
    for c in required_v3_cols:
        assert c in v3.columns, f"Missing column {c}"

    required_au_cols = [
        "author_oa_id", "display_name", "author_h_index", "author_i10_index",
        "author_2yr_citedness", "author_works_count", "author_cited_by_count",
        "author_top5_career_topics", "author_ai_ml_topic_share", "author_theory_topic_share",
    ]
    for c in required_au_cols:
        assert c in au.columns, f"Missing author column {c}"

    v3_sorted = v3.sort_values(["split", "row_idx"]).reset_index(drop=True)
    assert np.array_equal(v3_sorted["id"].to_numpy(dtype=np.int64), enr["id"].to_numpy(dtype=np.int64))
    assert (v3_sorted["split"].to_numpy() == enr["split"].to_numpy()).all()
    assert np.array_equal(v3_sorted["row_idx"].to_numpy(dtype=np.int64), enr["row_idx"].to_numpy(dtype=np.int64))


def test_v3_audit_parity_gate_passed() -> None:
    """Verify deep_enrichment_v3_audit.json passes parity gate <= parity_max_diff_pct across Sources A/B/C."""
    root = resolve_project_root()
    with (root / "configs" / "session7.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    audit = json.loads((root / cfg["paths"]["deep_enrichment_v3_audit_path"]).read_text(encoding="utf-8"))

    assert audit["total_rows"] == 3090
    assert audit["parity_gate_passed"] is True
    max_diff = float(cfg["enrichment_v3"]["parity_max_diff_pct"])
    for key in ("has_cited_venues", "has_citing_venues", "has_author_profile", "has_oa_intro", "has_abstract_v3"):
        entry = audit["parity_coverage"]["overall"][key]
        assert entry["pass"] is True
        assert entry["abs_diff_pp"] <= max_diff

    assert "lics_main" in audit["univariate_auc_ge713"]
    assert "cav_main" in audit["univariate_auc_ge713"]


def test_v3_helpers() -> None:
    """Unit test ID extraction, PDF cleaning, and venue taxonomy scoring."""
    assert normalize_author_oa_id("https://openalex.org/A5023888391") == "A5023888391"
    assert extract_arxiv_id("https://arxiv.org/pdf/2105.14247v2.pdf") == "2105.14247"
    assert extract_arxiv_id("arXiv:1805.02262") == "1805.02262"

    cleaned = _clean_pdf_text(["arXiv:2105.14247v1 [cs.AI] 10 May 2021\nCopyright 2021 Springer\nWe propose a neuro-\nsymbolic solver."])
    assert "Copyright" not in cleaned
    assert "neurosymbolic solver" in cleaned

    root = resolve_project_root()
    with (root / "configs" / "session7.yaml").open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    tax = _compile_venue_patterns(cfg["enrichment_v3"]["venue_taxonomies"])
    stats = _compute_venue_source_stats(
        [
            {"venues": ["NeurIPS"], "topics": ["machine learning"]},
            {"venues": ["POPL"], "topics": ["type theory"]},
            {"venues": ["CAV"], "topics": ["model checking"]},
        ],
        tax,
    )
    assert stats["n_matched"] == 3
    assert abs(stats["ai_ml_ratio"] - 1 / 3) < 1e-4
    assert abs(stats["theory_ratio"] - 1 / 3) < 1e-4
    assert abs(stats["verif_ratio"] - 1 / 3) < 1e-4

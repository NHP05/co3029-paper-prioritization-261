"""Tests for symmetric scholarly enrichment parity, schema integrity, zero self-ref leaks, and raw immutability."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets


def test_enrichment_schema_nulls_and_alignment() -> None:
    """Enrichment parquet must have 3,090 aligned rows, required schema, and 0 nulls."""
    cfg = load_config("configs/session3.yaml")
    enr_path = cfg.project_root / "data" / "external" / "scholarly_enrichment.parquet"
    assert enr_path.exists(), f"Missing enrichment parquet: {enr_path}"

    enr = pd.read_parquet(enr_path)
    assert len(enr) == 3090

    required_cols = [
        "split",
        "row_idx",
        "id",
        "venue",
        "year",
        "is_non_paper_header",
        "is_author_missing_raw",
        "openalex_id",
        "s2_paper_id",
        "resolved_doi",
        "abstract",
        "tldr",
        "abstract_source",
        "has_abstract",
        "has_tldr",
        "has_abstract_or_tldr",
        "canonical_refs_json",
        "n_canonical_refs",
        "reference_count_api",
        "cited_by_count",
        "influential_citation_count",
        "counts_by_year_json",
        "topics_json",
        "institutions_json",
        "recovered_authors_json",
        "recovered_n_authors",
        "biblio_pages",
        "work_type",
        "match_sources_json",
        "fetched_utc",
    ]
    for col in required_cols:
        assert col in enr.columns, f"Missing column {col}"
        assert int(enr[col].isna().sum()) == 0, f"Nulls found in column {col}"

    tr_raw, te_raw, _ = load_raw_datasets(cfg)
    tr_df = clean_dataframe(tr_raw, is_train=True, id_threshold=cfg.id_threshold)
    te_df = clean_dataframe(te_raw, is_train=False, id_threshold=cfg.id_threshold)

    enr_tr = enr[enr["split"] == "train"].sort_values("row_idx").reset_index(drop=True)
    enr_te = enr[enr["split"] == "test"].sort_values("row_idx").reset_index(drop=True)
    assert len(enr_tr) == 2494 == len(tr_df)
    assert len(enr_te) == 596 == len(te_df)
    assert np.array_equal(enr_tr["id"].to_numpy(dtype=np.int64), tr_df["id"].to_numpy(dtype=np.int64))
    assert np.array_equal(enr_te["id"].to_numpy(dtype=np.int64), te_df["id"].to_numpy(dtype=np.int64))


def test_enrichment_parity_gate_and_zero_self_ref_leaks() -> None:
    """Verify Train>=713 vs Test parity gate and zero self-reference leaks in canonical_refs."""
    cfg = load_config("configs/session3.yaml")
    enr_path = cfg.project_root / "data" / "external" / "scholarly_enrichment.parquet"
    enr = pd.read_parquet(enr_path)

    enr_tr_ge = enr[(enr["split"] == "train") & (enr["id"] >= int(cfg.id_threshold))]
    enr_te = enr[enr["split"] == "test"]
    assert len(enr_tr_ge) == 1781
    assert len(enr_te) == 596

    cov_tr = float(enr_tr_ge["has_abstract_or_tldr"].mean()) * 100.0
    cov_te = float(enr_te["has_abstract_or_tldr"].mean()) * 100.0
    assert cov_tr >= 90.0
    assert cov_te >= 90.0
    assert abs(cov_tr - cov_te) <= 3.0

    refs_tr = float((enr_tr_ge["n_canonical_refs"] > 0).mean()) * 100.0
    refs_te = float((enr_te["n_canonical_refs"] > 0).mean()) * 100.0
    assert refs_tr >= 85.0
    assert refs_te >= 85.0

    # Zero self-reference leaks across all 3,090 rows
    self_leaks = 0
    for row in enr.itertuples(index=False):
        own_ids: set[str] = set()
        if str(row.resolved_doi).strip():
            own_ids.add(f"DOI:{str(row.resolved_doi).strip().lower()}")
        if str(row.openalex_id).strip():
            oa = str(row.openalex_id).strip()
            oa_short = oa.rsplit("/", 1)[-1]
            own_ids.add(f"OA:{oa_short}")
            own_ids.add(f"OA:{oa}")
        if str(row.s2_paper_id).strip():
            own_ids.add(f"S2:{str(row.s2_paper_id).strip().lower()}")
        refs = json.loads(str(row.canonical_refs_json))
        for ref in refs:
            r_str = str(ref).strip()
            if r_str.startswith("DOI:") or r_str.startswith("S2:"):
                if r_str.lower() in {x.lower() for x in own_ids}:
                    self_leaks += 1
            elif r_str in own_ids:
                self_leaks += 1
    assert self_leaks == 0


def test_raw_data_immutability() -> None:
    """data/raw/ must have zero uncommitted modifications."""
    cfg = load_config("configs/session3.yaml")
    res = subprocess.run(
        ["git", "status", "--short", "--", "data/raw/"],
        cwd=str(cfg.project_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == ""

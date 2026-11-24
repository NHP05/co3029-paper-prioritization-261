"""Parity and alignment contract tests for Session 7 Deep Scholarly Enrichment v3."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd
import yaml

from src.utils.config import load_config, resolve_project_root
from src.utils.io_cleaner import decode_rtf_csv_bytes


def test_session7_v3_parquet_aligned_with_clean_splits_and_author_profiles() -> None:
    """Verify deep_scholarly_v3.parquet (3,090 rows) aligns 1:1 with train_clean (2,494) & test_clean (596)."""
    root = resolve_project_root()
    with (root / "configs" / "session7.yaml").open("r", encoding="utf-8") as fh:
        raw_s7 = yaml.safe_load(fh)
    paths = raw_s7["paths"]

    v3 = pd.read_parquet(root / paths["deep_enrichment_v3_path"])
    au = pd.read_parquet(root / paths["author_profiles_path"])
    train_clean = pd.read_parquet(root / paths["artifacts_dir"] / "train_clean.parquet")
    test_clean = pd.read_parquet(root / paths["artifacts_dir"] / "test_clean.parquet")

    assert len(train_clean) == 2494
    assert len(test_clean) == 596
    assert len(v3) == 3090

    v3_tr = v3[v3["split"] == "train"].sort_values("row_idx").reset_index(drop=True)
    v3_te = v3[v3["split"] == "test"].sort_values("row_idx").reset_index(drop=True)
    assert len(v3_tr) == 2494
    assert len(v3_te) == 596
    assert np.array_equal(v3_tr["id"].to_numpy(dtype=np.int64), train_clean["id"].to_numpy(dtype=np.int64))
    assert np.array_equal(v3_te["id"].to_numpy(dtype=np.int64), test_clean["id"].to_numpy(dtype=np.int64))

    assert len(au) > 0
    assert "author_oa_id" in au.columns
    assert int(au["author_oa_id"].isna().sum()) == 0
    assert (au["author_oa_id"].astype(str).str.strip() != "").all()
    assert int(au.isna().sum().sum()) == 0


def test_session7_v3_audit_parity_gate_all_sources() -> None:
    """Verify deep_enrichment_v3_audit.json passes parity_gate_passed and abs_diff_pp <= 4.0 for Sources A/B/C."""
    root = resolve_project_root()
    with (root / "configs" / "session7.yaml").open("r", encoding="utf-8") as fh:
        raw_s7 = yaml.safe_load(fh)

    audit_path = root / raw_s7["paths"]["deep_enrichment_v3_audit_path"]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    assert audit["total_rows"] == 3090
    assert audit["parity_gate_passed"] is True

    # Source A (cited_venues, citing_venues), Source B (author_profile), Source C (oa_intro, abstract_v3)
    overall = audit["parity_coverage"]["overall"]
    for source_key in (
        "has_cited_venues",
        "has_citing_venues",
        "has_author_profile",
        "has_oa_intro",
        "has_abstract_v3",
    ):
        entry = overall[source_key]
        assert entry["pass"] is True, f"{source_key} failed parity check"
        assert float(entry["abs_diff_pp"]) <= 4.0, f"{source_key} abs_diff_pp={entry['abs_diff_pp']} > 4.0"


def test_data_raw_unmodified() -> None:
    """Confirm data/raw/* files exist, decode cleanly, and have zero git modifications."""
    cfg = load_config("configs/session7.yaml")
    raw_dir = cfg.project_root / "data" / "raw"
    expected_files = {"train.csv", "Test.csv", "Submission.csv"}
    present_files = {p.name for p in raw_dir.iterdir() if p.is_file()}
    assert expected_files.issubset(present_files)

    import io

    train_raw = pd.read_csv(io.StringIO(decode_rtf_csv_bytes(cfg.train_path.read_bytes())))
    test_raw = pd.read_csv(io.StringIO(decode_rtf_csv_bytes(cfg.test_path.read_bytes())))
    assert len(train_raw) == 2494
    assert len(test_raw) == 596

    if (cfg.project_root / ".git").exists():
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--", "data/raw"],
            cwd=cfg.project_root,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == "", f"Unexpected modifications under data/raw: {proc.stdout}"

"""Test Git branch isolation and critical asset preservation."""

from __future__ import annotations
import os
import subprocess
import pytest


def test_git_branch_is_method4() -> None:
    """Verifies that the current git branch is Method-4."""
    res = subprocess.run(["git", "branch", "--show-current"], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    current_branch = res.stdout.strip()
    assert current_branch == "Method-4", f"Expected branch 'Method-4', found '{current_branch}'"


def test_raw_data_intact() -> None:
    """Verifies that raw data files exist and have non-zero size."""
    raw_files = [
        ("data/raw/train.csv", 2494),
        ("data/raw/Test.csv", 500),  # RTF wrapped file
        ("data/raw/Submission.csv", 596),
    ]
    for rel_path, min_lines in raw_files:
        assert os.path.exists(rel_path), f"Missing raw file: {rel_path}"
        with open(rel_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        assert len(lines) >= min_lines, f"File {rel_path} has fewer lines ({len(lines)}) than expected ({min_lines})"


def test_deep_research_documents_preserved() -> None:
    """Verifies that both .md and .pdf files of Deep Research are present in docs/deep_research/."""
    md_path = "docs/deep_research/Nghien_Cuu_Xep_Hang_Bai_Bao.md"
    pdf_path = "docs/deep_research/Nghien_Cuu_Xep_Hang_Bai_Bao.pdf"

    assert os.path.exists(md_path), f"Missing Deep Research markdown file: {md_path}"
    assert os.path.exists(pdf_path), f"Missing Deep Research PDF file: {pdf_path}"

    assert os.path.getsize(md_path) > 1000, "Deep Research markdown file is suspiciously small"
    assert os.path.getsize(pdf_path) > 50, "Deep Research PDF file is suspiciously small"


def test_historical_benchmarks_present() -> None:
    """Verifies that historical submission anchors are safely stored."""
    anchor_path = "submissions/historical_benchmarks/submission_old.csv"
    assert os.path.exists(anchor_path), f"Missing historical anchor: {anchor_path}"

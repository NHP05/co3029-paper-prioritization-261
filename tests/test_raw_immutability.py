"""Blocking tests verifying 100% immutability of data/raw/ against Method-4-old."""

from __future__ import annotations

import csv
import hashlib
import os
import subprocess
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED_METHOD4_OLD_COMMIT = "23eae7132d0940c25f15ad95837da53ce46406eb"

RAW_FILES_EXPECTED = {
    "data/raw/train.csv": {
        "sha256": "4f3a78eb18dced1934be466ac61f56a763399ffb464d7e85ada1fdbf5d129309",
        "min_rows": 2494,
    },
    "data/raw/Test.csv": {
        "sha256": "9e86941fe41b7c66fe922bc1a5ae8fa55b1c18bfa4cc4b93cd441677fc5bd0a9",
        "min_rows": 500,
    },
    "data/raw/Submission.csv": {
        "sha256": "88a1d0ff0b3b00b8a380fe87d1b353e6cdf2045ef06a571c1149e2ffb8e38816",
        "min_rows": 596,
    },
}


def _git(*args: str) -> bytes:
    """Run git inside REPO_ROOT and return raw stdout bytes."""
    return subprocess.check_output(
        ["git", *args],
        cwd=REPO_ROOT,
        stdin=subprocess.DEVNULL,
    )


def test_method4_old_branch_preserved() -> None:
    """Ensure the reference Method-4-old branch still points to 23eae71."""
    rev = _git("rev-parse", "--verify", "Method-4-old").decode("utf-8").strip()
    assert rev == EXPECTED_METHOD4_OLD_COMMIT, (
        f"Method-4-old moved! Expected {EXPECTED_METHOD4_OLD_COMMIT}, got {rev}"
    )


def test_raw_git_status_and_diff_clean() -> None:
    """Ensure git status and git diff vs Method-4-old are completely clean on data/raw/."""
    status_out = _git("status", "--porcelain", "--", "data/raw/").decode("utf-8").strip()
    assert status_out == "", f"Uncommitted changes detected in data/raw/: {status_out}"

    diff_out = _git("diff", "Method-4-old", "--", "data/raw/").decode("utf-8").strip()
    assert diff_out == "", f"Diff detected vs Method-4-old in data/raw/: {diff_out}"


def test_raw_hashes_timestamps_and_headers_match_method4_old() -> None:
    """Verify exact SHA-256 hashes, byte sizes, valid timestamps, and RTF/CSV headers."""
    now = time.time()

    for rel_path, spec in RAW_FILES_EXPECTED.items():
        abs_path = os.path.join(REPO_ROOT, rel_path)
        assert os.path.isfile(abs_path), f"Missing raw data file: {rel_path}"

        stat = os.stat(abs_path)
        assert stat.st_size > 0, f"Raw file is empty: {rel_path}"
        assert 0.0 < stat.st_mtime <= now + 5.0, (
            f"Suspicious timestamp on {rel_path}: mtime={stat.st_mtime}, now={now}"
        )

        with open(abs_path, "rb") as f:
            disk_bytes = f.read()

        blob_bytes = _git("show", f"Method-4-old:{rel_path}")
        assert len(disk_bytes) == len(blob_bytes), (
            f"Size mismatch for {rel_path}: disk={len(disk_bytes)} vs Method-4-old={len(blob_bytes)}"
        )

        disk_sha = hashlib.sha256(disk_bytes).hexdigest()
        blob_sha = hashlib.sha256(blob_bytes).hexdigest()
        assert disk_sha == blob_sha == spec["sha256"], (
            f"SHA-256 mismatch for {rel_path}: disk={disk_sha}, blob={blob_sha}, expected={spec['sha256']}"
        )

    # Format sanity checks
    with open(os.path.join(REPO_ROOT, "data/raw/Test.csv"), "rb") as f:
        assert f.read(16).startswith(b"{\\rtf1"), "data/raw/Test.csv must retain raw RTF header"

    with open(os.path.join(REPO_ROOT, "data/raw/train.csv"), "r", encoding="utf-8") as f:
        train_rows = list(csv.reader(f))
    assert len(train_rows) - 1 == 2494, f"Expected 2494 train rows, got {len(train_rows) - 1}"

    with open(os.path.join(REPO_ROOT, "data/raw/Submission.csv"), "r", encoding="utf-8") as f:
        sub_rows = list(csv.reader(f))
    assert sub_rows[0] == ["id", "priority"], f"Unexpected Submission.csv header: {sub_rows[0]}"
    assert len(sub_rows) - 1 == 596, f"Expected 596 Submission rows, got {len(sub_rows) - 1}"

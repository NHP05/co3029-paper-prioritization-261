"""Deterministic structural frontmatter and RTF preprocessing tests."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

from src.data.preprocessor import Preprocessor
from src.data.rtf_cleaner import RTFCleaner

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_rtf_cleaner_decodes_exact_row_counts_and_unicode() -> None:
    """RTFCleaner decodes 596 test rows and 2494 train rows cleanly without RTF/HTML artifacts."""
    test_raw = RTFCleaner.clean_test_csv(os.path.join(REPO_ROOT, "data/raw/Test.csv"))
    train_raw = RTFCleaner.clean_train_csv(os.path.join(REPO_ROOT, "data/raw/train.csv"))

    assert len(test_raw) == 596
    assert len(train_raw) == 2494
    assert list(test_raw.columns) == ["id", "title", "venue", "year", "authors", "doi", "authors_missing"]

    bad_patterns = ["\\uc0", "&apos;", "&quot;", "&amp;"]
    for df in (train_raw, test_raw):
        for col in ("title", "authors", "doi"):
            series = df[col].fillna("").astype(str)
            for pat in bad_patterns:
                assert not series.str.contains(pat, regex=False).any(), (
                    f"Residual artifact '{pat}' found in column {col}"
                )


def test_id_1372_and_real_papers_not_frontmatter() -> None:
    """Test id=1372 and real formal-methods papers MUST NOT be flagged as frontmatter."""
    test_raw = RTFCleaner.clean_test_csv(os.path.join(REPO_ROOT, "data/raw/Test.csv"))
    train_raw = RTFCleaner.clean_train_csv(os.path.join(REPO_ROOT, "data/raw/train.csv"))

    test_proc = Preprocessor.process_dataframe(test_raw)
    train_proc = Preprocessor.process_dataframe(train_raw)

    # Exact regression guard: Test id=1372 must have is_frontmatter=False
    row_1372 = test_proc[test_proc["id"] == 1372]
    assert len(row_1372) == 1
    assert bool(row_1372["is_frontmatter"].iloc[0]) is False

    # Formalizing/Formalising real papers must remain is_frontmatter=False
    formal_rows = test_proc[test_proc["title"].str.contains(r"\bFormali[sz]ing\b", case=False, regex=True)]
    assert len(formal_rows) >= 1
    assert (~formal_rows["is_frontmatter"].astype(bool)).all()

    # Target domain split invariants
    assert int(train_proc["is_target_domain"].astype(bool).sum()) == 1781
    assert bool(test_proc["is_target_domain"].astype(bool).all()) is True


def test_authors_nan_valid_papers_stay_non_frontmatter() -> None:
    """Valid research papers with raw authors=NaN/empty keep authors_missing=True and is_frontmatter=False."""
    synthetic = pd.DataFrame([
        {
            "id": 90001,
            "title": "Symbolic Reachability Analysis of Hybrid Automata with Polynomial Flows",
            "venue": "cav",
            "year": 2022,
            "authors": np.nan,
            "doi": "10.1007/978-3-031-13185-1_10",
        },
        {
            "id": 90002,
            "title": "Incremental Grounding and Solving for Answer Set Programming",
            "venue": "lpnmr",
            "year": 2022,
            "authors": None,
            "doi": "",
        },
        {
            "id": 90003,
            "title": "Second-Order Quantifier Elimination for Description Logics",
            "venue": "kr",
            "year": 2023,
            "authors": "",
            "doi": "10.24963/kr.2023/42",
        },
        {
            "id": 90004,
            "title": "Learning Probabilistic Termination Proofs via Martingales",
            "venue": "lics",
            "year": 2021,
            "authors": "nan",
            "doi": np.nan,
        },
    ])

    proc = Preprocessor.process_dataframe(synthetic)
    assert proc["authors_missing"].astype(bool).all()
    assert (~proc["is_frontmatter"].astype(bool)).all()

    # Real Test.csv also contains many genuine papers with missing raw authors
    test_proc = Preprocessor.process_dataframe(
        RTFCleaner.clean_test_csv(os.path.join(REPO_ROOT, "data/raw/Test.csv"))
    )
    missing_auth_non_fm = test_proc[
        test_proc["authors_missing"].astype(bool) & (~test_proc["is_frontmatter"].astype(bool))
    ]
    assert len(missing_auth_non_fm) >= 15, (
        "Valid Test rows with authors_missing=True must not be blanket-flagged as frontmatter"
    )


def test_true_structural_frontmatter_stubs_flagged() -> None:
    """Editorial, preface, foreword, TOC, proceedings headers, errata, and tiny stubs are frontmatter."""
    synthetic = pd.DataFrame([
        {
            "id": 91001,
            "title": "Preface",
            "venue": "kr",
            "year": 2023,
            "authors": "Program Chairs",
            "doi": "",
        },
        {
            "id": 91002,
            "title": "Foreword to the Special Issue on Automated Reasoning",
            "venue": "cav",
            "year": 2022,
            "authors": "Guest Editors",
            "doi": "",
        },
        {
            "id": 91003,
            "title": "Editorial: Highlights of LPNMR 2024",
            "venue": "lpnmr",
            "year": 2024,
            "authors": "John Doe",
            "doi": "",
        },
        {
            "id": 91004,
            "title": "Table of Contents",
            "venue": "cav",
            "year": 2023,
            "authors": np.nan,
            "doi": "",
        },
        {
            "id": 91005,
            "title": "Front Matter",
            "venue": "cav",
            "year": 2024,
            "authors": np.nan,
            "doi": "10.1007/978-3-031-65627-9",
        },
        {
            "id": 91006,
            "title": "Proceedings of the 20th International Conference on Principles of Knowledge Representation and Reasoning, KR 2023",
            "venue": "kr",
            "year": 2023,
            "authors": np.nan,
            "doi": "",
        },
        {
            "id": 91007,
            "title": "Computer Aided Verification - 36th International Conference, CAV 2024, Proceedings, Part II",
            "venue": "cav",
            "year": 2024,
            "authors": np.nan,
            "doi": "",
        },
        {
            "id": 91008,
            "title": "Title Page and Copyright Notice",
            "venue": "lics",
            "year": 2022,
            "authors": np.nan,
            "doi": "",
        },
        {
            "id": 91009,
            "title": "Author Index",
            "venue": "cav",
            "year": 2021,
            "authors": np.nan,
            "doi": "",
        },
        {
            "id": 91010,
            "title": "Erratum to: Symbolic Model Checking",
            "venue": "cav",
            "year": 2020,
            "authors": "Jane Roe",
            "doi": "",
        },
        {
            "id": 91011,
            "title": "Corrigendum: Decidable Fragments of Logic",
            "venue": "lics",
            "year": 2021,
            "authors": "Jane Roe",
            "doi": "",
        },
        {
            "id": 91012,
            "title": "List of Reviewers",
            "venue": "kr",
            "year": 2022,
            "authors": np.nan,
            "doi": "",
        },
        {
            "id": 91013,
            "title": "",
            "venue": "kr",
            "year": 2022,
            "authors": np.nan,
            "doi": "",
        },
    ])

    proc = Preprocessor.process_dataframe(synthetic)
    flagged = proc["is_frontmatter"].astype(bool).tolist()
    failed_titles = proc.loc[~proc["is_frontmatter"].astype(bool), "title"].tolist()
    assert all(flagged), f"Expected all frontmatter stubs flagged, missed: {failed_titles}"

"""Unit tests for raw RTF/CSV loading, text/author cleaning, and DOI forensics."""

from __future__ import annotations

import pandas as pd

from src.features.doi_forensics import build_doi_forensic_features, parse_doi_forensics
from src.utils.config import load_config
from src.utils.io_cleaner import (
    CORRUPTED_CEUR_URL,
    build_duplicate_group_ids,
    canonicalize_author,
    clean_dataframe,
    clean_text,
    is_non_paper_header,
    load_raw_datasets,
    parse_authors_column,
)


def test_load_raw_datasets_shapes_and_rtf_decoding() -> None:
    """Test.csv RTF wrapping is decoded transparently to (596, 6) matching Submission IDs."""
    cfg = load_config()
    train_df, test_df, sample_sub = load_raw_datasets(cfg)

    assert train_df.shape == (2494, 7)
    assert test_df.shape == (596, 6)
    assert sample_sub.shape == (596, 2)
    assert set(test_df["id"].astype(int)) == set(sample_sub["id"].astype(int))

    for col in ("title", "venue", "authors", "doi"):
        vals = test_df[col].dropna().astype(str)
        assert not vals.str.contains(r"\\cf0|\\rtf1|\\'").any(), (
            f"RTF escape artifacts found in test_df[{col}]"
        )


def test_clean_text_and_authors() -> None:
    """Verify HTML, LaTeX, leading slashes, domain hyphens, and author canonicalization."""
    raw = r"// \mathsf{Neuro-Symbolic} &amp; Answer-Set Reasoning*"
    cleaned = clean_text(raw)
    assert cleaned == "Neurosymbolic & Answer set Reasoning" or cleaned.lower() == (
        "neurosymbolic & answer set reasoning"
    )

    assert canonicalize_author("José Á. Pérez-López") == "jose lopez"
    assert canonicalize_author("A. B. Turing") == "turing"
    assert parse_authors_column("Alice Smith, Smith Alice, , Bob J. Jones") == [
        "alice smith",
        "bob jones",
    ]


def test_clean_dataframe_flags_and_duplicate_groups() -> None:
    """Verify missing author flag precedes fillna and corrupted CEUR is never grouped."""
    df = pd.DataFrame(
        [
            {
                "id": 100,
                "title": "Proceedings of KR 2024",
                "venue": "kr",
                "year": 2024,
                "authors": None,
                "doi": CORRUPTED_CEUR_URL,
                "Label": 1,
            },
            {
                "id": 800,
                "title": "A Distinct Paper on Answer-Set Solvers",
                "venue": "iclp",
                "year": 2024,
                "authors": "Jane Doe",
                "doi": CORRUPTED_CEUR_URL,
                "Label": 4,
            },
            {
                "id": 801,
                "title": "A Distinct Paper on Answer Set Solvers!",
                "venue": "lpnmr",
                "year": 2024,
                "authors": "Jane Doe",
                "doi": "10.1007/978-3-031-12345-6_1",
                "Label": 4,
            },
        ]
    )
    cleaned = clean_dataframe(df, is_train=True, id_threshold=713)

    assert cleaned["is_author_missing"].tolist() == [1, 0, 0]
    assert cleaned["is_non_paper_header"].tolist() == [1, 0, 0]
    assert cleaned["is_corrupted_ceur_url"].tolist() == [1, 1, 0]
    assert cleaned["clean_doi"].tolist()[:2] == ["", ""]
    assert cleaned["is_ge_713"].tolist() == [0, 1, 1]
    assert is_non_paper_header("Front Matter") == 1

    groups = build_duplicate_group_ids(cleaned)
    # Row 0 must NOT be grouped with Row 1 via corrupted CEUR URL
    assert groups[0] != groups[1]
    # Row 1 and Row 2 share identical norm_title_key -> MUST be grouped together
    assert groups[1] == groups[2]


def test_doi_forensics_cavs_fix_for_id_1626() -> None:
    """ID 1626 ('Vehicle Tutorial: Neural Network Verification with Vehicle') must NOT be cavs."""
    cfg = load_config()
    train_raw, test_raw, _ = load_raw_datasets(cfg)
    train_clean = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
    test_clean = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)

    _, doi_te = build_doi_forensic_features(train_clean, test_clean, cfg)
    row_1626 = doi_te.loc[test_clean["id"] == 1626].iloc[0]
    assert row_1626["sub_venue"] == "cav_main"
    assert float(row_1626["is_cavs"]) == 0.0

    # Genuine CAVS paper should match cavs_{year}
    res_cavs = parse_doi_forensics(
        doi="10.1109/CAVS59876.2023.10300001",
        venue="cav",
        year=2023,
        title_clean="Connected Vehicles Trajectory Control",
    )
    assert res_cavs["sub_venue"] == "cavs_2023"

    # KR4HC and EPTCS/LMCS mappings
    res_kr4hc = parse_doi_forensics(
        doi="10.1007/978-3-030-37446-4_3",
        venue="kr",
        year=2019,
        title_clean="Clinical Decision Support",
    )
    assert res_kr4hc["sub_venue"] == "kr4hc_medical"

    res_eptcs = parse_doi_forensics(
        doi="10.4204/EPTCS.350.1",
        venue="cav",
        year=2021,
        title_clean="Formal Methods Workshop Paper",
    )
    assert res_eptcs["sub_venue"] == "eptcs_in_cav"

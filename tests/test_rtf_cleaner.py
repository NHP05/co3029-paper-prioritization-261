"""Unit tests for RTF wrapper cleaning, hex/unicode decoding, and DataLoader schema checks."""

from __future__ import annotations

import pandas as pd

from src.data.loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.data.rtf_cleaner import clean_rtf_csv_text, load_clean_test_csv
from src.utils.system_env import resolve_path


def test_clean_rtf_hex_and_unicode_escapes() -> None:
    sample_rtf = (
        "{\\rtf1\\ansi\\ansicpg1252\n"
        "\\f0\\fs24 \\cf0 id,title,venue,year,authors,doi\\\n"
        "1725,Complementing B\\'fcchi Automata.,cav,2022,\"Vojt\\uc0\\u283 ch Havlena, Barbora \\'8amahl\\'edkov\\'e1\",10.1000/xyz\\\n"
        "2356,Gordon&apos;s Logic.,lics,2025,Andrei Popescu,10.1000/abc}"
    )
    cleaned = clean_rtf_csv_text(sample_rtf)
    assert "Büchi" in cleaned
    assert "Vojtěch" in cleaned
    assert "Šmahlíková" in cleaned
    assert "Gordon's Logic." in cleaned


def test_test_csv_row_count_and_columns() -> None:
    test_path = resolve_path("data/raw/Test.csv")
    if not test_path.exists():
        test_path = resolve_path("Test.csv")
    df = load_clean_test_csv(test_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 596, f"Expected 596 rows, got {len(df)}"
    assert list(df.columns) == ["id", "title", "venue", "year", "authors", "doi"]
    assert df["id"].isna().sum() == 0
    assert df["title"].isna().sum() == 0
    # Verify no RTF unicode escapes remain
    assert df["title"].str.contains(r"\\uc0|\\u\d+").sum() == 0
    assert df["authors"].fillna("").str.contains(r"\\uc0|\\u\d+").sum() == 0


def test_dataloader_and_preprocessor_missing_authors() -> None:
    loader = DataLoader()
    train_df, test_df, sub_df = loader.load_all(save_processed=True)
    assert len(train_df) == 2494
    assert len(test_df) == 596
    assert len(sub_df) == 596

    prep = DataPreprocessor()
    train_proc, test_proc = prep.fit_transform(train_df, test_df)
    assert int(train_proc["is_author_missing"].sum()) == 192
    assert int(test_proc["is_author_missing"].sum()) == 41
    assert (train_proc["authors"] == "Unknown_Author").sum() == 192
    assert (test_proc["authors"] == "Unknown_Author").sum() == 41
    assert train_proc["authors"].isna().sum() == 0
    assert test_proc["authors"].isna().sum() == 0

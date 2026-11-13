"""Cocoa RTF decoder and cleaner for raw train and test collections (read-only on data/raw)."""

from __future__ import annotations

import html
import io
import re
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class RTFCleaner:
    """Decodes and cleans Cocoa RTF wrapped files with multi-tier byte fallback."""

    @staticmethod
    def decode_rtf_bytes(raw_bytes: bytes) -> str:
        r"""Decodes raw RTF bytes by parsing hex sequences \'xx, \uc0\uXXXX Unicode, and HTML entities."""
        text = raw_bytes.decode("latin1", errors="ignore")

        if "{\\rtf" not in text:
            raw_str = raw_bytes.decode("utf-8", errors="replace")
            return html.unescape(raw_str)

        match = re.search(r"id,title,venue,year,authors,doi", text, flags=re.IGNORECASE)
        if match:
            text = text[match.start():]

        text = re.sub(r"\\\r?\n", "\n", text)
        text = re.sub(r"\}\s*$", "", text.strip())

        def hex_replacer(m: re.Match[str]) -> str:
            hex_str = m.group(0)
            bytes_list = bytearray()
            for h in re.findall(r"\\\'([0-9a-fA-F]{2})", hex_str):
                bytes_list.append(int(h, 16))
            for enc in ("utf-8", "cp1252"):
                try:
                    return bytes_list.decode(enc)
                except Exception:
                    continue
            return bytes_list.decode("latin1", errors="ignore")

        cleaned_text = re.sub(r"(?:\\\'[0-9a-fA-F]{2})+", hex_replacer, text)

        def u_replacer(m: re.Match[str]) -> str:
            code = int(m.group(1))
            if code < 0:
                code += 65536
            try:
                return chr(code)
            except Exception:
                return ""

        cleaned_text = re.sub(r"\\uc0\s*", "", cleaned_text)
        cleaned_text = re.sub(r"\\u(-?\d+)\s?", u_replacer, cleaned_text)
        cleaned_text = re.sub(r"\\[a-zA-Z]+\b\s*", "", cleaned_text)
        cleaned_text = html.unescape(cleaned_text)
        return cleaned_text

    @staticmethod
    def _clean_text_fields(df: pd.DataFrame) -> pd.DataFrame:
        """Cleans HTML entities, missing values, and comma-separated authors without mutating source files."""
        df = df.copy()
        df["id"] = pd.to_numeric(df["id"], errors="raise").astype("int64")
        if "year" in df.columns:
            df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype("int64")
        if "venue" in df.columns:
            df["venue"] = df["venue"].apply(lambda x: str(x).strip().lower() if pd.notna(x) else "")

        # Compute raw author missingness BEFORE string normalization
        if "authors" in df.columns:
            raw_auth = df["authors"]
            missing_mask = raw_auth.isna() | raw_auth.astype(str).str.strip().str.lower().isin(["", "nan", "none", "null"])
        else:
            missing_mask = pd.Series(True, index=df.index)

        for col in ("title", "authors", "doi"):
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: html.unescape(str(x)).strip()
                    if pd.notna(x) and str(x).strip().lower() not in ("nan", "none", "null")
                    else ""
                )

        if "authors" in df.columns:
            df["authors"] = df["authors"].apply(
                lambda s: ", ".join(
                    seg.strip()
                    for seg in str(s).split(",")
                    if seg.strip() and seg.strip().lower() not in ("nan", "none", "null")
                )
            )
            missing_mask = missing_mask | (df["authors"].str.len() == 0)

        df["authors_missing"] = missing_mask.astype(bool)
        df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
        return df

    @classmethod
    def clean_test_csv(cls, raw_path: str = "data/raw/Test.csv") -> pd.DataFrame:
        """Reads raw Test.csv (read-only), strips RTF wrapping, and returns clean DataFrame sorted by id."""
        logger.info(f"Reading test data from: {raw_path}")
        with open(raw_path, "rb") as f:
            raw_bytes = f.read()

        decoded_str = cls.decode_rtf_bytes(raw_bytes)
        df = pd.read_csv(io.StringIO(decoded_str), encoding="utf-8")

        expected_cols = ["id", "title", "venue", "year", "authors", "doi"]
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Decoded Test CSV is missing expected columns: {missing}")

        df = cls._clean_text_fields(df[expected_cols])
        logger.info(f"Decoded Test data successfully: shape={df.shape}")
        if len(df) != 596:
            logger.warning(f"Expected 596 test rows, found {len(df)}")
        return df

    @classmethod
    def clean_train_csv(cls, raw_path: str = "data/raw/train.csv") -> pd.DataFrame:
        """Reads raw train.csv (read-only), cleans HTML entities and authors, sorted by id."""
        logger.info(f"Reading train data from: {raw_path}")
        df = pd.read_csv(raw_path, encoding="utf-8")
        df = cls._clean_text_fields(df)
        if "Label" in df.columns:
            df["Label"] = pd.to_numeric(df["Label"], errors="raise").astype("int64")
        logger.info(f"Cleaned train data successfully: shape={df.shape}")
        return df

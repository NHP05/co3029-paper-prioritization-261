"""Cocoa RTF decoder and cleaner for test collection."""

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

        # Check if file has RTF header
        if "{\\rtf" not in text:
            # Not RTF, decode standard utf-8
            raw_str = raw_bytes.decode("utf-8", errors="replace")
            return html.unescape(raw_str)

        # Find header line start (id,title,venue...)
        match = re.search(r"id,title,venue,year,authors,doi", text, flags=re.IGNORECASE)
        if match:
            text = text[match.start():]

        # Strip line break backslashes
        text = re.sub(r"\\\r?\n", "\n", text)
        # Strip trailing RTF closing braces
        text = re.sub(r"\}\s*$", "", text.strip())

        # 1. Replace hex sequences \'xx with utf-8 / cp1252 / latin1
        def hex_replacer(m: re.Match[str]) -> str:
            hex_str = m.group(0)
            bytes_list = bytearray()
            for h in re.findall(r"\\\'([0-9a-fA-F]{2})", hex_str):
                bytes_list.append(int(h, 16))
            try:
                return bytes_list.decode("utf-8")
            except Exception:
                try:
                    return bytes_list.decode("cp1252")
                except Exception:
                    return bytes_list.decode("latin1", errors="ignore")

        cleaned_text = re.sub(r"(?:\\\'[0-9a-fA-F]{2})+", hex_replacer, text)

        # 2. Decode 16-bit RTF Unicode escape sequences \uc0 and \uXXXX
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

        # 3. Remove stray RTF control words like \cell, \row, \par
        cleaned_text = re.sub(r"\\[a-zA-Z]+\b\s*", "", cleaned_text)

        # 4. Unescape all HTML entities (&apos;, &quot;, &amp;, etc.)
        cleaned_text = html.unescape(cleaned_text)

        return cleaned_text

    @classmethod
    def clean_test_csv(cls, raw_path: str) -> pd.DataFrame:
        """Reads raw Test.csv, strips RTF wrapping, and returns clean DataFrame.

        Args:
            raw_path: Path to raw Test.csv.

        Returns:
            Clean pd.DataFrame with exactly 596 rows.
        """
        logger.info(f"Reading test data from: {raw_path}")
        with open(raw_path, "rb") as f:
            raw_bytes = f.read()

        decoded_str = cls.decode_rtf_bytes(raw_bytes)

        # Parse CSV with pandas
        df = pd.read_csv(io.StringIO(decoded_str), encoding="utf-8")

        # Standardize columns
        expected_cols = ["id", "title", "venue", "year", "authors", "doi"]
        missing = [c for c in expected_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Decoded Test CSV is missing expected columns: {missing}")

        df = df[expected_cols].copy()
        df["id"] = df["id"].astype(int)

        # Clean string columns: unescape HTML and strip leading commas in authors
        for col in ["title", "authors", "doi"]:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: html.unescape(str(x)) if pd.notna(x) else "")
        df["authors"] = df["authors"].str.replace(r"^[,\s]+", "", regex=True)

        logger.info(f"Decoded Test data successfully: shape={df.shape}")
        if len(df) != 596:
            logger.warning(f"Expected 596 test rows, found {len(df)}")

        return df

    @classmethod
    def clean_train_csv(cls, raw_path: str = "data/raw/train.csv") -> pd.DataFrame:
        """Reads raw train.csv, cleans HTML entities and leading commas in authors.

        Args:
            raw_path: Path to raw train.csv.

        Returns:
            Clean pd.DataFrame with 2494 rows.
        """
        logger.info(f"Reading train data from: {raw_path}")
        df = pd.read_csv(raw_path, encoding="utf-8")

        for col in ["title", "authors", "doi"]:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: html.unescape(str(x)) if pd.notna(x) else "")
        if "authors" in df.columns:
            df["authors"] = df["authors"].str.replace(r"^[,\s]+", "", regex=True)

        logger.info(f"Cleaned train data successfully: shape={df.shape}")
        return df


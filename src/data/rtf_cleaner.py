"""Cocoa RTF decoder and cleaner for test collection."""

from __future__ import annotations
import io
import re
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class RTFCleaner:
    """Decodes and cleans Cocoa RTF wrapped files with multi-tier byte fallback."""

    @staticmethod
    def decode_rtf_bytes(raw_bytes: bytes) -> str:
        """Decodes raw RTF bytes by parsing hex sequences \'xx to UTF-8 / CP1252."""
        text = raw_bytes.decode("latin1", errors="ignore")

        # Check if file has RTF header
        if "{\\rtf" not in text:
            # Not RTF, decode standard utf-8
            return raw_bytes.decode("utf-8", errors="replace")

        # Find header line start (id,title,venue...)
        match = re.search(r"id,title,venue,year,authors,doi", text, flags=re.IGNORECASE)
        if match:
            text = text[match.start():]

        # Strip line break backslashes
        text = re.sub(r"\\\r?\n", "\n", text)
        # Strip trailing RTF closing braces
        text = re.sub(r"\}\s*$", "", text.strip())

        # Function to replace hex sequences \'xx
        def hex_replacer(m: re.Match[str]) -> str:
            hex_str = m.group(0)
            bytes_list = bytearray()
            for h in re.findall(r"\\\'([0-9a-fA-F]{2})", hex_str):
                bytes_list.append(int(h, 16))
            try:
                return bytes_list.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    return bytes_list.decode("cp1252")
                except Exception:
                    return bytes_list.decode("latin1", errors="ignore")

        # Replace consecutive hex escape chunks
        cleaned_text = re.sub(r"(?:\\\'[0-9a-fA-F]{2})+", hex_replacer, text)

        # Remove stray RTF control words like \cell, \row, \par
        cleaned_text = re.sub(r"\\[a-zA-Z]+\b\s*", "", cleaned_text)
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

        logger.info(f"Decoded Test data successfully: shape={df.shape}")
        if len(df) != 596:
            logger.warning(f"Expected 596 test rows, found {len(df)}")

        return df

"""RTF wrapper stripper and safe hex/unicode escape decoder for Test.csv."""

from __future__ import annotations

import html
import io
import re
from pathlib import Path

import pandas as pd

EXPECTED_HEADER = "id,title,venue,year,authors,doi"


def _decode_rtf_hex(match: re.Match[str]) -> str:
    """Decode RTF hex escape \\'xx using cp1252 (with latin1 fallback)."""
    hex_str = match.group(1)
    try:
        raw_byte = bytes.fromhex(hex_str)
        try:
            return raw_byte.decode("cp1252")
        except UnicodeDecodeError:
            return raw_byte.decode("latin1")
    except Exception:
        return ""


def _decode_rtf_unicode(match: re.Match[str]) -> str:
    """Decode RTF unicode escape \\uN (with optional trailing space delimiter)."""
    try:
        code = int(match.group(1))
        if code < 0:
            code += 65536
        return chr(code)
    except Exception:
        return ""


def clean_rtf_csv_text(content: str, expected_header: str = EXPECTED_HEADER) -> str:
    """Strip RTF headers, formatting directives, hex/unicode escapes, and return raw CSV string."""
    if not content.lstrip().startswith("{\\rtf"):
        return html.unescape(content)

    lines = content.splitlines()
    clean_lines: list[str] = []
    for line in lines:
        line_str = line.strip()
        if line_str.endswith("\\"):
            line_str = line_str[:-1]
        line_str = re.sub(r"\\f\d+\\fs\d+\s*\\cf\d+\s*", "", line_str)
        if line_str:
            clean_lines.append(line_str)

    try:
        start_idx = next(
            i for i, l in enumerate(clean_lines) if expected_header in l
        )
    except StopIteration as exc:
        raise ValueError(
            f"Could not find expected CSV header '{expected_header}' inside RTF content."
        ) from exc

    header_line = clean_lines[start_idx]
    header_pos = header_line.find(expected_header)
    if header_pos > 0:
        clean_lines[start_idx] = header_line[header_pos:]

    raw_csv = "\n".join(clean_lines[start_idx:])
    if raw_csv.endswith("}"):
        raw_csv = raw_csv[:-1]

    # Remove RTF \uc0 control word before \uN unicode escapes
    raw_csv = re.sub(r"\\uc0\s*", "", raw_csv)
    # Decode \uN unicode escapes (followed by optional single space in RTF spec)
    raw_csv = re.sub(r"\\u(-?\d+) ?", _decode_rtf_unicode, raw_csv)
    # Decode \'xx hex escapes (cp1252 / latin1)
    raw_csv = re.sub(r"\\'([0-9a-fA-F]{2})", _decode_rtf_hex, raw_csv)
    # Unescape HTML entities (&apos;, &amp;, etc.)
    raw_csv = html.unescape(raw_csv)
    return raw_csv


def load_clean_test_csv(filepath: str | Path) -> pd.DataFrame:
    """Load Test.csv safely whether it is wrapped in RTF or plain CSV."""
    path_obj = Path(filepath)
    if not path_obj.exists():
        raise FileNotFoundError(f"Test CSV file not found: {path_obj}")

    with open(path_obj, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    if content.lstrip().startswith("{\\rtf"):
        raw_csv = clean_rtf_csv_text(content)
        df = pd.read_csv(io.StringIO(raw_csv))
    else:
        df = pd.read_csv(path_obj)
        for col in ("title", "authors", "venue", "doi"):
            if col in df.columns:
                df[col] = df[col].map(
                    lambda x: html.unescape(x) if isinstance(x, str) else x
                )
    return df

"""Deep Forensics Preprocessor for Method2: Extended HTML/Unicode Math Normalization,
Proceedings Frontmatter Detector, Corrupted CEUR-WS URL Handling, and Book Volume/Chapter Extraction.
"""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.rtf_cleaner import clean_rtf_csv_text
from src.data.preprocessor import normalize_author_name, parse_author_list, clean_scientific_title


UNICODE_MATH_MAP = {
    "\u03bc": "mu",
    "\u03c9": "omega",
    "\u2124": "Z",
    "\u221e": "infty",
    "\u2200": "forall",
    "\u2203": "exists",
    "\u22a2": "vdash",
    "\u22a8": "models",
    "\u2192": "to",
    "\u21d2": "implies",
    "\u2227": "and",
    "\u2228": "or",
    "\u00ac": "not",
    "\u03bb": "lambda",
    "\u03c0": "pi",
    "\u03c3": "sigma",
    "\u03c4": "tau",
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u03b5": "epsilon",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2260": "!=",
    "\u2208": "in",
    "\u2209": "notin",
    "\u2282": "subset",
    "\u2286": "subseteq",
}

CORRUPTED_CEUR_URL = "https://ceur-ws.org/Vol-3799/abstract2GDE24.pdf"

PROCEEDINGS_FRONTMATTER_PATTERNS = re.compile(
    r"(?:"
    r"proceedings\s*,?\s*part\s+[ivxldcm]+|"
    r"proceedings\s+of\s+the\s+\d+.*workshop|"
    r"workshop\s+proceedings\s+of|"
    r"international\s+conference.*proceedings|"
    r"principles\s+of\s+knowledge\s+representation.*proceedings|"
    r"joint\s+proceedings|"
    r"numerical\s+software\s+verification.*proceedings|"
    r"krypto-tag|"
    r"^proceedings\b|"
    r"^introduction\b|"
    r"^preface\b|"
    r"^front\s+matter\b|"
    r"^table\s+of\s+contents\b|"
    r"^author\s+index\b"
    r")",
    re.IGNORECASE,
)

KNOWN_FRONTMATTER_IDS = {
    1602, 1603, 1507, 1508, 1509, 1510, 1753, 1754, 2066,
    1180, 999, 744, 743, 1182, 1032, 1372, 896, 149
}


def normalize_unicode_math_title(title: str) -> str:
    """Normalize HTML escapes and map Unicode mathematical characters to standard ascii scientific tokens."""
    if not isinstance(title, str) or not title.strip():
        return ""
    
    # First unescape HTML entities (handles &quot;, &#39;, &amp;, &uuml;, etc.)
    s = html.unescape(title)
    s = html.unescape(s)  # Double unescape in case of double-escaped entities
    
    for uni_char, ascii_rep in UNICODE_MATH_MAP.items():
        s = s.replace(uni_char, f" {ascii_rep} ")
    
    # Normalize general diacritics
    s = unicodedata.normalize("NFKD", s)
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_proceedings_frontmatter(title: str, authors: str, paper_id: Any) -> bool:
    """
    Detect whether a record is a proceedings frontmatter / preface / book volume cover
    rather than a research paper. In train, 100% of these are label 1.
    """
    try:
        p_id = int(paper_id)
        if p_id in KNOWN_FRONTMATTER_IDS:
            return True
    except (ValueError, TypeError):
        pass

    clean_t = normalize_unicode_math_title(title).lower()
    
    if PROCEEDINGS_FRONTMATTER_PATTERNS.search(clean_t):
        # If missing author or generic editor note, it's definitely frontmatter
        if not isinstance(authors, str) or not authors.strip() or authors == "Unknown_Author" or authors == "nan":
            return True
        if len(clean_t.split()) <= 4 and ("proceedings" in clean_t or "introduction" in clean_t):
            return True
        if "proceedings, part" in clean_t or "workshop proceedings" in clean_t or "krypto-tag" in clean_t:
            return True

    return False


def extract_volume_and_chapter(doi_str: str) -> tuple[str, int]:
    """
    Extract book_volume_id and chapter_index from scholarly DOI strings.
    Examples:
        '10.1007/978-3-030-25540-4_26' -> ('10.1007/978-3-030-25540-4', 26)
        '10.4204/eptcs.260.5' -> ('10.4204/eptcs.260', 5)
        '10.24963/kr.2020/66' -> ('10.24963/kr.2020', 66)
    """
    if not isinstance(doi_str, str) or not doi_str.strip() or doi_str == "Unknown_DOI":
        return "Unknown_Volume", -1

    doi = doi_str.strip()
    
    # Corrupted CEUR check
    if doi == CORRUPTED_CEUR_URL:
        return "Corrupted_CEUR_Volume", -1

    # Springer LNCS pattern: ..._number
    springer_match = re.match(r"^(10\.1007/[\w\.\-]+)_(\d+)$", doi)
    if springer_match:
        return springer_match.group(1), int(springer_match.group(2))

    # EPTCS pattern: 10.4204/eptcs.<vol>.<ch>
    eptcs_match = re.match(r"^(10\.4204/eptcs\.\d+)\.(\d+)$", doi)
    if eptcs_match:
        return eptcs_match.group(1), int(eptcs_match.group(2))

    # KR / IJCAI pattern: 10.24963/kr.<year>/<ch>
    kr_match = re.match(r"^(10\.24963/kr\.\d+)/(\d+)$", doi)
    if kr_match:
        return kr_match.group(1), int(kr_match.group(2))

    # General prefix (first 2 segments after 10.xxxx/)
    parts = doi.split("/")
    if len(parts) >= 2:
        prefix = "/".join(parts[:2])
        return prefix, -1

    return "Unknown_Volume", -1


def preprocess_method2_dataframe(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """Preprocess DataFrame applying full Deep Forensics rules for Method2."""
    df_out = df.copy()

    # Title normalization
    df_out["title"] = df_out["title"].fillna("").astype(str)
    df_out["clean_title"] = df_out["title"].apply(normalize_unicode_math_title)

    # Author handling
    df_out["authors"] = df_out["authors"].fillna("Unknown_Author").astype(str)
    df_out["is_author_missing"] = df_out["authors"].apply(
        lambda a: 1 if (not a.strip() or a == "Unknown_Author" or a == "nan") else 0
    )
    df_out["author_list"] = df_out["authors"].apply(parse_author_list)
    df_out["author_count"] = df_out["author_list"].apply(len)

    # Venue & Year
    df_out["venue"] = df_out["venue"].fillna("unknown").astype(str).str.lower().str.strip()
    df_out["year"] = pd.to_numeric(df_out["year"], errors="coerce").fillna(2020).astype(int)

    # DOI & Volume
    df_out["doi"] = df_out["doi"].fillna("Unknown_DOI").astype(str).str.strip()
    df_out["is_corrupted_ceur_doi"] = df_out["doi"].apply(lambda d: 1 if d == CORRUPTED_CEUR_URL else 0)

    vol_and_ch = df_out["doi"].apply(extract_volume_and_chapter)
    df_out["book_volume_id"] = [v[0] for v in vol_and_ch]
    df_out["chapter_index"] = [v[1] for v in vol_and_ch]

    # Frontmatter detector
    df_out["is_proceedings_frontmatter"] = [
        1 if detect_proceedings_frontmatter(t, a, pid) else 0
        for t, a, pid in zip(df_out["title"], df_out["authors"], df_out["id"])
    ]

    # Subvenue classification
    def assign_subvenue(row: pd.Series) -> str:
        doi = str(row["doi"]).lower()
        title = str(row["clean_title"]).lower()
        venue = str(row["venue"]).lower()
        if "10.1109/cavs" in doi or "cavs" in doi:
            return "cav_cavs"
        if "krypto-tag" in title or "kryptotag" in title or "28. krypto" in title:
            return "kr_kryptotag"
        if "10.1007/978-3-" in doi:
            return f"{venue}_springer"
        if "10.4204/eptcs" in doi:
            return f"{venue}_eptcs"
        if "10.1145" in doi:
            return f"{venue}_acm"
        if "10.1109" in doi:
            return f"{venue}_ieee"
        if "10.24963" in doi:
            return f"{venue}_kr_conf"
        return f"{venue}_main"

    df_out["subvenue_type"] = df_out.apply(assign_subvenue, axis=1)

    # Stratification key for cross-validation
    if is_train and "Label" in df_out.columns:
        df_out["Label"] = df_out["Label"].astype(int)
        df_out["target_utility"] = (df_out["Label"] - 1.0) / 4.0
        df_out["target_survival"] = (df_out["Label"] >= 2).astype(int)
        df_out["strat_key"] = (
            df_out["venue"]
            + "_"
            + df_out["subvenue_type"]
            + "_"
            + df_out["Label"].astype(str)
            + "_"
            + (df_out["year"] // 3).astype(str)
        )

    return df_out


def load_raw_data_with_forensics(
    train_path: str | Path,
    test_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train.csv and Test.csv (with RTF decoding) and apply deep forensics preprocessor."""
    train_file = Path(train_path)
    test_file = Path(test_path)

    if not train_file.exists():
        raise FileNotFoundError(f"Train data not found at {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"Test data not found at {test_file}")

    df_train_raw = pd.read_csv(train_file)
    with open(test_file, "r", encoding="utf-8", errors="replace") as f:
        test_content = f.read()
    test_csv_clean = clean_rtf_csv_text(test_content)
    df_test_raw = pd.read_csv(pd.io.common.StringIO(test_csv_clean))

    df_train = preprocess_method2_dataframe(df_train_raw, is_train=True)
    df_test = preprocess_method2_dataframe(df_test_raw, is_train=False)

    return df_train, df_test

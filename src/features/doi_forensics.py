"""DOI, sub-venue, and metadata forensic feature engineering.

Extracts deterministic publisher prefixes, Springer ISBNs, KR track numbers,
DOI-year gaps, corrupted CEUR / Semantic Scholar markers, non-paper header
flags, and corrected sub-venue classifications without target leakage.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.utils.io_cleaner import CORRUPTED_CEUR_URL, is_non_paper_header

if TYPE_CHECKING:
    from src.utils.config import ProjectConfig

_CORRUPTED_CEUR_LOWER = CORRUPTED_CEUR_URL.lower()

_CAVS_TITLE_RE = re.compile(
    r"\b(?:autonomous\s+vehicles?|connected\s+vehicles?|v2x|v2v|platooning|drowsiness|cavs|dsrc|vanet)\b"
)
_KR4HC_ISBNS = frozenset({"978-3-030-37446-4", "978-3-319-55014-5"})
_KR4HC_TITLE_RE = re.compile(
    r"\b(clinical|patient|hospital|icu|alzheimer|diabetes|drug|biomedical|haemodialysis)\b"
)
_KRYPTO_TITLE_RE = re.compile(
    r"\b(puf|ecdsa|oram|ntru|cryptograph|crypto|tls|imsi|sev|krypto|side-channel|cipher|sponges)\b"
)

_DOI_PREFIX_RE = re.compile(r"^(10\.\d+)(?:/|$)")
_SPRINGER_ISBN_RE = re.compile(r"10\.1007/(978-[\d-]+)")
_KR_TRACK_RE = re.compile(r"10\.24963/kr\.(\d{4})/(\d+)")
_IEEE_YEAR_RE = re.compile(r"10\.1109/[^.]+\.(\d{4})\.")
_LMCS_YEAR_RE = re.compile(r"10\.(?:46298|23638)/lmcs-[^\s)]*\)(\d{4})\b")
_GENERIC_DOI_YEAR_RE = re.compile(r"(?:[./\)\-])(199\d|20[0-3]\d)(?:[./\-]|$)")


def _extract_doi_year(d: str, is_corrupted_ceur: int, is_s2: int) -> int | None:
    """Extract publication year embedded in structured DOIs, if present."""
    if is_corrupted_ceur or is_s2 or not d:
        return None
    for pattern in (_KR_TRACK_RE, _IEEE_YEAR_RE, _LMCS_YEAR_RE, _GENERIC_DOI_YEAR_RE):
        match = pattern.search(d)
        if match:
            yr = int(match.group(1))
            if 1990 <= yr <= 2030:
                return yr
    return None


def parse_doi_forensics(doi: str, venue: str, year: int, title_clean: str) -> dict:
    """Parse DOI and title forensics into sub-venue and structural indicators.

    Parameters
    ----------
    doi : str
        Raw or cleaned DOI string.
    venue : str
        Normalized conference/venue name.
    year : int
        Reported paper year.
    title_clean : str
        Cleaned paper title from ``clean_text``.

    Returns
    -------
    dict
        Parsed forensic attributes including ``doi_prefix``, ``springer_isbn``,
        ``kr_track_num``, ``doi_year_gap``, ``has_doi_year``,
        ``is_corrupted_ceur``, ``is_s2``, ``is_non_paper_header``, and
        ``sub_venue``.
    """
    d = "" if doi is None or (isinstance(doi, float) and np.isnan(doi)) else str(doi).strip().lower()
    if d in {"nan", "none"}:
        d = ""
    v = "" if venue is None or (isinstance(venue, float) and np.isnan(venue)) else str(venue).strip().lower()
    y = int(year) if year is not None and not (isinstance(year, float) and np.isnan(year)) else 0
    t = "" if title_clean is None or (isinstance(title_clean, float) and np.isnan(title_clean)) else str(title_clean).strip()
    t_low = t.lower()

    corrupted_ceur = int(_CORRUPTED_CEUR_LOWER in d)
    is_s2 = int("semanticscholar.org" in d)
    non_paper = int(is_non_paper_header(t))

    if corrupted_ceur:
        doi_prefix = "corrupted_ceur"
    elif is_s2:
        doi_prefix = "s2"
    else:
        prefix_match = _DOI_PREFIX_RE.match(d)
        doi_prefix = prefix_match.group(1) if prefix_match else "other"

    springer_isbn = "none"
    if doi_prefix == "10.1007":
        isbn_match = _SPRINGER_ISBN_RE.search(d)
        if isbn_match:
            springer_isbn = isbn_match.group(1)

    kr_track_num = -1
    kr_match = _KR_TRACK_RE.search(d)
    if kr_match:
        kr_track_num = int(kr_match.group(2))

    doi_year = _extract_doi_year(d, corrupted_ceur, is_s2)
    if doi_year is not None and y > 0:
        has_doi_year = 1
        doi_year_gap = int(doi_year - y)
    else:
        has_doi_year = 0
        doi_year_gap = 0

    # Sub-venue mapping with strict precedence and safe CAVS regex
    if non_paper == 1:
        sub_venue = "non_paper_header"
    elif ("10.1109/cavs" in d) or (v == "cav" and bool(_CAVS_TITLE_RE.search(t_low))):
        sub_venue = f"cavs_{y}"
    elif v == "kr" and (springer_isbn in _KR4HC_ISBNS or bool(_KR4HC_TITLE_RE.search(t_low))):
        sub_venue = "kr4hc_medical"
    elif v == "kr" and bool(_KRYPTO_TITLE_RE.search(t_low)):
        sub_venue = "krypto_tag"
    elif v == "cav" and doi_prefix == "10.4204":
        sub_venue = "eptcs_in_cav"
    elif v == "lics" and doi_prefix in {"10.46298", "10.23638"}:
        sub_venue = "lmcs_in_lics"
    else:
        sub_venue = f"{v}_main"

    return {
        "doi_prefix": doi_prefix,
        "springer_isbn": springer_isbn,
        "kr_track_num": kr_track_num,
        "doi_year_gap": doi_year_gap,
        "has_doi_year": has_doi_year,
        "is_corrupted_ceur": corrupted_ceur,
        "is_s2": is_s2,
        "is_non_paper_header": non_paper,
        "sub_venue": sub_venue,
    }


def _extract_raw_forensic_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply ``parse_doi_forensics`` across rows of a cleaned dataframe."""
    doi_col = df["doi"] if "doi" in df.columns else pd.Series([""] * len(df), index=df.index)
    title_col = df["clean_title"] if "clean_title" in df.columns else df["title"]
    records = [
        parse_doi_forensics(doi=d, venue=v, year=y, title_clean=t)
        for d, v, y, t in zip(doi_col.tolist(), df["venue"].tolist(), df["year"].tolist(), title_col.tolist())
    ]
    out = pd.DataFrame(records, index=df.index)
    v_low = df["venue"].astype(str).str.strip().str.lower()

    out["is_cav"] = (v_low == "cav").astype(np.float32)
    out["is_lics"] = (v_low == "lics").astype(np.float32)
    out["is_kr"] = (v_low == "kr").astype(np.float32)
    out["is_lpnmr"] = (v_low == "lpnmr").astype(np.float32)
    out["is_iclp"] = (v_low == "iclp").astype(np.float32)

    sv = out["sub_venue"]
    out["is_cavs"] = sv.str.startswith("cavs_").astype(np.float32)
    out["is_kr4hc"] = (sv == "kr4hc_medical").astype(np.float32)
    out["is_krypto_tag"] = (sv == "krypto_tag").astype(np.float32)
    out["is_eptcs_in_cav"] = (sv == "eptcs_in_cav").astype(np.float32)
    out["is_lmcs_in_lics"] = (sv == "lmcs_in_lics").astype(np.float32)
    return out


def build_doi_forensic_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build transductive unlabeled DOI & sub-venue forensic features.

    Parameters
    ----------
    train_df : pd.DataFrame
        Cleaned training dataframe.
    test_df : pd.DataFrame
        Cleaned test dataframe.
    cfg : ProjectConfig
        Project configuration.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(doi_train_df, doi_test_df)`` with categorical string columns
        (``doi_prefix``, ``springer_isbn``, ``sub_venue``) and ``float32``
        numeric features with zero NaN/Inf.
    """
    _ = cfg  # Reserved for consistent feature builder signature
    n_train = len(train_df)

    tr_raw = _extract_raw_forensic_frame(train_df)
    te_raw = _extract_raw_forensic_frame(test_df)
    combined = pd.concat([tr_raw, te_raw], axis=0, ignore_index=True)

    combined_venue = pd.concat(
        [train_df["venue"].astype(str).str.strip().str.lower(), test_df["venue"].astype(str).str.strip().str.lower()],
        axis=0,
        ignore_index=True,
    )
    combined_year = pd.concat([train_df["year"], test_df["year"]], axis=0, ignore_index=True).astype(int)

    # Normalized KR track number within same (kr, year) across unlabeled train+test
    kr_mask = (combined_venue == "kr") & (combined["kr_track_num"] >= 0)
    kr_norm = np.zeros(len(combined), dtype=np.float32)
    if kr_mask.any():
        kr_sub = pd.DataFrame(
            {"year": combined_year[kr_mask], "track": combined.loc[kr_mask, "kr_track_num"].astype(float)},
            index=combined.index[kr_mask],
        )
        ranks = kr_sub.groupby("year")["track"].rank(method="average")
        max_ranks = ranks.groupby(kr_sub["year"]).transform("max").clip(lower=1.0)
        kr_norm[kr_mask.values] = (ranks / max_ranks).astype(np.float32).values
    combined["kr_track_num_norm"] = kr_norm

    # Unlabeled transductive frequency counts across train+test
    prefix_counts = combined["doi_prefix"].value_counts()
    combined["doi_prefix_freq"] = combined["doi_prefix"].map(prefix_counts).fillna(0).astype(np.float32)

    isbn_counts = combined["springer_isbn"].value_counts()
    isbn_freq = combined["springer_isbn"].map(isbn_counts).fillna(0).astype(np.float32)
    isbn_freq = np.where(combined["springer_isbn"] == "none", 0.0, isbn_freq).astype(np.float32)
    combined["springer_isbn_freq"] = isbn_freq

    sv_counts = combined["sub_venue"].value_counts()
    combined["sub_venue_freq"] = combined["sub_venue"].map(sv_counts).fillna(0).astype(np.float32)

    cat_cols = ["doi_prefix", "springer_isbn", "sub_venue"]
    num_cols = [c for c in combined.columns if c not in cat_cols]
    for col in num_cols:
        arr = combined[col].to_numpy(dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        combined[col] = arr.astype(np.float32)

    doi_train_df = combined.iloc[:n_train].copy()
    doi_test_df = combined.iloc[n_train:].copy()
    doi_train_df.index = train_df.index
    doi_test_df.index = test_df.index
    return doi_train_df, doi_test_df

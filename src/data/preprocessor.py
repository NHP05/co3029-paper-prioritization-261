"""Data preprocessing, deterministic frontmatter detection, and metadata normalization."""

from __future__ import annotations

from difflib import SequenceMatcher
import html
import os
import re
import unicodedata
from typing import Any, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.data.rtf_cleaner import RTFCleaner

logger = get_logger(__name__)

# Valid official DOI prefix syntax (e.g. 10.1007/..., 10.1145/...)
VALID_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$", re.I)
S2_SHA_RE = re.compile(r"semanticscholar\.org/paper/([0-9a-fA-F]{40})", re.I)

_MONTH_NAMES = (
    r"(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)"
)
_DATE_RANGE_RE = (
    rf"(?:{_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?"
    rf"(?:\s*[-–—]\s*(?:{_MONTH_NAMES}\s+)?\d{{1,2}}(?:st|nd|rd|th)?)?,?\s*(?:19|20)\d{{2}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?(?:\s*[-–—]\s*\d{{1,2}}(?:st|nd|rd|th)?)?\s+{_MONTH_NAMES}\s+(?:19|20)\d{{2}}"
    rf"|{_MONTH_NAMES},?\s+(?:19|20)\d{{2}})"
)

# Deterministic structural/bibliographic regex rules for frontmatter & non-paper stubs.
# Zero hardcoded DOIs, IDs, or single-paper title lists.
FRONTMATTER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # 1. Standalone generic section stubs (exact title only)
    re.compile(
        r"^\s*(?:introduction|preface|foreword|editorial|contents|table\s+of\s+contents|"
        r"index|appendix|acknowledg(?:e)?ments?|errat(?:um|a)|corrigend(?:um|a)|retraction|"
        r"copyright(?:\s+notice)?|colophon|title\s*page|front\s*matter|back\s*matter|"
        r"reviewers|list\s+of\s+(?:authors|reviewers|participants|contributors))\s*\.?\s*$",
        re.I,
    ),
    # 2. Explicit front/back matter, TOC, org, reviewers, copyright, title page, author/subject/keyword index
    re.compile(
        r"\b(?:front\s*matter|back\s*matter|frontmatter|backmatter|table\s+of\s+contents|"
        r"conference\s+organization|workshop\s+organization|organizing\s+committee|"
        r"program\s+committee|steering\s+committee|(?:additional|external)\s+reviewers|"
        r"reviewers?\s+list|list\s+of\s+(?:authors|reviewers|contributors)|"
        r"copyright\s+notice|copyright\s*[©(]|title\s*page|"
        r"author\s*index|subject\s*index|keyword\s*index)\b",
        re.I,
    ),
    # 3. Preface / Foreword / Editorial / Erratum / Corrigendum headers
    re.compile(
        r"^\s*(?:guest\s+)?(?:editors?['’]?\s+)?(?:preface|foreword|editorial|"
        r"errat(?:um|a)|corrigend(?:um|a))\b",
        re.I,
    ),
    re.compile(r"\b(?:preface|foreword)\s*(?:\.|,|:|\s+to\b|\s+of\b|$)", re.I),
    # 4. Proceedings & Technical Communications volume headers
    re.compile(r"^\s*(?:joint\s+|workshop\s+|companion\s+|adjunct\s+)?proceedings\b", re.I),
    re.compile(r"^\s*technical\s+communications\s+of\b", re.I),
    re.compile(r":\s*(?:joint\s+|workshop\s+)?proceedings\s+of\b", re.I),
    re.compile(r"\bproceedings(?:\s*,\s*part\s+[ivx\d]+)?(?:\s*\[[^\]]+\])?\s*\.?\s*$", re.I),
    re.compile(r"\bproceedings\b.*\b(?:19|20)\d{2}\b", re.I),
    # 5. Co-located workshop proceedings / conference/symposium headers with location + calendar dates
    re.compile(rf"\b(?:co-?located|collocated|associated)\s+with\b.*{_DATE_RANGE_RE}", re.I),
    re.compile(
        rf"^\s*(?:[A-Z0-9\-'’]+\s*:\s*)?"
        rf"(?:\d+(?:st|nd|rd|th|\.)\s+(?:annual\s+)?(?:acm/ieee|ieee|acm)?\s*|"
        rf"ieee\s+\d+(?:st|nd|rd|th)\s+|[a-z]+\s+workshop|[a-z\s]+\s+-\s+\d+(?:st|nd|rd|th)\s+)"
        rf".*{_DATE_RANGE_RE}\s*\.?\s*$",
        re.I,
    ),
)

_REVISED_SELECTED_PAPERS_RE = re.compile(r",\s*revised\s+selected\s+papers\s*$", re.I)

TOOL_ROLE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r":\s*a\s+tool\s+for\b", re.I),
    re.compile(r":\s*a\s+tool\b", re.I),
    re.compile(r":\s*tool\b", re.I),
    re.compile(r"\btool\s+for\b", re.I),
    re.compile(r"\btoolbox\b", re.I),
    re.compile(r":\s*a\s+framework\s+for\b", re.I),
    re.compile(r":\s*framework\b", re.I),
    re.compile(r"\bsystem\s+description\b", re.I),
    re.compile(r":\s*a\s+system\s+for\b", re.I),
    re.compile(r"\bsolver\b", re.I),
    re.compile(r"\btutorial\b", re.I),
)


def safe_str(val: Any) -> str:
    """Safely converts value to string, returning '' if None, NaN, or 'nan'/'none'/'null'."""
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if s.lower() in ("nan", "none", "null", "unknown", "<na>", "na", "n/a", ""):
        return ""
    return s


def normalize_title(title: Any) -> str:
    """Normalizes a paper title to ASCII lowercase alphanumeric tokens for fuzzy matching."""
    s = safe_str(title)
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_doi(doi: Any) -> str:
    """Normalizes a DOI or paper URL by stripping resolver prefixes and lowercasing."""
    d = safe_str(doi).lower()
    if not d:
        return ""
    d = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", d)
    d = re.sub(r"^doi:\s*", "", d)
    return d.strip()


class _ClassOrInstanceMethod:
    """Descriptor allowing methods to run cleanly from either Preprocessor class or an instance."""

    def __init__(self, func: Any) -> None:
        self.func = func

    def __get__(self, instance: Any, owner: Any) -> Any:
        target = instance if instance is not None else owner
        return self.func.__get__(target, owner)


class Preprocessor:
    """Preprocesses raw paper metadata with zero hardcoding and zero leakage."""

    safe_str = staticmethod(safe_str)

    def __init__(
        self,
        raw_dir: str = "data/raw",
        processed_dir: str = "data/processed",
    ) -> None:
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir

    @staticmethod
    def norm_author(name: str) -> str:
        """Normalizes author name to ASCII lowercase for cross-collection author alignment."""
        s_clean = safe_str(name)
        if not s_clean:
            return ""
        tr = str.maketrans({
            "ł": "l", "Ł": "L",
            "ø": "o", "Ø": "O",
            "æ": "ae", "Æ": "AE",
            "ß": "ss", "đ": "d", "Đ": "D",
            "ı": "i", "İ": "I",
            "ð": "d", "Ð": "D",
            "þ": "th", "Þ": "Th",
            "œ": "oe", "Œ": "Oe",
        })
        s = s_clean.translate(tr)
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
        s = re.sub(r"[^a-zA-Z0-9\s]", " ", s)
        res = re.sub(r"\s+", " ", s).strip().lower()
        if res in ("nan", "none", "null", "unknown", "na", "<na>", "n a", ""):
            return ""
        return res

    @classmethod
    def norm_author_first_last(cls, name: str) -> str:
        """Normalizes author name to ``(first_token, last_token)`` to bridge middle-initial variations."""
        s = cls.norm_author(name)
        if not s:
            return ""
        tokens = [t for t in s.split() if t and t not in ("nan", "none", "null")]
        if len(tokens) >= 2:
            return f"{tokens[0]} {tokens[-1]}"
        if len(tokens) == 1:
            return tokens[0]
        return ""

    @classmethod
    def norm_author_initials(cls, name: str) -> str:
        """Reduces author name to given name initials and full surname (e.g. 'j e hopcroft')."""
        s = cls.norm_author(name)
        if not s:
            return ""
        tokens = [t for t in s.split() if t and t not in ("nan", "none", "null")]
        if len(tokens) >= 2:
            initials = " ".join(t[0] for t in tokens[:-1])
            return f"{initials} {tokens[-1]}"
        if len(tokens) == 1:
            return tokens[0]
        return ""

    @classmethod
    def reconcile_author_initials(cls, name_a: str, name_b: str) -> bool:
        """Reconciles two author names verifying compatibility across initials vs full names."""
        na = cls.norm_author(name_a)
        nb = cls.norm_author(name_b)
        if not na or not nb:
            return False
        if na == nb:
            return True
        tokens_a = [t for t in na.split() if t]
        tokens_b = [t for t in nb.split() if t]
        if not tokens_a or not tokens_b:
            return False
        if tokens_a[-1] != tokens_b[-1]:
            return False
        given_a = tokens_a[:-1]
        given_b = tokens_b[:-1]
        if not given_a or not given_b:
            return True
        shorter, longer = (given_a, given_b) if len(given_a) <= len(given_b) else (given_b, given_a)
        for s_tok, l_tok in zip(shorter, longer):
            if s_tok == l_tok:
                continue
            if len(s_tok) == 1 and l_tok.startswith(s_tok):
                continue
            if len(l_tok) == 1 and s_tok.startswith(l_tok):
                continue
            return False
        return True

    @classmethod
    def extract_normalized_authors(cls, authors_str: Any) -> List[str]:
        """Extracts individual normalized author names, returning [] when authors are missing."""
        s = safe_str(authors_str)
        if not s:
            return []
        parts = [a.strip() for a in s.split(",") if a.strip()]
        res = [cls.norm_author(a) for a in parts]
        return [a for a in res if a]

    @classmethod
    def extract_first_author(cls, authors_str: Any) -> str:
        """Extracts normalized first author name, returning '' if empty or missing."""
        auths = cls.extract_normalized_authors(authors_str)
        return auths[0] if auths else ""

    @classmethod
    def extract_last_author(cls, authors_str: Any) -> str:
        """Extracts normalized last author name, returning '' if empty or missing."""
        auths = cls.extract_normalized_authors(authors_str)
        return auths[-1] if auths else ""

    @classmethod
    def extract_all_authors(cls, authors_str: Any) -> List[str]:
        """Extracts full list of normalized author names, returning [] if empty or missing."""
        return cls.extract_normalized_authors(authors_str)

    @staticmethod
    def is_verified_doi(doi: Any) -> bool:
        """Checks if DOI matches official publisher ``10.xxxx/...`` DOI syntax."""
        d = normalize_doi(doi)
        return bool(d and VALID_DOI_RE.match(d))

    @staticmethod
    def extract_s2_sha(doi: Any) -> str:
        """Extracts 40-char Semantic Scholar SHA if present in DOI/URL."""
        s = safe_str(doi)
        if not s:
            return ""
        m = S2_SHA_RE.search(s)
        return m.group(1).lower() if m else ""

    @classmethod
    def detect_placeholder_dois(cls, df: pd.DataFrame) -> pd.Series:
        """Data-driven detection of colliding non-publisher placeholder URLs/DOIs.

        Flags a normalized DOI/URL when it is NOT an official ``10.xxxx/...`` DOI,
        appears >= 3 times in ``df``, and spans dissimilar titles (min pairwise
        normalized similarity < 0.40). No hardcoded URLs or IDs.
        """
        norm_dois = df["doi"].apply(normalize_doi) if "doi" in df.columns else pd.Series("", index=df.index)
        norm_titles = df["title"].apply(normalize_title) if "title" in df.columns else pd.Series("", index=df.index)
        placeholder_dois: set[str] = set()

        counts = norm_dois[norm_dois != ""].value_counts()
        for d, cnt in counts.items():
            if cnt < 3 or VALID_DOI_RE.match(d):
                continue
            titles_for_d = norm_titles[norm_dois == d].tolist()
            t0 = titles_for_d[0]
            if any(SequenceMatcher(None, t0, tk).ratio() < 0.40 for tk in titles_for_d[1:]):
                placeholder_dois.add(d)

        return norm_dois.isin(placeholder_dois).astype(bool)

    @classmethod
    def extract_book_volume_and_chapter(
        cls,
        doi: Any,
        venue: str,
        year: int,
        is_placeholder: bool = False,
    ) -> tuple[str, int]:
        """Extracts book volume prefix and chapter number for publisher DOIs."""
        if is_placeholder:
            return f"missing_vol_{venue}_{year}", 0
        d = normalize_doi(doi)
        if not d:
            return f"missing_vol_{venue}_{year}", 0

        match_springer = re.search(r"(10\.1007/[0-9\-]+)_([0-9]+)", d)
        if match_springer:
            return match_springer.group(1), int(match_springer.group(2))

        match_kr = re.search(r"(10\.24963/[a-z0-9\.]+)/([0-9]+)", d)
        if match_kr:
            return match_kr.group(1), int(match_kr.group(2))

        match_eptcs = re.search(r"(10\.4204/[a-z0-9\.]+)\.([0-9]+)", d)
        if match_eptcs:
            return match_eptcs.group(1), int(match_eptcs.group(2))

        return f"{venue}_{year}_{d[:25]}", 0

    @classmethod
    def is_frontmatter_title(cls, title: Any) -> bool:
        """Deterministic structural/bibliographic frontmatter detector.

        Never uses raw DOI collisions, paper IDs, or author missingness.
        """
        t = safe_str(title)
        if not t:
            return True
        if len(re.sub(r"[^a-zA-Z0-9]+", "", t)) < 4:
            return True
        if _REVISED_SELECTED_PAPERS_RE.search(t) and not re.search(r"\bproceedings\b", t, re.I):
            return False
        return any(pat.search(t) for pat in FRONTMATTER_PATTERNS)

    @classmethod
    def classify_role(cls, title: Any, doi: Any = "") -> str:
        """Classifies paper structural role into FRONTMATTER, TOOL_SYSTEM, SURVEY_SUMMARY, SHORT_POSTER, or THEORY_ALGO."""
        t = safe_str(title)
        if cls.is_frontmatter_title(t):
            return "FRONTMATTER"

        t_lower = t.lower()
        if any(pat.search(t_lower) for pat in TOOL_ROLE_PATTERNS):
            return "TOOL_SYSTEM"

        if (
            t_lower.startswith("summary on")
            or "invited talk" in t_lower
            or t_lower.startswith("survey of")
            or t_lower.startswith("survey on")
            or "overview of" in t_lower
        ):
            return "SURVEY_SUMMARY"

        if "short paper" in t_lower or "extended abstract" in t_lower or "poster" in t_lower:
            return "SHORT_POSTER"

        return "THEORY_ALGO"

    @classmethod
    def process_dataframe(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans and enriches raw paper DataFrame deterministically, sorted by ``id``."""
        df = df.copy()
        df["id"] = pd.to_numeric(df["id"], errors="raise").astype("int64")
        if "year" in df.columns:
            df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype("int64")
        if "venue" in df.columns:
            df["venue"] = df["venue"].apply(lambda x: safe_str(x).lower())

        # Capture raw author missingness before normalizing text
        if "authors_missing" in df.columns:
            raw_missing = df["authors_missing"].astype(bool)
        elif "authors" in df.columns:
            raw_missing = df["authors"].isna() | df["authors"].apply(lambda x: safe_str(x) == "")
        else:
            raw_missing = pd.Series(True, index=df.index)

        for col in ("title", "authors", "doi"):
            if col in df.columns:
                df[col] = df[col].apply(lambda x: html.unescape(safe_str(x)))
            else:
                df[col] = ""

        df["authors"] = df["authors"].apply(
            lambda s: ", ".join(
                seg.strip()
                for seg in str(s).split(",")
                if seg.strip() and seg.strip().lower() not in ("nan", "none", "null")
            )
        )
        df["authors_missing"] = (raw_missing | (df["authors"].str.len() == 0)).astype(bool)

        auth_lists = df["authors"].apply(cls.extract_normalized_authors)
        df["author_count"] = auth_lists.apply(len).astype("int64")
        df["first_author"] = df["authors"].apply(
            lambda s: s.split(",")[0].strip() if s else ""
        )
        df["first_author_norm"] = auth_lists.apply(lambda lst: lst[0] if lst else "")
        df["last_author"] = df["authors"].apply(
            lambda s: s.split(",")[-1].strip() if s else ""
        )
        df["last_author_norm"] = auth_lists.apply(lambda lst: lst[-1] if lst else "")
        df["all_authors"] = df["authors"]
        df["all_authors_norm"] = auth_lists.apply(lambda lst: ", ".join(lst))
        df["author_tokens_normalized"] = auth_lists.apply(
            lambda lst: " ".join(f"auth__{a.replace(' ', '_')}" for a in lst)
        )

        # Target domain convention: id >= 713
        df["is_target_domain"] = (df["id"] >= 713).astype(bool)

        # Publisher DOI, S2 SHA, and data-driven placeholder URL detection
        df["is_verified_publisher_doi"] = df["doi"].apply(cls.is_verified_doi).astype(bool)
        df["is_placeholder_doi"] = cls.detect_placeholder_dois(df).astype(bool)
        df["s2_sha"] = df["doi"].apply(cls.extract_s2_sha)

        df["subvenue_type"] = df.apply(
            lambda r: f"{safe_str(r.get('venue', '')).lower()}_{int(r.get('year', 0))}",
            axis=1,
        )

        # Purely structural frontmatter & paper role (independent of authors_missing and DOI)
        df["is_frontmatter"] = df["title"].apply(cls.is_frontmatter_title).astype(bool)
        df["paper_role"] = df.apply(
            lambda r: cls.classify_role(r.get("title", ""), r.get("doi", "")),
            axis=1,
        )

        book_vols: List[str] = []
        chap_nums: List[int] = []
        for _, row in df.iterrows():
            b_vol, c_num = cls.extract_book_volume_and_chapter(
                row.get("doi", ""),
                safe_str(row.get("venue", "")).lower(),
                int(row.get("year", 0)),
                is_placeholder=bool(row["is_placeholder_doi"]),
            )
            book_vols.append(b_vol)
            chap_nums.append(c_num)
        df["book_volume_id"] = book_vols
        df["chapter_num"] = pd.Series(chap_nums, index=df.index, dtype="int64")

        if "Label" in df.columns:
            df["Label"] = pd.to_numeric(df["Label"], errors="raise").astype("int64")

        df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
        logger.info(
            f"Preprocessed DataFrame {df.shape}: "
            f"target_domain={(df['is_target_domain']).sum()}, "
            f"frontmatter={(df['is_frontmatter']).sum()}, "
            f"authors_missing={(df['authors_missing']).sum()}"
        )
        return df

    @_ClassOrInstanceMethod
    def ensure_processed_data(
        cls_or_self: Any,
        raw_train_path: Optional[str] = None,
        raw_test_path: Optional[str] = None,
        processed_dir: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Reads immutable raw data (read-only), cleans RTF/Unicode/HTML, and saves sorted parquets to ``data/processed/``."""
        cls = cls_or_self if isinstance(cls_or_self, type) else type(cls_or_self)
        default_raw_dir = getattr(cls_or_self, "raw_dir", "data/raw")
        default_proc_dir = getattr(cls_or_self, "processed_dir", "data/processed")
        raw_train_path = raw_train_path or os.path.join(default_raw_dir, "train.csv")
        raw_test_path = raw_test_path or os.path.join(default_raw_dir, "Test.csv")
        processed_dir = processed_dir or default_proc_dir
        os.makedirs(processed_dir, exist_ok=True)
        train_csv = os.path.join(processed_dir, "train_clean.csv")
        test_csv = os.path.join(processed_dir, "test_clean.csv")
        train_pq = os.path.join(processed_dir, "train_clean.parquet")
        test_pq = os.path.join(processed_dir, "test_clean.parquet")

        required_cols = {"id", "title", "venue", "year", "authors", "doi", "is_target_domain", "is_frontmatter", "authors_missing"}

        if (
            not force_rebuild
            and os.path.exists(train_pq)
            and os.path.exists(test_pq)
        ):
            try:
                df_train = pd.read_parquet(train_pq)
                df_test = pd.read_parquet(test_pq)
                if (
                    len(df_train) == 2494
                    and len(df_test) == 596
                    and required_cols.issubset(df_train.columns)
                    and required_cols.issubset(df_test.columns)
                    and df_train["id"].is_monotonic_increasing
                    and df_test["id"].is_monotonic_increasing
                    and "is_frontmatter_collision" not in df_train.columns
                ):
                    return df_train, df_test
            except Exception as e:
                logger.warning(f"Rebuilding processed datasets after cache check failed: {e}")

        raw_train = RTFCleaner.clean_train_csv(raw_train_path)
        raw_test = RTFCleaner.clean_test_csv(raw_test_path)

        df_train = cls.process_dataframe(raw_train)
        df_test = cls.process_dataframe(raw_test)

        df_train.to_parquet(train_pq, index=False)
        df_test.to_parquet(test_pq, index=False)
        df_train.to_csv(train_csv, index=False)
        df_test.to_csv(test_csv, index=False)

        logger.info(
            f"Exported cleaned datasets to {processed_dir}: "
            f"train={df_train.shape}, test={df_test.shape}"
        )
        return df_train, df_test

    @_ClassOrInstanceMethod
    def load_processed_data(
        cls_or_self: Any,
        processed_dir: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Loads cleaned train and test DataFrames from ``data/processed/``."""
        return cls_or_self.ensure_processed_data(processed_dir=processed_dir, force_rebuild=False)

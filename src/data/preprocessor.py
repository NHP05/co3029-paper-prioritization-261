"""Data preprocessing, forensic feature engineering, and role classification."""

from __future__ import annotations
import html
import os
import re
import unicodedata
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

from src.utils.logger import get_logger
from src.data.rtf_cleaner import RTFCleaner

logger = get_logger(__name__)

# Verified DOI prefixes from major academic publishers
VERIFIED_PUBLISHER_PREFIXES = (
    "10.1007/",
    "10.1145/",
    "10.1109/",
    "10.24963/",
    "10.1613/",
    "10.4204/",
    "10.3233/",
    "10.1016/",
    "10.2168/",
)

# Hardware crypto and Krypto-Tag keywords for kr_unverified_hardware_crypto detection
HARDWARE_CRYPTO_KEYWORDS = [
    "cryptographic",
    "remote attestation",
    "amd sev",
    "sponges",
    "authenticated encryption",
    "grain version",
    "address trace",
    "placement of gates",
    "ecc designs",
    "modular inversion",
    "memory errors",
    "oram constructions",
    "sender identification",
    "controller area network",
    "ntruencrypt",
    "power analysis",
    "side-channel",
    "fault attack",
    "fpga",
    "cmos",
    "block cipher",
    "key recovery",
    "puf",
    "krypto",
]

# Core topic keywords that distinguish CORE_TOPIC_TOOL from NONCORE_DOMAIN_TOOL
CORE_TOPICS = [
    "neural network",
    "neural networks",
    "deep neural",
    "neural",
    "deep learning",
    "imagestar",
    "marabou",
    "reachability",
    "verification",
    "answer set programming",
    "asp",
    "grounding",
    "solving",
    "explainability",
    "xai",
    "argumentation",
    "datalog",
    "ontology",
    "description logic",
    "sat solver",
    "smt solver",
]

# Known frontmatter DOIs and collision DOIs from train Label=1
KNOWN_FRONTMATTER_DOIS = {
    "10.4204/eptcs.282",
    "10.3233/faia263",
    "https://www.semanticscholar.org/paper/9726da1ec6638b6b4f60f17fd9455a2fa55d7095",
    "https://www.semanticscholar.org/paper/1d517ee6c466ba2ca5eb51f2f116e456299fd4e9",
    "9726da1ec6638b6b4f60f17fd9455a2fa55d7095",
    "1d517ee6c466ba2ca5eb51f2f116e456299fd4e9",
}

# Known synthetic or placeholder duplicate DOIs across multiple papers
KNOWN_PLACEHOLDER_DOIS = {
    "https://ceur-ws.org/vol-3799/abstract2gde24.pdf",
    "https://www.semanticscholar.org/paper/8e42e29fda871771a1e22ebc95d96aac2bf097f3",
    "ceur-ws.org/vol-3799/abstract2gde24.pdf",
    "8e42e29fda871771a1e22ebc95d96aac2bf097f3",
}


def safe_str(val: Any) -> str:
    """Safely converts value to string, returning '' if None, NaN, or 'nan'/'none'/'null'."""
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "none", "null", ""):
        return ""
    return s


class Preprocessor:
    """Preprocesses raw paper metadata with forensic precision."""

    @staticmethod
    def norm_author(name: str) -> str:
        """Normalizes author name to ASCII lowercase for cross-collection author graph alignment."""
        if not isinstance(name, str):
            return ""
        s_clean = name.strip()
        if not s_clean or s_clean.lower() in ("nan", "none", "null"):
            return ""
        # Map specific non-decomposing Latin characters
        tr = str.maketrans({
            "ł": "l", "Ł": "L",
            "ø": "o", "Ø": "O",
            "æ": "ae", "Æ": "AE",
            "ß": "ss", "đ": "d", "Đ": "D"
        })
        s = s_clean.translate(tr)
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
        res = s.strip().lower()
        if res in ("nan", "none", "null"):
            return ""
        return res

    @classmethod
    def norm_author_first_last(cls, name: str) -> str:
        """Normalizes author name to (first_token, last_token) to bridge middle-initial variations.

        Examples:
            'Johannes Klaus Fichte' -> 'johannes fichte'
            'Johannes K. Fichte' -> 'johannes fichte'
            'Anthony Widjaja Lin' -> 'anthony lin'
            'Anthony W. Lin' -> 'anthony lin'
            'Przemysław A. Wałęga' -> 'przemyslaw walega'
        """
        if not isinstance(name, str):
            return ""
        s = cls.norm_author(name)
        if not s or s in ("nan", "none", "null"):
            return ""
        tokens = [t for t in re.split(r"[^a-z0-9]+", s) if t and t not in ("nan", "none", "null")]
        if len(tokens) >= 2:
            return f"{tokens[0]} {tokens[-1]}"
        elif len(tokens) == 1:
            return tokens[0]
        return ""

    @classmethod
    def extract_normalized_authors(cls, authors_str: str) -> List[str]:
        """Extracts individual normalized author names."""
        s = safe_str(authors_str)
        if not s:
            return []
        authors = [a.strip() for a in s.split(",") if a.strip()]
        res = [cls.norm_author(a) for a in authors if a.strip()]
        return [a for a in res if a and a not in ("nan", "none", "null")]

    @staticmethod
    def is_verified_doi(doi: str | float) -> bool:
        """Checks if DOI is an official publisher DOI rather than a search/semantic scholar URL."""
        if not isinstance(doi, str) or not doi.strip():
            return False
        d = doi.strip().lower()
        return any(d.startswith(prefix) for prefix in VERIFIED_PUBLISHER_PREFIXES)

    @classmethod
    def is_placeholder_doi(cls, doi: str | float) -> bool:
        """Checks if DOI is a known imputed or repeated placeholder URL."""
        if not isinstance(doi, str) or not doi.strip():
            return False
        d = doi.strip().lower()
        if "ceur-ws.org/vol-3799/abstract2gde24.pdf" in d:
            return True
        if "8e42e29fda871771a1e22ebc95d96aac2bf097f3" in d:
            return True
        return d in KNOWN_PLACEHOLDER_DOIS

    @classmethod
    def extract_book_volume_and_chapter(cls, doi: str | float, venue: str, year: int) -> tuple[str, int]:
        """Extracts book volume prefix and chapter number.

        Placeholder/imputed DOIs are quarantined to per-(venue, year) missing volumes.
        """
        if not isinstance(doi, str) or not doi.strip():
            return f"missing_vol_{venue}_{year}", 0

        # Quarantine placeholder repeated DOIs
        if cls.is_placeholder_doi(doi):
            return f"missing_vol_{venue}_{year}", 0

        d = doi.strip().lower()
        # Pattern 1: Springer style 10.1007/978-3-030-53288-8_12
        match_springer = re.search(r"(10\.1007/[0-9\-]+)_([0-9]+)", d)
        if match_springer:
            return match_springer.group(1), int(match_springer.group(2))

        # Pattern 2: KR style 10.24963/kr.2020/66
        match_kr = re.search(r"(10\.24963/[a-z0-9\.]+)/([0-9]+)", d)
        if match_kr:
            return match_kr.group(1), int(match_kr.group(2))

        # Pattern 3: EPTCS style 10.4204/eptcs.282.15
        match_eptcs = re.search(r"(10\.4204/[a-z0-9\.]+)\.([0-9]+)", d)
        if match_eptcs:
            return match_eptcs.group(1), int(match_eptcs.group(2))

        return f"{venue}_{year}_{d[:25]}", 0

    @classmethod
    def classify_role(cls, title: str, doi: str) -> str:
        """Classifies paper role into FRONTMATTER, CORE_TOPIC_TOOL, NONCORE_DOMAIN_TOOL, SURVEY, POSTER, or THEORY_ALGO."""
        if not isinstance(title, str):
            return "THEORY_ALGO"

        t_lower = title.lower().strip()
        doi_lower = str(doi).lower().strip() if isinstance(doi, str) else ""

        # 1. Frontmatter
        if (
            t_lower.startswith("proceedings of")
            or "proceedings of" in t_lower
            or t_lower.startswith("joint proceedings of")
            or "frontmatter" in t_lower
            or t_lower.startswith("front matter")
            or "preface" in t_lower
            or "table of contents" in t_lower
            or "conference organization" in t_lower
            or t_lower == "introduction."
            or t_lower == "introduction"
            or t_lower.startswith("introduction.")
            or bool(re.search(r"proceedings\s*,?\s*part\s+[ivx\d]+", t_lower))
            or (("computer aided verification" in t_lower or "numerical software verification" in t_lower) and "proceedings" in t_lower)
            or (
                bool(re.search(r"\bproceedings\b", t_lower))
                and (
                    "international conference" in t_lower
                    or "international workshop" in t_lower
                    or "symposium on" in t_lower
                    or "workshop on synthesis" in t_lower
                    or "technical communications" in t_lower
                )
            )
            or "krypto-tag" in t_lower
            or doi_lower in KNOWN_FRONTMATTER_DOIS
        ):
            return "FRONTMATTER"

        # Check for core topic match
        is_core = any(ct in t_lower for ct in CORE_TOPICS)

        # 2. Tool structure indicators
        tool_patterns = [
            r":\s*a tool for",
            r":\s*a tool",
            r":\s*tool\b",
            r"\btool for\b",
            r"\btoolbox\b",
            r":\s*a framework for",
            r":\s*framework\b",
            r"\bsystem description\b",
            r":\s*a system for",
            r"\bsolver\b",
            r"\btutorial\b",
        ]
        is_tool = any(re.search(pat, t_lower) for pat in tool_patterns)

        if is_tool:
            if is_core:
                return "CORE_TOPIC_TOOL"
            else:
                return "NONCORE_DOMAIN_TOOL"

        # 3. Survey / summary
        if (
            t_lower.startswith("summary on")
            or "invited talk" in t_lower
            or t_lower.startswith("survey of")
            or t_lower.startswith("survey on")
            or "overview of" in t_lower
        ):
            return "SURVEY_SUMMARY"

        # 4. Short / poster
        if "short paper" in t_lower or "extended abstract" in t_lower or "poster" in t_lower:
            return "SHORT_POSTER"

        return "THEORY_ALGO"

    @classmethod
    def process_dataframe(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Enriches DataFrame with domain, forensic, and structural features."""
        df = df.copy()

        # Clean string columns: unescape HTML and strip leading commas in authors
        for col in ["title", "authors", "doi"]:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: html.unescape(str(x)) if pd.notna(x) else "")
        if "authors" in df.columns:
            df["authors"] = df["authors"].str.replace(r"^[,\s]+", "", regex=True)
            df["author_tokens_normalized"] = df["authors"].apply(
                lambda s: " ".join([f"auth__{cls.norm_author(a).replace(' ', '_')}" for a in str(s).split(",") if a.strip()])
            )

        # 1. Target domain indicator (id >= 713)
        df["is_target_domain"] = (df["id"] >= 713).astype(int)

        # 2. Verified publisher DOI and imputed placeholder DOI
        df["is_verified_publisher_doi"] = df["doi"].apply(cls.is_verified_doi).astype(int)
        df["is_imputed_placeholder_doi"] = df["doi"].apply(cls.is_placeholder_doi).astype(int)

        # 3. kr_unverified_hardware_crypto
        def check_kr_hardware(row: pd.Series) -> int:
            if row["venue"] != "kr":
                return 0
            text = f"{row.get('title', '')} {row.get('doi', '')}".lower()
            kr_kryptotag_specific = [
                "cryptographic",
                "remote attestation",
                "amd sev",
                "sponges",
                "authenticated encryption",
                "grain version",
                "address trace",
                "placement of gates",
                "ecc designs",
                "modular inversion",
                "memory errors",
                "oram constructions",
                "sender identification",
                "controller area network",
                "ntruencrypt",
                "power analysis",
                "krypto",
            ]
            if any(k in text for k in kr_kryptotag_specific):
                return 1
            # If it has a verified publisher DOI, protect it!
            if row["is_verified_publisher_doi"] == 1:
                return 0
            # Check text for generic hardware crypto
            if any(k in text for k in HARDWARE_CRYPTO_KEYWORDS):
                return 1
            return 0

        df["is_kr_unverified_hardware_crypto"] = df.apply(check_kr_hardware, axis=1)

        # 4. Subvenue type
        def get_subvenue(row: pd.Series) -> str:
            v = str(row["venue"]).lower()
            y = int(row.get("year", 2020))
            if v == "cav":
                if y == 2019:
                    return "cavs_2019"
                elif y == 2020:
                    return "cavs_2020"
                return f"cavs_{y}"
            return f"{v}_{y}"

        df["subvenue_type"] = df.apply(get_subvenue, axis=1)

        # 5. Paper role
        df["paper_role"] = df.apply(lambda r: cls.classify_role(r.get("title", ""), r.get("doi", "")), axis=1)

        # 6. Frontmatter / Exact Volume DOI Collision
        def check_frontmatter(row: pd.Series) -> int:
            if row["paper_role"] == "FRONTMATTER":
                return 1
            doi_str = str(row.get("doi", "")).lower().strip()
            if doi_str in KNOWN_FRONTMATTER_DOIS:
                return 1
            return 0

        df["is_frontmatter_collision"] = df.apply(check_frontmatter, axis=1)

        # 7. Book volume & chapter num
        book_vols = []
        chap_nums = []
        for _, row in df.iterrows():
            b_vol, c_num = cls.extract_book_volume_and_chapter(row.get("doi", ""), str(row.get("venue", "")), int(row.get("year", 2020)))
            book_vols.append(b_vol)
            chap_nums.append(c_num)
        df["book_volume_id"] = book_vols
        df["chapter_num"] = chap_nums

        logger.info(f"Preprocessed DataFrame {df.shape}: target_domain count={(df['is_target_domain'] == 1).sum()}, "
                    f"frontmatter count={(df['is_frontmatter_collision'] == 1).sum()}")
        return df

    @classmethod
    def ensure_processed_data(
        cls,
        raw_train_path: str = "data/raw/train.csv",
        raw_test_path: str = "data/raw/Test.csv",
        processed_dir: str = "data/processed",
        force_rebuild: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Reads immutable raw data (Read-Only), cleans RTF/Unicode/HTML, and saves to data/processed/."""
        os.makedirs(processed_dir, exist_ok=True)
        train_csv = os.path.join(processed_dir, "train_clean.csv")
        test_csv = os.path.join(processed_dir, "test_clean.csv")
        train_pq = os.path.join(processed_dir, "train_clean.parquet")
        test_pq = os.path.join(processed_dir, "test_clean.parquet")

        if (
            not force_rebuild
            and os.path.exists(train_csv)
            and os.path.exists(test_csv)
            and os.path.exists(train_pq)
            and os.path.exists(test_pq)
        ):
            try:
                df_train = pd.read_parquet(train_pq)
                df_test = pd.read_parquet(test_pq)
                if (
                    len(df_train) == 2494
                    and len(df_test) == 596
                    and "is_frontmatter_collision" in df_train.columns
                    and (df_train["is_frontmatter_collision"] == 1).sum() >= 60
                    and (df_test["is_frontmatter_collision"] == 1).sum() == 17
                ):
                    return df_train, df_test
            except Exception:
                pass

        # Read strictly from immutable data/raw/
        raw_train = RTFCleaner.clean_train_csv(raw_train_path)
        raw_test = RTFCleaner.clean_test_csv(raw_test_path)

        df_train = cls.process_dataframe(raw_train)
        df_test = cls.process_dataframe(raw_test)

        # Save to data/processed/ in both CSV and Parquet formats
        df_train.to_csv(train_csv, index=False)
        df_test.to_csv(test_csv, index=False)
        try:
            df_train.to_parquet(train_pq, index=False)
            df_test.to_parquet(test_pq, index=False)
        except Exception as e:
            logger.warning(f"Could not write parquet to {processed_dir}: {e}")

        logger.info(
            f"Exported cleaned datasets to {processed_dir}: "
            f"train={df_train.shape}, test={df_test.shape}"
        )
        return df_train, df_test

    @classmethod
    def load_processed_data(
        cls,
        processed_dir: str = "data/processed",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Loads cleaned train and test DataFrames from data/processed/."""
        return cls.ensure_processed_data(processed_dir=processed_dir, force_rebuild=False)

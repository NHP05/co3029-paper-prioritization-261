"""Data preprocessing: missing value imputation, text normalization, and DBLP sub-volume forensic metadata extraction."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from src.utils.system_env import load_all_configs


def normalize_author_name(name: str) -> str:
    """Normalize an author name by stripping diacritics, punctuation, and lowercasing."""
    s = html.unescape(str(name)).strip()
    s = s.replace("\ufffd", "")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def parse_author_list(authors_str: str, missing_token: str = "Unknown_Author") -> list[str]:
    """Parse comma-separated author string into normalized unique author tokens."""
    if not isinstance(authors_str, str) or not authors_str.strip() or authors_str == missing_token:
        return []
    raw_parts = [p.strip() for p in authors_str.split(",") if p.strip()]
    normalized = []
    for p in raw_parts:
        norm = normalize_author_name(p)
        if len(norm) >= 2:
            normalized.append(norm)
    return list(dict.fromkeys(normalized))


def clean_scientific_title(title: str) -> str:
    """Normalize scientific title while keeping key technical acronyms and terms intact."""
    if not isinstance(title, str):
        return ""
    s = html.unescape(title)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[\r\n\t]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


MUST_READ_PATTERNS = re.compile(
    r"\b(?:deep neural|deep learning|neural network|neural networks|answer set|set programming|set programs|"
    r"goal directed|goal-directed|explainable|explaining|explanation|explanations|probabilistic answer|"
    r"probabilistic logic|large language|language model|language models|llm|llms|controlled natural|"
    r"neurosymbolic|neuro-symbolic|knowledge representation|prolog|datalog|asp|clingo|s\(casp\)|xasp|fastlas)\b",
    re.IGNORECASE,
)

POSITIVE_AI_PATTERNS = re.compile(
    r"\b(?:argumentation|belief revision|belief change|epistemic|ontology|ontologies|description logic|"
    r"nonmonotonic|abduction|defeasible|causal|commonsense|multi-agent|path finding|planning|heuristic search|"
    r"reinforcement learning|machine learning|transformer|transformers|medical|legal|visual|fraud|robot|robotics|"
    r"knowledge graph|knowledge base|natural language|question answering|decision tree|markov decision)\b",
    re.IGNORECASE,
)

NEGATIVE_SKIP_PATTERNS = re.compile(
    r"\b(?:quantum|homotopy|inductive types|higher inductive|monad|monads|timed automata|buchi|bisimulation|"
    r"ltl synthesis|reactive synthesis|infinite-state|infinite state|lower bound|lower bounds|qbf|"
    r"blockchain|smart contract|smart contracts|krypto|cryptography|cipher|encryption|lattice-based|"
    r"weak memory|separation logic|pointer|pointers|cartesian closed|sheaf|topos|coinductive|lambda calculus|"
    r"abelian group|semigroup|cliquewidth|twin-width|supermartingale|effectful|sygus-comp|syntcomp)\b",
    re.IGNORECASE,
)

CRYPTO_HARDWARE_PATTERNS = re.compile(
    r"\b(?:puf|pufs|ecdsa|sca attack|side-channel|side channel|ntruencrypt|oram|amd sev|imsi|esp32|"
    r"tls cipher|tls 1\.3|krypto-tag|kryptotag|white-box|fault attack|ring-lwe|post-quantum|key exchange|"
    r"diffie-hellman|block cipher|stream cipher|power analysis|smartcard|cryptanalysis)\b",
    re.IGNORECASE,
)

VEHICULAR_CAVS_PATTERNS = re.compile(
    r"\b(?:vehicular|connected vehicle|connected vehicles|automated vehicle|automated vehicles|platooning|"
    r"v2x|v2v|autonomous driving|automated driving|car-following|adas|traffic signal|lane change|cavs)\b",
    re.IGNORECASE,
)

PROCEEDINGS_VOLUME_PATTERNS = re.compile(
    r"(?:Proceedings|International Conference|Joint Proceedings|Part I|Part II|Part III|Part IV|"
    r"Workshop on|Annual ACM|Symposium on Logic|Technical Communications|Krypto-Tag|"
    r"Front Matter|Table of Contents|Conference Organization|CAVS 20|SyGuS-Comp|SYNTCOMP|"
    r"LICS 20\d\d foreword|International Joint Workshop|9th International Workshop|Workshop Proceedings)",
    re.IGNORECASE,
)

SINGLE_WORD_FRONTMATTER_PATTERNS = re.compile(
    r"^(?:introduction|preface|foreword|editorial|abstracts|welcome|committees|organization|contents)\.?$",
    re.IGNORECASE,
)


def parse_doi_volume_and_chapter(doi_str: str, venue: str, year: int) -> tuple[str, float]:
    """
    Extract DBLP sub-volume identifier (doi_volume_stem) and chapter/article sequence number (doi_chapter_num)
    across Springer LNCS, IEEE, Dagstuhl/KR, ACM, EPTCS, CEUR-WS, and SemanticScholar DOIs.
    """
    d = str(doi_str).strip()
    v = str(venue).strip().lower()
    y = int(year)

    if not d:
        return f"empty_{v}_{y}", -1.0

    # 1. Springer LNCS: 10.1007/978-3-030-53288-8_12
    if d.startswith("10.1007/"):
        if "_" in d:
            stem, chap_str = d.rsplit("_", 1)
            m_num = re.search(r"(\d+)", chap_str)
            chap = float(m_num.group(1)) if m_num else -1.0
            return stem.lower(), chap
        return d.lower(), 0.0

    # 2. IEEE (CAVS / LICS): 10.1109/cavs51000.2020.9334567 or 10.1109/lics.2017.8005060
    if d.startswith("10.1109/"):
        parts = d.split(".")
        if len(parts) >= 3:
            stem = ".".join(parts[:2]).lower()
            m_num = re.search(r"(\d+)$", parts[-1])
            chap = float(int(m_num.group(1)) % 10000) if m_num else -1.0
            return stem, chap
        return d[:18].lower(), -1.0

    # 3. Dagstuhl / KR: 10.24963/kr.2020/14
    if d.startswith("10.24963/"):
        parts = d.split("/")
        if len(parts) >= 3:
            stem = "/".join(parts[:2]).lower()
            m_num = re.search(r"(\d+)", parts[2])
            chap = float(m_num.group(1)) if m_num else -1.0
            return stem, chap
        return d.lower(), -1.0

    # 4. EPTCS (ICLP): 10.4204/eptcs.306.12
    if d.startswith("10.4204/eptcs."):
        parts = d.split(".")
        if len(parts) >= 4:
            stem = ".".join(parts[:3]).lower()
            m_num = re.search(r"(\d+)", parts[3])
            chap = float(m_num.group(1)) if m_num else -1.0
            return stem, chap
        return d.lower(), -1.0

    # 5. ACM (LICS): 10.1145/3209108.3209152
    if d.startswith("10.1145/"):
        parts = d.split("/")
        if len(parts) >= 2 and "." in parts[1]:
            vol_id, art_id = parts[1].split(".", 1)
            m_v = re.search(r"(\d+)", vol_id)
            m_a = re.search(r"(\d+)", art_id)
            chap = float(int(m_a.group(1)) - int(m_v.group(1))) if (m_v and m_a) else -1.0
            return f"10.1145/{vol_id.lower()}", max(-1.0, chap)
        return f"acm_{v}_{y}", -1.0

    # 6. CEUR-WS: https://ceur-ws.org/Vol-3799/paper5.pdf
    if d.startswith("https://ceur-ws.org/"):
        parts = d.split("/")
        vol = parts[3].lower() if len(parts) > 3 else "ceur"
        tail = parts[-1].lower() if len(parts) > 4 else ""
        m_num = re.search(r"(?:paper|short|invited|art)(\d+)", tail)
        chap = float(m_num.group(1)) if m_num else -1.0
        return f"ceur_{vol}", chap

    # 7. SemanticScholar fallback
    if d.startswith("https://www.semanticscholar.org"):
        return f"s2_{v}_{y}", -1.0

    return f"other_{v}_{y}", -1.0


class DataPreprocessor:
    """Preprocesses raw train and test DataFrames with DBLP sub-volume forensic metadata and polarity features."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        self.prep_cfg = self.config.get("preprocessing", {})
        self.missing_author_token: str = self.prep_cfg.get(
            "missing_author_token", "Unknown_Author"
        )
        self.missing_venue_token: str = self.prep_cfg.get(
            "missing_venue_token", "unknown_venue"
        )
        self.kryptotag_ranges: list[list[int]] = list(
            self.prep_cfg.get(
                "kryptotag_id_ranges", [[1013, 1044], [1047, 1048], [1154, 1183]]
            )
        )
        self.kr4hc_ranges: list[list[int]] = list(
            self.prep_cfg.get("medical_kr4hc_id_ranges", [[1000, 1012]])
        )
        self.cavs_2020_ranges: list[list[int]] = list(
            self.prep_cfg.get("cavs_2020_id_ranges", [[1927, 1957]])
        )
        self.max_year_observed: int = 2025
        self.stem_chapter_bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, train_df: pd.DataFrame, test_df: pd.DataFrame | None = None) -> "DataPreprocessor":
        """Learn global reference statistics and per-volume chapter number bounds."""
        combined = (
            pd.concat([train_df, test_df], ignore_index=True)
            if test_df is not None
            else train_df.copy()
        )
        years = combined["year"].dropna().astype(int)
        valid_years = years[years <= 2025]
        self.max_year_observed = int(valid_years.max()) if len(valid_years) > 0 else 2025

        # Learn chapter bounds per volume stem for [0, 1] normalization
        self.stem_chapter_bounds_.clear()
        dois = combined["doi"].fillna("").astype(str).tolist()
        venues = combined["venue"].fillna("").astype(str).tolist()
        yr_list = combined["year"].fillna(self.max_year_observed).astype(int).tolist()

        stem_chaps: dict[str, list[float]] = {}
        for d, v, y in zip(dois, venues, yr_list):
            stem, chap = parse_doi_volume_and_chapter(d, v, y)
            if chap >= 0.0:
                stem_chaps.setdefault(stem, []).append(chap)

        for stem, chaps in stem_chaps.items():
            self.stem_chapter_bounds_[stem] = (float(min(chaps)), float(max(chaps)))

        return self

    @staticmethod
    def _in_id_ranges(ids: np.ndarray, ranges: list[list[int]]) -> np.ndarray:
        mask = np.zeros(len(ids), dtype=bool)
        for low_id, high_id in ranges:
            mask |= (ids >= int(low_id)) & (ids <= int(high_id))
        return mask

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply missing value imputation, text cleaning, and forensic DBLP sub-volume feature extraction."""
        out = df.copy()
        n = len(out)

        # 1. Missing author handling (192 in Train, 41 in Test)
        raw_authors = out["authors"].fillna("").astype(str).str.strip()
        out["is_author_missing"] = (raw_authors == "").astype(np.int32)
        out["authors"] = np.where(
            raw_authors == "", self.missing_author_token, raw_authors
        )

        # 2. Parse normalized authors & first/last author extraction
        parsed_authors = [
            parse_author_list(a, self.missing_author_token) for a in out["authors"]
        ]
        out["author_list"] = parsed_authors
        out["author_count"] = np.array([len(a) for a in parsed_authors], dtype=np.int32)
        out["first_author"] = [
            a[0] if len(a) > 0 else "unknown_first_author" for a in parsed_authors
        ]
        out["last_author"] = [
            a[-1] if len(a) > 0 else "unknown_last_author" for a in parsed_authors
        ]

        # 3. Venue & Year normalization
        out["venue"] = (
            out["venue"]
            .fillna(self.missing_venue_token)
            .astype(str)
            .str.strip()
            .str.lower()
        )
        out["year"] = out["year"].fillna(self.max_year_observed).astype(np.int32)
        out["year_diff_from_max"] = (self.max_year_observed - out["year"]).clip(lower=-1)
        out["venue_year"] = out["venue"] + "_" + out["year"].astype(str)

        # 4. Title normalization & structural indicators
        out["title"] = out["title"].fillna("").astype(str)
        out["title_clean"] = [clean_scientific_title(t) for t in out["title"]]
        out["title_lower"] = out["title_clean"].str.lower()
        out["title_char_len"] = out["title_clean"].str.len().astype(np.int32)
        out["title_word_count"] = (
            out["title_clean"].str.split().str.len().fillna(0).astype(np.int32)
        )
        out["title_has_colon"] = out["title_clean"].str.contains(":", regex=False).astype(np.int32)
        out["title_has_question"] = out["title_clean"].str.contains("?", regex=False).astype(np.int32)

        # 5. Domain Polarity Keyword Counters & Front-Matter Detection
        is_proc_pat = out["title_clean"].str.contains(PROCEEDINGS_VOLUME_PATTERNS, regex=True)
        is_single_fm = out["title_clean"].str.contains(SINGLE_WORD_FRONTMATTER_PATTERNS, regex=True)
        out["is_proceedings_frontmatter"] = (is_proc_pat | is_single_fm).astype(np.int32)
        out["is_proceedings_volume"] = out["is_proceedings_frontmatter"].copy()

        out["is_invited_or_tutorial"] = (
            out["title_clean"]
            .str.contains(
                r"\b(?:Invited Talk|Invited Paper|Invited Tutorial|Keynote|Tutorial)\b",
                case=False,
                regex=True,
            )
            .astype(np.int32)
        )
        out["is_short_or_abstract"] = (
            out["title_clean"]
            .str.contains(
                r"\b(?:short paper|extended abstract|preliminary report|project report|doctoral consortium|research summary)\b",
                case=False,
                regex=True,
            )
            .astype(np.int32)
        )

        must_read_cnt = np.array(
            [len(MUST_READ_PATTERNS.findall(t)) for t in out["title_clean"]],
            dtype=np.float32,
        )
        pos_ai_cnt = np.array(
            [len(POSITIVE_AI_PATTERNS.findall(t)) for t in out["title_clean"]],
            dtype=np.float32,
        )
        neg_skip_cnt = np.array(
            [len(NEGATIVE_SKIP_PATTERNS.findall(t)) for t in out["title_clean"]],
            dtype=np.float32,
        )
        crypto_hw_cnt = np.array(
            [len(CRYPTO_HARDWARE_PATTERNS.findall(t)) for t in out["title_clean"]],
            dtype=np.float32,
        )
        vehicular_cnt = np.array(
            [len(VEHICULAR_CAVS_PATTERNS.findall(t)) for t in out["title_clean"]],
            dtype=np.float32,
        )

        out["kw_must_read_count"] = must_read_cnt
        out["kw_positive_ai_count"] = pos_ai_cnt
        out["kw_negative_skip_count"] = neg_skip_cnt
        out["kw_crypto_hw_count"] = crypto_hw_cnt
        out["kw_vehicular_count"] = vehicular_cnt
        out["has_core_asp_logic_kw"] = ((must_read_cnt + pos_ai_cnt) > 0).astype(np.int32)

        # 6. Forensic DBLP Sub-Volume & Acronym Collision Extraction
        doi_str = out["doi"].fillna("").astype(str).str.strip()
        ids_arr = out["id"].to_numpy(dtype=np.int64) if "id" in out.columns else np.arange(n, dtype=np.int64)
        venues_arr = out["venue"].to_numpy(dtype=str)
        years_arr = out["year"].to_numpy(dtype=np.int32)

        out["is_semanticscholar_doi"] = doi_str.str.startswith("https://www.semanticscholar.org").astype(np.int32)
        out["is_ceur_doi"] = doi_str.str.startswith("https://ceur-ws.org").astype(np.int32)
        out["is_springer_doi"] = doi_str.str.startswith("10.1007/").astype(np.int32)
        out["is_ieee_doi"] = doi_str.str.startswith("10.1109/").astype(np.int32)
        out["is_acm_doi"] = doi_str.str.startswith("10.1145/").astype(np.int32)
        out["is_kr_doi"] = doi_str.str.startswith("10.24963/").astype(np.int32)

        stems: list[str] = []
        chap_nums = np.full(n, -1.0, dtype=np.float32)
        chap_norms = np.full(n, 0.5, dtype=np.float32)

        for idx, (d, v, y) in enumerate(zip(doi_str, venues_arr, years_arr)):
            stem, c_num = parse_doi_volume_and_chapter(d, v, int(y))
            stems.append(stem)
            chap_nums[idx] = c_num
            if c_num >= 0.0 and stem in self.stem_chapter_bounds_:
                c_min, c_max = self.stem_chapter_bounds_[stem]
                if c_max > c_min:
                    chap_norms[idx] = float(np.clip((c_num - c_min) / (c_max - c_min), 0.0, 1.0))
                else:
                    chap_norms[idx] = 0.5

        out["doi_volume_stem"] = stems
        out["doi_chapter_num"] = chap_nums
        out["doi_chapter_norm"] = chap_norms

        def _extract_doi_prefix(d: str) -> str:
            if d.startswith("https://www.semanticscholar.org"):
                return "semanticscholar"
            if d.startswith("https://ceur-ws.org/"):
                parts = d.split("/")
                return parts[3] if len(parts) > 3 else "ceur"
            if "_" in d:
                return d.split("_")[0].lower()
            m_doi = re.match(r"^(10\.\d+/[^/]+?)(?:[./]\d+)$", d)
            if m_doi:
                return m_doi.group(1).lower()
            if "/" in d:
                parts = d.split("/")
                return "/".join(parts[:2])[:26].lower()
            return d[:22].lower() if d else "unknown_doi"

        out["doi_prefix"] = [_extract_doi_prefix(d) for d in doi_str]
        out["venue_year_doi_prefix"] = (
            out["venue"] + "_" + out["year"].astype(str) + "_" + out["doi_prefix"]
        )
        out["venue_year_stem"] = (
            out["venue"] + "_" + out["year"].astype(str) + "_" + out["doi_volume_stem"]
        )

        # Sub-venue forensic flags (IEEE CAVS, Krypto-Tag, Medical KR4HC)
        in_kryptotag_ids = self._in_id_ranges(ids_arr, self.kryptotag_ranges)
        in_kr4hc_ids = self._in_id_ranges(ids_arr, self.kr4hc_ranges)
        in_cavs20_ids = self._in_id_ranges(ids_arr, self.cavs_2020_ranges)

        is_cavs_doi = doi_str.str.lower().str.startswith("10.1109/cavs").to_numpy(dtype=bool)
        is_cavs_kw = (venues_arr == "cav") & np.isin(years_arr, [2019, 2020]) & (vehicular_cnt > 0)
        is_cavs_ieee = is_cavs_doi | in_cavs20_ids | is_cavs_kw
        is_cavs_2020 = is_cavs_ieee & (years_arr == 2020)

        is_kryptotag = (
            ((venues_arr == "kr") & in_kryptotag_ids)
            | (crypto_hw_cnt > 0)
        )
        is_kr4hc = (
            in_kr4hc_ids
            | doi_str.str.contains("978-3-030-37446-4|978-3-319-55014-5", regex=True, na=False).to_numpy(dtype=bool)
        )

        out["is_cavs_ieee"] = is_cavs_ieee.astype(np.int32)
        out["is_cavs_2020"] = is_cavs_2020.astype(np.int32)
        out["is_kryptotag_or_crypto_hardware"] = is_kryptotag.astype(np.int32)
        out["is_medical_kr4hc"] = is_kr4hc.astype(np.int32)

        subvenue_types: list[str] = []
        for idx in range(n):
            if out["is_proceedings_frontmatter"].iat[idx] == 1:
                subvenue_types.append(f"{venues_arr[idx]}_frontmatter")
            elif is_cavs_2020[idx]:
                subvenue_types.append("cavs_2020")
            elif is_cavs_ieee[idx]:
                subvenue_types.append("cavs_2019")
            elif is_kryptotag[idx]:
                subvenue_types.append("kr_kryptotag")
            elif is_kr4hc[idx]:
                subvenue_types.append("kr_medical_kr4hc")
            else:
                subvenue_types.append(f"{venues_arr[idx]}_main")
        out["subvenue_type"] = subvenue_types

        out["net_domain_keyword_polarity"] = (
            2.2 * must_read_cnt
            + 1.0 * pos_ai_cnt
            + 1.8 * is_cavs_2020.astype(np.float32)
            + 1.4 * is_kr4hc.astype(np.float32)
            - 1.8 * neg_skip_cnt
            - 2.4 * is_kryptotag.astype(np.float32)
            - 5.0 * out["is_proceedings_frontmatter"].to_numpy(dtype=np.float32)
        ).astype(np.float32)

        # 7. Context-Enriched Scientific Prompt for Multi-Backbone Embeddings
        prompts: list[str] = []
        for v, y, sv, fa, la, tc in zip(
            out["venue"],
            out["year"],
            out["subvenue_type"],
            out["first_author"],
            out["last_author"],
            out["title_clean"],
        ):
            prompts.append(
                f"Venue: {v} | Year: {y} | Track: {sv} | Authors: {fa}, {la} | Title: {tc}"
            )
        out["scientific_prompt"] = prompts

        return out

    def fit_transform(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame | None = None
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Fit on train (and optional test) and return transformed DataFrame(s)."""
        self.fit(train_df, test_df)
        train_proc = self.transform(train_df)
        if test_df is None:
            return train_proc
        test_proc = self.transform(test_df)
        return train_proc, test_proc

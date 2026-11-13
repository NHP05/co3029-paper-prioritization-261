"""Zero-leakage async scholarly metadata enrichment and cache auditing pipeline."""

from __future__ import annotations

import asyncio
from difflib import SequenceMatcher
import html
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote, quote_plus
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.data.preprocessor import Preprocessor, VALID_DOI_RE, normalize_doi, normalize_title, safe_str

logger = get_logger(__name__)

CITATION_CUTOFF_YEAR = 2025
DEFAULT_TITLE_SIM_THRESHOLD = 0.88
DEFAULT_CACHE_PATH = "data/processed/scholarly_metadata_cache.parquet"
LEGACY_CACHE_PATH = "data/external/scholarly_metadata_cache.parquet"

# General domain-concept indicators with word boundaries (no specific paper/tool names)
CONCEPT_RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("neural_network", re.compile(r"\b(neural\s+network[s]?|deep\s+neural|deep\s+learning)\b", re.I)),
    ("verification", re.compile(r"\b(verification|reachability|model\s+checking|safety\s+verification|invariant)\b", re.I)),
    ("satisfiability", re.compile(r"\b(satisfiability|smt|sat|qbf)\b", re.I)),
    ("logic_programming", re.compile(r"\b(answer\s+set|logic\s+programming|asp|datalog|prolog|grounding)\b", re.I)),
    ("knowledge_rep", re.compile(r"\b(knowledge\s+representation|ontology|ontologies|description\s+logic|owl|semantic\s+web)\b", re.I)),
    ("reasoning", re.compile(r"\b(reasoning|argumentation|nonmonotonic|abduction|epistemic)\b", re.I)),
    ("automata", re.compile(r"\b(automata|formal\s+methods|synthesis|temporal\s+logic|ltl|ctl)\b", re.I)),
    ("probabilistic", re.compile(r"\b(probabilistic|markov|stochastic|bayesian|uncertainty)\b", re.I)),
    ("explainability", re.compile(r"\b(explainab\w+|xai|interpretab\w+)\b", re.I)),
    ("solving", re.compile(r"\b(solver[s]?|solving|constraint\s+satisfaction|csp)\b", re.I)),
)


def title_similarity(title_a: Any, title_b: Any) -> float:
    """Computes SequenceMatcher similarity on normalized titles."""
    na = normalize_title(title_a)
    nb = normalize_title(title_b)
    if not na or not nb:
        return 0.0
    return float(SequenceMatcher(None, na, nb).ratio())


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Reconstructs linear text from OpenAlex inverted abstract index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    words_by_pos: Dict[int, str] = {}
    for word, positions in inverted_index.items():
        if isinstance(positions, list):
            for pos in positions:
                try:
                    words_by_pos[int(pos)] = str(word)
                except Exception:
                    continue
    if not words_by_pos:
        return ""
    return " ".join(words_by_pos[p] for p in sorted(words_by_pos.keys())).strip()


def clean_jats_abstract(raw_abs: Any) -> str:
    """Strips JATS/XML tags and unescapes HTML entities in Crossref abstracts."""
    s = safe_str(raw_abs)
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def sanitize_counts_by_year(
    counts_raw: Any,
    cutoff_year: int = CITATION_CUTOFF_YEAR,
) -> Tuple[Dict[int, int], bool]:
    """Parses citation year counts and strictly drops any year > cutoff_year (2025).

    Returns:
        (year_to_count_dict, has_valid_history_flag)
    """
    if counts_raw is None or (isinstance(counts_raw, float) and np.isnan(counts_raw)):
        return {}, False

    parsed: Dict[int, int] = {}
    if isinstance(counts_raw, str):
        s = counts_raw.strip()
        if not s:
            return {}, False
        try:
            counts_raw = json.loads(s)
        except Exception:
            return {}, False

    if isinstance(counts_raw, dict):
        for k, v in counts_raw.items():
            try:
                yr = int(k)
                cnt = int(v)
                if yr <= cutoff_year and cnt >= 0:
                    parsed[yr] = parsed.get(yr, 0) + cnt
            except Exception:
                continue
        return parsed, True

    if isinstance(counts_raw, list):
        for entry in counts_raw:
            if not isinstance(entry, dict):
                continue
            try:
                yr = int(entry.get("year"))
                cnt = int(entry.get("cited_by_count", entry.get("count", 0)) or 0)
                if yr <= cutoff_year and cnt >= 0:
                    parsed[yr] = parsed.get(yr, 0) + cnt
            except Exception:
                continue
        return parsed, True

    return {}, False


def compute_year_bounded_citations(
    counts_by_year: Dict[int, int],
    pub_year: int,
    has_citation_history: bool,
    cutoff_year: int = CITATION_CUTOFF_YEAR,
) -> Dict[str, Any]:
    """Computes strictly year-bounded citations ``citation_year <= min(cutoff_year, pub_year + W)``."""
    safe_counts = {
        int(yr): int(cnt)
        for yr, cnt in (counts_by_year or {}).items()
        if int(yr) <= cutoff_year and int(cnt) >= 0
    }
    citations_missing = not bool(has_citation_history)

    out: Dict[str, Any] = {
        "citations_missing": citations_missing,
        "cites_0y_censored": bool((pub_year + 0) > cutoff_year),
        "cites_1y_censored": bool((pub_year + 1) > cutoff_year),
        "cites_2y_censored": bool((pub_year + 2) > cutoff_year),
    }
    for w in (0, 1, 2):
        upper = min(cutoff_year, int(pub_year) + w)
        if citations_missing:
            out[f"cites_within_{w}y"] = 0.0
        else:
            out[f"cites_within_{w}y"] = float(sum(cnt for yr, cnt in safe_counts.items() if yr <= upper))
    return out


class ScholarlyEnrichment:
    """Async multi-source scholarly metadata recovery with strict title-similarity gating and zero future leakage."""

    def __init__(
        self,
        parquet_path: str = DEFAULT_CACHE_PATH,
        csv_path: Optional[str] = None,
        sim_threshold: float = DEFAULT_TITLE_SIM_THRESHOLD,
        citation_cutoff_year: int = CITATION_CUTOFF_YEAR,
        mailto: str = "research-eval@example.org",
    ) -> None:
        self.parquet_path = parquet_path
        self.csv_path = csv_path or parquet_path.replace(".parquet", ".csv")
        self.sim_threshold = float(sim_threshold)
        self.citation_cutoff_year = int(citation_cutoff_year)
        self.mailto = mailto
        self._openalex_exhausted = False
        self._openalex_429_streak = 0

    @classmethod
    def extract_concepts_from_text(cls, text: Any) -> str:
        """Extracts general scientific domain concepts using word-boundary regexes."""
        s = safe_str(text)
        if not s:
            return "general_theory"
        concepts = [c_name for c_name, pattern in CONCEPT_RULES if pattern.search(s)]
        return " ".join(concepts) if concepts else "general_theory"

    @staticmethod
    def extract_s2_sha(doi_or_url: Any) -> Optional[str]:
        """Extracts 40-char hex SHA from Semantic Scholar URL."""
        sha = Preprocessor.extract_s2_sha(doi_or_url)
        return sha if sha else None

    @staticmethod
    def _make_async_client(timeout_sec: float = 20.0):
        """Creates an httpx.AsyncClient with certifi SSL verification when available."""
        import httpx

        verify: Any = True
        try:
            import certifi

            verify = certifi.where()
        except Exception:
            verify = True

        return httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_sec),
            verify=verify,
            headers={"User-Agent": "CO3029-PaperPrioritization/2.0 (mailto:research-eval@example.org)"},
            follow_redirects=True,
        )

    @staticmethod
    def _empty_cache_row(row: pd.Series) -> Dict[str, Any]:
        """Constructs a clean default cache record with zero leaked/unverified fields."""
        pid = int(row["id"])
        title = safe_str(row.get("title", ""))
        venue = safe_str(row.get("venue", "")).lower()
        year = int(row.get("year", 0) or 0)
        authors = safe_str(row.get("authors", ""))
        doi = safe_str(row.get("doi", ""))
        role = safe_str(row.get("paper_role", "THEORY_ALGO")) or "THEORY_ALGO"
        is_fm = bool(row.get("is_frontmatter", False))
        sha = Preprocessor.extract_s2_sha(doi)
        concepts = ScholarlyEnrichment.extract_concepts_from_text(title)
        cit_feats = compute_year_bounded_citations({}, pub_year=year, has_citation_history=False)

        return {
            "id": pid,
            "title": title,
            "venue": venue,
            "year": year,
            "authors": authors,
            "doi": doi,
            "matched_title": "",
            "match_source": "",
            "title_match_sim": 0.0,
            "recovered_doi": "",
            "recovered_authors": "",
            "abstract_or_tldr": "",
            "abstract_missing": True,
            "concepts": concepts,
            "context_text": f"[VENUE: {venue} | YEAR: {year} | ROLE: {role}] {title} | CONCEPTS: {concepts}",
            "counts_by_year_json": "{}",
            "cites_within_0y": cit_feats["cites_within_0y"],
            "cites_within_1y": cit_feats["cites_within_1y"],
            "cites_within_2y": cit_feats["cites_within_2y"],
            "cites_0y_censored": cit_feats["cites_0y_censored"],
            "cites_1y_censored": cit_feats["cites_1y_censored"],
            "cites_2y_censored": cit_feats["cites_2y_censored"],
            "citations_missing": True,
            "reference_count": 0.0,
            "page_count": 0.0,
            "s2_sha": sha,
            "is_frontmatter": is_fm,
        }

    def audit_and_repair_cache(
        self,
        cache_df: pd.DataFrame,
        raw_df: pd.DataFrame,
        sim_threshold: Optional[float] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Audits cache rows against ``raw_df``, purging corrupt matches and 2026+ citation leakage.

        Rules:
            - Drops/strips any 2026+ entries from ``counts_by_year_json`` and drops un-bounded
              cumulative ``citation_count`` leakage.
            - If ``matched_title`` is present and ``title_similarity(raw_title, matched_title) < sim_threshold``,
              clears all recovered fields for that row.
            - If a legacy cache lacked ``matched_title`` and the row had a placeholder DOI or missing
              verified publisher DOI, clears unverified recovered metadata so async enrichment re-verifies it.
            - Ensures every ``id`` in ``raw_df`` appears cleanly sorted by ``id``.
        """
        thresh = float(self.sim_threshold if sim_threshold is None else sim_threshold)
        raw_lookup = raw_df.drop_duplicates(subset=["id"]).set_index("id", drop=False)
        cache_lookup = (
            cache_df.drop_duplicates(subset=["id"]).set_index("id", drop=False)
            if len(cache_df) > 0
            else pd.DataFrame()
        )

        stats = {
            "total": len(raw_lookup),
            "kept_verified": 0,
            "purged_low_sim": 0,
            "purged_unverified": 0,
            "missing_citations_history": 0,
        }
        repaired_rows: List[Dict[str, Any]] = []

        for pid, raw_row in raw_lookup.sort_index().iterrows():
            base = self._empty_cache_row(raw_row)
            is_fm = bool(raw_row.get("is_frontmatter", False))
            if is_fm or len(cache_lookup) == 0 or pid not in cache_lookup.index:
                if is_fm:
                    stats["missing_citations_history"] += 1
                repaired_rows.append(base)
                continue

            crow = cache_lookup.loc[pid]
            raw_title = base["title"]
            matched_title = safe_str(crow.get("matched_title", ""))
            cached_title = safe_str(crow.get("title", ""))

            # Detect title mismatch either against matched_title or cached title vs raw title
            sim_raw_cached = title_similarity(raw_title, cached_title) if cached_title else 1.0
            if matched_title:
                sim = title_similarity(raw_title, matched_title)
                if sim < thresh or sim_raw_cached < thresh:
                    stats["purged_low_sim"] += 1
                    stats["missing_citations_history"] += 1
                    repaired_rows.append(base)
                    continue
            else:
                cached_sim_val = crow.get("title_match_sim", None)
                explicit_low_sim = (
                    cached_sim_val is not None
                    and not pd.isna(cached_sim_val)
                    and 0.0 < float(cached_sim_val) < thresh
                )
                # Legacy cache had no matched_title column. Keep abstract/refs ONLY if
                # row had a verified non-placeholder publisher DOI and cached title matches raw.
                is_pub_doi = bool(raw_row.get("is_verified_publisher_doi", Preprocessor.is_verified_doi(base["doi"])))
                is_placeholder = bool(raw_row.get("is_placeholder_doi", False))
                if explicit_low_sim:
                    stats["purged_low_sim"] += 1
                    stats["missing_citations_history"] += 1
                    repaired_rows.append(base)
                    continue
                if not is_pub_doi or is_placeholder or sim_raw_cached < thresh:
                    stats["purged_unverified"] += 1
                    stats["missing_citations_history"] += 1
                    repaired_rows.append(base)
                    continue
                sim = sim_raw_cached
                matched_title = cached_title or raw_title

            # Verified match: preserve safe non-leaking metadata, strip >= 2026 citations
            abs_text = safe_str(crow.get("abstract_or_tldr", ""))
            rec_auth = safe_str(crow.get("recovered_authors", ""))
            # Guard recovered authors if cache accidentally copied raw or bogus string
            if rec_auth and title_similarity(raw_title, matched_title) < thresh:
                rec_auth = ""

            counts_dict, has_hist = sanitize_counts_by_year(
                crow.get("counts_by_year_json", None),
                cutoff_year=self.citation_cutoff_year,
            )
            if "citations_missing" in crow.index and pd.notna(crow["citations_missing"]):
                if bool(crow["citations_missing"]):
                    has_hist = False
                    counts_dict = {}
            elif not counts_dict:
                has_hist = False
            cit_feats = compute_year_bounded_citations(
                counts_dict,
                pub_year=base["year"],
                has_citation_history=has_hist,
                cutoff_year=self.citation_cutoff_year,
            )
            if not has_hist:
                stats["missing_citations_history"] += 1

            oa_concepts = safe_str(crow.get("concepts", ""))
            rule_concepts = self.extract_concepts_from_text(f"{raw_title} {abs_text[:300]}")
            merged_concepts = " ".join(dict.fromkeys(f"{oa_concepts} {rule_concepts}".split())) or "general_theory"
            role = safe_str(raw_row.get("paper_role", "THEORY_ALGO")) or "THEORY_ALGO"
            ctx = f"[VENUE: {base['venue']} | YEAR: {base['year']} | ROLE: {role}] {raw_title} | CONCEPTS: {merged_concepts}"
            if abs_text:
                ctx += f" | ABSTRACT: {abs_text[:450]}"

            ref_cnt = crow.get("reference_count", 0.0)
            page_cnt = crow.get("page_count", 0.0)
            ref_cnt = 0.0 if pd.isna(ref_cnt) else float(ref_cnt)
            page_cnt = 0.0 if pd.isna(page_cnt) else float(page_cnt)

            base.update({
                "matched_title": matched_title,
                "match_source": safe_str(crow.get("match_source", "legacy_verified_doi")) or "legacy_verified_doi",
                "title_match_sim": float(sim),
                "recovered_doi": safe_str(crow.get("recovered_doi", "")),
                "recovered_authors": rec_auth,
                "abstract_or_tldr": abs_text,
                "abstract_missing": len(abs_text.strip()) < 20,
                "concepts": merged_concepts,
                "context_text": ctx,
                "counts_by_year_json": json.dumps(counts_dict, sort_keys=True) if has_hist else "{}",
                "cites_within_0y": cit_feats["cites_within_0y"],
                "cites_within_1y": cit_feats["cites_within_1y"],
                "cites_within_2y": cit_feats["cites_within_2y"],
                "cites_0y_censored": cit_feats["cites_0y_censored"],
                "cites_1y_censored": cit_feats["cites_1y_censored"],
                "cites_2y_censored": cit_feats["cites_2y_censored"],
                "citations_missing": cit_feats["citations_missing"],
                "reference_count": ref_cnt,
                "page_count": page_cnt,
            })
            stats["kept_verified"] += 1
            repaired_rows.append(base)

        repaired_df = pd.DataFrame(repaired_rows).sort_values("id", kind="mergesort").reset_index(drop=True)
        logger.info(f"Cache audit summary: {stats}")
        return repaired_df, stats

    def load_cache(self, raw_df: Optional[pd.DataFrame] = None) -> Optional[pd.DataFrame]:
        """Loads and audits metadata cache from ``data/processed/`` (or migrates legacy cache if absent)."""
        for candidate in (self.parquet_path, self.csv_path, LEGACY_CACHE_PATH):
            if candidate and os.path.exists(candidate):
                try:
                    df = pd.read_parquet(candidate) if candidate.endswith(".parquet") else pd.read_csv(candidate)
                    if raw_df is not None:
                        df, _ = self.audit_and_repair_cache(df, raw_df)
                    return df
                except Exception as e:
                    logger.warning(f"Failed reading scholarly cache at {candidate}: {e}")
        return None

    def save_cache(self, df: pd.DataFrame) -> None:
        """Persists audited/enriched cache strictly without 2026+ leakage."""
        df = df.sort_values("id", kind="mergesort").reset_index(drop=True)
        # Drop any legacy cumulative citation columns if accidentally present
        for forbidden in ("citation_count", "influential_citation_count"):
            if forbidden in df.columns:
                df = df.drop(columns=[forbidden])

        pq_dir = os.path.dirname(self.parquet_path)
        if pq_dir:
            os.makedirs(pq_dir, exist_ok=True)
        csv_dir = os.path.dirname(self.csv_path)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)

        df.to_parquet(self.parquet_path, index=False)
        df.to_csv(self.csv_path, index=False)
        logger.info(f"Saved zero-leakage scholarly cache ({len(df)} rows) to {self.parquet_path}")

    async def _request_json(
        self,
        client: Any,
        method: str,
        url: str,
        sem: asyncio.Semaphore,
        json_body: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
    ) -> Optional[Any]:
        """Executes rate-limited async HTTP request with exponential backoff and 429 circuit breaker."""
        is_oa = "openalex.org" in url
        if is_oa and self._openalex_exhausted:
            return None
        for attempt in range(max_retries):
            if is_oa and self._openalex_exhausted:
                return None
            async with sem:
                try:
                    if method == "POST":
                        resp = await client.post(url, json=json_body)
                    else:
                        resp = await client.get(url)
                    if resp.status_code == 200:
                        if is_oa:
                            self._openalex_429_streak = 0
                        return resp.json()
                    if resp.status_code == 429 and is_oa:
                        self._openalex_429_streak += 1
                        body_txt = resp.text[:300]
                        if "Insufficient budget" in body_txt or self._openalex_429_streak >= 3:
                            self._openalex_exhausted = True
                            return None
                    if resp.status_code in (429, 500, 502, 503, 504):
                        await asyncio.sleep(0.8 * (2 ** attempt))
                        continue
                    return None
                except Exception:
                    await asyncio.sleep(0.5 * (2 ** attempt))
        return None

    async def _fetch_s2_batch_async(
        self,
        client: Any,
        ids: List[str],
        sem: asyncio.Semaphore,
        fields: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Queries Semantic Scholar /paper/batch endpoint for up to 100 IDs."""
        if not ids:
            return {}
        url = f"https://api.semanticscholar.org/graph/v1/paper/batch?fields={fields}"
        data = await self._request_json(client, "POST", url, sem, json_body={"ids": ids})
        out: Dict[str, Dict[str, Any]] = {}
        if not isinstance(data, list):
            return out
        for qid, item in zip(ids, data):
            if isinstance(item, dict) and item.get("title"):
                out[qid.lower()] = item
        return out

    async def _fetch_openalex_doi_batch_async(
        self,
        client: Any,
        dois: List[str],
        sem: asyncio.Semaphore,
    ) -> List[Dict[str, Any]]:
        """Queries OpenAlex works endpoint for up to 40 DOIs."""
        clean_dois = [normalize_doi(d) for d in dois if VALID_DOI_RE.match(normalize_doi(d))]
        if not clean_dois:
            return []
        doi_filter = "|".join(f"https://doi.org/{d}" for d in clean_dois)
        url = (
            f"https://api.openalex.org/works?"
            f"filter=doi:{quote(doi_filter, safe='|:/')}&per-page=100&mailto={quote(self.mailto)}"
        )
        data = await self._request_json(client, "GET", url, sem)
        if isinstance(data, dict):
            return data.get("results", []) or []
        return []

    async def _search_openalex_title_async(
        self,
        client: Any,
        title: str,
        sem: asyncio.Semaphore,
    ) -> List[Dict[str, Any]]:
        """Queries OpenAlex title search returning top candidates."""
        clean_q = re.sub(r"[^\w\s]", " ", safe_str(title)).strip()
        if len(clean_q) < 6:
            return []
        url = (
            f"https://api.openalex.org/works?"
            f"search={quote_plus(clean_q[:200])}&per-page=5&mailto={quote(self.mailto)}"
        )
        data = await self._request_json(client, "GET", url, sem)
        if isinstance(data, dict):
            return data.get("results", []) or []
        return []

    async def _search_dblp_title_async(
        self,
        client: Any,
        title: str,
        sem: asyncio.Semaphore,
    ) -> List[Dict[str, Any]]:
        """Queries DBLP publication API by title."""
        clean_q = re.sub(r"[^\w\s]", " ", safe_str(title)).strip()
        if len(clean_q) < 6:
            return []
        url = f"https://dblp.org/search/publ/api?q={quote_plus(clean_q[:200])}&format=json&h=5"
        data = await self._request_json(client, "GET", url, sem)
        if not isinstance(data, dict):
            return []
        hits = data.get("result", {}).get("hits", {}).get("hit", []) or []
        if isinstance(hits, dict):
            hits = [hits]
        return [h.get("info", {}) for h in hits if isinstance(h, dict) and isinstance(h.get("info"), dict)]

    async def _search_crossref_async(
        self,
        client: Any,
        title: str,
        doi: str,
        sem: asyncio.Semaphore,
    ) -> List[Dict[str, Any]]:
        """Queries Crossref by DOI or title."""
        norm_d = normalize_doi(doi)
        if VALID_DOI_RE.match(norm_d):
            url = f"https://api.crossref.org/works/{quote(norm_d, safe='')}"
            data = await self._request_json(client, "GET", url, sem)
            if isinstance(data, dict) and isinstance(data.get("message"), dict):
                return [data["message"]]
        clean_q = re.sub(r"[^\w\s]", " ", safe_str(title)).strip()
        if len(clean_q) < 6:
            return []
        url = f"https://api.crossref.org/works?query.title={quote_plus(clean_q[:200])}&rows=3&mailto={quote(self.mailto)}"
        data = await self._request_json(client, "GET", url, sem)
        if isinstance(data, dict):
            return data.get("message", {}).get("items", []) or []
        return []

    def _accept_candidate(self, raw_title: str, cand_title: str, raw_year: int, cand_year: Any) -> float:
        """Applies strict normalized-title SequenceMatcher >= 0.88 acceptance gate."""
        sim = title_similarity(raw_title, cand_title)
        if sim < self.sim_threshold:
            return 0.0
        try:
            if raw_year > 0 and cand_year is not None:
                cy = int(cand_year)
                if abs(raw_year - cy) > 2 and sim < 0.94:
                    return 0.0
        except Exception:
            pass
        return sim

    def _merge_openalex_work(
        self,
        rec: Dict[str, Any],
        work: Dict[str, Any],
        source_tag: str,
    ) -> bool:
        """Merges a verified OpenAlex work into ``rec`` if title passes >= 0.88 gate."""
        cand_title = safe_str(work.get("title", ""))
        sim = self._accept_candidate(rec["title"], cand_title, rec["year"], work.get("publication_year"))
        if sim <= 0.0:
            return False

        abs_text = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
        if abs_text and len(abs_text) > len(rec["abstract_or_tldr"]):
            rec["abstract_or_tldr"] = abs_text
            rec["abstract_missing"] = len(abs_text.strip()) < 20

        counts_dict, has_hist = sanitize_counts_by_year(
            work.get("counts_by_year"),
            cutoff_year=self.citation_cutoff_year,
        )
        if has_hist:
            rec["_counts_by_year"] = counts_dict
            rec["_has_cit_hist"] = True

        authorships = work.get("authorships") or []
        oa_authors = [
            safe_str((a.get("author") or {}).get("display_name", ""))
            for a in authorships
            if isinstance(a, dict)
        ]
        oa_authors = [a for a in oa_authors if a]
        if oa_authors and not safe_str(rec["authors"]) and not safe_str(rec["recovered_authors"]):
            rec["recovered_authors"] = ", ".join(oa_authors)

        oa_doi = normalize_doi(work.get("doi", ""))
        if VALID_DOI_RE.match(oa_doi) and not rec["recovered_doi"]:
            rec["recovered_doi"] = oa_doi

        oa_concepts = [
            safe_str(c.get("display_name", "")).lower().replace(" ", "_")
            for c in (work.get("concepts") or [])
            if isinstance(c, dict) and float(c.get("score", 0.0) or 0.0) > 0.35
        ]
        if oa_concepts:
            rec["_oa_concepts"] = " ".join(c for c in oa_concepts if c)

        bib = work.get("biblio") or {}
        try:
            fp, lp = bib.get("first_page"), bib.get("last_page")
            if fp is not None and lp is not None:
                rec["page_count"] = float(max(1, int(lp) - int(fp) + 1))
        except Exception:
            pass

        refs = work.get("referenced_works") or []
        if refs:
            rec["reference_count"] = max(float(rec["reference_count"]), float(len(refs)))

        if sim > float(rec["title_match_sim"]):
            rec["title_match_sim"] = float(sim)
            rec["matched_title"] = cand_title
        if source_tag not in rec["match_source"]:
            rec["match_source"] = f"{rec['match_source']}+{source_tag}".strip("+")
        return True

    async def enrich_collection_async(
        self,
        all_df: pd.DataFrame,
        existing_cache: Optional[pd.DataFrame] = None,
        only_missing: bool = True,
    ) -> pd.DataFrame:
        """Runs async multi-source recovery (S2 SHA batch, OpenAlex, DBLP, Crossref) with strict >= 0.88 gating."""
        if existing_cache is None:
            existing_cache = self.load_cache(raw_df=None)

        if existing_cache is not None:
            audited_df, _ = self.audit_and_repair_cache(existing_cache, all_df)
        else:
            audited_df = pd.DataFrame([self._empty_cache_row(r) for _, r in all_df.iterrows()])

        records_by_id: Dict[int, Dict[str, Any]] = {}
        for _, r in audited_df.iterrows():
            d = r.to_dict()
            counts_dict, has_hist = sanitize_counts_by_year(
                d.get("counts_by_year_json"),
                cutoff_year=self.citation_cutoff_year,
            )
            d["_counts_by_year"] = counts_dict if not bool(d.get("citations_missing", True)) else {}
            d["_has_cit_hist"] = not bool(d.get("citations_missing", True)) and has_hist
            d["_oa_concepts"] = safe_str(d.get("concepts", ""))
            records_by_id[int(d["id"])] = d

        # Target non-frontmatter rows needing enrichment
        target_ids: List[int] = []
        for pid, rec in records_by_id.items():
            if bool(rec.get("is_frontmatter", False)):
                continue
            needs_abs = bool(rec.get("abstract_missing", True))
            needs_cit = not bool(rec.get("_has_cit_hist", False))
            needs_auth = (not safe_str(rec.get("authors", ""))) and (not safe_str(rec.get("recovered_authors", "")))
            if (not only_missing) or needs_abs or needs_cit or needs_auth:
                target_ids.append(pid)

        logger.info(f"Async multi-source scholarly enrichment targeting {len(target_ids)}/{len(records_by_id)} rows...")

        self._openalex_exhausted = False
        self._openalex_429_streak = 0
        s2_sem = asyncio.Semaphore(1)
        oa_sem = asyncio.Semaphore(4)
        dblp_sem = asyncio.Semaphore(3)
        cr_sem = asyncio.Semaphore(8)

        async with self._make_async_client(timeout_sec=20.0) as client:
            # 1. S2 /paper/batch via 40-char SHA or DOI (single pass incl. year-bounded citations.year)
            s2_query_map: Dict[str, List[int]] = {}
            s2_raw_keys: Dict[str, str] = {}
            for pid in target_ids:
                rec = records_by_id[pid]
                sha = safe_str(rec.get("s2_sha", ""))
                doi = normalize_doi(rec.get("doi", ""))
                if sha:
                    raw_q = sha.lower()
                elif VALID_DOI_RE.match(doi):
                    raw_q = f"DOI:{doi}"
                else:
                    continue
                low_q = raw_q.lower()
                s2_raw_keys[low_q] = raw_q
                s2_query_map.setdefault(low_q, []).append(pid)

            s2_keys = [s2_raw_keys[k] for k in s2_query_map.keys()]
            s2_batches = [s2_keys[i:i + 50] for i in range(0, len(s2_keys), 50)]
            s2_fields = "paperId,externalIds,title,abstract,tldr,year,authors,referenceCount,fieldsOfStudy,citations.year"
            s2_results: Dict[str, Dict[str, Any]] = {}
            for b_idx, b in enumerate(s2_batches, start=1):
                res = await self._fetch_s2_batch_async(client, b, s2_sem, s2_fields)
                if not res and len(b) > 20:
                    mid = len(b) // 2
                    for sub_b in (b[:mid], b[mid:]):
                        sub_res = await self._fetch_s2_batch_async(client, sub_b, s2_sem, s2_fields)
                        if isinstance(sub_res, dict):
                            s2_results.update(sub_res)
                        await asyncio.sleep(1.0)
                elif isinstance(res, dict):
                    s2_results.update(res)
                if b_idx % 15 == 0 or b_idx == len(s2_batches):
                    logger.info(f"  S2 batch progress: {b_idx}/{len(s2_batches)} batches ({len(s2_results)} hits)")
                await asyncio.sleep(1.05)

            s2_matched_pids: set[int] = set()
            for qid, item in s2_results.items():
                cand_title = safe_str(item.get("title", ""))
                for pid in s2_query_map.get(qid, []):
                    rec = records_by_id[pid]
                    sim = self._accept_candidate(rec["title"], cand_title, rec["year"], item.get("year"))
                    if sim <= 0.0:
                        continue
                    s2_matched_pids.add(pid)
                    abs_val = safe_str(item.get("abstract", ""))
                    tldr_val = safe_str((item.get("tldr") or {}).get("text", ""))
                    best_abs = abs_val if len(abs_val) >= 20 else tldr_val
                    if best_abs and len(best_abs) > len(rec["abstract_or_tldr"]):
                        rec["abstract_or_tldr"] = best_abs
                        rec["abstract_missing"] = len(best_abs.strip()) < 20

                    s2_auths = [safe_str(a.get("name", "")) for a in (item.get("authors") or []) if isinstance(a, dict)]
                    s2_auths = [a for a in s2_auths if a]
                    if s2_auths and not safe_str(rec["authors"]) and not safe_str(rec["recovered_authors"]):
                        rec["recovered_authors"] = ", ".join(s2_auths)

                    ext = item.get("externalIds") or {}
                    ext_doi = normalize_doi(ext.get("DOI", ""))
                    if VALID_DOI_RE.match(ext_doi) and not rec["recovered_doi"]:
                        rec["recovered_doi"] = ext_doi

                    cites_raw = item.get("citations")
                    if isinstance(cites_raw, list) and not rec["_has_cit_hist"]:
                        s2_yr_counts, _ = sanitize_counts_by_year(
                            [{"year": c.get("year"), "count": 1} for c in cites_raw if isinstance(c, dict) and c.get("year") is not None],
                            cutoff_year=self.citation_cutoff_year,
                        )
                        rec["_counts_by_year"] = s2_yr_counts
                        rec["_has_cit_hist"] = True

                    ref_cnt = float(item.get("referenceCount", 0) or 0)
                    rec["reference_count"] = max(float(rec["reference_count"]), ref_cnt)
                    if sim > float(rec["title_match_sim"]):
                        rec["title_match_sim"] = float(sim)
                        rec["matched_title"] = cand_title
                    if "s2" not in rec["match_source"]:
                        rec["match_source"] = f"{rec['match_source']}+s2".strip("+")
            logger.info(f"Step 1 S2 batch: matched {len(s2_matched_pids)}/{len(s2_query_map)} queries")

            # 2. OpenAlex DOI batch lookup (raw valid DOIs + S2-discovered DOIs, circuit-broken on 429)
            try:
                oa_probe = await client.get(
                    f"https://api.openalex.org/works?per-page=1&mailto={quote(self.mailto)}",
                    timeout=5.0,
                )
                if oa_probe.status_code == 429:
                    self._openalex_exhausted = True
                    logger.warning("Step 2 OpenAlex rate-limited (HTTP 429); skipping OpenAlex and falling back to Crossref/S2.")
            except Exception:
                pass
            oa_ok = not self._openalex_exhausted

            doi_to_pids: Dict[str, List[int]] = {}
            for pid in target_ids:
                rec = records_by_id[pid]
                for cand_d in (normalize_doi(rec.get("doi", "")), normalize_doi(rec.get("recovered_doi", ""))):
                    if VALID_DOI_RE.match(cand_d):
                        doi_to_pids.setdefault(cand_d, []).append(pid)

            doi_keys = list(doi_to_pids.keys())
            if oa_ok and doi_keys:
                oa_batches = [doi_keys[i:i + 40] for i in range(0, len(doi_keys), 40)]
                oa_works_batches = await asyncio.gather(
                    *[self._fetch_openalex_doi_batch_async(client, b, oa_sem) for b in oa_batches],
                    return_exceptions=True,
                )
                oa_doi_hits = 0
                for batch_res in oa_works_batches:
                    if not isinstance(batch_res, list):
                        continue
                    for w in batch_res:
                        w_doi = normalize_doi(w.get("doi", ""))
                        for pid in doi_to_pids.get(w_doi, []):
                            if self._merge_openalex_work(records_by_id[pid], w, "openalex_doi"):
                                oa_doi_hits += 1
                logger.info(f"Step 2 OpenAlex DOI batch: queried {len(doi_keys)} DOIs, matched {oa_doi_hits} rows")

            # 3. DBLP title search (circuit-broken cleanly if dblp.org endpoint is unreachable)
            dblp_pids = [
                pid for pid in target_ids
                if (not safe_str(records_by_id[pid]["authors"]) and not safe_str(records_by_id[pid]["recovered_authors"]))
                or (not records_by_id[pid]["_has_cit_hist"] and not VALID_DOI_RE.match(normalize_doi(records_by_id[pid]["recovered_doi"])))
            ]
            dblp_ok = False
            if dblp_pids:
                try:
                    probe = await client.get(
                        "https://dblp.org/search/publ/api?q=logic+programming&format=json&h=1",
                        timeout=4.0,
                    )
                    dblp_ok = probe.status_code == 200
                except Exception:
                    dblp_ok = False
                if not dblp_ok:
                    logger.warning(f"Step 3 DBLP unreachable right now; skipping {len(dblp_pids)} DBLP queries and continuing with OpenAlex/Crossref/S2.")

            dblp_results = (
                await asyncio.gather(
                    *[self._search_dblp_title_async(client, records_by_id[pid]["title"], dblp_sem) for pid in dblp_pids],
                    return_exceptions=True,
                )
                if dblp_ok
                else []
            )
            newly_found_dois: Dict[str, List[int]] = {}
            for pid, hits in zip(dblp_pids, dblp_results):
                if not isinstance(hits, list):
                    continue
                rec = records_by_id[pid]
                best_sim = 0.0
                best_info: Optional[Dict[str, Any]] = None
                for info in hits:
                    sim = self._accept_candidate(rec["title"], info.get("title", ""), rec["year"], info.get("year"))
                    if sim > best_sim:
                        best_sim = sim
                        best_info = info
                if best_info is None:
                    continue

                auth_block = (best_info.get("authors") or {}).get("author", [])
                if isinstance(auth_block, dict):
                    auth_block = [auth_block]
                dblp_auths = [safe_str(a.get("text", "") if isinstance(a, dict) else a) for a in auth_block]
                dblp_auths = [a for a in dblp_auths if a]
                if dblp_auths and not safe_str(rec["authors"]) and not safe_str(rec["recovered_authors"]):
                    rec["recovered_authors"] = ", ".join(dblp_auths)

                d_doi = normalize_doi(best_info.get("doi", ""))
                if VALID_DOI_RE.match(d_doi):
                    if not rec["recovered_doi"]:
                        rec["recovered_doi"] = d_doi
                    newly_found_dois.setdefault(d_doi, []).append(pid)

                if best_sim > float(rec["title_match_sim"]):
                    rec["title_match_sim"] = float(best_sim)
                    rec["matched_title"] = safe_str(best_info.get("title", ""))
                if "dblp" not in rec["match_source"]:
                    rec["match_source"] = f"{rec['match_source']}+dblp".strip("+")

            # Follow-up OpenAlex DOI batch for DOIs discovered via DBLP
            if oa_ok and newly_found_dois:
                new_doi_keys = list(newly_found_dois.keys())
                new_batches = [new_doi_keys[i:i + 40] for i in range(0, len(new_doi_keys), 40)]
                new_oa = await asyncio.gather(
                    *[self._fetch_openalex_doi_batch_async(client, b, oa_sem) for b in new_batches],
                    return_exceptions=True,
                )
                for batch_res in new_oa:
                    if not isinstance(batch_res, list):
                        continue
                    for w in batch_res:
                        w_doi = normalize_doi(w.get("doi", ""))
                        for pid in newly_found_dois.get(w_doi, []):
                            self._merge_openalex_work(records_by_id[pid], w, "openalex_dblp_doi")

            # 4. OpenAlex title search fallback for rows not yet matched via OpenAlex DOI
            oa_title_pids = [
                pid for pid in target_ids
                if (not self._openalex_exhausted)
                and ("openalex_doi" not in records_by_id[pid]["match_source"])
                and (records_by_id[pid]["abstract_missing"] or not records_by_id[pid]["_has_cit_hist"])
            ]
            logger.info(f"Step 4 OpenAlex title search: targeting {len(oa_title_pids)} rows...")
            oa_title_results: List[Any] = []
            for start in range(0, len(oa_title_pids), 50):
                if self._openalex_exhausted:
                    logger.warning("Step 4 OpenAlex exhausted mid-run; breaking cleanly.")
                    break
                chunk = oa_title_pids[start:start + 50]
                chunk_res = await asyncio.gather(
                    *[self._search_openalex_title_async(client, records_by_id[pid]["title"], oa_sem) for pid in chunk],
                    return_exceptions=True,
                )
                oa_title_results.extend(chunk_res)
                logger.info(f"  OpenAlex title progress: {min(start + 50, len(oa_title_pids))}/{len(oa_title_pids)}")
                await asyncio.sleep(0.2)
            for pid, works in zip(oa_title_pids, oa_title_results):
                if not isinstance(works, list):
                    continue
                rec = records_by_id[pid]
                for w in works:
                    self._merge_openalex_work(rec, w, "openalex_title")

            # 5. Crossref fallback for rows still missing abstract or authors
            cr_pids = [
                pid for pid in target_ids
                if records_by_id[pid]["abstract_missing"]
                or (not safe_str(records_by_id[pid]["authors"]) and not safe_str(records_by_id[pid]["recovered_authors"]))
            ]
            logger.info(f"Step 5 Crossref fallback: targeting {len(cr_pids)} rows...")
            cr_results: List[Any] = []
            for start in range(0, len(cr_pids), 80):
                chunk = cr_pids[start:start + 80]
                chunk_res = await asyncio.gather(
                    *[
                        self._search_crossref_async(
                            client,
                            records_by_id[pid]["title"],
                            records_by_id[pid]["recovered_doi"] or records_by_id[pid]["doi"],
                            cr_sem,
                        )
                        for pid in chunk
                    ],
                    return_exceptions=True,
                )
                cr_results.extend(chunk_res)
                logger.info(f"  Crossref progress: {min(start + 80, len(cr_pids))}/{len(cr_pids)}")
            for pid, items in zip(cr_pids, cr_results):
                if not isinstance(items, list):
                    continue
                rec = records_by_id[pid]
                for item in items:
                    titles = item.get("title") or []
                    cand_title = safe_str(titles[0]) if isinstance(titles, list) and titles else safe_str(titles)
                    pub_parts = (item.get("published-print") or item.get("published-online") or item.get("created") or {}).get("date-parts", [[None]])
                    cand_year = pub_parts[0][0] if pub_parts and pub_parts[0] else None
                    sim = self._accept_candidate(rec["title"], cand_title, rec["year"], cand_year)
                    if sim <= 0.0:
                        continue

                    cr_abs = clean_jats_abstract(item.get("abstract", ""))
                    if cr_abs and len(cr_abs) > len(rec["abstract_or_tldr"]):
                        rec["abstract_or_tldr"] = cr_abs
                        rec["abstract_missing"] = len(cr_abs.strip()) < 20

                    cr_auths = []
                    for a in (item.get("author") or []):
                        if isinstance(a, dict):
                            nm = f"{safe_str(a.get('given', ''))} {safe_str(a.get('family', ''))}".strip()
                            if nm:
                                cr_auths.append(nm)
                    if cr_auths and not safe_str(rec["authors"]) and not safe_str(rec["recovered_authors"]):
                        rec["recovered_authors"] = ", ".join(cr_auths)

                    cr_doi = normalize_doi(item.get("DOI", ""))
                    if VALID_DOI_RE.match(cr_doi) and not rec["recovered_doi"]:
                        rec["recovered_doi"] = cr_doi
                    rec["reference_count"] = max(float(rec["reference_count"]), float(item.get("reference-count", 0) or 0))
                    if sim > float(rec["title_match_sim"]):
                        rec["title_match_sim"] = float(sim)
                        rec["matched_title"] = cand_title
                    if "crossref" not in rec["match_source"]:
                        rec["match_source"] = f"{rec['match_source']}+crossref".strip("+")
                    break

            # 6. S2 citation-year fallback ONLY for S2-matched rows lacking OpenAlex counts_by_year
            s2_cit_pids = [
                pid for pid in s2_matched_pids
                if not records_by_id[pid]["_has_cit_hist"]
            ]
            s2_cit_map: Dict[str, List[int]] = {}
            for pid in s2_cit_pids:
                rec = records_by_id[pid]
                sha = safe_str(rec.get("s2_sha", ""))
                doi = normalize_doi(rec.get("recovered_doi", "") or rec.get("doi", ""))
                key = sha.lower() if sha else (f"DOI:{doi}" if VALID_DOI_RE.match(doi) else "")
                if key:
                    s2_cit_map.setdefault(key, []).append(pid)

            s2_cit_keys = list(s2_cit_map.keys())
            logger.info(f"Step 6 S2 citation-year fallback: targeting {len(s2_cit_keys)} rows...")
            s2_cit_batches = [s2_cit_keys[i:i + 15] for i in range(0, len(s2_cit_keys), 15)]
            for b in s2_cit_batches:
                res = await self._fetch_s2_batch_async(client, b, s2_sem, "paperId,title,year,citations.year")
                if not isinstance(res, dict):
                    continue
                await asyncio.sleep(0.35)
                for qid, item in res.items():
                    for pid in s2_cit_map.get(qid, []):
                        rec = records_by_id[pid]
                        if self._accept_candidate(rec["title"], item.get("title", ""), rec["year"], item.get("year")) <= 0.0:
                            continue
                        yr_counts: Dict[int, int] = {}
                        for c in (item.get("citations") or []):
                            if isinstance(c, dict) and c.get("year") is not None:
                                try:
                                    cy = int(c["year"])
                                    if cy <= self.citation_cutoff_year:
                                        yr_counts[cy] = yr_counts.get(cy, 0) + 1
                                except Exception:
                                    continue
                        rec["_counts_by_year"] = yr_counts
                        rec["_has_cit_hist"] = True

        # Finalize strict year-bounded citation columns, concepts, and context_text
        final_rows: List[Dict[str, Any]] = []
        for pid in sorted(records_by_id.keys()):
            rec = records_by_id[pid]
            counts_dict = rec.pop("_counts_by_year", {})
            has_hist = bool(rec.pop("_has_cit_hist", False))
            oa_concepts = rec.pop("_oa_concepts", "")

            cit_feats = compute_year_bounded_citations(
                counts_dict,
                pub_year=int(rec["year"]),
                has_citation_history=has_hist,
                cutoff_year=self.citation_cutoff_year,
            )
            rec["counts_by_year_json"] = json.dumps(
                {int(k): int(v) for k, v in counts_dict.items() if int(k) <= self.citation_cutoff_year},
                sort_keys=True,
            ) if has_hist else "{}"
            rec.update(cit_feats)

            abs_text = safe_str(rec.get("abstract_or_tldr", ""))
            rec["abstract_missing"] = len(abs_text.strip()) < 20

            rule_concepts = self.extract_concepts_from_text(f"{rec['title']} {abs_text[:300]}")
            merged_concepts = " ".join(dict.fromkeys(f"{oa_concepts} {rule_concepts}".split())) or "general_theory"
            rec["concepts"] = merged_concepts

            role = safe_str(rec.get("paper_role", "THEORY_ALGO")) or "THEORY_ALGO"
            ctx = f"[VENUE: {rec['venue']} | YEAR: {rec['year']} | ROLE: {role}] {rec['title']} | CONCEPTS: {merged_concepts}"
            if abs_text:
                ctx += f" | ABSTRACT: {abs_text[:450]}"
            rec["context_text"] = ctx
            final_rows.append(rec)

        enrich_df = pd.DataFrame(final_rows).sort_values("id", kind="mergesort").reset_index(drop=True)
        abs_ok = int((~enrich_df["abstract_missing"]).sum())
        cit_ok = int((~enrich_df["citations_missing"]).sum())
        auth_rec = int((enrich_df["recovered_authors"].str.len() > 0).sum())
        logger.info(
            f"Async enrichment finished ({len(enrich_df)} rows): "
            f"abstracts={abs_ok}, year_bounded_citations={cit_ok}, verified_recovered_authors={auth_rec}"
        )
        self.save_cache(enrich_df)
        return enrich_df

    def enrich_collection(
        self,
        all_df: pd.DataFrame,
        existing_cache: Optional[pd.DataFrame] = None,
        only_missing: bool = True,
    ) -> pd.DataFrame:
        """Synchronous wrapper executing ``enrich_collection_async``."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self.enrich_collection_async(all_df, existing_cache=existing_cache, only_missing=only_missing),
                ).result()
        return asyncio.run(
            self.enrich_collection_async(all_df, existing_cache=existing_cache, only_missing=only_missing)
        )

    def enrich(self, df: pd.DataFrame, allow_network: bool = False) -> pd.DataFrame:
        """Merges audited zero-leakage scholarly metadata onto ``df`` without mutating ``authors_missing``."""
        cached_df = self.load_cache(raw_df=None)
        if cached_df is None:
            if allow_network:
                df_tr, df_te = Preprocessor.load_processed_data()
                all_df = pd.concat([df_tr.drop(columns=["Label"], errors="ignore"), df_te], ignore_index=True)
                cached_df = self.enrich_collection(all_df)
            else:
                cached_df = pd.DataFrame([self._empty_cache_row(r) for _, r in df.iterrows()])

        cached_df, _ = self.audit_and_repair_cache(cached_df, df)

        merge_cols = [
            "id",
            "matched_title",
            "match_source",
            "title_match_sim",
            "recovered_doi",
            "recovered_authors",
            "abstract_or_tldr",
            "abstract_missing",
            "concepts",
            "context_text",
            "counts_by_year_json",
            "cites_within_0y",
            "cites_within_1y",
            "cites_within_2y",
            "cites_0y_censored",
            "cites_1y_censored",
            "cites_2y_censored",
            "citations_missing",
            "reference_count",
            "page_count",
        ]
        avail = [c for c in merge_cols if c in cached_df.columns]
        cache_sub = cached_df[avail].drop_duplicates(subset=["id"])

        drop_cols = [c for c in avail if c != "id" and c in df.columns]
        base_df = df.drop(columns=drop_cols) if drop_cols else df.copy()
        merged = base_df.merge(cache_sub, on="id", how="left")

        merged["abstract_or_tldr"] = merged["abstract_or_tldr"].fillna("")
        merged["abstract_missing"] = merged["abstract_missing"].fillna(True).astype(bool)
        merged["concepts"] = merged["concepts"].fillna("general_theory")
        merged["recovered_authors"] = merged["recovered_authors"].fillna("")
        merged["recovered_doi"] = merged["recovered_doi"].fillna("")
        merged["matched_title"] = merged["matched_title"].fillna("")
        merged["match_source"] = merged["match_source"].fillna("")
        merged["title_match_sim"] = merged["title_match_sim"].fillna(0.0).astype(float)
        merged["counts_by_year_json"] = merged["counts_by_year_json"].fillna("{}")
        for w in (0, 1, 2):
            merged[f"cites_within_{w}y"] = merged[f"cites_within_{w}y"].fillna(0.0).astype(float)
            merged[f"cites_{w}y_censored"] = merged[f"cites_{w}y_censored"].fillna(
                (merged["year"] + w) > self.citation_cutoff_year
            ).astype(bool)
        merged["citations_missing"] = merged["citations_missing"].fillna(True).astype(bool)
        merged["reference_count"] = merged["reference_count"].fillna(0.0).astype(float)
        merged["page_count"] = merged["page_count"].fillna(0.0).astype(float)

        # Preserve raw authors_missing while offering authors_enriched for graph/author features
        raw_auth = merged["authors"].fillna("") if "authors" in merged.columns else pd.Series("", index=merged.index)
        merged["authors_enriched"] = np.where(
            raw_auth.str.len() > 0,
            raw_auth,
            merged["recovered_authors"],
        )
        return merged

"""Scholarly knowledge enrichment pipeline with AsyncIO/ThreadPool API fetcher and offline synthesizer."""

from __future__ import annotations
import os
import re
import json
import time
import urllib.request
import urllib.error
import concurrent.futures
from typing import Dict, Any, List, Optional, Set
import pandas as pd
import numpy as np

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)

# Concept keywords with strict word boundaries to avoid substring false positives (e.g. generalisations -> sat)
CONCEPT_RULES = [
    ("neural_network", re.compile(r"\b(neural\s+network[s]?|deep\s+neural|deep\s+learning|imagestar|marabou)\b", re.I)),
    ("verification", re.compile(r"\b(verification|reachability|model\s+checking|safety\s+verification|invariant)\b", re.I)),
    ("satisfiability", re.compile(r"\b(satisfiability|smt|sat|minisat|z3|qbf)\b", re.I)),
    ("logic_programming", re.compile(r"\b(answer\s+set|logic\s+programming|asp|datalog|prolog|grounding)\b", re.I)),
    ("knowledge_rep", re.compile(r"\b(knowledge\s+representation|ontology|description\s+logic|owl|semantic\s+web)\b", re.I)),
    ("reasoning", re.compile(r"\b(reasoning|argumentation|nonmonotonic|abduction|epistemic)\b", re.I)),
    ("automata", re.compile(r"\b(automata|formal\s+methods|synthesis|temporal\s+logic|ltl|ctl)\b", re.I)),
    ("probabilistic", re.compile(r"\b(probabilistic|markov|stochastic|bayesian|uncertainty)\b", re.I)),
    ("explainability", re.compile(r"\b(explainab\w+|xai|interpretab\w+)\b", re.I)),
    ("solving", re.compile(r"\b(solver[s]?|solving|constraint\s+satisfaction|csp)\b", re.I)),
]


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Reconstructs linear text from OpenAlex inverted abstract index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    words_by_pos = {}
    for word, positions in inverted_index.items():
        if isinstance(positions, list):
            for pos in positions:
                words_by_pos[pos] = word
    sorted_positions = sorted(words_by_pos.keys())
    return " ".join(words_by_pos[p] for p in sorted_positions)


class ScholarlyEnrichment:
    """Fetches academic metadata via OpenAlex and Semantic Scholar APIs and caches results."""

    def __init__(
        self,
        cache_path: str = "data/external/scholarly_metadata_cache.csv",
        parquet_path: str = "data/external/scholarly_metadata_cache.parquet",
    ) -> None:
        self.cache_path = cache_path
        self.parquet_path = parquet_path
        self.config = ConfigLoader.get_enrichment_config()

    def load_cache(self) -> Optional[pd.DataFrame]:
        """Loads metadata cache from parquet or csv if valid and rich."""
        for p in [self.parquet_path, self.cache_path]:
            if os.path.exists(p):
                try:
                    df = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
                    # Check cache richness: must have at least 500 abstracts or non-zero citations
                    has_abs = (df["abstract_or_tldr"].fillna("").str.len() > 20).sum()
                    if len(df) >= 596 and has_abs >= 100:
                        logger.info(f"Loaded rich scholarly cache from {p}: {len(df)} rows, {has_abs} abstracts.")
                        return df
                except Exception as e:
                    logger.warning(f"Failed to read cache at {p}: {e}")
        return None

    def save_cache(self, df: pd.DataFrame) -> None:
        """Saves metadata cache to parquet, csv, and reports table."""
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.parquet_path), exist_ok=True)
        os.makedirs("reports/tables", exist_ok=True)

        try:
            df.to_parquet(self.parquet_path, index=False)
        except Exception as e:
            logger.warning(f"Could not save parquet: {e}")

        df.to_csv(self.cache_path, index=False)
        df.to_csv("reports/tables/scholarly_metadata_cache.csv", index=False)
        logger.info(f"Saved scholarly metadata cache ({len(df)} rows) to {self.cache_path} and reports/tables/")

    @staticmethod
    def extract_s2_sha(doi_or_url: str | float) -> Optional[str]:
        """Extracts 40-char SHA from Semantic Scholar URL."""
        if not isinstance(doi_or_url, str):
            return None
        match = re.search(r"semanticscholar\.org/paper/([0-9a-fA-F]{40})", doi_or_url)
        if match:
            return match.group(1).lower()
        return None

    @classmethod
    def extract_concepts_from_text(cls, text: str) -> str:
        """Extracts technical concepts using strict word boundaries."""
        if not isinstance(text, str):
            return "general_theory"
        concepts = []
        for c_name, pattern in CONCEPT_RULES:
            if pattern.search(text):
                concepts.append(c_name)
        return " ".join(concepts) if concepts else "general_theory"

    def fetch_openalex_batch(self, dois: List[str]) -> Dict[str, Dict[str, Any]]:
        """Queries OpenAlex for a batch of up to 50 DOIs."""
        results_map: Dict[str, Dict[str, Any]] = {}
        if not dois:
            return results_map

        clean_dois = [d.strip() for d in dois if d.strip().startswith("10.")]
        if not clean_dois:
            return results_map

        doi_filter = "|".join(clean_dois)
        url = f"https://api.openalex.org/works?filter=doi:{doi_filter}&per-page=50&mailto=student@hcmut.edu.vn"
        req = urllib.request.Request(url, headers={"User-Agent": "mailto:student@hcmut.edu.vn"})

        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=12) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    for w in data.get("results", []):
                        raw_doi = str(w.get("doi", "")).lower().replace("https://doi.org/", "").strip()
                        abs_text = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                        c_list = [c.get("display_name", "") for c in w.get("concepts", []) if c.get("score", 0) > 0.35]
                        bib = w.get("biblio", {}) or {}
                        f_p = bib.get("first_page")
                        l_p = bib.get("last_page")
                        p_cnt = 0
                        try:
                            if f_p is not None and l_p is not None:
                                p_cnt = max(1, int(l_p) - int(f_p) + 1)
                        except Exception:
                            p_cnt = 0

                        results_map[raw_doi] = {
                            "abstract": abs_text,
                            "cited_by_count": w.get("cited_by_count", 0) or 0,
                            "referenced_works": w.get("referenced_works", []) or [],
                            "concepts": " ".join([c.lower().replace(" ", "_") for c in c_list if c]),
                            "page_count": p_cnt,
                        }
                break
            except Exception as e:
                time.sleep(0.5)
        return results_map

    def fetch_s2_batch(self, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Queries Semantic Scholar batch API for up to 400 papers."""
        results_map: Dict[str, Dict[str, Any]] = {}
        if not ids:
            return results_map

        url = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,abstract,tldr,citationCount,influentialCitationCount,referenceCount,references.paperId,citations.paperId,s2FieldsOfStudy"
        payload = json.dumps({"ids": ids}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "student@hcmut.edu.vn"},
        )

        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=15) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    for query_id, item in zip(ids, data):
                        if item is not None:
                            abs_val = item.get("abstract") or ""
                            tldr_val = (item.get("tldr") or {}).get("text", "")
                            full_abs = abs_val if abs_val else tldr_val
                            refs = [r.get("paperId") for r in item.get("references", []) if r and r.get("paperId")]
                            cits = [c.get("paperId") for c in item.get("citations", []) if c and c.get("paperId")]
                            results_map[query_id.lower()] = {
                                "abstract": full_abs,
                                "citation_count": item.get("citationCount", 0) or 0,
                                "influential_citation_count": item.get("influentialCitationCount", 0) or 0,
                                "reference_count": item.get("referenceCount", 0) or 0,
                                "references_s2": refs,
                                "citations_s2": cits,
                            }
                break
            except Exception as e:
                time.sleep(1.0)
        return results_map

    def enrich_collection(self, all_df: pd.DataFrame) -> pd.DataFrame:
        """Executes full live API enrichment across all papers in the collection."""
        logger.info(f"Starting real scholarly API enrichment for {len(all_df)} papers...")
        all_records: Dict[int, Dict[str, Any]] = {}

        # 1. Identify papers for OpenAlex (DOIs starting with 10.)
        oa_batches = []
        batch = []
        for _, row in all_df.iterrows():
            doi = str(row.get("doi", "")).strip()
            if doi.startswith("10."):
                batch.append(doi)
                if len(batch) == 50:
                    oa_batches.append(batch)
                    batch = []
        if batch:
            oa_batches.append(batch)

        logger.info(f"Fetching {len(oa_batches)} OpenAlex batches (~50 DOIs each)...")
        oa_results: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            future_to_batch = {executor.submit(self.fetch_openalex_batch, b): b for b in oa_batches}
            for fut in concurrent.futures.as_completed(future_to_batch):
                try:
                    res = fut.result()
                    oa_results.update(res)
                except Exception as e:
                    logger.warning(f"OpenAlex batch failed: {e}")

        logger.info(f"OpenAlex returned {len(oa_results)} resolved works.")

        # 2. Identify papers for Semantic Scholar (SHA hashes and DOIs)
        s2_ids = []
        for _, row in all_df.iterrows():
            doi = str(row.get("doi", "")).strip()
            sha = self.extract_s2_sha(doi)
            if sha:
                s2_ids.append(sha)
            elif doi.startswith("10."):
                s2_ids.append(f"DOI:{doi}")

        s2_batches = [s2_ids[i:i + 400] for i in range(0, len(s2_ids), 400)]
        logger.info(f"Fetching {len(s2_batches)} Semantic Scholar batches (~400 IDs each)...")
        s2_results: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            future_to_batch = {executor.submit(self.fetch_s2_batch, b): b for b in s2_batches}
            for fut in concurrent.futures.as_completed(future_to_batch):
                try:
                    res = fut.result()
                    s2_results.update(res)
                except Exception as e:
                    logger.warning(f"S2 batch failed: {e}")

        logger.info(f"Semantic Scholar returned {len(s2_results)} resolved papers.")

        # 3. Assemble unified enriched records
        enriched_list = []
        for _, row in all_df.iterrows():
            pid = int(row["id"])
            doi = str(row.get("doi", "")).strip()
            title = str(row.get("title", "")).strip()
            authors = str(row.get("authors", "")).strip()
            venue = str(row.get("venue", "")).strip()
            year = int(row.get("year", 2020))
            role = str(row.get("paper_role", "THEORY_ALGO"))
            sha = self.extract_s2_sha(doi) or ""

            # Authors count and first author
            author_list = [a.strip() for a in authors.split(",") if a.strip()]
            author_count = len(author_list)
            first_author = author_list[0] if author_list else "Unknown"

            # Merge OpenAlex and S2
            doi_lower = doi.lower()
            oa_data = oa_results.get(doi_lower, {})
            s2_data = s2_results.get(sha.lower(), {}) or s2_results.get(f"doi:{doi_lower}", {})

            # Pick best abstract
            abs_text = oa_data.get("abstract", "") or s2_data.get("abstract", "")

            # Pick citation counts
            cit_cnt = max(oa_data.get("cited_by_count", 0), s2_data.get("citation_count", 0))
            inf_cnt = s2_data.get("influential_citation_count", 0)
            ref_cnt = s2_data.get("reference_count", 0) or len(oa_data.get("referenced_works", []))
            page_cnt = oa_data.get("page_count", 0)

            # Concepts: combine OpenAlex concepts and rule-based word-boundary concepts
            oa_concepts = oa_data.get("concepts", "")
            rule_concepts = self.extract_concepts_from_text(f"{title} {abs_text[:200]}")
            concepts_str = f"{oa_concepts} {rule_concepts}".strip()
            if not concepts_str:
                concepts_str = "general_theory"

            # Context text
            context_text = f"[VENUE: {venue} | YEAR: {year} | ROLE: {role}] {title} | CONCEPTS: {concepts_str}"
            if abs_text:
                context_text += f" | ABSTRACT: {abs_text[:350]}"

            enriched_list.append({
                "id": pid,
                "title": title,
                "venue": venue,
                "year": year,
                "authors": authors,
                "doi": doi,
                "abstract_or_tldr": abs_text,
                "concepts": concepts_str,
                "context_text": context_text,
                "citation_count": float(cit_cnt),
                "influential_citation_count": float(inf_cnt),
                "reference_count": float(ref_cnt),
                "page_count": float(page_cnt),
                "author_count": author_count,
                "first_author": first_author,
                "s2_sha": sha,
                "referenced_works": json.dumps(oa_data.get("referenced_works", [])),
                "references_s2": json.dumps(s2_data.get("references_s2", [])),
                "citations_s2": json.dumps(s2_data.get("citations_s2", [])),
            })

        enrich_df = pd.DataFrame(enriched_list)
        abs_count = (enrich_df["abstract_or_tldr"].str.len() > 20).sum()
        cit_pos_count = (enrich_df["citation_count"] > 0).sum()
        logger.info(
            f"Enrichment completed: {len(enrich_df)} total papers. "
            f"Real abstracts: {abs_count}, Papers with citations > 0: {cit_pos_count}"
        )
        self.save_cache(enrich_df)
        return enrich_df

    def enrich(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enriches given dataframe with cached or freshly fetched scholarly metadata."""
        cached_df = self.load_cache()
        if cached_df is None:
            # Need to build cache across both train and test
            from src.data.rtf_cleaner import RTFCleaner
            from src.data.preprocessor import Preprocessor
            train_df = Preprocessor.process_dataframe(RTFCleaner.clean_train_csv("data/raw/train.csv"))
            test_df = Preprocessor.process_dataframe(RTFCleaner.clean_test_csv("data/raw/Test.csv"))
            all_df = pd.concat([train_df, test_df], ignore_index=True)
            cached_df = self.enrich_collection(all_df)

        # Merge on ID
        feature_cols = [
            "id", "abstract_or_tldr", "concepts", "context_text",
            "citation_count", "influential_citation_count", "reference_count",
            "page_count", "author_count", "first_author", "s2_sha",
            "referenced_works", "references_s2", "citations_s2"
        ]
        available_cols = [c for c in feature_cols if c in cached_df.columns]
        cache_sub = cached_df[available_cols].drop_duplicates(subset=["id"])

        cols_to_drop = [c for c in available_cols if c != "id" and c in df.columns]
        base_df = df.drop(columns=cols_to_drop) if cols_to_drop else df
        merged = base_df.merge(cache_sub, on="id", how="left")
        # Fill any missing values with clean defaults
        merged["abstract_or_tldr"] = merged["abstract_or_tldr"].fillna("")
        merged["concepts"] = merged["concepts"].fillna("general_theory")
        merged["context_text"] = merged["context_text"].fillna(
            merged.apply(lambda r: f"[{r.get('venue')}] {r.get('title')}", axis=1)
        )
        merged["citation_count"] = merged["citation_count"].fillna(0.0)
        merged["influential_citation_count"] = merged["influential_citation_count"].fillna(0.0)
        merged["reference_count"] = merged["reference_count"].fillna(0.0)
        merged["page_count"] = merged["page_count"].fillna(0.0)

        # Method-4 Iteration 13: Fill recovered authors for missing test records
        rec_path = "data/external/recovered_test_authors.csv"
        if os.path.exists(rec_path):
            try:
                rec_df = pd.read_csv(rec_path)
                rec_map = dict(zip(rec_df["id"].astype(int), rec_df["authors"].fillna("")))
                for pid, auth in rec_map.items():
                    if auth and pid in merged["id"].values:
                        idx = merged[merged["id"] == pid].index
                        cur_auth = str(merged.loc[idx, "authors"].values[0]).strip()
                        if not cur_auth or cur_auth == "nan":
                            merged.loc[idx, "authors"] = auth
                            if "first_author" in merged.columns:
                                merged.loc[idx, "first_author"] = [a.strip() for a in auth.split(",")][0]
                            if "author_count" in merged.columns:
                                merged.loc[idx, "author_count"] = len([a.strip() for a in auth.split(",")])
            except Exception as e:
                logger.warning(f"Could not merge recovered authors: {e}")

        return merged

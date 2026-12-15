"""Symmetric multi-source scholarly metadata enrichment waterfall (Session 3).

Fetches abstract, TL;DR, canonical references, citation counts, topics,
institutions, canonicalized authors, biblio pages, and work types for both
train and test datasets from public scholarly APIs (Semantic Scholar, OpenAlex,
CrossRef, arXiv, and DBLP when JSON-accessible), with strict title+year match
guards and resume-safe JSONL checkpointing.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import yaml

from src.utils.config import resolve_project_root
from src.utils.io_cleaner import canonicalize_author

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_S2_ID_RE = re.compile(r"semanticscholar\.org/paper/([0-9a-f]{40})", re.IGNORECASE)
_PAGE_RANGE_RE = re.compile(r"(\d+)\s*[-\u2013\u2014]\s*(\d+)")
_DIGITS_RE = re.compile(r"^\d+$")

_S2_FIELDS = (
    "paperId,externalIds,title,year,abstract,tldr,citationCount,"
    "influentialCitationCount,referenceCount,fieldsOfStudy,s2FieldsOfStudy,"
    "authors,references.paperId,references.externalIds"
)
_OA_SELECT = (
    "id,doi,title,publication_year,abstract_inverted_index,referenced_works,"
    "cited_by_count,counts_by_year,topics,concepts,authorships,biblio,type"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_markup_text(text: Any) -> str:
    """Strip XML/JATS/HTML tags, unescape HTML entities, and normalize whitespace."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def normalize_doi(raw_doi: Any) -> str:
    """Normalize DOI string to lowercase bare 10.xxxx/... form, or '' if not a DOI."""
    if raw_doi is None or (isinstance(raw_doi, float) and np.isnan(raw_doi)):
        return ""
    s = str(raw_doi).strip().lower()
    if not s or s in {"nan", "none"}:
        return ""
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s if s.startswith("10.") else ""


def normalize_openalex_id(raw_id: Any) -> str:
    """Normalize OpenAlex work URL/ID to bare 'W...' form."""
    if raw_id is None or (isinstance(raw_id, float) and np.isnan(raw_id)):
        return ""
    s = str(raw_id).strip()
    if not s:
        return ""
    if "/" in s:
        s = s.rstrip("/").rsplit("/", 1)[-1]
    s = s.upper()
    return s if s.startswith("W") and s[1:].isdigit() else ""


def extract_s2_id_from_url(raw_doi: Any) -> str:
    """Extract 40-hex Semantic Scholar paperId from a semanticscholar.org URL."""
    if raw_doi is None or (isinstance(raw_doi, float) and np.isnan(raw_doi)):
        return ""
    m = _S2_ID_RE.search(str(raw_doi))
    return m.group(1).lower() if m else ""


def decode_openalex_inverted_index(inv_idx: dict[str, list[int]] | None) -> str:
    """Decode OpenAlex abstract_inverted_index into a clean abstract string."""
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inv_idx.items():
        if not positions:
            continue
        for pos in positions:
            try:
                pairs.append((int(pos), str(word)))
            except (TypeError, ValueError):
                continue
    if not pairs:
        return ""
    pairs.sort(key=lambda item: item[0])
    return clean_markup_text(" ".join(word for _, word in pairs))


def normalize_title_tokens(title: str) -> list[str]:
    """Lowercase alphanumeric word tokens for strict title similarity checks."""
    cleaned = clean_markup_text(title).lower()
    cleaned = _NON_ALNUM_SPACE_RE.sub(" ", cleaned)
    return [tok for tok in cleaned.split() if tok]


def title_similarity(title_a: str, title_b: str) -> float:
    """Compute max(token_jaccard, SequenceMatcher.ratio) on normalized titles."""
    toks_a = normalize_title_tokens(title_a)
    toks_b = normalize_title_tokens(title_b)
    if not toks_a or not toks_b:
        return 0.0
    set_a = set(toks_a)
    set_b = set(toks_b)
    jaccard = len(set_a & set_b) / max(1, len(set_a | set_b))
    seq_ratio = SequenceMatcher(None, " ".join(toks_a), " ".join(toks_b)).ratio()
    return float(max(jaccard, seq_ratio))


def is_strict_title_year_match(
    query_title: str,
    query_year: int,
    cand_title: str,
    cand_year: int | None,
    threshold: float = 0.90,
) -> bool:
    """Verify strict title similarity >= threshold and |year_api - year| <= 1."""
    if not cand_title:
        return False
    sim = title_similarity(query_title, cand_title)
    if sim < threshold:
        return False
    if cand_year is not None and query_year > 0:
        if abs(int(cand_year) - int(query_year)) > 1:
            return False
    return True


def _parse_year(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        yr = int(str(val).strip()[:4])
        if 1950 <= yr <= 2035:
            return yr
    except (ValueError, TypeError):
        pass
    return None


def _parse_biblio_pages(first_page: Any, last_page: Any, page_str: Any = None) -> int:
    if first_page is not None and last_page is not None:
        fp = str(first_page).strip()
        lp = str(last_page).strip()
        if _DIGITS_RE.match(fp) and _DIGITS_RE.match(lp):
            diff = int(lp) - int(fp) + 1
            if 1 <= diff <= 500:
                return diff
    if page_str:
        m = _PAGE_RANGE_RE.search(str(page_str))
        if m:
            diff = int(m.group(2)) - int(m.group(1)) + 1
            if 1 <= diff <= 500:
                return diff
    return -1


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _empty_state(row: dict[str, Any]) -> dict[str, Any]:
    raw_doi = str(row.get("clean_doi", "") or "")
    init_s2 = extract_s2_id_from_url(raw_doi)
    init_doi = normalize_doi(raw_doi) if not init_s2 else ""
    return {
        "key": f"{row['split']}:{int(row['row_idx'])}",
        "split": str(row["split"]),
        "row_idx": int(row["row_idx"]),
        "id": int(row["id"]),
        "venue": str(row["venue"]),
        "year": int(row["year"]),
        "title": str(row["clean_title"] or row["title"]),
        "is_non_paper_header": int(row["is_non_paper_header"]),
        "is_author_missing_raw": int(row["is_author_missing_raw"]),
        "is_corrupted_ceur": int(row["is_corrupted_ceur"]),
        "init_doi": init_doi,
        "init_s2_id": init_s2,
        "openalex_id": "",
        "s2_paper_id": init_s2,
        "resolved_doi": init_doi,
        "arxiv_id": "",
        "abstract": "",
        "abstract_source": "none",
        "tldr": "",
        "refs_raw": [],
        "s2_reference_count": 0,
        "oa_cited_by_count": 0,
        "s2_citation_count": 0,
        "influential_citation_count": 0,
        "counts_by_year": {},
        "topics": [],
        "institutions": [],
        "recovered_authors": [],
        "biblio_pages": -1,
        "work_type": "",
        "match_sources": [],
        "tiers_done": [],
        "fetched_utc": "",
    }


def _merge_s2_payload(state: dict[str, Any], payload: dict[str, Any]) -> None:
    if not payload or not isinstance(payload, dict):
        return
    pid = str(payload.get("paperId") or "").strip().lower()
    if pid:
        state["s2_paper_id"] = pid
    ext = payload.get("externalIds") or {}
    if isinstance(ext, dict):
        doi = normalize_doi(ext.get("DOI"))
        if doi and not state["resolved_doi"]:
            state["resolved_doi"] = doi
        mag = str(ext.get("MAG") or "").strip()
        if mag.isdigit() and not state["openalex_id"]:
            state["openalex_id"] = f"W{mag}"
        arxiv = str(ext.get("ArXiv") or "").strip()
        if arxiv and not state["arxiv_id"]:
            state["arxiv_id"] = arxiv

    abs_txt = clean_markup_text(payload.get("abstract"))
    if abs_txt and not state["abstract"]:
        state["abstract"] = abs_txt
        state["abstract_source"] = "s2"

    tldr_obj = payload.get("tldr")
    if isinstance(tldr_obj, dict):
        tldr_txt = clean_markup_text(tldr_obj.get("text"))
        if tldr_txt and not state["tldr"]:
            state["tldr"] = tldr_txt

    if payload.get("citationCount") is not None:
        state["s2_citation_count"] = max(state["s2_citation_count"], int(payload["citationCount"]))
    if payload.get("influentialCitationCount") is not None:
        state["influential_citation_count"] = max(
            state["influential_citation_count"], int(payload["influentialCitationCount"])
        )
    if payload.get("referenceCount") is not None:
        state["s2_reference_count"] = max(state["s2_reference_count"], int(payload["referenceCount"]))

    topics: list[str] = list(state["topics"])
    for fos in payload.get("fieldsOfStudy") or []:
        if isinstance(fos, str) and fos.strip():
            topics.append(fos.strip().lower())
    for sfos in payload.get("s2FieldsOfStudy") or []:
        if isinstance(sfos, dict) and sfos.get("category"):
            topics.append(str(sfos["category"]).strip().lower())
    state["topics"] = _dedup_preserve(topics)

    authors: list[str] = list(state["recovered_authors"])
    for a in payload.get("authors") or []:
        if isinstance(a, dict) and a.get("name"):
            canon = canonicalize_author(str(a["name"]))
            if canon:
                authors.append(canon)
    state["recovered_authors"] = _dedup_preserve(authors)

    refs: list[str] = list(state["refs_raw"])
    for r in payload.get("references") or []:
        if not isinstance(r, dict):
            continue
        rext = r.get("externalIds") or {}
        rdoi = normalize_doi(rext.get("DOI")) if isinstance(rext, dict) else ""
        rmag = str(rext.get("MAG") or "").strip() if isinstance(rext, dict) else ""
        rpid = str(r.get("paperId") or "").strip().lower()
        if rdoi:
            refs.append(f"DOI:{rdoi}")
        elif rmag.isdigit():
            refs.append(f"OA:W{rmag}")
        elif rpid:
            refs.append(f"S2:{rpid}")
    state["refs_raw"] = _dedup_preserve(refs)
    state["match_sources"] = _dedup_preserve(list(state["match_sources"]) + ["s2"])
    state["fetched_utc"] = _utc_now_iso()


def _merge_openalex_payload(state: dict[str, Any], work: dict[str, Any]) -> None:
    if not work or not isinstance(work, dict):
        return
    oa_id = normalize_openalex_id(work.get("id"))
    if oa_id:
        state["openalex_id"] = oa_id
    doi = normalize_doi(work.get("doi"))
    if doi and not state["resolved_doi"]:
        state["resolved_doi"] = doi

    abs_txt = decode_openalex_inverted_index(work.get("abstract_inverted_index"))
    if abs_txt:
        # Preserve existing non-empty abstracts in v2 gap-fill; in v1 prefer OpenAlex over crossref snippet
        if not state["abstract"] or (not state.get("preserve_existing", False) and state["abstract_source"] in {"none", "crossref"}):
            state["abstract"] = abs_txt
            state["abstract_source"] = "openalex"

    if work.get("cited_by_count") is not None:
        state["oa_cited_by_count"] = max(state["oa_cited_by_count"], int(work["cited_by_count"]))

    cby = dict(state["counts_by_year"])
    for item in work.get("counts_by_year") or []:
        if isinstance(item, dict) and item.get("year") is not None and item.get("cited_by_count") is not None:
            cby[str(int(item["year"]))] = int(item["cited_by_count"])
    if cby:
        state["counts_by_year"] = dict(sorted(cby.items()))

    topics: list[str] = list(state["topics"])
    for t in work.get("topics") or []:
        if isinstance(t, dict) and t.get("display_name"):
            topics.append(str(t["display_name"]).strip().lower())
    for c in work.get("concepts") or []:
        if isinstance(c, dict) and c.get("display_name"):
            score = float(c.get("score") or 0.0)
            if score >= 0.25 or len(topics) < 8:
                topics.append(str(c["display_name"]).strip().lower())
    state["topics"] = _dedup_preserve(topics)

    insts: list[str] = list(state["institutions"])
    authors: list[str] = list(state["recovered_authors"])
    for ash in work.get("authorships") or []:
        if not isinstance(ash, dict):
            continue
        au = ash.get("author") or {}
        if isinstance(au, dict) and au.get("display_name"):
            canon = canonicalize_author(str(au["display_name"]))
            if canon:
                authors.append(canon)
        for inst in ash.get("institutions") or []:
            if isinstance(inst, dict) and inst.get("display_name"):
                insts.append(str(inst["display_name"]).strip().lower())
    state["institutions"] = _dedup_preserve(insts)
    state["recovered_authors"] = _dedup_preserve(authors)

    refs: list[str] = list(state["refs_raw"])
    for ref_url in work.get("referenced_works") or []:
        wid = normalize_openalex_id(ref_url)
        if wid:
            refs.append(f"OA:{wid}")
    state["refs_raw"] = _dedup_preserve(refs)

    bib = work.get("biblio") or {}
    if isinstance(bib, dict) and state["biblio_pages"] < 0:
        pages = _parse_biblio_pages(bib.get("first_page"), bib.get("last_page"))
        if pages > 0:
            state["biblio_pages"] = pages

    wtype = str(work.get("type") or "").strip().lower()
    if wtype and not state["work_type"]:
        state["work_type"] = wtype

    state["match_sources"] = _dedup_preserve(list(state["match_sources"]) + ["openalex"])
    state["fetched_utc"] = _utc_now_iso()


def _merge_crossref_payload(state: dict[str, Any], msg: dict[str, Any]) -> None:
    if not msg or not isinstance(msg, dict):
        return
    doi = normalize_doi(msg.get("DOI"))
    if doi and not state["resolved_doi"]:
        state["resolved_doi"] = doi

    abs_txt = clean_markup_text(msg.get("abstract"))
    if abs_txt and not state["abstract"]:
        state["abstract"] = abs_txt
        state["abstract_source"] = "crossref"

    if state["biblio_pages"] < 0:
        pages = _parse_biblio_pages(None, None, msg.get("page"))
        if pages > 0:
            state["biblio_pages"] = pages

    wtype = str(msg.get("type") or "").strip().lower()
    if wtype and not state["work_type"]:
        state["work_type"] = wtype

    authors: list[str] = list(state["recovered_authors"])
    for au in msg.get("author") or []:
        if isinstance(au, dict):
            full = " ".join(x for x in [str(au.get("given") or "").strip(), str(au.get("family") or "").strip()] if x)
            canon = canonicalize_author(full)
            if canon:
                authors.append(canon)
    state["recovered_authors"] = _dedup_preserve(authors)

    if msg.get("is-referenced-by-count") is not None:
        state["oa_cited_by_count"] = max(state["oa_cited_by_count"], int(msg["is-referenced-by-count"]))

    refs: list[str] = list(state["refs_raw"])
    for ref in msg.get("reference") or []:
        if isinstance(ref, dict) and ref.get("DOI"):
            rdoi = normalize_doi(ref["DOI"])
            if rdoi:
                refs.append(f"DOI:{rdoi}")
    state["refs_raw"] = _dedup_preserve(refs)

    state["match_sources"] = _dedup_preserve(list(state["match_sources"]) + ["crossref"])
    state["fetched_utc"] = _utc_now_iso()


def _request_with_backoff(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    max_retries: int = 5,
    base_delay: float = 1.5,
) -> httpx.Response | None:
    """Execute HTTP request with polite exponential backoff + jitter on 429/5xx."""
    for attempt in range(max_retries):
        try:
            resp = client.request(method, url, params=params, json=json_body)
            if resp.status_code == 200:
                return resp
            if resp.status_code == 404:
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if resp.status_code == 429 and retry_after:
                    try:
                        if float(retry_after) > 120.0:
                            logger.warning("HTTP 429 with Retry-After=%ss (>120s) on %s; aborting retries.", retry_after, url)
                            return resp
                    except ValueError:
                        pass
                wait_s = base_delay * (2**attempt) + random.uniform(0.2, 0.9)
                if retry_after:
                    try:
                        wait_s = max(wait_s, float(retry_after) + 0.5)
                    except ValueError:
                        pass
                wait_s = min(wait_s, 45.0)
                logger.debug("HTTP %s on %s (attempt %d/%d); sleeping %.1fs", resp.status_code, url, attempt + 1, max_retries, wait_s)
                time.sleep(wait_s)
                continue
            return resp
        except httpx.HTTPError as exc:
            wait_s = min(base_delay * (2**attempt) + random.uniform(0.2, 0.8), 30.0)
            logger.debug("HTTPError %s on %s (attempt %d/%d); sleeping %.1fs", exc, url, attempt + 1, max_retries, wait_s)
            time.sleep(wait_s)
    return None


def _load_checkpoint(ckpt_path: Path, states: dict[str, dict[str, Any]]) -> None:
    if not ckpt_path.exists():
        return
    loaded = 0
    with ckpt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            key = rec.get("key")
            if key in states:
                states[key].update(rec)
                loaded += 1
    logger.info("Loaded %d checkpoint records from %s", loaded, ckpt_path)


def _append_checkpoint(ckpt_path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _mark_tier_done(state: dict[str, Any], tier: int) -> None:
    tiers = list(state.get("tiers_done") or [])
    if tier not in tiers:
        tiers.append(tier)
    state["tiers_done"] = sorted(tiers)


def _run_s2_batch_for_keys(
    keys: list[str],
    id_lookup: dict[str, str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    batch_size: int = 200,
    tier_tag: int | None = 1,
) -> None:
    for start in range(0, len(keys), batch_size):
        chunk_keys = keys[start : start + batch_size]
        chunk_ids = [id_lookup[k] for k in chunk_keys]
        api_stats["s2_batch_queries"] += 1
        resp = _request_with_backoff(
            client,
            "POST",
            "https://api.semanticscholar.org/graph/v1/paper/batch",
            params={"fields": _S2_FIELDS},
            json_body={"ids": chunk_ids},
            max_retries=6,
            base_delay=2.0,
        )
        updated: list[dict[str, Any]] = []
        if resp is not None and resp.status_code == 200:
            payloads = resp.json()
            if isinstance(payloads, list):
                for k, payload in zip(chunk_keys, payloads):
                    st = states[k]
                    if isinstance(payload, dict):
                        _merge_s2_payload(st, payload)
                    if tier_tag is not None:
                        _mark_tier_done(st, tier_tag)
                    updated.append(st)
        else:
            api_stats["s2_batch_failures"] += 1
            logger.warning("S2 batch failed for chunk %d..%d (status=%s)", start, start + len(chunk_keys), getattr(resp, "status_code", None))
        _append_checkpoint(ckpt_path, updated)
        time.sleep(1.35)


def _run_openalex_batch(
    keys: list[str],
    filter_values: dict[str, str],
    filter_field: str,
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    mailto: str,
    batch_size: int = 50,
    parallel_workers: int = 4,
    tier_tag: int | None = 2,
) -> None:
    # Deduplicate query values per batch while mapping back to all matching keys
    chunks: list[list[str]] = [keys[i : i + batch_size] for i in range(0, len(keys), batch_size)]

    def _fetch_chunk(chunk_keys: list[str]) -> tuple[list[str], list[dict[str, Any]] | None]:
        val_to_keys: dict[str, list[str]] = {}
        for k in chunk_keys:
            v = filter_values[k]
            val_to_keys.setdefault(v, []).append(k)
        filter_str = f"{filter_field}:" + "|".join(val_to_keys.keys())
        resp = _request_with_backoff(
            client,
            "GET",
            "https://api.openalex.org/works",
            params={
                "filter": filter_str,
                "select": _OA_SELECT,
                "per-page": min(200, max(50, len(val_to_keys) * 2)),
                "mailto": mailto,
            },
            max_retries=5,
            base_delay=1.0,
        )
        if resp is not None and resp.status_code == 200:
            return chunk_keys, resp.json().get("results") or []
        return chunk_keys, None

    with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
        futures = [pool.submit(_fetch_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            api_stats["openalex_batch_queries"] += 1
            chunk_keys, results = fut.result()
            if results is None:
                api_stats["openalex_batch_failures"] += 1
                continue
            by_doi: dict[str, dict[str, Any]] = {}
            by_wid: dict[str, dict[str, Any]] = {}
            for w in results:
                if not isinstance(w, dict):
                    continue
                wid = normalize_openalex_id(w.get("id"))
                if wid:
                    by_wid[wid] = w
                wdoi = normalize_doi(w.get("doi"))
                if wdoi:
                    by_doi[wdoi] = w
            updated: list[dict[str, Any]] = []
            for k in chunk_keys:
                st = states[k]
                if filter_field == "doi":
                    d = normalize_doi(filter_values[k])
                    work = by_doi.get(d)
                else:
                    wid = normalize_openalex_id(filter_values[k])
                    work = by_wid.get(wid)
                if work is not None:
                    _merge_openalex_payload(st, work)
                if tier_tag is not None:
                    _mark_tier_done(st, tier_tag)
                updated.append(st)
            _append_checkpoint(ckpt_path, updated)


def _needs_enrichment_tier3(st: dict[str, Any]) -> bool:
    if st["is_non_paper_header"] == 1:
        return False
    has_text = bool(st["abstract"]) or bool(st["tldr"])
    has_refs = len(st["refs_raw"]) > 0
    return (not has_text) or (not has_refs)


def _needs_enrichment_tier4(st: dict[str, Any]) -> bool:
    if st["is_non_paper_header"] == 1:
        return False
    has_text = bool(st["abstract"]) or bool(st["tldr"])
    has_refs = len(st["refs_raw"]) > 0
    return (not has_text) or (not has_refs)


def _tier3_crossref_doi_enrich(
    keys: list[str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    mailto: str,
    parallel_workers: int,
) -> None:
    if not keys:
        return

    def _fetch_one(k: str) -> tuple[str, dict[str, Any] | None]:
        doi = states[k]["resolved_doi"]
        resp = _request_with_backoff(
            client,
            "GET",
            f"https://api.crossref.org/works/{doi}",
            params={"mailto": mailto},
            max_retries=4,
            base_delay=1.0,
        )
        if resp is not None and resp.status_code == 200:
            return k, resp.json().get("message")
        return k, None

    updated: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
        futures = [pool.submit(_fetch_one, k) for k in keys]
        for fut in as_completed(futures):
            api_stats["crossref_doi_queries"] += 1
            k, msg = fut.result()
            if msg:
                _merge_crossref_payload(states[k], msg)
                updated.append(states[k])
            if len(updated) >= 50:
                _append_checkpoint(ckpt_path, updated)
                updated = []
    _append_checkpoint(ckpt_path, updated)


def _tier3_openalex_search(
    keys: list[str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    mailto: str,
    threshold: float,
    parallel_workers: int,
) -> None:
    if not keys:
        return

    updated: list[dict[str, Any]] = []
    for k in keys:
        st = states[k]
        q_title = clean_markup_text(st["title"])
        q_year = int(st["year"])
        if not q_title:
            continue
        api_stats["openalex_search_queries"] += 1
        resp = _request_with_backoff(
            client,
            "GET",
            "https://api.openalex.org/works",
            params={"search": q_title, "select": _OA_SELECT, "per-page": 5, "mailto": mailto},
            max_retries=3,
            base_delay=1.0,
        )
        if resp is None:
            continue
        if resp.status_code == 429:
            logger.warning("OpenAlex search budget/rate-limit reached; skipping remaining Tier 3b OpenAlex search queries.")
            break
        if resp.status_code != 200:
            continue
        for cand in resp.json().get("results") or []:
            cand_title = str(cand.get("title") or "")
            cand_year = _parse_year(cand.get("publication_year"))
            if is_strict_title_year_match(q_title, q_year, cand_title, cand_year, threshold=threshold):
                _merge_openalex_payload(st, cand)
                updated.append(st)
                break
        if len(updated) >= 25:
            _append_checkpoint(ckpt_path, updated)
            updated = []
        time.sleep(0.12)
    _append_checkpoint(ckpt_path, updated)


def _tier3_s2_title_match(
    keys: list[str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    threshold: float,
) -> None:
    if not keys:
        return
    updated: list[dict[str, Any]] = []
    consec_fail = 0
    for k in keys:
        st = states[k]
        q_title = clean_markup_text(st["title"])
        q_year = int(st["year"])
        if not q_title:
            continue
        api_stats["s2_title_match_queries"] += 1
        resp = _request_with_backoff(
            client,
            "GET",
            "https://api.semanticscholar.org/graph/v1/paper/search/match",
            params={"query": q_title, "fields": _S2_FIELDS},
            max_retries=4,
            base_delay=1.5,
        )
        if resp is not None and resp.status_code == 200:
            consec_fail = 0
            data = resp.json().get("data") or []
            for cand in data:
                cand_title = str(cand.get("title") or "")
                cand_year = _parse_year(cand.get("year"))
                if is_strict_title_year_match(q_title, q_year, cand_title, cand_year, threshold=threshold):
                    _merge_s2_payload(st, cand)
                    updated.append(st)
                    break
        elif resp is not None and resp.status_code == 404:
            consec_fail = 0
        else:
            consec_fail += 1
            if consec_fail >= 5:
                logger.warning("S2 title match hit %d consecutive rate-limit/failures; stopping Tier 3c cleanly.", consec_fail)
                break
        if len(updated) >= 25:
            _append_checkpoint(ckpt_path, updated)
            updated = []
        time.sleep(1.25)
    _append_checkpoint(ckpt_path, updated)


def _tier3_crossref_search(
    keys: list[str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    mailto: str,
    threshold: float,
    parallel_workers: int,
) -> None:
    if not keys:
        return

    def _search_one(k: str) -> tuple[str, dict[str, Any] | None]:
        st = states[k]
        q_title = clean_markup_text(st["title"])
        q_year = int(st["year"])
        if not q_title:
            return k, None
        resp = _request_with_backoff(
            client,
            "GET",
            "https://api.crossref.org/works",
            params={"query.bibliographic": f"{q_title} {q_year}", "rows": 5, "mailto": mailto},
            max_retries=4,
            base_delay=1.0,
        )
        if resp is None or resp.status_code != 200:
            return k, None
        items = (resp.json().get("message") or {}).get("items") or []
        for cand in items:
            titles = cand.get("title") or []
            cand_title = str(titles[0]) if titles else ""
            cand_year = None
            for date_key in ("published-print", "published-online", "issued", "created"):
                parts = ((cand.get(date_key) or {}).get("date-parts") or [[]])[0]
                if parts:
                    cand_year = _parse_year(parts[0])
                    if cand_year is not None:
                        break
            if is_strict_title_year_match(q_title, q_year, cand_title, cand_year, threshold=threshold):
                return k, cand
        return k, None

    updated: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
        futures = [pool.submit(_search_one, k) for k in keys]
        for fut in as_completed(futures):
            api_stats["crossref_search_queries"] += 1
            k, item = fut.result()
            if item:
                _merge_crossref_payload(states[k], item)
                updated.append(states[k])
            if len(updated) >= 50:
                _append_checkpoint(ckpt_path, updated)
                updated = []
    _append_checkpoint(ckpt_path, updated)


def _parse_arxiv_atom(xml_text: str) -> list[dict[str, Any]]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return entries
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        sum_el = entry.find("atom:summary", ns)
        pub_el = entry.find("atom:published", ns)
        id_el = entry.find("atom:id", ns)
        authors = []
        for au in entry.findall("atom:author", ns):
            nm = au.find("atom:name", ns)
            if nm is not None and nm.text:
                authors.append(nm.text.strip())
        arxiv_id = ""
        if id_el is not None and id_el.text:
            arxiv_id = id_el.text.rstrip("/").rsplit("/", 1)[-1].split("v")[0]
        entries.append(
            {
                "arxiv_id": arxiv_id,
                "title": clean_markup_text(title_el.text if title_el is not None else ""),
                "abstract": clean_markup_text(sum_el.text if sum_el is not None else ""),
                "year": _parse_year(pub_el.text if pub_el is not None else None),
                "authors": authors,
            }
        )
    return entries


def _tier4_arxiv_enrich(
    keys: list[str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    threshold: float = 0.92,
) -> None:
    if not keys:
        return

    # 4a. Exact arXiv ID batch lookup for papers with arxiv_id from S2
    id_keys = [k for k in keys if states[k].get("arxiv_id") and not states[k]["abstract"]]
    for start in range(0, len(id_keys), 20):
        chunk = id_keys[start : start + 20]
        id_list = ",".join(states[k]["arxiv_id"] for k in chunk)
        api_stats["arxiv_queries"] += 1
        resp = _request_with_backoff(
            client,
            "GET",
            "https://export.arxiv.org/api/query",
            params={"id_list": id_list, "max_results": len(chunk)},
            max_retries=4,
            base_delay=3.0,
        )
        if resp is not None and resp.status_code == 200:
            entries = _parse_arxiv_atom(resp.text)
            by_aid = {e["arxiv_id"]: e for e in entries if e.get("arxiv_id")}
            updated: list[dict[str, Any]] = []
            for k in chunk:
                st = states[k]
                hit = by_aid.get(st["arxiv_id"])
                if hit and hit["abstract"]:
                    st["abstract"] = hit["abstract"]
                    st["abstract_source"] = "arxiv"
                    for nm in hit["authors"]:
                        c = canonicalize_author(nm)
                        if c and c not in st["recovered_authors"]:
                            st["recovered_authors"].append(c)
                    st["match_sources"] = _dedup_preserve(list(st["match_sources"]) + ["arxiv"])
                    st["fetched_utc"] = _utc_now_iso()
                    updated.append(st)
            _append_checkpoint(ckpt_path, updated)
        time.sleep(3.1)

    # 4b. Title search fallback on arXiv for rows still missing abstract_or_tldr
    title_keys = [
        k for k in keys if not states[k]["abstract"] and not states[k]["tldr"] and states[k]["is_non_paper_header"] == 0
    ]
    updated_title: list[dict[str, Any]] = []
    consec_arxiv_err = 0
    for k in title_keys:
        st = states[k]
        q_title = clean_markup_text(st["title"])
        if not q_title:
            continue
        toks = normalize_title_tokens(q_title)[:10]
        if len(toks) < 3:
            continue
        query_expr = " AND ".join(f"ti:{tok}" for tok in toks)
        api_stats["arxiv_queries"] += 1
        resp = _request_with_backoff(
            client,
            "GET",
            "https://export.arxiv.org/api/query",
            params={"search_query": query_expr, "max_results": 3},
            max_retries=1,
            base_delay=3.0,
        )
        if resp is not None and resp.status_code == 200:
            consec_arxiv_err = 0
            for hit in _parse_arxiv_atom(resp.text):
                if is_strict_title_year_match(q_title, int(st["year"]), hit["title"], hit["year"], threshold=threshold):
                    if hit["arxiv_id"] and not st["arxiv_id"]:
                        st["arxiv_id"] = hit["arxiv_id"]
                    if hit["abstract"] and not st["abstract"]:
                        st["abstract"] = hit["abstract"]
                        st["abstract_source"] = "arxiv"
                    for nm in hit["authors"]:
                        c = canonicalize_author(nm)
                        if c and c not in st["recovered_authors"]:
                            st["recovered_authors"].append(c)
                    st["match_sources"] = _dedup_preserve(list(st["match_sources"]) + ["arxiv"])
                    st["fetched_utc"] = _utc_now_iso()
                    updated_title.append(st)
                    break
        else:
            consec_arxiv_err += 1
            if resp is not None and resp.status_code == 429:
                logger.warning("arXiv rate-limited; stopping remaining arXiv title queries cleanly.")
                break
            if consec_arxiv_err >= 3:
                logger.warning("arXiv timed out/errored %d times consecutively; stopping remaining arXiv title queries.", consec_arxiv_err)
                break
        if len(updated_title) >= 15:
            _append_checkpoint(ckpt_path, updated_title)
            updated_title = []
        time.sleep(3.1)
    _append_checkpoint(ckpt_path, updated_title)


def _tier4_dblp_enrich(
    keys: list[str],
    states: dict[str, dict[str, Any]],
    client: httpx.Client,
    ckpt_path: Path,
    api_stats: dict[str, int],
    threshold: float = 0.92,
) -> None:
    if not keys:
        return
    updated: list[dict[str, Any]] = []
    for k in keys:
        st = states[k]
        q_title = clean_markup_text(st["title"])
        q_year = int(st["year"])
        if not q_title:
            continue
        api_stats["dblp_queries"] += 1
        try:
            resp = client.get(
                "https://dblp.org/search/publ/api",
                params={"q": q_title, "format": "json", "h": 5},
            )
        except httpx.HTTPError:
            continue
        # Respect anti-bot PoW gates: never attempt to solve/bypass 202 HTML challenges
        if resp.status_code != 200 or "application/json" not in resp.headers.get("content-type", "").lower():
            api_stats["dblp_antibot_skipped"] += 1
            logger.info("DBLP returned status=%s (non-JSON/anti-bot gate); skipping DBLP cleanly.", resp.status_code)
            break
        hits = (((resp.json().get("result") or {}).get("hits") or {}).get("hit")) or []
        for h in hits:
            info = h.get("info") or {}
            cand_title = str(info.get("title") or "")
            cand_year = _parse_year(info.get("year"))
            if is_strict_title_year_match(q_title, q_year, cand_title, cand_year, threshold=threshold):
                doi = normalize_doi(info.get("doi"))
                if doi and not st["resolved_doi"]:
                    st["resolved_doi"] = doi
                if st["biblio_pages"] < 0 and info.get("pages"):
                    pages = _parse_biblio_pages(None, None, info.get("pages"))
                    if pages > 0:
                        st["biblio_pages"] = pages
                au_block = (info.get("authors") or {}).get("author") or []
                if isinstance(au_block, dict):
                    au_block = [au_block]
                for a in au_block:
                    nm = a.get("text") if isinstance(a, dict) else str(a)
                    c = canonicalize_author(nm)
                    if c and c not in st["recovered_authors"]:
                        st["recovered_authors"].append(c)
                st["match_sources"] = _dedup_preserve(list(st["match_sources"]) + ["dblp"])
                st["fetched_utc"] = _utc_now_iso()
                updated.append(st)
                break
        time.sleep(0.5)
    _append_checkpoint(ckpt_path, updated)


def _finalize_row(st: dict[str, Any]) -> dict[str, Any]:
    self_oa = f"OA:{st['openalex_id']}" if st["openalex_id"] else ""
    self_s2 = f"S2:{st['s2_paper_id'].lower()}" if st["s2_paper_id"] else ""
    self_doi = f"DOI:{st['resolved_doi'].lower()}" if st["resolved_doi"] else ""
    self_init_doi = f"DOI:{st['init_doi'].lower()}" if st["init_doi"] else ""
    self_init_s2 = f"S2:{st['init_s2_id'].lower()}" if st["init_s2_id"] else ""
    forbidden_self = {x for x in (self_oa, self_s2, self_doi, self_init_doi, self_init_s2) if x}

    canonical_refs = sorted(
        {
            r
            for r in st.get("refs_raw") or []
            if r and r not in forbidden_self
        }
    )

    abstract = str(st.get("abstract") or "").strip()
    tldr = str(st.get("tldr") or "").strip()
    has_abs = int(bool(abstract))
    has_tldr = int(bool(tldr))
    has_abs_or_tldr = int(bool(has_abs or has_tldr))
    abs_src = str(st.get("abstract_source") or "none")
    if not has_abs and has_tldr:
        abs_src = "s2_tldr_only"
    elif not has_abs and not has_tldr:
        abs_src = "none"

    cited_by = max(int(st.get("oa_cited_by_count") or 0), int(st.get("s2_citation_count") or 0))
    ref_count_api = max(int(st.get("s2_reference_count") or 0), len(canonical_refs))
    topics = _dedup_preserve([str(x).strip().lower() for x in (st.get("topics") or []) if str(x).strip()])
    insts = _dedup_preserve([str(x).strip().lower() for x in (st.get("institutions") or []) if str(x).strip()])
    authors = _dedup_preserve([str(x).strip().lower() for x in (st.get("recovered_authors") or []) if str(x).strip()])

    return {
        "split": str(st["split"]),
        "row_idx": np.int64(st["row_idx"]),
        "id": np.int64(st["id"]),
        "venue": str(st["venue"]),
        "year": np.int64(st["year"]),
        "is_non_paper_header": np.int8(st["is_non_paper_header"]),
        "is_author_missing_raw": np.int8(st["is_author_missing_raw"]),
        "openalex_id": str(st.get("openalex_id") or ""),
        "s2_paper_id": str(st.get("s2_paper_id") or ""),
        "resolved_doi": str(st.get("resolved_doi") or ""),
        "abstract": abstract,
        "tldr": tldr,
        "abstract_source": abs_src,
        "has_abstract": np.int8(has_abs),
        "has_tldr": np.int8(has_tldr),
        "has_abstract_or_tldr": np.int8(has_abs_or_tldr),
        "canonical_refs_json": json.dumps(canonical_refs, ensure_ascii=False),
        "n_canonical_refs": np.int32(len(canonical_refs)),
        "reference_count_api": np.int32(ref_count_api),
        "cited_by_count": np.int32(cited_by),
        "influential_citation_count": np.int32(int(st.get("influential_citation_count") or 0)),
        "counts_by_year_json": json.dumps(st.get("counts_by_year") or {}, sort_keys=True),
        "topics_json": json.dumps(topics, ensure_ascii=False),
        "institutions_json": json.dumps(insts, ensure_ascii=False),
        "recovered_authors_json": json.dumps(authors, ensure_ascii=False),
        "recovered_n_authors": np.int32(len(authors)),
        "biblio_pages": np.int32(int(st.get("biblio_pages", -1))),
        "work_type": str(st.get("work_type") or ""),
        "match_sources_json": json.dumps(_dedup_preserve(list(st.get("match_sources") or [])), ensure_ascii=False),
        "fetched_utc": str(st.get("fetched_utc") or _utc_now_iso()),
        "cited_ai_ml_ratio": np.float32(np.clip(float(st.get("cited_ai_ml_ratio", 0.0) or 0.0), 0.0, 1.0)),
    }


def _compute_subset_stats(df: pd.DataFrame) -> dict[str, Any]:
    n = int(len(df))
    if n == 0:
        return {"n": 0}
    real = df[df["is_non_paper_header"] == 0]
    n_real = int(len(real))
    return {
        "n_all": n,
        "n_real_papers": n_real,
        "has_abstract_pct": round(100.0 * float(df["has_abstract"].mean()), 2),
        "has_tldr_pct": round(100.0 * float(df["has_tldr"].mean()), 2),
        "has_abstract_or_tldr_pct": round(100.0 * float(df["has_abstract_or_tldr"].mean()), 2),
        "has_refs_pct": round(100.0 * float((df["n_canonical_refs"] > 0).mean()), 2),
        "real_has_abstract_or_tldr_pct": round(100.0 * float(real["has_abstract_or_tldr"].mean()), 2) if n_real else 0.0,
        "real_has_refs_pct": round(100.0 * float((real["n_canonical_refs"] > 0).mean()), 2) if n_real else 0.0,
        "recovered_authors_pct": round(100.0 * float((df["recovered_n_authors"] > 0).mean()), 2),
        "resolved_doi_pct": round(100.0 * float((df["resolved_doi"] != "").mean()), 2),
        "openalex_matched_pct": round(100.0 * float((df["openalex_id"] != "").mean()), 2),
        "s2_matched_pct": round(100.0 * float((df["s2_paper_id"] != "").mean()), 2),
    }


def build_audit_report(df: pd.DataFrame, api_stats: dict[str, int], fetched_utc: str) -> dict[str, Any]:
    """Compute coverage, parity, and per-venue audit JSON."""
    train_all = df[df["split"] == "train"]
    train_ge713 = train_all[train_all["id"] >= 713]
    test_all = df[df["split"] == "test"]

    venue_breakdown: dict[str, dict[str, Any]] = {}
    for split_name, sub in [("train_all", train_all), ("train_ge713", train_ge713), ("test", test_all)]:
        venue_breakdown[split_name] = {}
        for v in sorted(sub["venue"].unique()):
            venue_breakdown[split_name][v] = _compute_subset_stats(sub[sub["venue"] == v])

    s_ge = _compute_subset_stats(train_ge713)
    s_te = _compute_subset_stats(test_all)
    parity_abs_diff = round(abs(s_ge["has_abstract_or_tldr_pct"] - s_te["has_abstract_or_tldr_pct"]), 2)
    refs_parity_abs_diff = round(abs(s_ge["has_refs_pct"] - s_te["has_refs_pct"]), 2)

    return {
        "fetched_utc": fetched_utc,
        "total_rows": int(len(df)),
        "api_queries": api_stats,
        "abstract_source_counts": {str(k): int(v) for k, v in df["abstract_source"].value_counts().items()},
        "overall": _compute_subset_stats(df),
        "train_all": _compute_subset_stats(train_all),
        "train_ge713": s_ge,
        "test": s_te,
        "parity_gate": {
            "train_ge713_abs_or_tldr_pct": s_ge["has_abstract_or_tldr_pct"],
            "test_abs_or_tldr_pct": s_te["has_abstract_or_tldr_pct"],
            "abs_diff_pct": parity_abs_diff,
            "train_ge713_refs_pct": s_ge["has_refs_pct"],
            "test_refs_pct": s_te["has_refs_pct"],
            "refs_abs_diff_pct": refs_parity_abs_diff,
            "passed": bool(
                s_ge["has_abstract_or_tldr_pct"] >= 90.0
                and s_te["has_abstract_or_tldr_pct"] >= 90.0
                and parity_abs_diff <= 3.0
                and s_ge["has_refs_pct"] >= 85.0
                and s_te["has_refs_pct"] >= 85.0
            ),
        },
        "per_venue": venue_breakdown,
    }


def run_enrichment_pipeline(cfg_path: str | Path = "configs/session3.yaml") -> pd.DataFrame:
    """Execute symmetric 4-tier scholarly enrichment waterfall with resume checkpointing."""
    root = resolve_project_root()
    cfg_file = Path(cfg_path)
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    enr_cfg = raw_cfg.get("enrichment", {}) or {}
    oa_batch_size = int(enr_cfg.get("openalex_batch_size", 50))
    s2_batch_size = int(enr_cfg.get("s2_batch_size", 200))
    cr_thresh = float(enr_cfg.get("crossref_title_threshold", 0.90))
    parallel_workers = int(enr_cfg.get("parallel_workers", 4))
    mailto = str(enr_cfg.get("mailto", os.environ.get("OPENALEX_MAILTO", "research@example.org")))

    out_parquet = root / str(raw_cfg.get("external_enrichment_path", "data/external/scholarly_enrichment.parquet"))
    out_audit = root / str(raw_cfg.get("enrichment_audit_path", "data/external/enrichment_audit.json"))
    ckpt_path = root / str(raw_cfg.get("enrichment_checkpoint_path", "data/external/enrichment_checkpoint.jsonl"))
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    train_clean = pd.read_parquet(root / "artifacts/session1/train_clean.parquet")
    test_clean = pd.read_parquet(root / "artifacts/session1/test_clean.parquet")
    doi_train = pd.read_parquet(root / "artifacts/session1/doi_forensics_train.parquet")
    doi_test = pd.read_parquet(root / "artifacts/session1/doi_forensics_test.parquet")

    train_clean = train_clean.reset_index(drop=True)
    test_clean = test_clean.reset_index(drop=True)
    doi_train = doi_train.reset_index(drop=True)
    doi_test = doi_test.reset_index(drop=True)

    rows_meta: list[dict[str, Any]] = []
    for split_name, df_c, df_d in [("train", train_clean, doi_train), ("test", test_clean, doi_test)]:
        for idx in range(len(df_c)):
            r = df_c.iloc[idx]
            d = df_d.iloc[idx]
            rows_meta.append(
                {
                    "split": split_name,
                    "row_idx": idx,
                    "id": int(r["id"]),
                    "venue": str(r["venue"]).strip().lower(),
                    "year": int(r["year"]),
                    "title": str(r["title"]),
                    "clean_title": str(r["clean_title"]),
                    "clean_doi": str(r["clean_doi"]),
                    "is_non_paper_header": int(d["is_non_paper_header"]),
                    "is_corrupted_ceur": int(d["is_corrupted_ceur"]),
                    "is_author_missing_raw": int(r["is_author_missing"]),
                }
            )

    ordered_keys = [f"{r['split']}:{r['row_idx']}" for r in rows_meta]
    states: dict[str, dict[str, Any]] = {f"{r['split']}:{r['row_idx']}": _empty_state(r) for r in rows_meta}
    _load_checkpoint(ckpt_path, states)

    api_stats: dict[str, int] = {
        "s2_batch_queries": 0,
        "s2_batch_failures": 0,
        "openalex_batch_queries": 0,
        "openalex_batch_failures": 0,
        "crossref_doi_queries": 0,
        "openalex_search_queries": 0,
        "s2_title_match_queries": 0,
        "crossref_search_queries": 0,
        "arxiv_queries": 0,
        "dblp_queries": 0,
        "dblp_antibot_skipped": 0,
    }

    headers = {"User-Agent": f"CO3029-PaperRanking/1.0 (mailto:{mailto})"}
    with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
        # ---------------- TIER 1: Semantic Scholar Batch API ----------------
        t1_keys = []
        t1_lookup: dict[str, str] = {}
        for k in ordered_keys:
            st = states[k]
            if 1 in st.get("tiers_done", []):
                continue
            if st["init_s2_id"]:
                t1_keys.append(k)
                t1_lookup[k] = st["init_s2_id"]
            elif st["init_doi"]:
                t1_keys.append(k)
                t1_lookup[k] = f"DOI:{st['init_doi']}"
        logger.info("[Tier 1] S2 batch pending keys: %d", len(t1_keys))
        if t1_keys:
            _run_s2_batch_for_keys(t1_keys, t1_lookup, states, client, ckpt_path, api_stats, batch_size=s2_batch_size, tier_tag=1)

        # ---------------- TIER 2: OpenAlex Batch API ----------------
        # 2a. Batch by resolved_doi (covers original DOIs + S2-recovered DOIs!)
        t2_doi_keys = []
        t2_doi_vals: dict[str, str] = {}
        for k in ordered_keys:
            st = states[k]
            if 2 in st.get("tiers_done", []):
                continue
            if st["resolved_doi"]:
                t2_doi_keys.append(k)
                t2_doi_vals[k] = f"https://doi.org/{st['resolved_doi']}"
        logger.info("[Tier 2a] OpenAlex DOI batch pending keys: %d", len(t2_doi_keys))
        if t2_doi_keys:
            _run_openalex_batch(
                t2_doi_keys,
                t2_doi_vals,
                "doi",
                states,
                client,
                ckpt_path,
                api_stats,
                mailto=mailto,
                batch_size=oa_batch_size,
                parallel_workers=parallel_workers,
                tier_tag=2,
            )

        # 2b. Batch by S2 MAG->OpenAlex W-ID for rows still missing OpenAlex match
        t2_wid_keys = []
        t2_wid_vals: dict[str, str] = {}
        for k in ordered_keys:
            st = states[k]
            if st["openalex_id"] and "openalex" not in st.get("match_sources", []):
                t2_wid_keys.append(k)
                t2_wid_vals[k] = st["openalex_id"]
        logger.info("[Tier 2b] OpenAlex W-ID (from S2 MAG) batch pending keys: %d", len(t2_wid_keys))
        if t2_wid_keys:
            _run_openalex_batch(
                t2_wid_keys,
                t2_wid_vals,
                "ids.openalex",
                states,
                client,
                ckpt_path,
                api_stats,
                mailto=mailto,
                batch_size=oa_batch_size,
                parallel_workers=parallel_workers,
                tier_tag=2,
            )

        # ---------------- TIER 3: CrossRef & OpenAlex & S2 Strict Title+Year ----------------
        t3_pending = [k for k in ordered_keys if 3 not in states[k].get("tiers_done", []) and _needs_enrichment_tier3(states[k])]
        logger.info("[Tier 3] Rows needing abstract or refs (non-paper skipped): %d", len(t3_pending))
        if t3_pending:
            # 3a. CrossRef /works/{doi} for known DOIs missing abstract or refs
            cr_doi_keys = [
                k for k in t3_pending
                if states[k]["resolved_doi"] and (not states[k]["abstract"] or not states[k]["refs_raw"])
            ]
            logger.info("[Tier 3a] CrossRef DOI lookup: %d", len(cr_doi_keys))
            _tier3_crossref_doi_enrich(cr_doi_keys, states, client, ckpt_path, api_stats, mailto, parallel_workers)

            # 3b. CrossRef bibliographic strict search for rows still missing abstract or doi
            cr_search_keys = [k for k in t3_pending if not states[k]["abstract"] or not states[k]["resolved_doi"]]
            logger.info("[Tier 3b] CrossRef bibliographic strict search: %d", len(cr_search_keys))
            _tier3_crossref_search(cr_search_keys, states, client, ckpt_path, api_stats, mailto, cr_thresh, parallel_workers)

            # 3c. OpenAlex search= for rows still missing abstract or refs
            oa_search_keys = [k for k in t3_pending if _needs_enrichment_tier3(states[k])]
            logger.info("[Tier 3c] OpenAlex strict title+year search: %d", len(oa_search_keys))
            _tier3_openalex_search(oa_search_keys, states, client, ckpt_path, api_stats, mailto, cr_thresh, parallel_workers)

            # 3d. S2 /paper/search/match for rows still missing abstract/tldr
            s2_match_keys = [
                k for k in t3_pending
                if (not states[k]["abstract"] and not states[k]["tldr"])
            ]
            logger.info("[Tier 3d] S2 strict title match: %d", len(s2_match_keys))
            _tier3_s2_title_match(s2_match_keys, states, client, ckpt_path, api_stats, cr_thresh)

            # 3e. Backfill newly discovered DOIs / MAG W-IDs / S2 IDs from Tier 3!
            new_oa_doi_keys = [
                k for k in t3_pending if states[k]["resolved_doi"] and "openalex" not in states[k]["match_sources"]
            ]
            if new_oa_doi_keys:
                logger.info("[Tier 3e] OpenAlex backfill on Tier-3 DOIs: %d", len(new_oa_doi_keys))
                _run_openalex_batch(
                    new_oa_doi_keys,
                    {k: f"https://doi.org/{states[k]['resolved_doi']}" for k in new_oa_doi_keys},
                    "doi",
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    mailto=mailto,
                    batch_size=oa_batch_size,
                    parallel_workers=parallel_workers,
                    tier_tag=None,
                )
            new_oa_wid_keys = [
                k for k in t3_pending if states[k]["openalex_id"] and "openalex" not in states[k]["match_sources"]
            ]
            if new_oa_wid_keys:
                logger.info("[Tier 3e] OpenAlex backfill on Tier-3 W-IDs: %d", len(new_oa_wid_keys))
                _run_openalex_batch(
                    new_oa_wid_keys,
                    {k: states[k]["openalex_id"] for k in new_oa_wid_keys},
                    "ids.openalex",
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    mailto=mailto,
                    batch_size=oa_batch_size,
                    parallel_workers=parallel_workers,
                    tier_tag=None,
                )
            new_s2_keys = [
                k for k in t3_pending
                if "s2" not in states[k]["match_sources"] and (states[k]["s2_paper_id"] or states[k]["resolved_doi"])
            ]
            if new_s2_keys:
                logger.info("[Tier 3e] S2 backfill on Tier-3 IDs: %d", len(new_s2_keys))
                _run_s2_batch_for_keys(
                    new_s2_keys,
                    {k: (states[k]["s2_paper_id"] or f"DOI:{states[k]['resolved_doi']}") for k in new_s2_keys},
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    batch_size=s2_batch_size,
                    tier_tag=None,
                )

            # Mark Tier 3 done on pending keys
            done_records = []
            for k in t3_pending:
                _mark_tier_done(states[k], 3)
                done_records.append(states[k])
            _append_checkpoint(ckpt_path, done_records)

        # ---------------- TIER 4: arXiv & DBLP Fallback ----------------
        t4_pending = [k for k in ordered_keys if 4 not in states[k].get("tiers_done", []) and _needs_enrichment_tier4(states[k])]
        logger.info("[Tier 4] Rows remaining for arXiv/DBLP fallback: %d", len(t4_pending))
        if t4_pending:
            _tier4_arxiv_enrich(t4_pending, states, client, ckpt_path, api_stats, threshold=0.92)
            dblp_keys = [k for k in t4_pending if _needs_enrichment_tier4(states[k])]
            _tier4_dblp_enrich(dblp_keys, states, client, ckpt_path, api_stats, threshold=0.92)

            # Backfill any newly discovered DOIs from DBLP or arXiv IDs
            t4_new_doi_keys = [
                k for k in t4_pending if states[k]["resolved_doi"] and "openalex" not in states[k]["match_sources"]
            ]
            if t4_new_doi_keys:
                _run_openalex_batch(
                    t4_new_doi_keys,
                    {k: f"https://doi.org/{states[k]['resolved_doi']}" for k in t4_new_doi_keys},
                    "doi",
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    mailto=mailto,
                    batch_size=oa_batch_size,
                    parallel_workers=parallel_workers,
                    tier_tag=None,
                )
            t4_new_s2_keys = [
                k for k in t4_pending if "s2" not in states[k]["match_sources"] and (states[k]["resolved_doi"] or states[k]["arxiv_id"])
            ]
            if t4_new_s2_keys:
                _run_s2_batch_for_keys(
                    t4_new_s2_keys,
                    {
                        k: (f"DOI:{states[k]['resolved_doi']}" if states[k]["resolved_doi"] else f"ARXIV:{states[k]['arxiv_id']}")
                        for k in t4_new_s2_keys
                    },
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    batch_size=s2_batch_size,
                    tier_tag=None,
                )

            done_t4 = []
            for k in t4_pending:
                _mark_tier_done(states[k], 4)
                done_t4.append(states[k])
            _append_checkpoint(ckpt_path, done_t4)

    final_rows = [_finalize_row(states[k]) for k in ordered_keys]
    out_df = pd.DataFrame(final_rows)
    out_df.to_parquet(out_parquet, index=False)

    audit = build_audit_report(out_df, api_stats, _utc_now_iso())
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    with out_audit.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)

    logger.info("Saved %d rows to %s", len(out_df), out_parquet)
    logger.info("Parity gate: %s", json.dumps(audit["parity_gate"]))
    return out_df


_AI_ML_REF_KEYWORDS = (
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "neural network",
    "neural",
    "explainable",
    "xai",
    "probabilistic",
    "bayesian",
    "reinforcement",
    "natural language",
    "language model",
    "computer vision",
    "data mining",
    "pattern recognition",
    "statistical learning",
    "generative",
    "transformer",
    "adversarial",
    "clustering",
    "recommender",
    "decision tree",
    "random forest",
    "support vector",
    "representation learning",
    "graph neural",
)

_LOGIC_FM_REF_KEYWORDS = (
    "formal methods",
    "formal verification",
    "model checking",
    "automata",
    "automaton",
    "temporal logic",
    "modal logic",
    "first-order logic",
    "description logic",
    "propositional logic",
    "boolean satisfiability",
    "sat solver",
    "smt",
    "theorem proving",
    "proof assistant",
    "type theory",
    "lambda calculus",
    "petri net",
    "process algebra",
    "hardware verification",
    "circuit",
    "vlsi",
    "fpga",
    "static analysis",
    "program verification",
    "abstract interpretation",
    "answer set programming",
    "logic programming",
    "computability",
    "decidability",
    "complexity theory",
)


def _safe_json_loads_list(raw: Any) -> list[str]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if x is not None]
    s = str(raw).strip()
    if not s or s == "[]":
        return []
    try:
        val = json.loads(s)
        return [str(x) for x in val if x is not None] if isinstance(val, list) else []
    except json.JSONDecodeError:
        return []


def _safe_json_loads_dict(raw: Any) -> dict[str, int]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        return {str(k): int(v) for k, v in raw.items()}
    s = str(raw).strip()
    if not s or s == "{}":
        return {}
    try:
        val = json.loads(s)
        if isinstance(val, dict):
            return {str(k): int(v) for k, v in val.items()}
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return {}


def _load_existing_parquet_into_states(
    parquet_path: Path,
    states: dict[str, dict[str, Any]],
) -> int:
    """Populate states from existing scholarly_enrichment.parquet preserving all non-empty fields."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Existing enrichment parquet not found: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    loaded = 0
    for row in df.to_dict(orient="records"):
        key = f"{row['split']}:{int(row['row_idx'])}"
        st = states.get(key)
        if st is None:
            continue
        if int(row["id"]) != int(st["id"]):
            raise ValueError(f"ID mismatch for {key}: parquet={row['id']} vs clean={st['id']}")
        st["preserve_existing"] = True
        st["openalex_id"] = str(row.get("openalex_id") or "") or st["openalex_id"]
        st["s2_paper_id"] = str(row.get("s2_paper_id") or "") or st["s2_paper_id"]
        st["resolved_doi"] = str(row.get("resolved_doi") or "") or st["resolved_doi"]
        st["abstract"] = str(row.get("abstract") or "")
        st["tldr"] = str(row.get("tldr") or "")
        st["abstract_source"] = str(row.get("abstract_source") or "none")
        st["refs_raw"] = _dedup_preserve(_safe_json_loads_list(row.get("canonical_refs_json")))
        st["s2_reference_count"] = int(row.get("reference_count_api") or 0)
        st["oa_cited_by_count"] = int(row.get("cited_by_count") or 0)
        st["s2_citation_count"] = int(row.get("cited_by_count") or 0)
        st["influential_citation_count"] = int(row.get("influential_citation_count") or 0)
        st["counts_by_year"] = _safe_json_loads_dict(row.get("counts_by_year_json"))
        st["topics"] = _dedup_preserve([x.strip().lower() for x in _safe_json_loads_list(row.get("topics_json")) if x.strip()])
        st["institutions"] = _dedup_preserve([x.strip().lower() for x in _safe_json_loads_list(row.get("institutions_json")) if x.strip()])
        st["recovered_authors"] = _dedup_preserve([x.strip().lower() for x in _safe_json_loads_list(row.get("recovered_authors_json")) if x.strip()])
        bp = int(row.get("biblio_pages", -1))
        st["biblio_pages"] = bp
        st["work_type"] = str(row.get("work_type") or "")
        st["match_sources"] = _dedup_preserve(_safe_json_loads_list(row.get("match_sources_json")))
        st["fetched_utc"] = str(row.get("fetched_utc") or "")
        if "cited_ai_ml_ratio" in row and row["cited_ai_ml_ratio"] is not None:
            st["cited_ai_ml_ratio"] = float(row["cited_ai_ml_ratio"])
        loaded += 1
    return loaded


def _own_forbidden_ref_ids(st: dict[str, Any]) -> set[str]:
    self_oa = f"OA:{st['openalex_id']}" if st.get("openalex_id") else ""
    self_s2 = f"S2:{st['s2_paper_id'].lower()}" if st.get("s2_paper_id") else ""
    self_doi = f"DOI:{st['resolved_doi'].lower()}" if st.get("resolved_doi") else ""
    self_init_doi = f"DOI:{st['init_doi'].lower()}" if st.get("init_doi") else ""
    self_init_s2 = f"S2:{st['init_s2_id'].lower()}" if st.get("init_s2_id") else ""
    return {x for x in (self_oa, self_s2, self_doi, self_init_doi, self_init_s2) if x}


def _score_ref_topics_ai_ml(topic_list: list[str]) -> float | None:
    """Score a cited work's topics/concepts in [0, 1] (AI/ML vs Logic/FM), or None if uninformative."""
    if not topic_list:
        return None
    ai_hits = 0
    logic_hits = 0
    for t in topic_list:
        tl = t.lower()
        if any(kw in tl for kw in _AI_ML_REF_KEYWORDS):
            ai_hits += 1
        if any(kw in tl for kw in _LOGIC_FM_REF_KEYWORDS):
            logic_hits += 1
    tot = ai_hits + logic_hits
    if tot == 0:
        return None
    return float(ai_hits / tot)


def _compute_cited_ai_ml_ratios(
    states: dict[str, dict[str, Any]],
    ordered_keys: list[str],
    client: httpx.Client,
    api_stats: dict[str, int],
    *,
    mailto: str,
    batch_size: int = 50,
    parallel_workers: int = 4,
    fetch_ref_concepts_batch: bool = True,
    max_ref_concept_queries: int = 60,
) -> None:
    """Populate `cited_ai_ml_ratio` in [0, 1] on every state using OpenAlex ref concepts + internal corpus topics."""
    from collections import Counter

    ref_topics_map: dict[str, list[str]] = {}
    for k in ordered_keys:
        st = states[k]
        tops = [str(t).strip().lower() for t in (st.get("topics") or []) if str(t).strip()]
        if not tops:
            continue
        if st.get("openalex_id"):
            ref_topics_map.setdefault(f"OA:{st['openalex_id']}", tops)
        if st.get("resolved_doi"):
            ref_topics_map.setdefault(f"DOI:{st['resolved_doi'].lower()}", tops)
        if st.get("s2_paper_id"):
            ref_topics_map.setdefault(f"S2:{st['s2_paper_id'].lower()}", tops)

    oa_ref_counts: Counter[str] = Counter()
    for k in ordered_keys:
        st = states[k]
        forbidden = _own_forbidden_ref_ids(st)
        for r in st.get("refs_raw") or []:
            if not r or r in forbidden:
                continue
            if r.startswith("OA:W"):
                oa_ref_counts[r[3:]] += 1

    if fetch_ref_concepts_batch and max_ref_concept_queries > 0 and oa_ref_counts:
        top_n = max_ref_concept_queries * max(1, batch_size)
        target_wids = [
            wid for wid, _ in oa_ref_counts.most_common(top_n * 2)
            if f"OA:{wid}" not in ref_topics_map
        ][:top_n]
        chunks = [target_wids[i : i + batch_size] for i in range(0, len(target_wids), batch_size)]
        chunks = chunks[:max_ref_concept_queries]

        def _fetch_concepts(wids: list[str]) -> list[dict[str, Any]]:
            resp = _request_with_backoff(
                client,
                "GET",
                "https://api.openalex.org/works",
                params={
                    "filter": "openalex:" + "|".join(wids),
                    "select": "id,topics,concepts",
                    "per-page": min(200, max(50, len(wids))),
                    "mailto": mailto,
                },
                max_retries=4,
                base_delay=1.0,
            )
            if resp is not None and resp.status_code == 200:
                return resp.json().get("results") or []
            return []

        with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
            futures = [pool.submit(_fetch_concepts, ch) for ch in chunks]
            for fut in as_completed(futures):
                api_stats["ref_concepts_batch_queries"] += 1
                results = fut.result()
                for w in results:
                    if not isinstance(w, dict):
                        continue
                    wid = normalize_openalex_id(w.get("id"))
                    if not wid:
                        continue
                    t_list: list[str] = []
                    for t in w.get("topics") or []:
                        if isinstance(t, dict) and t.get("display_name"):
                            t_list.append(str(t["display_name"]).strip().lower())
                    for c in w.get("concepts") or []:
                        if isinstance(c, dict) and c.get("display_name"):
                            if float(c.get("score") or 0.0) >= 0.20 or len(t_list) < 6:
                                t_list.append(str(c["display_name"]).strip().lower())
                    if t_list:
                        ref_topics_map[f"OA:{wid}"] = _dedup_preserve(t_list)
                        api_stats["ref_concepts_matched_works"] += 1

    for k in ordered_keys:
        st = states[k]
        forbidden = _own_forbidden_ref_ids(st)
        scores: list[float] = []
        for r in st.get("refs_raw") or []:
            if not r or r in forbidden:
                continue
            r_norm = r
            if r.startswith("DOI:") or r.startswith("S2:"):
                r_norm = r[:4] + r[4:].lower() if r.startswith("DOI:") else "S2:" + r[3:].lower()
            t_list = ref_topics_map.get(r_norm) or ref_topics_map.get(r)
            if not t_list:
                continue
            sc = _score_ref_topics_ai_ml(t_list)
            if sc is not None:
                scores.append(sc)
        st["cited_ai_ml_ratio"] = float(np.clip(float(np.mean(scores)), 0.0, 1.0)) if scores else 0.0


def run_enrichment_v2_gap_fill(cfg_path: str | Path = "configs/session5.yaml") -> pd.DataFrame:
    """Incrementally gap-fill existing scholarly_enrichment.parquet without overwriting non-empty fields."""
    root = resolve_project_root()
    cfg_file = Path(cfg_path)
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    enr_v2 = raw_cfg.get("enrichment_v2", {}) or {}
    mailto = str(enr_v2.get("mailto", os.environ.get("OPENALEX_MAILTO", "research@example.org")))
    cr_thresh = float(enr_v2.get("crossref_title_threshold", 0.90))
    arxiv_thresh = float(enr_v2.get("arxiv_title_threshold", 0.92))
    oa_batch_size = int(enr_v2.get("openalex_batch_size", 50))
    parallel_workers = int(enr_v2.get("parallel_workers", 4))
    fetch_ref_concepts = bool(enr_v2.get("fetch_ref_concepts_batch", True))
    max_ref_concept_queries = int(enr_v2.get("max_ref_concept_queries", 60))

    out_parquet = root / str(raw_cfg.get("external_enrichment_path", "data/external/scholarly_enrichment.parquet"))
    out_audit = root / str(raw_cfg.get("enrichment_audit_path", "data/external/enrichment_audit.json"))
    ckpt_path = root / str(raw_cfg.get("enrichment_checkpoint_path", "data/external/enrichment_checkpoint.jsonl"))

    train_clean = pd.read_parquet(root / "artifacts/session1/train_clean.parquet").reset_index(drop=True)
    test_clean = pd.read_parquet(root / "artifacts/session1/test_clean.parquet").reset_index(drop=True)
    doi_train = pd.read_parquet(root / "artifacts/session1/doi_forensics_train.parquet").reset_index(drop=True)
    doi_test = pd.read_parquet(root / "artifacts/session1/doi_forensics_test.parquet").reset_index(drop=True)

    rows_meta: list[dict[str, Any]] = []
    for split_name, df_c, df_d in [("train", train_clean, doi_train), ("test", test_clean, doi_test)]:
        for idx in range(len(df_c)):
            r = df_c.iloc[idx]
            d = df_d.iloc[idx]
            rows_meta.append(
                {
                    "split": split_name,
                    "row_idx": idx,
                    "id": int(r["id"]),
                    "venue": str(r["venue"]).strip().lower(),
                    "year": int(r["year"]),
                    "title": str(r["title"]),
                    "clean_title": str(r["clean_title"]),
                    "clean_doi": str(r["clean_doi"]),
                    "is_non_paper_header": int(d["is_non_paper_header"]),
                    "is_corrupted_ceur": int(d["is_corrupted_ceur"]),
                    "is_author_missing_raw": int(r["is_author_missing"]),
                }
            )

    ordered_keys = [f"{r['split']}:{r['row_idx']}" for r in rows_meta]
    states: dict[str, dict[str, Any]] = {f"{r['split']}:{r['row_idx']}": _empty_state(r) for r in rows_meta}
    n_loaded = _load_existing_parquet_into_states(out_parquet, states)
    logger.info("[v2 Gap-Fill] Loaded %d existing rows from %s", n_loaded, out_parquet)

    def _is_gap_row(st: dict[str, Any]) -> bool:
        return st["is_non_paper_header"] == 0 and (not st["abstract"] or len(st["refs_raw"]) == 0)

    def _venue_priority_key(k: str) -> tuple[int, int, str]:
        st = states[k]
        v_prio = 0 if st["venue"] in {"lpnmr", "kr"} else (1 if st["id"] >= 713 else 2)
        split_prio = 0 if st["split"] == "test" else 1
        return (v_prio, split_prio, k)

    gap_keys = sorted([k for k in ordered_keys if _is_gap_row(states[k])], key=_venue_priority_key)
    logger.info("[v2 Gap-Fill] Target gap rows (missing abstract or 0 canonical refs): %d", len(gap_keys))

    api_stats: dict[str, int] = {
        "s2_batch_queries": 0,
        "s2_batch_failures": 0,
        "openalex_batch_queries": 0,
        "openalex_batch_failures": 0,
        "crossref_doi_queries": 0,
        "openalex_search_queries": 0,
        "s2_title_match_queries": 0,
        "crossref_search_queries": 0,
        "arxiv_queries": 0,
        "dblp_queries": 0,
        "dblp_antibot_skipped": 0,
        "ref_concepts_batch_queries": 0,
        "ref_concepts_matched_works": 0,
    }

    headers = {"User-Agent": f"CO3029-PaperRanking/1.0 (mailto:{mailto})"}
    with httpx.Client(timeout=30.0, headers=headers, follow_redirects=True) as client:
        if gap_keys:
            # 1. OpenAlex DOI & W-ID batch for gap rows missing abstract or refs
            oa_doi_keys = [
                k for k in gap_keys
                if states[k]["resolved_doi"] and ("openalex" not in states[k]["match_sources"] or not states[k]["abstract"] or not states[k]["refs_raw"])
            ]
            if oa_doi_keys:
                logger.info("[v2] OpenAlex DOI batch on %d gap rows", len(oa_doi_keys))
                _run_openalex_batch(
                    oa_doi_keys,
                    {k: f"https://doi.org/{states[k]['resolved_doi']}" for k in oa_doi_keys},
                    "doi",
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    mailto=mailto,
                    batch_size=oa_batch_size,
                    parallel_workers=parallel_workers,
                    tier_tag=None,
                )

            oa_wid_keys = [
                k for k in gap_keys
                if states[k]["openalex_id"] and (not states[k]["abstract"] or not states[k]["refs_raw"]) and "openalex" not in states[k]["match_sources"]
            ]
            if oa_wid_keys:
                logger.info("[v2] OpenAlex W-ID batch on %d gap rows", len(oa_wid_keys))
                _run_openalex_batch(
                    oa_wid_keys,
                    {k: states[k]["openalex_id"] for k in oa_wid_keys},
                    "ids.openalex",
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    mailto=mailto,
                    batch_size=oa_batch_size,
                    parallel_workers=parallel_workers,
                    tier_tag=None,
                )

            # 2. CrossRef /works/{doi} for gap rows with DOI still missing abstract or refs
            cr_doi_keys = [
                k for k in gap_keys
                if states[k]["resolved_doi"] and (not states[k]["abstract"] or not states[k]["refs_raw"])
            ]
            if cr_doi_keys:
                logger.info("[v2] CrossRef DOI lookup on %d gap rows", len(cr_doi_keys))
                _tier3_crossref_doi_enrich(cr_doi_keys, states, client, ckpt_path, api_stats, mailto, parallel_workers)

            # 3. CrossRef bibliographic strict search ONLY for gap rows missing resolved_doi
            cr_search_keys = [
                k for k in gap_keys
                if not states[k]["resolved_doi"]
            ]
            if cr_search_keys:
                logger.info("[v2] CrossRef bibliographic search on %d gap rows (missing DOI)", len(cr_search_keys))
                _tier3_crossref_search(cr_search_keys, states, client, ckpt_path, api_stats, mailto, cr_thresh, min(2, parallel_workers))

            # 4. OpenAlex strict title+year search ONLY for gap rows not yet matched in OpenAlex
            oa_search_keys = [
                k for k in gap_keys
                if _is_gap_row(states[k]) and "openalex" not in states[k]["match_sources"]
            ]
            if oa_search_keys:
                logger.info("[v2] OpenAlex title+year search on %d gap rows (unmatched in OpenAlex)", len(oa_search_keys))
                _tier3_openalex_search(oa_search_keys, states, client, ckpt_path, api_stats, mailto, cr_thresh, parallel_workers)

            # 5. OpenAlex batch backfill for newly resolved DOIs
            new_oa_keys = [
                k for k in gap_keys
                if states[k]["resolved_doi"] and "openalex" not in states[k]["match_sources"]
            ]
            if new_oa_keys:
                logger.info("[v2] OpenAlex backfill on %d newly discovered DOIs", len(new_oa_keys))
                _run_openalex_batch(
                    new_oa_keys,
                    {k: f"https://doi.org/{states[k]['resolved_doi']}" for k in new_oa_keys},
                    "doi",
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    mailto=mailto,
                    batch_size=oa_batch_size,
                    parallel_workers=parallel_workers,
                    tier_tag=None,
                )

            # 6. S2 batch lookup on remaining missing-abstract gap rows with s2_paper_id to harvest ArXiv IDs/abstracts
            s2_gap_keys = [
                k for k in gap_keys
                if (not states[k]["abstract"] or not states[k]["refs_raw"]) and states[k]["s2_paper_id"]
            ]
            if s2_gap_keys:
                logger.info("[v2] S2 batch lookup on %d gap rows for ArXiv IDs/abstracts", len(s2_gap_keys))
                _run_s2_batch_for_keys(
                    s2_gap_keys,
                    {k: states[k]["s2_paper_id"] for k in s2_gap_keys},
                    states,
                    client,
                    ckpt_path,
                    api_stats,
                    batch_size=200,
                    tier_tag=None,
                )

            # 7. arXiv ID batch + title search (focused on lpnmr & kr + any with arxiv_id)
            arxiv_keys = [
                k for k in gap_keys
                if not states[k]["abstract"] and (states[k].get("arxiv_id") or states[k]["venue"] in {"lpnmr", "kr"})
            ]
            if arxiv_keys:
                logger.info("[v2] arXiv ID/title enrichment on %d focused gap rows", len(arxiv_keys))
                _tier4_arxiv_enrich(arxiv_keys, states, client, ckpt_path, api_stats, threshold=arxiv_thresh)

        # 8. Compute cited_ai_ml_ratio across all 3,090 rows
        logger.info("[v2] Computing cited_ai_ml_ratio via OpenAlex ref concepts + internal topics...")
        _compute_cited_ai_ml_ratios(
            states,
            ordered_keys,
            client,
            api_stats,
            mailto=mailto,
            batch_size=oa_batch_size,
            parallel_workers=parallel_workers,
            fetch_ref_concepts_batch=fetch_ref_concepts,
            max_ref_concept_queries=max_ref_concept_queries,
        )

    final_rows = [_finalize_row(states[k]) for k in ordered_keys]
    out_df = pd.DataFrame(final_rows).sort_values(["split", "row_idx"]).reset_index(drop=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_parquet, index=False)

    audit = build_audit_report(out_df, api_stats, _utc_now_iso())
    audit["enrichment_version"] = "v2_gap_fill"
    audit["cited_ai_ml_ratio_stats"] = {
        "mean": round(float(out_df["cited_ai_ml_ratio"].mean()), 4),
        "nonzero_pct": round(100.0 * float((out_df["cited_ai_ml_ratio"] > 0).mean()), 2),
        "by_venue_mean": {
            str(v): round(float(sub["cited_ai_ml_ratio"].mean()), 4)
            for v, sub in out_df.groupby("venue")
        },
    }
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    with out_audit.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)

    logger.info("Saved %d rows to %s", len(out_df), out_parquet)
    logger.info("Parity gate: %s", json.dumps(audit["parity_gate"]))
    return out_df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run symmetric multi-source scholarly enrichment.")
    parser.add_argument("--config", default="configs/session3.yaml", help="Path to YAML config.")
    parser.add_argument("--v2-gap-fill", action="store_true", help="Run Session 5 v2 incremental gap-fill.")
    args = parser.parse_args()
    if args.v2_gap_fill:
        run_enrichment_v2_gap_fill(args.config)
    else:
        run_enrichment_pipeline(args.config)


if __name__ == "__main__":
    main()

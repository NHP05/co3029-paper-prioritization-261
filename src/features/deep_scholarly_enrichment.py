"""Deep Scholarly Enrichment v3 (Session 7).

Builds symmetric, leak-free scholarly signals across all 3,090 train+test papers:
  - Step 1A: Base OpenAlex work hydration (with automatic single-entity fallback
    if OpenAlex filter daily budget is exhausted) + Semantic Scholar batch enrichment.
  - Step 1B: Source A1 — Cited works venues & topics (OpenAlex refs + S2 refs).
  - Step 1C: Source A2 — Citing works venues & topics (OpenAlex citing / S2 citations
    + OpenCitations v2 gap-fill).
  - Step 1D: Source B — Author career profiles (h-index, i10, 2yr citedness,
    works count, career topics, AI/ML & Theory shares) -> author_profiles.parquet.
  - Step 1E: Source C — arXiv abstract recovery (lpnmr/kr missing abstracts) &
    symmetric OA PDF intro/abstract extraction via pypdf.
  - Step 1F: Save deep_scholarly_v3.parquet, author_profiles.parquet, and
    deep_enrichment_v3_audit.json (parity coverage + univariate AUCs on Label > 1).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pypdf
import yaml
from sklearn.metrics import roc_auc_score

from src.features.scholarly_enrichment import (
    _parse_arxiv_atom,
    _dedup_preserve,
    clean_markup_text,
    normalize_doi,
    normalize_openalex_id,
    normalize_title_tokens,
    title_similarity,
)
from src.utils.config import resolve_project_root
from src.utils.hardware_runtime import resource_monitor

logger = logging.getLogger(__name__)

_ARXIV_ID_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+/[0-9]{7})(?:v\d+)?(?:\.pdf)?",
    re.IGNORECASE,
)
_BARE_ARXIV_RE = re.compile(r"([0-9]{4}\.[0-9]{4,5}|[a-z\-]+/[0-9]{7})(?:v\d+)?$", re.IGNORECASE)
_OA_AUTHOR_RE = re.compile(r"(A\d+)$", re.IGNORECASE)
_HYPHEN_WRAP_RE = re.compile(r"([a-zA-Z]{2,})-\s*\n\s*([a-zA-Z]{2,})")
_MULTI_SPACE_RE = re.compile(r"\s+")
_ABSTRACT_HEAD_RE = re.compile(r"\babstract\b[\s.:—–-]*", re.IGNORECASE)
_INTRO_HEAD_RE = re.compile(r"(?:^|\n|\s)(?:1\.?\s+|i\.?\s+)?introduction\b[\s.:—–-]*", re.IGNORECASE)
_SECTION_END_RE = re.compile(
    r"(?:\b(?:1\.?\s+)?introduction\b|\bkeywords\b|\bindex\s+terms\b|\bccs\s+concepts\b|\b1\s+[A-Z][a-z]+)",
    re.IGNORECASE,
)
_BOILERPLATE_LINE_RE = re.compile(
    r"(?:^©|\bcopyright\b|permission\s+to\s+make\s+digital|springer\s+nature|"
    r"springer-verlag|all\s+rights\s+reserved|licensed\s+under\s+creative\s+commons|"
    r"\bpreprint\b|published\s+as\s+a\s+conference\s+paper|"
    r"^proceedings\s+of\b|^\s*\d{1,4}\s*$|\borcid\.org\b|^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})",
    re.IGNORECASE,
)
_ARXIV_STAMP_RE = re.compile(r"arXiv:\s*[0-9]{4}\.[0-9]{4,5}(?:v\d+)?\s*(?:\[[^\]]+\])?\s*(?:\d{1,2}\s+[A-Za-z]{3}\s+\d{4})?", re.IGNORECASE)

_OA_WORK_SELECT = "id,authorships,primary_location,best_oa_location,open_access,locations,ids,cited_by_count,topics"
_OA_REF_SELECT = "id,primary_location,topics"
_OA_AUTHOR_SELECT = "id,display_name,works_count,cited_by_count,summary_stats,topics"
_S2_RICH_FIELDS = (
    "paperId,openAccessPdf,externalIds,"
    "authors.authorId,authors.name,authors.hIndex,authors.paperCount,authors.citationCount,"
    "references.venue,references.publicationVenue,references.s2FieldsOfStudy,"
    "citations.venue,citations.publicationVenue,citations.s2FieldsOfStudy,citations.citationCount"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_author_oa_id(raw_id: Any) -> str:
    """Normalize OpenAlex author URL/ID to bare 'A...' form."""
    if raw_id is None or (isinstance(raw_id, float) and np.isnan(raw_id)):
        return ""
    s = str(raw_id).strip()
    if not s:
        return ""
    if "/" in s:
        s = s.rstrip("/").rsplit("/", 1)[-1]
    s = s.upper()
    return s if s.startswith("A") and s[1:].isdigit() else ""


def extract_arxiv_id(raw: Any) -> str:
    """Extract canonical bare arXiv ID (without vN suffix) from URL or ID string."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none"}:
        return ""
    m = _ARXIV_ID_RE.search(s)
    if m:
        return m.group(1)
    if s.lower().startswith("arxiv:"):
        s = s[6:].strip()
    m2 = _BARE_ARXIV_RE.match(s)
    return m2.group(1) if m2 else ""


def _resolve_cfg_path(root: Path, raw_cfg: dict[str, Any], key: str, default_rel: str) -> Path:
    paths = raw_cfg.get("paths", {}) or {}
    val = paths.get(key, raw_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (root / p)


def _load_jsonl_map(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            k = str(rec.get(key_field) or "")
            if k:
                records[k] = rec
    return records


class _JsonlWriter:
    """Thread-safe append-only JSONL checkpoint writer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(payload)


class _AdaptiveRateLimiter:
    """Thread-safe token pacer with gentle AIMD backoff on 429s."""

    def __init__(self, initial_rps: float = 9.0, min_rps: float = 2.0, max_rps: float = 10.5) -> None:
        self.rps = float(initial_rps)
        self.min_rps = float(min_rps)
        self.max_rps = float(max_rps)
        self._next_t = time.perf_counter()
        self._ok_streak = 0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.perf_counter()
            wait = self._next_t - now
            interval = 1.0 / max(0.5, self.rps)
            if wait > 0:
                self._next_t = self._next_t + interval
            else:
                self._next_t = now + interval
        if wait > 0:
            time.sleep(wait)

    def on_success(self) -> None:
        with self._lock:
            self._ok_streak += 1
            if self._ok_streak >= 30:
                self.rps = min(self.max_rps, self.rps + 0.5)
                self._ok_streak = 0

    def on_rate_limit(self) -> None:
        with self._lock:
            self._ok_streak = 0
            self.rps = max(self.min_rps, self.rps * 0.65)
            self._next_t = max(self._next_t, time.perf_counter() + 0.75)


def _is_oa_daily_budget_429(resp: httpx.Response | None) -> bool:
    if resp is None or resp.status_code != 429:
        return False
    rem = resp.headers.get("x-ratelimit-remaining")
    if rem == "0":
        return True
    try:
        body = resp.json()
        if isinstance(body, dict) and body.get("reason") == "daily_budget":
            return True
    except Exception:
        pass
    return False


def _request_with_backoff(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: Any = None,
    timeout: float = 15.0,
    max_retries: int = 5,
    base_delay: float = 1.0,
    limiter: _AdaptiveRateLimiter | None = None,
) -> httpx.Response | None:
    for attempt in range(max_retries):
        if limiter is not None:
            limiter.acquire()
        try:
            resp = client.request(method, url, params=params, json=json_body, timeout=timeout)
            if resp.status_code in (200, 400, 404):
                if limiter is not None and resp.status_code == 200:
                    limiter.on_success()
                return resp
            if _is_oa_daily_budget_429(resp):
                return resp
            if resp.status_code in (429, 500, 502, 503, 504):
                if limiter is not None and resp.status_code == 429:
                    limiter.on_rate_limit()
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        ra = float(retry_after)
                        if ra > 120.0:
                            return resp
                        wait_s = min(ra + 0.5, 45.0)
                    except ValueError:
                        wait_s = min(base_delay * (2**attempt) + random.uniform(0.2, 0.8), 45.0)
                else:
                    wait_s = min(base_delay * (2**attempt) + random.uniform(0.2, 0.8), 45.0)
                time.sleep(wait_s)
                continue
            return resp
        except httpx.HTTPError:
            wait_s = min(base_delay * (2**attempt) + random.uniform(0.2, 0.8), 30.0)
            time.sleep(wait_s)
    return None


# ---------------------------------------------------------------------------
# Extraction Helpers
# ---------------------------------------------------------------------------


def _extract_oa_work_record(work: dict[str, Any]) -> dict[str, Any]:
    oa_id = normalize_openalex_id(work.get("id"))
    author_oa_ids: list[str] = []
    author_display_names: list[str] = []
    for au in work.get("authorships") or []:
        if not isinstance(au, dict):
            continue
        author_obj = au.get("author") or {}
        aid = normalize_author_oa_id(author_obj.get("id"))
        if aid:
            author_oa_ids.append(aid)
        disp = clean_markup_text(author_obj.get("display_name") or au.get("raw_author_name") or "")
        if disp:
            author_display_names.append(disp)

    pdf_candidates: list[str] = []
    best_oa = work.get("best_oa_location") or {}
    prim_loc = work.get("primary_location") or {}
    oa_block = work.get("open_access") or {}

    for loc in [best_oa, prim_loc] + list(work.get("locations") or []):
        if not isinstance(loc, dict):
            continue
        pu = str(loc.get("pdf_url") or "").strip()
        if pu and pu.startswith("http"):
            pdf_candidates.append(pu)
        lu = str(loc.get("landing_page_url") or "").strip()
        if lu and "arxiv.org/" in lu.lower():
            aid = extract_arxiv_id(lu)
            if aid:
                pdf_candidates.append(f"https://arxiv.org/pdf/{aid}.pdf")

    oa_url = str(oa_block.get("oa_url") or "").strip()
    if oa_url and oa_url.startswith("http"):
        if ".pdf" in oa_url.lower() or "arxiv.org/" in oa_url.lower() or "ceur-ws.org/" in oa_url.lower() or "drops.dagstuhl.de" in oa_url.lower():
            pdf_candidates.append(oa_url)

    pdf_candidates = _dedup_preserve(pdf_candidates)
    best_oa_pdf_url = pdf_candidates[0] if pdf_candidates else ""

    ids_obj = work.get("ids") or {}
    arxiv_id = extract_arxiv_id(ids_obj.get("arxiv"))
    if not arxiv_id:
        for u in pdf_candidates + [oa_url]:
            arxiv_id = extract_arxiv_id(u)
            if arxiv_id:
                break

    src = prim_loc.get("source") or {}
    primary_venue = clean_markup_text(src.get("display_name") or "")
    topics: list[str] = []
    for t in work.get("topics") or []:
        if isinstance(t, dict) and t.get("display_name"):
            topics.append(clean_markup_text(t["display_name"]).lower())

    return {
        "oa_id": oa_id,
        "author_oa_ids": author_oa_ids,
        "author_display_names": author_display_names,
        "best_oa_pdf_url": best_oa_pdf_url,
        "all_oa_pdf_urls": pdf_candidates[:6],
        "arxiv_id": arxiv_id,
        "primary_venue": primary_venue,
        "topics": _dedup_preserve(topics),
        "cited_by_count": int(work.get("cited_by_count") or 0),
    }


def _extract_oa_ref_record(work: dict[str, Any]) -> dict[str, Any]:
    oa_id = normalize_openalex_id(work.get("id"))
    prim_loc = work.get("primary_location") or {}
    src = prim_loc.get("source") or {}
    venue = clean_markup_text(src.get("display_name") or "")
    topics: list[str] = []
    for t in work.get("topics") or []:
        if isinstance(t, dict) and t.get("display_name"):
            topics.append(clean_markup_text(t["display_name"]).lower())
    return {
        "oa_id": oa_id,
        "primary_venue": venue,
        "topics": _dedup_preserve(topics),
        "cited_by_count": int(work.get("cited_by_count") or 0),
    }


def _extract_s2_rich_record(key: str, payload: dict[str, Any] | None, citing_per_paper: int) -> dict[str, Any]:
    if not payload or not isinstance(payload, dict):
        return {
            "key": key,
            "s2_found": 0,
            "s2_oa_pdf_url": "",
            "arxiv_id": "",
            "author_display_names": [],
            "s2_authors": [],
            "s2_references": [],
            "s2_citations": [],
        }
    oa_pdf = payload.get("openAccessPdf") or {}
    s2_oa_pdf_url = str(oa_pdf.get("url") or "").strip() if isinstance(oa_pdf, dict) else ""
    if s2_oa_pdf_url and not s2_oa_pdf_url.startswith("http"):
        s2_oa_pdf_url = ""

    ext = payload.get("externalIds") or {}
    arxiv_id = extract_arxiv_id(ext.get("ArXiv")) if isinstance(ext, dict) else ""

    author_names: list[str] = []
    s2_authors: list[dict[str, Any]] = []
    for au in payload.get("authors") or []:
        if not isinstance(au, dict):
            continue
        nm = clean_markup_text(au.get("name") or "")
        if nm:
            author_names.append(nm)
        s2_authors.append(
            {
                "author_id": str(au.get("authorId") or ""),
                "name": nm,
                "h_index": int(au["hIndex"]) if au.get("hIndex") is not None else -1,
                "paper_count": int(au["paperCount"]) if au.get("paperCount") is not None else -1,
                "citation_count": int(au["citationCount"]) if au.get("citationCount") is not None else -1,
            }
        )

    def _parse_s2_work_list(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            venues: list[str] = []
            pv = it.get("publicationVenue") or {}
            if isinstance(pv, dict):
                if pv.get("name"):
                    venues.append(clean_markup_text(pv["name"]))
                for alt in pv.get("alternate_names") or []:
                    if alt:
                        venues.append(clean_markup_text(alt))
            v_str = clean_markup_text(it.get("venue") or "")
            if v_str:
                venues.append(v_str)
            venues = _dedup_preserve([v for v in venues if v])
            fields = _dedup_preserve(
                [
                    clean_markup_text(f.get("category") or "").lower()
                    for f in (it.get("s2FieldsOfStudy") or [])
                    if isinstance(f, dict) and f.get("category")
                ]
            )
            if venues or fields:
                out.append(
                    {
                        "venues": venues,
                        "fields": fields,
                        "citation_count": int(it.get("citationCount") or 0),
                    }
                )
        return out

    s2_refs = _parse_s2_work_list(payload.get("references") or [])
    s2_cites = _parse_s2_work_list(payload.get("citations") or [])
    s2_cites.sort(key=lambda x: x["citation_count"], reverse=True)
    s2_cites = s2_cites[:citing_per_paper]

    return {
        "key": key,
        "s2_found": 1,
        "s2_oa_pdf_url": s2_oa_pdf_url,
        "arxiv_id": arxiv_id,
        "author_display_names": author_names,
        "s2_authors": s2_authors,
        "s2_references": s2_refs,
        "s2_citations": s2_cites,
    }


def _extract_oa_author_record(
    author: dict[str, Any],
    ai_ml_kws: list[str],
    theory_kws: list[str],
) -> dict[str, Any]:
    aid = normalize_author_oa_id(author.get("id"))
    disp = clean_markup_text(author.get("display_name") or "")
    works_count = int(author.get("works_count") or 0)
    cited_by_count = int(author.get("cited_by_count") or 0)
    stats = author.get("summary_stats") or {}
    h_idx = int(stats.get("h_index") or 0)
    i10_idx = int(stats.get("i10_index") or 0)
    two_yr = float(stats.get("2yr_mean_citedness") or 0.0)

    topic_items: list[tuple[str, float]] = []
    ai_w = 0.0
    th_w = 0.0
    tot_w = 0.0
    for t in author.get("topics") or []:
        if not isinstance(t, dict):
            continue
        t_name = clean_markup_text(t.get("display_name") or "")
        sub_name = clean_markup_text((t.get("subfield") or {}).get("display_name") or "")
        fld_name = clean_markup_text((t.get("field") or {}).get("display_name") or "")
        cnt = float(t.get("count") or 1.0)
        tot_w += cnt
        blob = f"{t_name} {sub_name} {fld_name}".lower()
        if any(kw in blob for kw in ai_ml_kws):
            ai_w += cnt
        if any(kw in blob for kw in theory_kws):
            th_w += cnt
        if t_name:
            topic_items.append((t_name.lower(), cnt))

    topic_items.sort(key=lambda x: x[1], reverse=True)
    top5 = _dedup_preserve([t[0] for t in topic_items])[:5]
    denom = max(1.0, tot_w)
    return {
        "author_oa_id": aid,
        "display_name": disp,
        "author_h_index": h_idx,
        "author_i10_index": i10_idx,
        "author_2yr_citedness": round(two_yr, 4),
        "author_works_count": works_count,
        "author_cited_by_count": cited_by_count,
        "author_top5_career_topics": json.dumps(top5, ensure_ascii=False),
        "author_ai_ml_topic_share": round(float(ai_w / denom), 6),
        "author_theory_topic_share": round(float(th_w / denom), 6),
    }


# ---------------------------------------------------------------------------
# OpenAlex Batch-or-Single Fetchers
# ---------------------------------------------------------------------------


def _probe_oa_batch_available(client: httpx.Client, sample_id: str, mailto: str, timeout: float) -> bool:
    resp = _request_with_backoff(
        client,
        "GET",
        "https://api.openalex.org/works",
        params={"filter": f"openalex_id:{sample_id}", "per-page": 1, "select": "id", "mailto": mailto},
        timeout=timeout,
        max_retries=2,
    )
    if resp is not None and resp.status_code == 200:
        return True
    if _is_oa_daily_budget_429(resp):
        logger.warning("OpenAlex filter endpoint daily budget exhausted; switching to 0-credit single-entity GET mode.")
    return False


def _fetch_oa_entities(
    entity_type: str,
    ids: list[str],
    select: str,
    cache_path: Path,
    key_field: str,
    extractor: Any,
    client: httpx.Client,
    mailto: str,
    batch_size: int,
    parallel_workers: int,
    timeout: float,
    use_batch: bool,
    limiter: _AdaptiveRateLimiter,
) -> dict[str, dict[str, Any]]:
    """Fetch OpenAlex works or authors with resume-safe JSONL caching."""
    cached = _load_jsonl_map(cache_path, key_field)
    pending = [x for x in _dedup_preserve(ids) if x and x not in cached]
    logger.info("[OpenAlex %s] total=%d, cached=%d, pending=%d, batch_mode=%s", entity_type, len(ids), len(cached), len(pending), use_batch)
    if not pending:
        return cached

    writer = _JsonlWriter(cache_path)
    normalizer = normalize_openalex_id if entity_type == "works" else normalize_author_oa_id

    if use_batch:
        chunks = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]

        def _fetch_batch(chunk: list[str]) -> tuple[list[str], list[dict[str, Any]] | None, bool]:
            resp = _request_with_backoff(
                client,
                "GET",
                f"https://api.openalex.org/{entity_type}",
                params={
                    "filter": f"openalex_id:{'|'.join(chunk)}",
                    "per-page": min(200, max(50, len(chunk))),
                    "select": select,
                    "mailto": mailto,
                },
                timeout=timeout,
                max_retries=4,
                limiter=limiter,
            )
            if _is_oa_daily_budget_429(resp):
                return chunk, None, True
            if resp is not None and resp.status_code == 200:
                return chunk, resp.json().get("results") or [], False
            return chunk, None, False

        fallback_ids: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
            futs = [pool.submit(_fetch_batch, ch) for ch in chunks]
            for fut in as_completed(futs):
                chunk, results, budget_hit = fut.result()
                if budget_hit or results is None:
                    fallback_ids.extend(chunk)
                    continue
                recs: list[dict[str, Any]] = []
                seen_in_chunk: set[str] = set()
                for item in results:
                    if not isinstance(item, dict):
                        continue
                    rec = extractor(item)
                    kid = rec.get(key_field, "")
                    if kid:
                        seen_in_chunk.add(kid)
                        cached[kid] = rec
                        recs.append(rec)
                for miss_id in chunk:
                    if miss_id not in seen_in_chunk:
                        stub = {key_field: miss_id, "_not_found": 1}
                        cached[miss_id] = stub
                        recs.append(stub)
                writer.append(recs)
        pending = [x for x in fallback_ids if x not in cached]
        if pending:
            logger.warning("[OpenAlex %s] falling back to single-entity GET for %d remaining IDs", entity_type, len(pending))

    if pending:
        done_cnt = 0
        buf: list[dict[str, Any]] = []
        buf_lock = threading.Lock()

        def _fetch_one(eid: str) -> dict[str, Any] | None:
            resp = _request_with_backoff(
                client,
                "GET",
                f"https://api.openalex.org/{entity_type}/{eid}",
                params={"select": select, "mailto": mailto},
                timeout=timeout,
                max_retries=4,
                base_delay=0.75,
                limiter=limiter,
            )
            if resp is not None and resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    rec = extractor(data)
                    if not rec.get(key_field):
                        rec[key_field] = normalizer(eid)
                    return rec
            if resp is not None and resp.status_code == 404:
                return {key_field: eid, "_not_found": 1}
            return None

        with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
            futs = [pool.submit(_fetch_one, eid) for eid in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                done_cnt += 1
                if rec is not None:
                    kid = rec.get(key_field, "")
                    if kid:
                        cached[kid] = rec
                        with buf_lock:
                            buf.append(rec)
                            if len(buf) >= 50:
                                writer.append(buf)
                                buf = []
                if done_cnt % 500 == 0:
                    logger.info("[OpenAlex %s] progress %d / %d", entity_type, done_cnt, len(pending))
        if buf:
            writer.append(buf)

    return cached


# ---------------------------------------------------------------------------
# Step 1A S2 Rich Batch
# ---------------------------------------------------------------------------


def _run_s2_rich_batch(
    base_rows: list[dict[str, Any]],
    cache_path: Path,
    client: httpx.Client,
    batch_size: int,
    citing_per_paper: int,
    timeout: float,
) -> dict[str, dict[str, Any]]:
    cached = _load_jsonl_map(cache_path, "key")
    pending: list[tuple[str, str]] = []
    for row in base_rows:
        k = row["key"]
        if k in cached and cached[k].get("s2_found") is not None:
            continue
        if row["s2_paper_id"]:
            pending.append((k, row["s2_paper_id"]))
        elif row["resolved_doi"]:
            pending.append((k, f"DOI:{row['resolved_doi']}"))

    logger.info("[S2 Rich Batch] total_eligible=%d, cached=%d, pending=%d", len(base_rows), len(cached), len(pending))
    if not pending:
        return cached

    writer = _JsonlWriter(cache_path)
    # Cap initial batch at 100 when citations+references are requested so JSON stays < 3 MB
    eff_batch = min(int(batch_size), 100)

    def _process_chunk(chunk: list[tuple[str, str]]) -> None:
        if not chunk:
            return
        chunk_keys = [x[0] for x in chunk]
        chunk_ids = [x[1] for x in chunk]
        resp = _request_with_backoff(
            client,
            "POST",
            "https://api.semanticscholar.org/graph/v1/paper/batch",
            params={"fields": _S2_RICH_FIELDS},
            json_body={"ids": chunk_ids},
            timeout=max(timeout, 35.0),
            max_retries=5,
            base_delay=2.5,
        )
        if resp is not None and resp.status_code == 200:
            arr = resp.json()
            if isinstance(arr, list):
                recs: list[dict[str, Any]] = []
                for k, payload in zip(chunk_keys, arr):
                    rec = _extract_s2_rich_record(k, payload, citing_per_paper=citing_per_paper)
                    cached[k] = rec
                    recs.append(rec)
                writer.append(recs)
                time.sleep(1.8)
                return
        # If oversized/timeout/5xx and chunk > 25, split in half recursively
        if len(chunk) > 25:
            mid = len(chunk) // 2
            logger.warning("[S2 Rich Batch] status=%s on len=%d; splitting into %d + %d", getattr(resp, "status_code", None), len(chunk), mid, len(chunk) - mid)
            time.sleep(2.5)
            _process_chunk(chunk[:mid])
            _process_chunk(chunk[mid:])
        else:
            logger.warning("[S2 Rich Batch] failed chunk of len=%d (status=%s); skipping gracefully", len(chunk), getattr(resp, "status_code", None))
            time.sleep(2.5)

    for start in range(0, len(pending), eff_batch):
        chunk = pending[start : start + eff_batch]
        _process_chunk(chunk)
        if (start // eff_batch + 1) % 10 == 0:
            logger.info("[S2 Rich Batch] processed %d / %d", min(start + eff_batch, len(pending)), len(pending))

    return cached


# ---------------------------------------------------------------------------
# Step 1C Citing Works (OA cites filter OR S2 + OpenCitations fallback)
# ---------------------------------------------------------------------------


def _fetch_oa_citing_works(
    base_rows: list[dict[str, Any]],
    oa_citing_cache_path: Path,
    client: httpx.Client,
    mailto: str,
    citing_per_paper: int,
    parallel_workers: int,
    timeout: float,
    limiter: _AdaptiveRateLimiter,
) -> dict[str, list[dict[str, Any]]]:
    cached_raw = _load_jsonl_map(oa_citing_cache_path, "oa_id")
    out: dict[str, list[dict[str, Any]]] = {
        oa_id: rec.get("citing_works") or [] for oa_id, rec in cached_raw.items()
    }

    target_oa_ids = _dedup_preserve(
        [
            r["openalex_id"]
            for r in base_rows
            if r["openalex_id"] and r["cited_by_count"] > 0 and r["openalex_id"] not in out
        ]
    )
    if not target_oa_ids:
        return out

    writer = _JsonlWriter(oa_citing_cache_path)
    logger.info("[OpenAlex Citing] pending=%d papers", len(target_oa_ids))

    def _fetch_one(oa_id: str) -> tuple[str, list[dict[str, Any]] | None]:
        resp = _request_with_backoff(
            client,
            "GET",
            "https://api.openalex.org/works",
            params={
                "filter": f"cites:{oa_id}",
                "per-page": citing_per_paper,
                "sort": "cited_by_count:desc",
                "select": _OA_REF_SELECT,
                "mailto": mailto,
            },
            timeout=timeout,
            max_retries=4,
            limiter=limiter,
        )
        if resp is not None and resp.status_code == 200:
            items = [_extract_oa_ref_record(w) for w in (resp.json().get("results") or []) if isinstance(w, dict)]
            return oa_id, items
        return oa_id, None

    buf: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, parallel_workers)) as pool:
        futs = [pool.submit(_fetch_one, oid) for oid in target_oa_ids]
        for fut in as_completed(futs):
            oid, items = fut.result()
            if items is not None:
                out[oid] = items
                buf.append({"oa_id": oid, "citing_works": items})
                if len(buf) >= 25:
                    writer.append(buf)
                    buf = []
    if buf:
        writer.append(buf)
    return out


def _fetch_opencitations_gap_fill(
    base_rows: list[dict[str, Any]],
    s2_rich: dict[str, dict[str, Any]],
    oc_cache_path: Path,
    oa_refs_cache: dict[str, dict[str, Any]],
    oa_works_cache: dict[str, dict[str, Any]],
    oa_refs_cache_path: Path,
    client: httpx.Client,
    mailto: str,
    citing_per_paper: int,
    parallel_workers: int,
    timeout: float,
    limiter: _AdaptiveRateLimiter,
) -> dict[str, list[str]]:
    """Use OpenCitations v2 for papers with cited_by_count > 0 & DOI that lack S2 citations."""
    oc_cached = _load_jsonl_map(oc_cache_path, "key")
    key_to_citing_wids: dict[str, list[str]] = {
        k: rec.get("citing_wids") or [] for k, rec in oc_cached.items()
    }

    pending_rows = [
        r
        for r in base_rows
        if r["key"] not in key_to_citing_wids
        and r["cited_by_count"] > 0
        and r["resolved_doi"]
        and len((s2_rich.get(r["key"]) or {}).get("s2_citations") or []) == 0
    ]
    logger.info("[OpenCitations Gap-Fill] pending=%d papers (cited_by>0, has DOI, 0 S2 citations)", len(pending_rows))

    if pending_rows:
        writer = _JsonlWriter(oc_cache_path)
        oc_limiter = _AdaptiveRateLimiter(initial_rps=5.0, min_rps=1.5, max_rps=7.0)

        def _fetch_oc(row: dict[str, Any]) -> dict[str, Any] | None:
            doi = row["resolved_doi"]
            resp = _request_with_backoff(
                client,
                "GET",
                f"https://api.opencitations.net/index/v2/citations/doi:{doi}",
                timeout=timeout,
                max_retries=3,
                base_delay=1.0,
                limiter=oc_limiter,
            )
            if resp is None or resp.status_code != 200:
                return None
            try:
                items = resp.json()
            except Exception:
                return None
            if not isinstance(items, list):
                return None
            wids: list[str] = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                citing_str = str(it.get("citing") or "")
                for tok in citing_str.split():
                    if tok.lower().startswith("openalex:w"):
                        wid = normalize_openalex_id(tok.split(":", 1)[1])
                        if wid:
                            wids.append(wid)
            wids = _dedup_preserve(wids)[:citing_per_paper]
            return {"key": row["key"], "citing_wids": wids}

        buf: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=min(4, max(1, parallel_workers))) as pool:
            futs = [pool.submit(_fetch_oc, r) for r in pending_rows]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    key_to_citing_wids[rec["key"]] = rec["citing_wids"]
                    buf.append(rec)
                    if len(buf) >= 25:
                        writer.append(buf)
                        buf = []
        if buf:
            writer.append(buf)

    needed_wids = _dedup_preserve(
        [
            wid
            for wids in key_to_citing_wids.values()
            for wid in wids
            if wid not in oa_refs_cache and wid not in oa_works_cache
        ]
    )
    if needed_wids:
        logger.info("[OpenCitations Gap-Fill] hydrating %d citing OpenAlex works", len(needed_wids))
        extra = _fetch_oa_entities(
            "works",
            needed_wids,
            _OA_REF_SELECT,
            oa_refs_cache_path,
            "oa_id",
            _extract_oa_ref_record,
            client=client,
            mailto=mailto,
            batch_size=50,
            parallel_workers=parallel_workers,
            timeout=timeout,
            use_batch=False,
            limiter=limiter,
        )
        oa_refs_cache.update(extra)

    return key_to_citing_wids


# ---------------------------------------------------------------------------
# Step 1E: arXiv Recovery & OA PDF Intro Extraction
# ---------------------------------------------------------------------------


def _run_arxiv_recovery(
    base_rows: list[dict[str, Any]],
    arxiv_known_by_key: dict[str, str],
    arxiv_cache_path: Path,
    client: httpx.Client,
    title_threshold: float,
    timeout: float,
) -> dict[str, dict[str, Any]]:
    """Recover missing abstracts & arXiv IDs symmetrically for lpnmr & kr papers."""
    cached = _load_jsonl_map(arxiv_cache_path, "key")
    writer = _JsonlWriter(arxiv_cache_path)

    target_rows = [
        r
        for r in base_rows
        if r["venue"] in {"lpnmr", "kr"} and r["has_abstract"] == 0 and r["is_non_paper_header"] == 0 and r["key"] not in cached
    ]
    logger.info("[Step 1E-1 arXiv] pending=%d missing-abstract lpnmr/kr rows (cached=%d)", len(target_rows), len(cached))
    if not target_rows:
        return cached

    # 1. Batch id_list lookup for those that already have an arxiv_id
    id_rows = [r for r in target_rows if arxiv_known_by_key.get(r["key"])]
    for start in range(0, len(id_rows), 20):
        chunk = id_rows[start : start + 20]
        id_list = ",".join(arxiv_known_by_key[r["key"]] for r in chunk)
        resp = _request_with_backoff(
            client,
            "GET",
            "https://export.arxiv.org/api/query",
            params={"id_list": id_list, "max_results": len(chunk)},
            timeout=max(timeout, 20.0),
            max_retries=3,
            base_delay=2.0,
        )
        if resp is not None and resp.status_code == 200:
            entries = _parse_arxiv_atom(resp.text)
            by_aid = {extract_arxiv_id(e.get("arxiv_id")): e for e in entries if e.get("arxiv_id")}
            recs: list[dict[str, Any]] = []
            for r in chunk:
                aid = arxiv_known_by_key[r["key"]]
                hit = by_aid.get(aid)
                if hit and hit.get("abstract"):
                    rec = {"key": r["key"], "arxiv_id": aid, "arxiv_abstract": hit["abstract"], "matched": 1}
                    cached[r["key"]] = rec
                    recs.append(rec)
            writer.append(recs)
        time.sleep(1.6)

    # 2. Title search for remaining lpnmr/kr rows without abstract
    search_rows = [r for r in target_rows if r["key"] not in cached]
    consec_err = 0
    buf: list[dict[str, Any]] = []
    for r in search_rows:
        q_title = clean_markup_text(r["clean_title"])
        q_year = int(r["year"])
        toks = normalize_title_tokens(q_title)[:10]
        if len(toks) < 3:
            rec = {"key": r["key"], "arxiv_id": "", "arxiv_abstract": "", "matched": 0}
            cached[r["key"]] = rec
            buf.append(rec)
            continue

        # Try exact phrase first; if 0 hits, try AND tokens
        matched_rec: dict[str, Any] | None = None
        for query_expr in (f'ti:"{q_title}"', " AND ".join(f"ti:{t}" for t in toks)):
            resp = _request_with_backoff(
                client,
                "GET",
                "https://export.arxiv.org/api/query",
                params={"search_query": query_expr, "max_results": 5},
                timeout=max(timeout, 20.0),
                max_retries=2,
                base_delay=2.5,
            )
            if resp is None or resp.status_code != 200:
                consec_err += 1
                break
            consec_err = 0
            entries = _parse_arxiv_atom(resp.text)
            for hit in entries:
                sim = title_similarity(q_title, hit.get("title") or "")
                hit_year = hit.get("year")
                year_ok = (hit_year is None) or (q_year <= 0) or (abs(int(hit_year) - q_year) <= 2)
                if sim >= title_threshold and year_ok:
                    aid = extract_arxiv_id(hit.get("arxiv_id"))
                    matched_rec = {
                        "key": r["key"],
                        "arxiv_id": aid,
                        "arxiv_abstract": hit.get("abstract") or "",
                        "matched": 1,
                    }
                    break
            if matched_rec is not None or entries:
                break
            time.sleep(1.5)

        if consec_err >= 5:
            logger.warning("[Step 1E-1 arXiv] %d consecutive arXiv errors; stopping search cleanly.", consec_err)
            break

        if matched_rec is None:
            matched_rec = {"key": r["key"], "arxiv_id": "", "arxiv_abstract": "", "matched": 0}
        cached[r["key"]] = matched_rec
        buf.append(matched_rec)
        if len(buf) >= 20:
            writer.append(buf)
            buf = []
        time.sleep(1.55)

    if buf:
        writer.append(buf)
    return cached


def _clean_pdf_text(raw_pages_text: list[str]) -> str:
    """Strip headers, footers, copyright notices, vertical arXiv stamps, and line wraps."""
    joined = "\n".join(raw_pages_text)
    joined = _ARXIV_STAMP_RE.sub(" ", joined)
    joined = _HYPHEN_WRAP_RE.sub(r"\1\2", joined)
    clean_lines: list[str] = []
    for ln in joined.splitlines():
        s = ln.strip()
        if not s:
            continue
        if _BOILERPLATE_LINE_RE.search(s):
            continue
        if len(s) <= 3 and s.isdigit():
            continue
        clean_lines.append(s)
    text = _MULTI_SPACE_RE.sub(" ", " ".join(clean_lines)).strip()
    return text


def _extract_pdf_abstract_and_intro(pdf_bytes: bytes, max_intro_words: int) -> tuple[str, str]:
    """Extract cleaned (pdf_abstract, oa_intro_snippet) from pages 0..2 via pypdf."""
    reader = pypdf.PdfReader(io.BytesIO(pdf_bytes), strict=False)
    pages_txt: list[str] = []
    for page in reader.pages[:3]:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt:
            pages_txt.append(txt)
    if not pages_txt:
        return "", ""

    cleaned = _clean_pdf_text(pages_txt)
    if not cleaned:
        return "", ""

    pdf_abstract = ""
    abs_m = _ABSTRACT_HEAD_RE.search(cleaned)
    if abs_m is not None:
        after_abs = cleaned[abs_m.end() :]
        end_m = _SECTION_END_RE.search(after_abs)
        abs_slice = after_abs[: end_m.start()] if end_m is not None else after_abs
        abs_words = abs_slice.strip().split()
        if len(abs_words) >= 25:
            pdf_abstract = " ".join(abs_words[:300])

    # Build intro snippet starting from Abstract or Introduction (or cleaned body)
    intro_start = 0
    if abs_m is not None:
        intro_start = abs_m.start()
    else:
        intro_m = _INTRO_HEAD_RE.search(cleaned)
        if intro_m is not None:
            intro_start = intro_m.start()

    intro_words = cleaned[intro_start:].strip().split()
    if len(intro_words) < 30:
        intro_words = cleaned.split()
    intro_snippet = " ".join(intro_words[:max_intro_words])
    return pdf_abstract, intro_snippet


def _download_pdf_bytes(
    client: httpx.Client,
    url: str,
    timeout: float,
    max_pdf_bytes: int,
    arxiv_limiter: _AdaptiveRateLimiter,
) -> bytes | None:
    if "arxiv.org" in url.lower():
        arxiv_limiter.acquire()
    try:
        with client.stream("GET", url, timeout=timeout, follow_redirects=True) as resp:
            if resp.status_code != 200:
                return None
            chunks: list[bytes] = []
            total = 0
            checked_magic = False
            for chunk in resp.iter_bytes(chunk_size=16384):
                if not chunk:
                    continue
                if not checked_magic:
                    checked_magic = True
                    if not chunk.lstrip()[:5].startswith(b"%PDF-"):
                        return None
                total += len(chunk)
                if total > max_pdf_bytes:
                    return None
                chunks.append(chunk)
            data = b"".join(chunks)
            return data if data.lstrip()[:5].startswith(b"%PDF-") else None
    except Exception:
        return None


def _run_oa_pdf_extraction(
    base_rows: list[dict[str, Any]],
    candidate_urls_by_key: dict[str, list[tuple[str, str]]],
    arxiv_rec_by_key: dict[str, dict[str, Any]],
    pdf_cache_path: Path,
    client: httpx.Client,
    pdf_parallel_workers: int,
    pdf_timeout: float,
    max_pdf_bytes: int,
    oa_intro_max_words: int,
) -> dict[str, dict[str, Any]]:
    """Symmetrically download & parse OA PDFs across all papers with public PDF URLs."""
    cached = _load_jsonl_map(pdf_cache_path, "key")
    pending = [
        r
        for r in base_rows
        if r["key"] not in cached
        and (
            bool(candidate_urls_by_key.get(r["key"]))
            or bool((arxiv_rec_by_key.get(r["key"]) or {}).get("arxiv_abstract"))
        )
    ]
    logger.info("[Step 1E-2 OA PDF] total_rows=%d, cached=%d, pending=%d", len(base_rows), len(cached), len(pending))
    if not pending:
        return cached

    writer = _JsonlWriter(pdf_cache_path)
    arxiv_limiter = _AdaptiveRateLimiter(initial_rps=2.5, min_rps=1.0, max_rps=3.5)

    def _process_one(row: dict[str, Any]) -> dict[str, Any]:
        k = row["key"]
        cands = candidate_urls_by_key.get(k) or []
        arxiv_abs = str((arxiv_rec_by_key.get(k) or {}).get("arxiv_abstract") or "").strip()

        pdf_abs = ""
        intro_snip = ""
        used_source = "none"

        for src_label, url in cands:
            raw_pdf = _download_pdf_bytes(client, url, timeout=pdf_timeout, max_pdf_bytes=max_pdf_bytes, arxiv_limiter=arxiv_limiter)
            if raw_pdf is None:
                continue
            try:
                p_abs, p_intro = _extract_pdf_abstract_and_intro(raw_pdf, max_intro_words=oa_intro_max_words)
            except Exception:
                p_abs, p_intro = "", ""
            if len(p_intro.split()) >= 30 or len(p_abs.split()) >= 25:
                pdf_abs = p_abs
                intro_snip = p_intro
                used_source = src_label
                break

        rec_abs = ""
        if row["has_abstract"] == 0:
            if len(arxiv_abs.split()) >= 25:
                rec_abs = arxiv_abs
                if used_source == "none":
                    used_source = "arxiv"
            elif len(pdf_abs.split()) >= 25:
                rec_abs = pdf_abs

        if not intro_snip and len(rec_abs.split()) >= 30:
            intro_snip = " ".join(rec_abs.split()[:oa_intro_max_words])

        return {
            "key": k,
            "recovered_abstract_v3": rec_abs,
            "oa_intro_snippet": intro_snip,
            "has_oa_intro": int(len(intro_snip.split()) >= 30),
            "has_recovered_abstract_v3": int(len(rec_abs.split()) >= 25),
            "oa_pdf_source": used_source,
        }

    buf: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, pdf_parallel_workers)) as pool:
        futs = [pool.submit(_process_one, r) for r in pending]
        for fut in as_completed(futs):
            rec = fut.result()
            cached[rec["key"]] = rec
            buf.append(rec)
            done += 1
            if len(buf) >= 25:
                writer.append(buf)
                buf = []
            if done % 250 == 0:
                logger.info("[Step 1E-2 OA PDF] processed %d / %d", done, len(pending))
    if buf:
        writer.append(buf)
    return cached


# ---------------------------------------------------------------------------
# Feature Assembly & Audit
# ---------------------------------------------------------------------------


def _compile_venue_patterns(taxonomies: dict[str, list[str]]) -> dict[str, list[re.Pattern[str]]]:
    compiled: dict[str, list[re.Pattern[str]]] = {}
    for bucket, patterns in taxonomies.items():
        compiled[bucket] = [re.compile(str(p), re.IGNORECASE) for p in patterns]
    return compiled


def _classify_venue_buckets(
    venue_strings: list[str],
    compiled_tax: dict[str, list[re.Pattern[str]]],
) -> dict[str, bool]:
    blob = " | ".join(v for v in venue_strings if v)
    return {
        bucket: any(pat.search(blob) is not None for pat in pats)
        for bucket, pats in compiled_tax.items()
    }


def _compute_venue_source_stats(
    items: list[dict[str, Any]],
    compiled_tax: dict[str, list[re.Pattern[str]]],
) -> dict[str, Any]:
    """Compute matched count, taxonomy ratios, top5 venues, and top5 topics."""
    venue_items = [it for it in items if it.get("venues")]
    n_matched = len(venue_items)
    ai_cnt = 0
    th_cnt = 0
    vf_cnt = 0
    venue_freq: Counter[str] = Counter()
    topic_freq: Counter[str] = Counter()

    for it in items:
        vs = [v for v in (it.get("venues") or []) if v]
        if vs:
            venue_freq[vs[0]] += 1
            flags = _classify_venue_buckets(vs, compiled_tax)
            if flags.get("ai_ml"):
                ai_cnt += 1
            if flags.get("pure_theory_hw"):
                th_cnt += 1
            if flags.get("verif_fm"):
                vf_cnt += 1
        for tp in it.get("topics") or []:
            if tp:
                topic_freq[tp] += 1

    denom = float(max(1, n_matched))
    ai_r = float(ai_cnt / denom) if n_matched > 0 else 0.0
    th_r = float(th_cnt / denom) if n_matched > 0 else 0.0
    vf_r = float(vf_cnt / denom) if n_matched > 0 else 0.0

    top5_venues = ", ".join(v for v, _ in venue_freq.most_common(5))
    top5_topics = ", ".join(t for t, _ in topic_freq.most_common(5))
    return {
        "n_matched": int(n_matched),
        "ai_ml_ratio": round(ai_r, 6),
        "theory_ratio": round(th_r, 6),
        "verif_ratio": round(vf_r, 6),
        "ai_minus_theory": round(ai_r - th_r, 6),
        "top5_venues": top5_venues,
        "top5_topics": top5_topics,
    }


def _compute_subset_coverage(df: pd.DataFrame) -> dict[str, Any]:
    n = int(len(df))
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "has_cited_venues_pct": round(100.0 * float(df["has_cited_venues"].mean()), 2),
        "has_citing_venues_pct": round(100.0 * float(df["has_citing_venues"].mean()), 2),
        "has_author_profile_pct": round(100.0 * float(df["has_author_profile"].mean()), 2),
        "has_oa_intro_pct": round(100.0 * float(df["has_oa_intro"].mean()), 2),
        "has_recovered_abstract_v3_pct": round(100.0 * float(df["has_recovered_abstract_v3"].mean()), 2),
        "has_abstract_v3_pct": round(100.0 * float(df["has_abstract_v3"].mean()), 2),
    }


def build_v3_audit_report(
    v3_df: pd.DataFrame,
    enr_df: pd.DataFrame,
    root: Path,
    raw_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute strict parity coverage and ge713 univariate AUCs (Label used ONLY here)."""
    id_threshold = int(raw_cfg.get("id_threshold", 713))
    enr_v3_cfg = raw_cfg.get("enrichment_v3", {}) or {}
    parity_max_diff = float(enr_v3_cfg.get("parity_max_diff_pct", 4.0))

    artifacts_dir = _resolve_cfg_path(root, raw_cfg, "artifacts_dir", "artifacts/session1")
    train_clean = pd.read_parquet(artifacts_dir / "train_clean.parquet").reset_index(drop=True)
    doi_train = pd.read_parquet(artifacts_dir / "doi_forensics_train.parquet").reset_index(drop=True)

    df = v3_df.copy()
    df["has_abstract_orig"] = enr_df["has_abstract"].astype(int).values
    df["has_abstract_v3"] = ((df["has_abstract_orig"] == 1) | (df["has_recovered_abstract_v3"] == 1)).astype(int)

    tr_mask = df["split"] == "train"
    te_mask = df["split"] == "test"
    tr_ge_mask = tr_mask & (df["id"] >= id_threshold)
    tr_lt_mask = tr_mask & (df["id"] < id_threshold)

    cov_ge = _compute_subset_coverage(df[tr_ge_mask])
    cov_lt = _compute_subset_coverage(df[tr_lt_mask])
    cov_te = _compute_subset_coverage(df[te_mask])

    parity_summary: dict[str, Any] = {}
    metric_keys = [
        "has_cited_venues",
        "has_citing_venues",
        "has_author_profile",
        "has_oa_intro",
        "has_abstract_v3",
    ]
    all_pass = True
    for m in metric_keys:
        pk = f"{m}_pct"
        v_ge = float(cov_ge[pk])
        v_lt = float(cov_lt[pk])
        v_te = float(cov_te[pk])
        diff_pp = round(abs(v_ge - v_te), 2)
        passed = bool(diff_pp <= parity_max_diff)
        if not passed:
            all_pass = False
        parity_summary[m] = {
            "train_ge713": v_ge,
            "train_lt713": v_lt,
            "test": v_te,
            "abs_diff_pp": diff_pp,
            "pass": passed,
        }

    by_venue: dict[str, Any] = {}
    for split_name, mask in [("train_ge713", tr_ge_mask), ("train_all", tr_mask), ("test", te_mask)]:
        sub = df[mask]
        by_venue[split_name] = {
            str(v): _compute_subset_coverage(sub[sub["venue"] == v])
            for v in sorted(sub["venue"].unique())
        }

    # Univariate AUC on train_ge713 (Label > 1)
    tr_df = df[tr_mask].sort_values("row_idx").reset_index(drop=True)
    tr_df["Label"] = train_clean["Label"].values
    tr_df["sub_venue"] = doi_train["sub_venue"].values
    tr_ge = tr_df[tr_df["id"] >= id_threshold].copy()
    tr_ge["y_bin"] = (tr_ge["Label"] > 1).astype(int)

    numeric_cols = [
        "has_cited_venues",
        "has_citing_venues",
        "n_cited_venues_matched",
        "n_citing_venues_matched",
        "cited_ai_ml_venue_ratio",
        "citing_ai_ml_venue_ratio",
        "cited_pure_theory_hw_ratio",
        "citing_pure_theory_hw_ratio",
        "cited_verif_fm_ratio",
        "citing_verif_fm_ratio",
        "cited_ai_minus_theory_ratio",
        "citing_ai_minus_theory_ratio",
        "has_author_profile",
        "first_auth_h_index",
        "last_auth_h_index",
        "max_auth_h_index",
        "mean_auth_h_index",
        "max_auth_i10_index",
        "max_auth_2yr_citedness",
        "mean_auth_works_count",
        "mean_auth_ai_ml_share",
        "max_auth_ai_ml_share",
        "mean_auth_theory_share",
        "max_auth_theory_share",
        "author_ai_minus_theory_share",
        "has_oa_intro",
        "has_recovered_abstract_v3",
        "has_abstract_v3",
    ]

    subsets = {
        "all_ge713": tr_ge,
        "lics_main": tr_ge[tr_ge["sub_venue"] == "lics_main"],
        "cav_main": tr_ge[tr_ge["sub_venue"] == "cav_main"],
        "kr_main": tr_ge[tr_ge["sub_venue"] == "kr_main"],
        "lpnmr_main": tr_ge[tr_ge["sub_venue"] == "lpnmr_main"],
    }

    univariate_auc: dict[str, dict[str, float]] = {}
    for s_name, s_df in subsets.items():
        univariate_auc[s_name] = {}
        y = s_df["y_bin"].values
        if len(np.unique(y)) < 2:
            continue
        for col in numeric_cols:
            vals = pd.to_numeric(s_df[col], errors="coerce").fillna(0.0).values
            if np.std(vals) == 0:
                univariate_auc[s_name][col] = 0.5
            else:
                univariate_auc[s_name][col] = round(float(roc_auc_score(y, vals)), 4)

    return {
        "generated_utc": _utc_now_iso(),
        "total_rows": int(len(df)),
        "parity_max_diff_pct": parity_max_diff,
        "parity_gate_passed": all_pass,
        "parity_coverage": {
            "overall": parity_summary,
            "by_venue": by_venue,
        },
        "oa_pdf_source_counts": {str(k): int(v) for k, v in df["oa_pdf_source"].value_counts().items()},
        "univariate_auc_ge713": univariate_auc,
    }


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------


def run_deep_enrichment_v3(cfg_path: str | Path = "configs/session7.yaml") -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the 5-step Deep Scholarly Enrichment v3 pipeline."""
    root = resolve_project_root()
    p = Path(cfg_path)
    if not p.is_absolute():
        p = root / p
    with p.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    enr_v3 = raw_cfg.get("enrichment_v3", {}) or {}
    mailto = str(enr_v3["mailto"])
    oa_batch_size = int(enr_v3["openalex_batch_size"])
    s2_batch_size = int(enr_v3["s2_batch_size"])
    parallel_workers = int(enr_v3["parallel_workers"])
    pdf_parallel_workers = int(enr_v3["pdf_parallel_workers"])
    req_timeout = float(enr_v3["request_timeout_sec"])
    pdf_timeout = float(enr_v3["pdf_timeout_sec"])
    max_pdf_bytes = int(enr_v3["max_pdf_bytes"])
    ref_min_freq = int(enr_v3["ref_min_freq"])
    ref_top_k_per_paper = int(enr_v3["ref_top_k_per_paper"])
    max_unique_refs = int(enr_v3["max_unique_refs"])
    citing_per_paper = int(enr_v3["citing_per_paper"])
    max_authors_profile = int(enr_v3["max_authors_per_paper_profile"])
    oa_intro_max_words = int(enr_v3["oa_intro_max_words"])
    arxiv_title_threshold = float(enr_v3["arxiv_title_threshold"])
    venue_taxonomies = dict(enr_v3["venue_taxonomies"])
    author_topic_kws = dict(enr_v3["author_topic_keywords"])
    ai_ml_kws = [str(x).lower() for x in author_topic_kws["ai_ml"]]
    theory_kws = [str(x).lower() for x in author_topic_kws["theory"]]

    artifacts_dir = _resolve_cfg_path(root, raw_cfg, "artifacts_dir", "artifacts/session1")
    enr_path = _resolve_cfg_path(root, raw_cfg, "external_enrichment_path", "data/external/scholarly_enrichment.parquet")
    old_ckpt_path = _resolve_cfg_path(root, raw_cfg, "enrichment_checkpoint_path", "data/external/enrichment_checkpoint.jsonl")
    out_v3_path = _resolve_cfg_path(root, raw_cfg, "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet")
    out_authors_path = _resolve_cfg_path(root, raw_cfg, "author_profiles_path", "data/external/author_profiles.parquet")
    out_audit_path = _resolve_cfg_path(root, raw_cfg, "deep_enrichment_v3_audit_path", "data/external/deep_enrichment_v3_audit.json")
    cache_dir = _resolve_cfg_path(root, raw_cfg, "deep_enrichment_v3_cache_dir", "data/external/v3_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load symmetric base tables (NEVER touch Label here!)
    train_clean = pd.read_parquet(artifacts_dir / "train_clean.parquet").reset_index(drop=True)
    test_clean = pd.read_parquet(artifacts_dir / "test_clean.parquet").reset_index(drop=True)
    enr_df = pd.read_parquet(enr_path).sort_values(["split", "row_idx"]).reset_index(drop=True)

    title_lookup: dict[str, str] = {}
    for idx in range(len(train_clean)):
        title_lookup[f"train:{idx}"] = str(train_clean.iloc[idx]["clean_title"] or train_clean.iloc[idx]["title"])
    for idx in range(len(test_clean)):
        title_lookup[f"test:{idx}"] = str(test_clean.iloc[idx]["clean_title"] or test_clean.iloc[idx]["title"])

    old_arxiv_by_key: dict[str, str] = {}
    if old_ckpt_path.exists():
        for k, rec in _load_jsonl_map(old_ckpt_path, "key").items():
            aid = extract_arxiv_id(rec.get("arxiv_id"))
            if aid:
                old_arxiv_by_key[k] = aid

    base_rows: list[dict[str, Any]] = []
    for idx in range(len(enr_df)):
        r = enr_df.iloc[idx]
        key = f"{r['split']}:{int(r['row_idx'])}"
        refs_list = json.loads(r["canonical_refs_json"]) if r["canonical_refs_json"] else []
        oa_refs = [normalize_openalex_id(x[3:]) for x in refs_list if isinstance(x, str) and x.startswith("OA:W")]
        oa_refs = [x for x in oa_refs if x]
        base_rows.append(
            {
                "key": key,
                "split": str(r["split"]),
                "row_idx": int(r["row_idx"]),
                "id": int(r["id"]),
                "venue": str(r["venue"]).strip().lower(),
                "year": int(r["year"]),
                "clean_title": title_lookup.get(key, ""),
                "is_non_paper_header": int(r["is_non_paper_header"]),
                "openalex_id": normalize_openalex_id(r["openalex_id"]),
                "s2_paper_id": str(r["s2_paper_id"] or "").strip(),
                "resolved_doi": normalize_doi(r["resolved_doi"]),
                "has_abstract": int(r["has_abstract"]),
                "cited_by_count": int(r["cited_by_count"] or 0),
                "oa_refs": oa_refs,
                "recovered_authors": json.loads(r["recovered_authors_json"]) if r["recovered_authors_json"] else [],
            }
        )

    headers = {"User-Agent": f"CO3029-PaperRanking-v3/1.0 (mailto:{mailto})"}
    oa_works_cache_path = cache_dir / "oa_works_meta.jsonl"
    s2_rich_cache_path = cache_dir / "s2_works_rich.jsonl"
    oa_refs_cache_path = cache_dir / "oa_refs_meta.jsonl"
    oa_citing_cache_path = cache_dir / "oa_citing_meta.jsonl"
    oc_citing_cache_path = cache_dir / "oc_citing_meta.jsonl"
    oa_authors_cache_path = cache_dir / "oa_authors_meta.jsonl"
    arxiv_cache_path = cache_dir / "arxiv_recovery.jsonl"
    pdf_cache_path = cache_dir / "oa_pdf_intro.jsonl"

    oa_limiter = _AdaptiveRateLimiter(initial_rps=9.5, min_rps=2.5, max_rps=10.5)

    with resource_monitor("deep_scholarly_v3_full", logger=logger):
        with httpx.Client(
            timeout=req_timeout,
            headers=headers,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=20),
        ) as client:
            # Probe OpenAlex filter batch availability once
            all_oa_ids = _dedup_preserve([r["openalex_id"] for r in base_rows if r["openalex_id"]])
            oa_batch_ok = _probe_oa_batch_available(client, all_oa_ids[0], mailto, req_timeout) if all_oa_ids else False

            # ---------------- Step 1A: OpenAlex works + S2 rich batch (parallel hosts!) ----------------
            with resource_monitor("step_1a_works_hydration", logger=logger):
                oa_works_future = None
                with ThreadPoolExecutor(max_workers=2) as host_pool:
                    oa_works_future = host_pool.submit(
                        _fetch_oa_entities,
                        "works",
                        all_oa_ids,
                        _OA_WORK_SELECT,
                        oa_works_cache_path,
                        "oa_id",
                        _extract_oa_work_record,
                        client,
                        mailto,
                        oa_batch_size,
                        parallel_workers,
                        req_timeout,
                        oa_batch_ok,
                        oa_limiter,
                    )
                    s2_rich_future = host_pool.submit(
                        _run_s2_rich_batch,
                        base_rows,
                        s2_rich_cache_path,
                        client,
                        s2_batch_size,
                        citing_per_paper,
                        req_timeout,
                    )
                    oa_works_cache = oa_works_future.result()
                    s2_rich_cache = s2_rich_future.result()

            # ---------------- Step 1B: Cited Works Venues & Topics ----------------
            with resource_monitor("step_1b_cited_refs", logger=logger):
                ref_freq: Counter[str] = Counter()
                top_k_union: set[str] = set()
                for r in base_rows:
                    for wid in r["oa_refs"]:
                        ref_freq[wid] += 1
                    for wid in r["oa_refs"][:ref_top_k_per_paper]:
                        top_k_union.add(wid)

                selected_refs = [
                    wid
                    for wid, cnt in ref_freq.most_common()
                    if cnt >= ref_min_freq or wid in top_k_union
                ][:max_unique_refs]
                # Skip IDs already hydrated in oa_works_cache
                pending_refs = [wid for wid in selected_refs if wid not in oa_works_cache]

                if oa_batch_ok:
                    oa_refs_cache = _fetch_oa_entities(
                        "works",
                        pending_refs,
                        _OA_REF_SELECT,
                        oa_refs_cache_path,
                        "oa_id",
                        _extract_oa_ref_record,
                        client=client,
                        mailto=mailto,
                        batch_size=oa_batch_size,
                        parallel_workers=parallel_workers,
                        timeout=req_timeout,
                        use_batch=True,
                        limiter=oa_limiter,
                    )
                else:
                    # Single-entity mode: fetch top frequent OA refs (freq >= 5, capped at 3,500)
                    # while S2 rich references already cover the full bibliography tail.
                    top_freq_refs = [wid for wid in pending_refs if ref_freq[wid] >= 5][:3500]
                    logger.info(
                        "[Step 1B fallback] fetching top %d OA refs (freq>=5) via 0-credit single-entity GET + full S2 refs",
                        len(top_freq_refs),
                    )
                    oa_refs_cache = _fetch_oa_entities(
                        "works",
                        top_freq_refs,
                        _OA_REF_SELECT,
                        oa_refs_cache_path,
                        "oa_id",
                        _extract_oa_ref_record,
                        client=client,
                        mailto=mailto,
                        batch_size=oa_batch_size,
                        parallel_workers=parallel_workers,
                        timeout=req_timeout,
                        use_batch=False,
                        limiter=oa_limiter,
                    )
                # Also merge any previously cached OA refs
                for wid, rec in _load_jsonl_map(oa_refs_cache_path, "oa_id").items():
                    oa_refs_cache.setdefault(wid, rec)

            # ---------------- Step 1C: Citing Works Venues & Topics ----------------
            with resource_monitor("step_1c_citing_works", logger=logger):
                oa_citing_by_oid: dict[str, list[dict[str, Any]]] = {}
                oc_citing_by_key: dict[str, list[str]] = {}
                if oa_batch_ok:
                    oa_citing_by_oid = _fetch_oa_citing_works(
                        base_rows,
                        oa_citing_cache_path,
                        client=client,
                        mailto=mailto,
                        citing_per_paper=citing_per_paper,
                        parallel_workers=parallel_workers,
                        timeout=req_timeout,
                        limiter=oa_limiter,
                    )
                else:
                    oc_citing_by_key = _fetch_opencitations_gap_fill(
                        base_rows,
                        s2_rich_cache,
                        oc_citing_cache_path,
                        oa_refs_cache,
                        oa_works_cache,
                        oa_refs_cache_path,
                        client=client,
                        mailto=mailto,
                        citing_per_paper=citing_per_paper,
                        parallel_workers=parallel_workers,
                        timeout=req_timeout,
                        limiter=oa_limiter,
                    )

            # ---------------- Step 1D & 1E-1: Author Career Profiles + arXiv Recovery (parallel hosts!) ----------------
            with resource_monitor("step_1d_authors_and_1e1_arxiv", logger=logger):
                paper_selected_aids: dict[str, list[str]] = {}
                paper_full_aids: dict[str, list[str]] = {}
                all_needed_aids: list[str] = []
                for r in base_rows:
                    w = oa_works_cache.get(r["openalex_id"]) or {}
                    aids = [normalize_author_oa_id(a) for a in (w.get("author_oa_ids") or [])]
                    aids = [a for a in aids if a]
                    paper_full_aids[r["key"]] = aids
                    if aids:
                        sel = _dedup_preserve([aids[0], aids[-1]] + aids[:max_authors_profile])
                    else:
                        sel = []
                    paper_selected_aids[r["key"]] = sel
                    all_needed_aids.extend(sel)
                all_needed_aids = _dedup_preserve(all_needed_aids)

                arxiv_known_by_key: dict[str, str] = {}
                for r in base_rows:
                    k = r["key"]
                    w = oa_works_cache.get(r["openalex_id"]) or {}
                    s2 = s2_rich_cache.get(k) or {}
                    aid = extract_arxiv_id(w.get("arxiv_id")) or extract_arxiv_id(s2.get("arxiv_id")) or old_arxiv_by_key.get(k, "")
                    if aid:
                        arxiv_known_by_key[k] = aid

                def _author_extractor(au: dict[str, Any]) -> dict[str, Any]:
                    return _extract_oa_author_record(au, ai_ml_kws=ai_ml_kws, theory_kws=theory_kws)

                with ThreadPoolExecutor(max_workers=2) as host_pool:
                    au_fut = host_pool.submit(
                        _fetch_oa_entities,
                        "authors",
                        all_needed_aids,
                        _OA_AUTHOR_SELECT,
                        oa_authors_cache_path,
                        "author_oa_id",
                        _author_extractor,
                        client,
                        mailto,
                        oa_batch_size,
                        parallel_workers,
                        req_timeout,
                        oa_batch_ok,
                        oa_limiter,
                    )
                    arxiv_fut = host_pool.submit(
                        _run_arxiv_recovery,
                        base_rows,
                        arxiv_known_by_key,
                        arxiv_cache_path,
                        client,
                        arxiv_title_threshold,
                        req_timeout,
                    )
                    oa_authors_cache = au_fut.result()
                    arxiv_rec_by_key = arxiv_fut.result()

            # ---------------- Step 1E-2: Symmetric OA PDF Intro & Abstract Extraction ----------------
            with resource_monitor("step_1e2_oa_pdf_intro", logger=logger):
                candidate_urls_by_key: dict[str, list[tuple[str, str]]] = {}
                for r in base_rows:
                    k = r["key"]
                    w = oa_works_cache.get(r["openalex_id"]) or {}
                    s2 = s2_rich_cache.get(k) or {}
                    arx_rec = arxiv_rec_by_key.get(k) or {}
                    aid = (
                        extract_arxiv_id(arx_rec.get("arxiv_id"))
                        or arxiv_known_by_key.get(k, "")
                    )
                    cands: list[tuple[str, str]] = []
                    seen_u: set[str] = set()
                    if aid:
                        u = f"https://arxiv.org/pdf/{aid}.pdf"
                        cands.append(("arxiv", u))
                        seen_u.add(u)
                    for u in w.get("all_oa_pdf_urls") or []:
                        if u and u not in seen_u:
                            cands.append(("openalex_oa", u))
                            seen_u.add(u)
                    s2_u = str(s2.get("s2_oa_pdf_url") or "").strip()
                    if s2_u and s2_u not in seen_u:
                        cands.append(("s2_oa", s2_u))
                        seen_u.add(s2_u)
                    candidate_urls_by_key[k] = cands

                pdf_results = _run_oa_pdf_extraction(
                    base_rows,
                    candidate_urls_by_key=candidate_urls_by_key,
                    arxiv_rec_by_key=arxiv_rec_by_key,
                    pdf_cache_path=pdf_cache_path,
                    client=client,
                    pdf_parallel_workers=pdf_parallel_workers,
                    pdf_timeout=pdf_timeout,
                    max_pdf_bytes=max_pdf_bytes,
                    oa_intro_max_words=oa_intro_max_words,
                )

    # ---------------- Build author_profiles.parquet ----------------
    author_rows = [
        rec
        for rec in oa_authors_cache.values()
        if rec.get("author_oa_id") and not rec.get("_not_found")
    ]
    author_profiles_df = pd.DataFrame(author_rows)
    if len(author_profiles_df) > 0:
        author_profiles_df = author_profiles_df.sort_values("author_oa_id").reset_index(drop=True)
        for col in ["author_h_index", "author_i10_index", "author_works_count", "author_cited_by_count"]:
            author_profiles_df[col] = author_profiles_df[col].astype(np.int32)
        for col in ["author_2yr_citedness", "author_ai_ml_topic_share", "author_theory_topic_share"]:
            author_profiles_df[col] = author_profiles_df[col].astype(np.float32)
    else:
        author_profiles_df = pd.DataFrame(
            columns=[
                "author_oa_id",
                "display_name",
                "author_h_index",
                "author_i10_index",
                "author_2yr_citedness",
                "author_works_count",
                "author_cited_by_count",
                "author_top5_career_topics",
                "author_ai_ml_topic_share",
                "author_theory_topic_share",
            ]
        )
    out_authors_path.parent.mkdir(parents=True, exist_ok=True)
    author_profiles_df.to_parquet(out_authors_path, index=False)

    # ---------------- Assemble 3,090-row deep_scholarly_v3.parquet ----------------
    compiled_tax = _compile_venue_patterns(venue_taxonomies)
    v3_records: list[dict[str, Any]] = []

    for r in base_rows:
        k = r["key"]
        oid = r["openalex_id"]
        oa_w = oa_works_cache.get(oid) or {}
        s2_w = s2_rich_cache.get(k) or {}
        arx_r = arxiv_rec_by_key.get(k) or {}
        pdf_r = pdf_results.get(k) or {}

        # Source A1: Cited works items
        oa_cited_items: list[dict[str, Any]] = []
        for wid in r["oa_refs"]:
            ref_w = oa_works_cache.get(wid) or oa_refs_cache.get(wid)
            if ref_w and not ref_w.get("_not_found"):
                v = ref_w.get("primary_venue") or ""
                tps = ref_w.get("topics") or []
                if v or tps:
                    oa_cited_items.append({"venues": [v] if v else [], "topics": tps})

        s2_cited_items = [
            {"venues": it.get("venues") or [], "topics": it.get("fields") or []}
            for it in (s2_w.get("s2_references") or [])
        ]
        n_oa_cited_v = sum(1 for x in oa_cited_items if x["venues"])
        n_s2_cited_v = sum(1 for x in s2_cited_items if x["venues"])
        cited_items = oa_cited_items if n_oa_cited_v >= n_s2_cited_v else s2_cited_items
        cited_stats = _compute_venue_source_stats(cited_items, compiled_tax)

        # Source A2: Citing works items
        oa_citing_items: list[dict[str, Any]] = []
        if oid and oid in oa_citing_by_oid:
            for cw in oa_citing_by_oid[oid]:
                v = cw.get("primary_venue") or ""
                tps = cw.get("topics") or []
                if v or tps:
                    oa_citing_items.append({"venues": [v] if v else [], "topics": tps})
        s2_citing_items = [
            {"venues": it.get("venues") or [], "topics": it.get("fields") or []}
            for it in (s2_w.get("s2_citations") or [])
        ]
        oc_citing_items: list[dict[str, Any]] = []
        for cwid in oc_citing_by_key.get(k) or []:
            cw = oa_works_cache.get(cwid) or oa_refs_cache.get(cwid)
            if cw and not cw.get("_not_found"):
                v = cw.get("primary_venue") or ""
                tps = cw.get("topics") or []
                if v or tps:
                    oc_citing_items.append({"venues": [v] if v else [], "topics": tps})

        if oa_citing_items:
            citing_items = oa_citing_items
        elif s2_citing_items:
            citing_items = s2_citing_items
        else:
            citing_items = oc_citing_items
        citing_stats = _compute_venue_source_stats(citing_items, compiled_tax)

        # Source B: Author Career Profiles (OA primary + S2 fallback when OA missing)
        full_aids = paper_full_aids.get(k) or []
        sel_aids = paper_selected_aids.get(k) or []
        valid_oa_profiles = [
            oa_authors_cache[aid]
            for aid in sel_aids
            if aid in oa_authors_cache and not oa_authors_cache[aid].get("_not_found")
        ]
        first_profile = (
            oa_authors_cache[full_aids[0]]
            if full_aids and full_aids[0] in oa_authors_cache and not oa_authors_cache[full_aids[0]].get("_not_found")
            else None
        )
        last_profile = (
            oa_authors_cache[full_aids[-1]]
            if full_aids and full_aids[-1] in oa_authors_cache and not oa_authors_cache[full_aids[-1]].get("_not_found")
            else None
        )

        s2_authors = [a for a in (s2_w.get("s2_authors") or []) if a.get("h_index", -1) >= 0]
        if valid_oa_profiles:
            has_auth = 1
            h_vals = [float(p["author_h_index"]) for p in valid_oa_profiles]
            i10_vals = [float(p["author_i10_index"]) for p in valid_oa_profiles]
            twoyr_vals = [float(p["author_2yr_citedness"]) for p in valid_oa_profiles]
            wc_vals = [float(p["author_works_count"]) for p in valid_oa_profiles]
            ai_vals = [float(p["author_ai_ml_topic_share"]) for p in valid_oa_profiles]
            th_vals = [float(p["author_theory_topic_share"]) for p in valid_oa_profiles]

            first_h = float(first_profile["author_h_index"]) if first_profile else h_vals[0]
            last_h = float(last_profile["author_h_index"]) if last_profile else h_vals[-1]
            max_h = float(max(h_vals))
            mean_h = float(np.mean(h_vals))
            max_i10 = float(max(i10_vals))
            max_2yr = float(max(twoyr_vals))
            mean_wc = float(np.mean(wc_vals))
            mean_ai = float(np.mean(ai_vals))
            max_ai = float(max(ai_vals))
            mean_th = float(np.mean(th_vals))
            max_th = float(max(th_vals))

            auth_topic_cnt: Counter[str] = Counter()
            for p in valid_oa_profiles:
                for tp in json.loads(p.get("author_top5_career_topics") or "[]"):
                    auth_topic_cnt[tp] += 1
            career_topics_str = ", ".join(t for t, _ in auth_topic_cnt.most_common(5))
        elif s2_authors:
            has_auth = 1
            s2_sel = _dedup_preserve([a["author_id"] for a in [s2_authors[0], s2_authors[-1]] + s2_authors[:max_authors_profile] if a.get("author_id")])
            s2_map = {a["author_id"]: a for a in s2_authors if a.get("author_id")}
            sel_objs = [s2_map[x] for x in s2_sel if x in s2_map] or s2_authors[:max_authors_profile]
            h_vals = [float(a["h_index"]) for a in sel_objs]
            wc_vals = [float(max(0, a["paper_count"])) for a in sel_objs]
            first_h = float(s2_authors[0]["h_index"])
            last_h = float(s2_authors[-1]["h_index"])
            max_h = float(max(h_vals))
            mean_h = float(np.mean(h_vals))
            max_i10 = 0.0
            max_2yr = 0.0
            mean_wc = float(np.mean(wc_vals))
            mean_ai = 0.0
            max_ai = 0.0
            mean_th = 0.0
            max_th = 0.0
            career_topics_str = ""
        else:
            has_auth = 0
            first_h = last_h = max_h = mean_h = 0.0
            max_i10 = max_2yr = mean_wc = 0.0
            mean_ai = max_ai = mean_th = max_th = 0.0
            career_topics_str = ""

        # Naturally capitalized display names (OA preferred -> S2 -> recovered_authors title-cased fallback)
        disp_names = list(oa_w.get("author_display_names") or [])
        if not disp_names:
            disp_names = list(s2_w.get("author_display_names") or [])
        if not disp_names and r["recovered_authors"]:
            disp_names = [a.title() for a in r["recovered_authors"] if a]

        arxiv_id = (
            extract_arxiv_id(arx_r.get("arxiv_id"))
            or extract_arxiv_id(oa_w.get("arxiv_id"))
            or extract_arxiv_id(s2_w.get("arxiv_id"))
            or old_arxiv_by_key.get(k, "")
        )

        rec_abs = str(pdf_r.get("recovered_abstract_v3") or "").strip()
        if not rec_abs and r["has_abstract"] == 0 and len(str(arx_r.get("arxiv_abstract") or "").split()) >= 25:
            rec_abs = str(arx_r["arxiv_abstract"]).strip()
        intro_snip = str(pdf_r.get("oa_intro_snippet") or "").strip()
        if not intro_snip and len(rec_abs.split()) >= 30:
            intro_snip = " ".join(rec_abs.split()[:oa_intro_max_words])

        has_oa_intro = int(len(intro_snip.split()) >= 30)
        has_rec_abs = int(r["has_abstract"] == 0 and len(rec_abs.split()) >= 25)
        has_abs_v3 = int(r["has_abstract"] == 1 or has_rec_abs == 1)
        pdf_src = str(pdf_r.get("oa_pdf_source") or ("arxiv" if has_rec_abs and arxiv_id else "none"))

        v3_records.append(
            {
                "split": r["split"],
                "row_idx": np.int64(r["row_idx"]),
                "id": np.int64(r["id"]),
                "venue": r["venue"],
                "year": np.int64(r["year"]),
                "arxiv_id": arxiv_id,
                "best_oa_pdf_url": str(oa_w.get("best_oa_pdf_url") or ""),
                "s2_oa_pdf_url": str(s2_w.get("s2_oa_pdf_url") or ""),
                # Source A
                "has_cited_venues": np.int8(cited_stats["n_matched"] > 0),
                "has_citing_venues": np.int8(citing_stats["n_matched"] > 0),
                "n_cited_venues_matched": np.int32(cited_stats["n_matched"]),
                "n_citing_venues_matched": np.int32(citing_stats["n_matched"]),
                "cited_ai_ml_venue_ratio": np.float32(cited_stats["ai_ml_ratio"]),
                "citing_ai_ml_venue_ratio": np.float32(citing_stats["ai_ml_ratio"]),
                "cited_pure_theory_hw_ratio": np.float32(cited_stats["theory_ratio"]),
                "citing_pure_theory_hw_ratio": np.float32(citing_stats["theory_ratio"]),
                "cited_verif_fm_ratio": np.float32(cited_stats["verif_ratio"]),
                "citing_verif_fm_ratio": np.float32(citing_stats["verif_ratio"]),
                "cited_ai_minus_theory_ratio": np.float32(cited_stats["ai_minus_theory"]),
                "citing_ai_minus_theory_ratio": np.float32(citing_stats["ai_minus_theory"]),
                "cited_venues_top5": cited_stats["top5_venues"],
                "citing_venues_top5": citing_stats["top5_venues"],
                "citing_topics_top5": citing_stats["top5_topics"],
                # Source B
                "has_author_profile": np.int8(has_auth),
                "first_auth_h_index": np.float32(first_h),
                "last_auth_h_index": np.float32(last_h),
                "max_auth_h_index": np.float32(max_h),
                "mean_auth_h_index": np.float32(mean_h),
                "max_auth_i10_index": np.float32(max_i10),
                "max_auth_2yr_citedness": np.float32(max_2yr),
                "mean_auth_works_count": np.float32(mean_wc),
                "mean_auth_ai_ml_share": np.float32(mean_ai),
                "max_auth_ai_ml_share": np.float32(max_ai),
                "mean_auth_theory_share": np.float32(mean_th),
                "max_auth_theory_share": np.float32(max_th),
                "author_ai_minus_theory_share": np.float32(mean_ai - mean_th),
                "author_career_topics_summary": career_topics_str,
                "author_display_names_json": json.dumps(disp_names, ensure_ascii=False),
                # Source C
                "recovered_abstract_v3": rec_abs,
                "oa_intro_snippet": intro_snip,
                "has_oa_intro": np.int8(has_oa_intro),
                "has_recovered_abstract_v3": np.int8(has_rec_abs),
                "has_abstract_v3": np.int8(has_abs_v3),
                "oa_pdf_source": pdf_src,
            }
        )

    v3_df = pd.DataFrame(v3_records).sort_values(["split", "row_idx"]).reset_index(drop=True)
    out_v3_path.parent.mkdir(parents=True, exist_ok=True)
    v3_df.to_parquet(out_v3_path, index=False)

    audit = build_v3_audit_report(v3_df, enr_df, root, raw_cfg)
    audit["author_profiles_count"] = int(len(author_profiles_df))
    audit["oa_batch_mode_used"] = bool(oa_batch_ok)
    out_audit_path.parent.mkdir(parents=True, exist_ok=True)
    with out_audit_path.open("w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)

    logger.info("Saved %d rows to %s and %d author profiles to %s", len(v3_df), out_v3_path, len(author_profiles_df), out_authors_path)
    logger.info("Parity gate passed=%s | summary=%s", audit["parity_gate_passed"], json.dumps(audit["parity_coverage"]["overall"]))
    return v3_df, author_profiles_df, audit


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Session 7 Deep Scholarly Enrichment v3 pipeline.")
    parser.add_argument("--config", default="configs/session7.yaml", help="Path to YAML configuration.")
    args = parser.parse_args()
    run_deep_enrichment_v3(args.config)


if __name__ == "__main__":
    main()

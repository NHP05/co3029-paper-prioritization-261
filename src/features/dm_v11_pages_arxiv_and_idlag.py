"""Session 18 WP1: Pure Data Mining v11 — OpenAlex v5 Struct (biblio/pages/type/refs/date),
arXiv Categories, HTML Unescape, and Venue-Aware Ultra-Local ID-Lag OOF Features.

Builds & caches permanently:
1. ``data/external/deep_scholarly_v5_struct.parquet`` & ``deep_scholarly_v5_struct_audit.json``
2. ``artifacts/session18_dm/dm_v11_features_{l1,l2_legacy,l2_true}.npz``
3. ``artifacts/session18_dm/dm_v11_feature_audit.json``

Strictly 0 Generative LLMs, 0 Block A columns, and exact delta == 0.0 label-perturbation invariance
across L1 (5x5), L2_legacy (5-fold), and L2_true_author_group (5-fold).
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import yaml

from src.features.dm_v8_entity_graph_and_tracks import _align_split_df
from src.features.dm_v9_institutions_and_reftitles import _standalone_block_oof_auc
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import resource_monitor

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)

_CANONICAL_ARXIV_CATS = (
    "cs.LO",
    "cs.AI",
    "cs.LG",
    "cs.FL",
    "cs.PL",
    "cs.SE",
    "cs.CC",
    "math.LO",
)

_SHORT_DEMO_RE = re.compile(
    r"\b(tool|demo|demonstration|short paper|system description|abstract|extended abstract|poster|tool paper|software)\b",
    re.IGNORECASE,
)
_INVITED_TUT_RE = re.compile(
    r"\b(invited|keynote|tutorial|plenary|panel|overview|survey|challenge)\b",
    re.IGNORECASE,
)


def _resolve_path(root: Path, val: str | Path) -> Path:
    p = Path(val)
    return p if p.is_absolute() else (root / p)


def load_session18_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
) -> dict[str, Any]:
    """Load Session 18 Pure Data Mining v11 YAML settings and resolve all paths (0 LLMs)."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yp = _resolve_path(root, config_path)
    if not yp.exists():
        raise FileNotFoundError(f"Session 18 config not found: {yp}")
    raw = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _p(key: str, default: str) -> Path:
        return _resolve_path(root, raw.get(key, paths_cfg.get(key, default)))

    model_search_dirs = [
        _p("models_s18_dir", "artifacts/session18_dm/models"),
        _p("models_s17_dir", "artifacts/session17_dm/models"),
        _p("models_s16_dir", "artifacts/session16_dm/models"),
        _p("models_s15_dir", "artifacts/session15_dm/models"),
        _p("models_s11_dir", "artifacts/session11/models"),
        _p("models_s10_dir", "artifacts/session10/models"),
        _p("models_s9_dir", "artifacts/session9/models"),
        _p("models_s8_dir", "artifacts/session8/models"),
        _p("models_s7_dir", "artifacts/session7/models"),
        _p("models_s6_dir", "artifacts/session6/models"),
        _p("models_s5_dir", "artifacts/session5/models"),
        _p("models_s4_dir", "artifacts/session4/models"),
        _p("models_s4_final_dir", "artifacts/session4/models_final"),
    ]
    return {
        "raw": raw,
        "config_path": yp,
        "project_root": root,
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "artifacts_dir": _p("artifacts_dir", "artifacts/session1"),
        "artifacts_s15_dir": _p("artifacts_s15_dir", "artifacts/session15_dm"),
        "artifacts_s16_dir": _p("artifacts_s16_dir", "artifacts/session16_dm"),
        "artifacts_s17_dir": _p("artifacts_s17_dir", "artifacts/session17_dm"),
        "artifacts_s18_dir": _p("artifacts_s18_dir", "artifacts/session18_dm"),
        "models_s15_dir": _p("models_s15_dir", "artifacts/session15_dm/models"),
        "models_s16_dir": _p("models_s16_dir", "artifacts/session16_dm/models"),
        "models_s17_dir": _p("models_s17_dir", "artifacts/session17_dm/models"),
        "models_s18_dir": _p("models_s18_dir", "artifacts/session18_dm/models"),
        "model_search_dirs": model_search_dirs,
        "external_enrichment_path": _p("external_enrichment_path", "data/external/scholarly_enrichment.parquet"),
        "deep_enrichment_v3_path": _p("deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"),
        "deep_enrichment_v4_path": _p("deep_enrichment_v4_path", "data/external/deep_scholarly_v4.parquet"),
        "deep_enrichment_v5_path": _p("deep_enrichment_v5_path", "data/external/deep_scholarly_v5_struct.parquet"),
        "deep_enrichment_v5_audit_path": _p(
            "deep_enrichment_v5_audit_path", "data/external/deep_scholarly_v5_struct_audit.json"
        ),
        "v5_cache_dir": _p("v5_cache_dir", "data/external/v5_cache"),
        "primary_sub_path": _p("primary_sub_path", "submissions/submission.csv"),
        "hedge_sub_path": _p("hedge_sub_path", "submissions/submission_hedge.csv"),
        "s6_hedge_archive_path": _p("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _p("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _p("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _p("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _p("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "s10_primary_archive_path": _p("s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"),
        "s10_hedge_archive_path": _p("s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"),
        "s11_primary_archive_path": _p("s11_primary_archive_path", "submissions/archive/session11_primary_066420.csv"),
        "s11_hedge_archive_path": _p("s11_hedge_archive_path", "submissions/archive/session11_hedge_066183.csv"),
        "s13_hedge_archive_path": _p("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s15_primary_archive_path": _p("s15_primary_archive_path", "submissions/archive/session15_primary_066302.csv"),
        "s15_hedge_archive_path": _p("s15_hedge_archive_path", "submissions/archive/session15_hedge_066291.csv"),
        "s16_primary_archive_path": _p("s16_primary_archive_path", "submissions/archive/session16_primary_066574.csv"),
        "s16_hedge_archive_path": _p("s16_hedge_archive_path", "submissions/archive/session16_hedge_066810.csv"),
        "s17_primary_archive_path": _p("s17_primary_archive_path", "submissions/archive/session17_primary_066537.csv"),
        "s17_hedge_archive_path": _p("s17_hedge_archive_path", "submissions/archive/session17_hedge_066265.csv"),
        "dm_v11_features": dict(raw.get("dm_v11_features", {}) or {}),
        "finetuned_encoders_s18": dict(raw.get("finetuned_encoders_s18", {}) or {}),
        "dm_v11_models": dict(raw.get("dm_v11_models", {}) or {}),
        "optimization_s18_dm": dict(raw.get("optimization_s18_dm", {}) or {}),
    }


def _short_oa_id(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s if s.startswith("W") else ""


def _parse_int_page(val: Any) -> int:
    if val is None:
        return -1
    s = str(val).strip()
    if not s:
        return -1
    # Handle formats like "123", "pp. 12-34", "12:1", "e123"
    m = re.search(r"(\d+)", s)
    if not m:
        return -1
    try:
        v = int(m.group(1))
        return v if 0 <= v <= 100000 else -1
    except Exception:
        return -1


def _compute_page_count(first_raw: Any, last_raw: Any, fallback_pages: Any = -1) -> tuple[int, int, int]:
    fp = _parse_int_page(first_raw)
    lp = _parse_int_page(last_raw)
    pc = -1
    if fp > 0 and lp >= fp:
        diff = lp - fp + 1
        if 1 <= diff <= 120:
            pc = diff
    if pc <= 0:
        try:
            fb = int(fallback_pages)
            if 1 <= fb <= 120:
                pc = fb
        except Exception:
            pc = -1
    return fp, lp, pc


def _page_bucket(page_count: int, short_max: int = 8, full_min: int = 15) -> str:
    if page_count <= 0:
        return "missing"
    if page_count <= short_max:
        return "short_lt8"
    if page_count < full_min:
        return "mid_9_14"
    if page_count <= 24:
        return "full_15_24"
    return "long_ge25"


def _strip_arxiv_version(aid: str) -> str:
    s = str(aid or "").strip()
    if not s:
        return ""
    return re.sub(r"v\d+$", "", s)


def _fetch_oa_v5_biblio_batch(
    oa_ids: Sequence[str],
    cache_jsonl: Path,
    batch_size: int = 50,
    timeout_sec: float = 30.0,
) -> dict[str, dict[str, Any]]:
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_jsonl.exists():
        with cache_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    oid = str(rec.get("oa_id", ""))
                    if oid:
                        cached[oid] = rec
                except Exception:
                    continue

    missing = [oid for oid in sorted(set(oa_ids)) if oid and oid not in cached]
    if not missing:
        return cached

    if os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("ALLOW_OPENALEX_FETCH") != "1":
        _LOGGER.warning("Offline mode active; %d OA IDs not in %s.", len(missing), cache_jsonl)
        return cached

    headers = {"User-Agent": "CO3029-DataMining-Project/1.0 (mailto:research@example.edu)"}
    select_fields = "id,biblio,type,referenced_works_count,cited_by_count,publication_date"
    with httpx.Client(timeout=timeout_sec, headers=headers, follow_redirects=True) as client:
        with cache_jsonl.open("a", encoding="utf-8") as out_fh:
            for i in range(0, len(missing), batch_size):
                chunk = missing[i : i + batch_size]
                url = (
                    "https://api.openalex.org/works"
                    f"?filter=openalex:{'|'.join(chunk)}&per-page={len(chunk)}&select={select_fields}"
                )
                data_results: list[dict[str, Any]] = []
                for attempt in range(3):
                    try:
                        resp = client.get(url)
                        if resp.status_code == 200:
                            data_results = list((resp.json() or {}).get("results", []) or [])
                            break
                        time.sleep(1.0 * (attempt + 1))
                    except Exception as exc:
                        _LOGGER.warning("OpenAlex v5 batch %d attempt %d failed: %s", i, attempt + 1, exc)
                        time.sleep(1.5 * (attempt + 1))
                seen_in_chunk: set[str] = set()
                for item in data_results:
                    oid = _short_oa_id(item.get("id", ""))
                    if not oid:
                        continue
                    seen_in_chunk.add(oid)
                    bib = dict(item.get("biblio") or {})
                    rec = {
                        "oa_id": oid,
                        "first_page": bib.get("first_page"),
                        "last_page": bib.get("last_page"),
                        "oa_type": str(item.get("type") or ""),
                        "referenced_works_count": int(item.get("referenced_works_count") or 0),
                        "cited_by_count": int(item.get("cited_by_count") or 0),
                        "publication_date": str(item.get("publication_date") or ""),
                    }
                    cached[oid] = rec
                    out_fh.write(json.dumps(rec) + "\n")
                for oid in chunk:
                    if oid not in seen_in_chunk:
                        rec = {
                            "oa_id": oid,
                            "first_page": None,
                            "last_page": None,
                            "oa_type": "",
                            "referenced_works_count": -1,
                            "cited_by_count": -1,
                            "publication_date": "",
                        }
                        cached[oid] = rec
                        out_fh.write(json.dumps(rec) + "\n")
                out_fh.flush()
                time.sleep(0.15)
    return cached


def _fetch_arxiv_cats_batch(
    arxiv_ids: Sequence[str],
    cache_jsonl: Path,
    batch_size: int = 80,
    timeout_sec: float = 35.0,
) -> dict[str, dict[str, Any]]:
    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_jsonl.exists():
        with cache_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    aid = str(rec.get("arxiv_id", ""))
                    if aid:
                        cached[aid] = rec
                except Exception:
                    continue

    norm_ids = sorted({_strip_arxiv_version(a) for a in arxiv_ids if _strip_arxiv_version(a)})
    missing = [a for a in norm_ids if a not in cached]
    if not missing:
        return cached

    if os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("ALLOW_OPENALEX_FETCH") != "1":
        _LOGGER.warning("Offline mode active; %d arXiv IDs not in %s.", len(missing), cache_jsonl)
        return cached

    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    headers = {"User-Agent": "CO3029-DataMining-Project/1.0 (academic research)"}
    with httpx.Client(timeout=timeout_sec, headers=headers, follow_redirects=True) as client:
        with cache_jsonl.open("a", encoding="utf-8") as out_fh:
            for i in range(0, len(missing), batch_size):
                chunk = missing[i : i + batch_size]
                url = f"https://export.arxiv.org/api/query?id_list={','.join(chunk)}&max_results={len(chunk)}"
                xml_text = ""
                for attempt in range(3):
                    try:
                        resp = client.get(url)
                        if resp.status_code == 200 and "<entry>" in resp.text:
                            xml_text = resp.text
                            break
                        time.sleep(2.0 * (attempt + 1))
                    except Exception as exc:
                        _LOGGER.warning("arXiv batch %d attempt %d failed: %s", i, attempt + 1, exc)
                        time.sleep(2.5 * (attempt + 1))

                seen_chunk: set[str] = set()
                if xml_text:
                    try:
                        root_el = ET.fromstring(xml_text)
                        for entry in root_el.findall("atom:entry", ns):
                            id_el = entry.find("atom:id", ns)
                            if id_el is None or not id_el.text:
                                continue
                            raw_id = id_el.text.strip().rsplit("/abs/", 1)[-1]
                            aid = _strip_arxiv_version(raw_id)
                            if not aid:
                                continue
                            pcat_el = entry.find("arxiv:primary_category", ns)
                            pcat = str(pcat_el.attrib.get("term", "")) if pcat_el is not None else ""
                            cats: list[str] = []
                            for cel in entry.findall("atom:category", ns):
                                t = str(cel.attrib.get("term", "")).strip()
                                if t and t not in cats:
                                    cats.append(t)
                            if not pcat and cats:
                                pcat = cats[0]
                            rec = {"arxiv_id": aid, "primary_category": pcat, "categories": cats}
                            cached[aid] = rec
                            seen_chunk.add(aid)
                            out_fh.write(json.dumps(rec) + "\n")
                    except Exception as exc:
                        _LOGGER.warning("arXiv XML parse error batch %d: %s", i, exc)

                for aid in chunk:
                    if aid not in seen_chunk and aid not in cached:
                        rec = {"arxiv_id": aid, "primary_category": "", "categories": []}
                        cached[aid] = rec
                        out_fh.write(json.dumps(rec) + "\n")
                out_fh.flush()
                time.sleep(1.0)
    return cached


def unescape_html_clean(text: Any) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    # Apply twice in case of double-encoded entities like &amp;apos;
    s = html.unescape(html.unescape(s))
    return " ".join(s.split())


def build_or_load_deep_scholarly_v5_struct(
    cfg: ProjectConfig,
    settings: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_tr: pd.DataFrame,
    doi_te: pd.DataFrame,
    *,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build or load symmetric label-free OpenAlex v5 Struct + arXiv Categories + HTML-clean table (3,090 rows)."""
    out_p = Path(settings["deep_enrichment_v5_path"])
    audit_p = Path(settings["deep_enrichment_v5_audit_path"])
    if out_p.exists() and audit_p.exists() and not force_rebuild:
        df_v5 = pd.read_parquet(out_p)
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        if len(df_v5) == len(train_df) + len(test_df):
            return df_v5, audit

    cfg_v11 = settings["dm_v11_features"]
    se_df = pd.read_parquet(settings["external_enrichment_path"])
    v3_df = pd.read_parquet(settings["deep_enrichment_v3_path"])

    se_tr = _align_split_df(train_df, se_df, "train")
    se_te = _align_split_df(test_df, se_df, "test")
    v3_tr = _align_split_df(train_df, v3_df, "train")
    v3_te = _align_split_df(test_df, v3_df, "test")

    all_oa_ids = [
        _short_oa_id(x)
        for x in list(se_tr["openalex_id"].tolist()) + list(se_te["openalex_id"].tolist())
    ]
    all_arxiv_ids = [
        _strip_arxiv_version(str(x or ""))
        for x in list(v3_tr["arxiv_id"].fillna("").tolist()) + list(v3_te["arxiv_id"].fillna("").tolist())
    ]

    v5_cache_dir = Path(settings["v5_cache_dir"])
    oa_cache = _fetch_oa_v5_biblio_batch(
        [x for x in all_oa_ids if x],
        cache_jsonl=v5_cache_dir / "oa_v5_biblio.jsonl",
        batch_size=int(cfg_v11.get("oa_batch_size", 50)),
        timeout_sec=float(cfg_v11.get("oa_timeout_sec", 30.0)),
    )
    arxiv_cache = _fetch_arxiv_cats_batch(
        [x for x in all_arxiv_ids if x],
        cache_jsonl=v5_cache_dir / "arxiv_cats_v5.jsonl",
        batch_size=int(cfg_v11.get("arxiv_batch_size", 80)),
        timeout_sec=float(cfg_v11.get("arxiv_timeout_sec", 35.0)),
    )

    short_max = int(cfg_v11.get("short_paper_max_pages", 8))
    full_min = int(cfg_v11.get("full_paper_min_pages", 15))

    rows: list[dict[str, Any]] = []
    html_fixed_train = 0
    html_fixed_test = 0
    for split_name, base_df, doi_df, se_s, v3_s in (
        ("train", train_df, doi_tr, se_tr, v3_tr),
        ("test", test_df, doi_te, se_te, v3_te),
    ):
        for r_idx in range(len(base_df)):
            rid = int(base_df["id"].iloc[r_idx])
            venue = str(base_df["venue"].iloc[r_idx]).strip().lower()
            year = int(base_df["year"].iloc[r_idx]) if pd.notna(base_df["year"].iloc[r_idx]) else -1
            raw_title = str(base_df["title"].iloc[r_idx] if "title" in base_df.columns else base_df["clean_title"].iloc[r_idx])
            unesc_title = unescape_html_clean(raw_title)
            if unesc_title != " ".join(raw_title.split()):
                if split_name == "train":
                    html_fixed_train += 1
                else:
                    html_fixed_test += 1

            raw_doi = str(base_df["doi"].iloc[r_idx] if "doi" in base_df.columns else "")
            sub_venue = str(doi_df["sub_venue"].iloc[r_idx]) if "sub_venue" in doi_df.columns else "unknown"

            oid = _short_oa_id(se_s["openalex_id"].iloc[r_idx])
            oa_rec = oa_cache.get(oid, {}) if oid else {}
            fb_pages = se_s["biblio_pages"].iloc[r_idx] if "biblio_pages" in se_s.columns else -1
            fp, lp, pc = _compute_page_count(oa_rec.get("first_page"), oa_rec.get("last_page"), fb_pages)

            oa_type = str(oa_rec.get("oa_type") or "").strip().lower()
            if not oa_type and "work_type" in se_s.columns:
                oa_type = str(se_s["work_type"].iloc[r_idx] or "").strip().lower()
            oa_type_cat = oa_type if oa_type else "missing"

            ref_cnt = int(oa_rec.get("referenced_works_count", -1)) if oa_rec else -1
            if ref_cnt < 0 and "reference_count_api" in se_s.columns and pd.notna(se_s["reference_count_api"].iloc[r_idx]):
                ref_cnt = max(int(se_s["reference_count_api"].iloc[r_idx]), 0)
            cit_cnt = int(oa_rec.get("cited_by_count", -1)) if oa_rec else -1
            if cit_cnt < 0 and "cited_by_count" in se_s.columns and pd.notna(se_s["cited_by_count"].iloc[r_idx]):
                cit_cnt = max(int(se_s["cited_by_count"].iloc[r_idx]), 0)

            pub_date = str(oa_rec.get("publication_date") or "")
            pub_month = 0
            m_dt = re.match(r"^\d{4}-(\d{2})", pub_date)
            if m_dt:
                pm = int(m_dt.group(1))
                pub_month = pm if 1 <= pm <= 12 else 0

            aid = _strip_arxiv_version(str(v3_s["arxiv_id"].iloc[r_idx] or ""))
            arx_rec = arxiv_cache.get(aid, {}) if aid else {}
            pcat_raw = str(arx_rec.get("primary_category") or "").strip()
            cats_list = [str(c).strip() for c in (arx_rec.get("categories") or []) if str(c).strip()]
            if not pcat_raw and cats_list:
                pcat_raw = cats_list[0]

            if not pcat_raw:
                pcat_bucket = "none"
            elif pcat_raw in _CANONICAL_ARXIV_CATS:
                pcat_bucket = pcat_raw
            else:
                pcat_bucket = "other"

            cats_set = set(cats_list)
            is_ai_lg = int(("cs.AI" in cats_set) or ("cs.LG" in cats_set))
            is_lo_only = int(len(cats_set) == 1 and "cs.LO" in cats_set)

            # Intrinsic structural title/DOI signals (100% label-free, symmetric)
            has_colon_tool = int(
                ":" in unesc_title and len(unesc_title.split(":", 1)[0].strip()) <= 28
            )
            is_short_demo_t = int(bool(_SHORT_DEMO_RE.search(unesc_title)))
            is_inv_tut_t = int(bool(_INVITED_TUT_RE.search(unesc_title)))
            is_cavs_2019 = int(venue == "cav" and year == 2019 and ("cavs" in sub_venue.lower() or "10.1007/978-3-030-25543" in raw_doi.lower() or "easychair" in raw_doi.lower()))
            is_cavs_2020 = int(venue == "cav" and year == 2020 and ("cavs" in sub_venue.lower() or "easychair" in raw_doi.lower()))
            is_s2_url_doi = int("semanticscholar.org" in raw_doi.lower() or "api.semanticscholar" in raw_doi.lower())

            rows.append(
                {
                    "split": split_name,
                    "row_idx": int(r_idx),
                    "id": rid,
                    "venue": venue,
                    "year": year,
                    "oa_id": oid,
                    "title_unescaped": unesc_title,
                    "first_page": int(fp),
                    "last_page": int(lp),
                    "page_count": int(pc),
                    "has_page_count": int(pc > 0),
                    "is_short_paper_lt8p": int(0 < pc <= short_max),
                    "is_full_paper_ge15p": int(pc >= full_min),
                    "page_bucket_cat": _page_bucket(pc, short_max, full_min),
                    "oa_type_cat": oa_type_cat,
                    "has_oa_struct": int(bool(oid and oa_rec)),
                    "ref_count": int(max(ref_cnt, 0)),
                    "log1p_ref_count": float(np.log1p(max(ref_cnt, 0))),
                    "cit_by_count_v5": int(max(cit_cnt, 0)),
                    "cit_per_ref_ratio": float((max(cit_cnt, 0) + 0.5) / (max(ref_cnt, 0) + 5.0)),
                    "pub_month": int(pub_month),
                    "arxiv_id": aid,
                    "has_arxiv": int(bool(aid)),
                    "has_arxiv_cat": int(bool(pcat_raw)),
                    "arxiv_primary_cat": pcat_bucket,
                    "arxiv_primary_cat_raw": pcat_raw,
                    "is_arxiv_cs_ai_lg": is_ai_lg,
                    "is_arxiv_cs_lo_only": is_lo_only,
                    "n_arxiv_cats": int(len(cats_list)),
                    "arxiv_cats_text": " ".join(cats_list),
                    "has_colon_tool_style": has_colon_tool,
                    "is_short_or_demo_title": is_short_demo_t,
                    "is_invited_or_tutorial_title": is_inv_tut_t,
                    "is_cavs_2019": is_cavs_2019,
                    "is_cavs_2020": is_cavs_2020,
                    "is_s2_url_doi": is_s2_url_doi,
                }
            )

    df_v5 = pd.DataFrame(rows)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_v5.to_parquet(out_p, index=False)

    # Parity Audit (Train ge713 vs Test)
    m_tr_ge = (df_v5["split"] == "train") & (df_v5["id"] >= int(settings["id_threshold"]))
    m_te = df_v5["split"] == "test"
    max_parity_pp = float(cfg_v11.get("max_parity_diff_pp", 3.0))
    parity_checks: dict[str, dict[str, Any]] = {}
    max_diff_pp = 0.0
    for col in ("has_page_count", "has_oa_struct", "has_arxiv", "has_arxiv_cat"):
        tr_pct = 100.0 * float(df_v5.loc[m_tr_ge, col].mean())
        te_pct = 100.0 * float(df_v5.loc[m_te, col].mean())
        diff_pp = abs(tr_pct - te_pct)
        max_diff_pp = max(max_diff_pp, diff_pp)
        parity_checks[col] = {
            "train_ge713_pct": round(tr_pct, 3),
            "test_pct": round(te_pct, 3),
            "abs_diff_pp": round(diff_pp, 3),
            "passed": bool(diff_pp <= max_parity_pp),
        }

    # Verify zero remaining HTML entities in unescaped titles
    rem_entities = int(
        df_v5["title_unescaped"].str.contains(r"&(?:apos|quot|amp|lt|gt|#\d+);", regex=True, na=False).sum()
    )
    audit = {
        "n_rows": int(len(df_v5)),
        "html_unescaped_train": int(html_fixed_train),
        "html_unescaped_test": int(html_fixed_test),
        "remaining_html_entities": rem_entities,
        "max_parity_diff_pp": round(max_diff_pp, 3),
        "parity_threshold_pp": max_parity_pp,
        "parity_gate_passed": bool(max_diff_pp <= max_parity_pp),
        "parity_checks": parity_checks,
        "page_bucket_counts_ge713": df_v5.loc[m_tr_ge, "page_bucket_cat"].value_counts().to_dict(),
        "arxiv_primary_cat_counts_ge713": df_v5.loc[m_tr_ge, "arxiv_primary_cat"].value_counts().to_dict(),
    }
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return df_v5, audit


def compute_venue_aware_idlag_for_fold(
    ids_all: np.ndarray,
    venues_all: np.ndarray,
    years_all: np.ndarray,
    sub_venues_all: np.ndarray,
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    sigmas: Sequence[float] = (1.5, 4.0),
    shrink_m: float = 0.5,
    active_venues: Sequence[str] = ("kr", "lpnmr", "cav"),
) -> tuple[np.ndarray, list[str]]:
    """Compute strictly in-fold Venue-Aware Ultra-Local ID-Lag features.

    For `venue == 'lics'` (or any venue not in `active_venues`), all lag features are HARD-ZEROED (0.0)
    to completely suppress alphabetical-order noise. For active venues (`kr`, `lpnmr`, `cav`), computes
    exponential kernel deviations from `(venue, year)` fit prior + immediate left/right neighbor signals,
    excluding self when `eval_idx` overlaps `fit_idx`.
    """
    active_set = {str(v).lower() for v in active_venues}
    feat_names: list[str] = []
    for s in sigmas:
        tag = str(s).replace(".", "")
        feat_names.extend([f"v11_idlag_gain_s{tag}", f"v11_idlag_worth_s{tag}"])
    feat_names.extend(
        [
            "v11_nearest_left_gain",
            "v11_nearest_right_gain",
            "v11_nearest_lr_mean_worth",
            "v11_min_id_dist_log",
            "v11_same_subvenue_lr_worth",
        ]
    )
    out = np.zeros((len(eval_idx), len(feat_names)), dtype=np.float32)

    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    y_fit = y_train_all[fit_idx]
    g_fit = (y_fit.astype(np.float64) - 1.0) / 4.0
    w_fit = (y_fit > 1).astype(np.float64)

    global_g = float(np.mean(g_fit)) if len(g_fit) else 0.35
    global_w = float(np.mean(w_fit)) if len(w_fit) else 0.60

    # Group fit_idx by (venue, year) and compute venue priors
    v_fit_arr = np.asarray([str(venues_all[i]).lower() for i in fit_idx], dtype=object)
    venue_prior_g: dict[str, float] = {}
    venue_prior_w: dict[str, float] = {}
    for v in active_set:
        mv = v_fit_arr == v
        if np.any(mv):
            venue_prior_g[v] = float(np.mean(g_fit[mv]))
            venue_prior_w[v] = float(np.mean(w_fit[mv]))
        else:
            venue_prior_g[v] = global_g
            venue_prior_w[v] = global_w

    vy_groups: dict[tuple[str, int], dict[str, Any]] = {}
    for local_pos, gidx in enumerate(fit_idx):
        v = str(venues_all[gidx]).lower()
        if v not in active_set:
            continue
        yr = int(years_all[gidx])
        key = (v, yr)
        if key not in vy_groups:
            vy_groups[key] = {"idx": [], "ids": [], "g": [], "w": [], "sv": []}
        vy_groups[key]["idx"].append(int(gidx))
        vy_groups[key]["ids"].append(int(ids_all[gidx]))
        vy_groups[key]["g"].append(float(g_fit[local_pos]))
        vy_groups[key]["w"].append(float(w_fit[local_pos]))
        vy_groups[key]["sv"].append(str(sub_venues_all[gidx]))

    for key, grp in vy_groups.items():
        order = np.argsort(grp["ids"])
        grp["idx"] = np.asarray(grp["idx"], dtype=np.int64)[order]
        grp["ids"] = np.asarray(grp["ids"], dtype=np.float64)[order]
        grp["g"] = np.asarray(grp["g"], dtype=np.float64)[order]
        grp["w"] = np.asarray(grp["w"], dtype=np.float64)[order]
        grp["sv"] = np.asarray(grp["sv"], dtype=object)[order]
        v = key[0]
        n_g = len(grp["g"])
        # Empirical-Bayes (venue, year) prior shrunk gently toward venue prior
        grp["prior_g"] = float((np.sum(grp["g"]) + 3.0 * venue_prior_g[v]) / (n_g + 3.0))
        grp["prior_w"] = float((np.sum(grp["w"]) + 3.0 * venue_prior_w[v]) / (n_g + 3.0))

    n_sig = len(sigmas)
    for out_r, q_idx in enumerate(eval_idx):
        v = str(venues_all[q_idx]).lower()
        if v not in active_set:
            # LICS and any non-active venue stay identically 0.0
            continue
        yr = int(years_all[q_idx])
        grp = vy_groups.get((v, yr))
        if grp is None or len(grp["ids"]) == 0:
            continue

        q_id = float(ids_all[q_idx])
        q_sv = str(sub_venues_all[q_idx])
        g_ids = grp["ids"]
        g_idx = grp["idx"]
        not_self = g_idx != int(q_idx)
        if not np.any(not_self):
            continue

        d_ids = g_ids[not_self]
        d_g = grp["g"][not_self]
        d_w = grp["w"][not_self]
        d_sv = grp["sv"][not_self]
        pg = grp["prior_g"]
        pw = grp["prior_w"]

        abs_diff = np.abs(d_ids - q_id)
        for s_i, sig in enumerate(sigmas):
            wts = np.exp(-abs_diff / max(float(sig), 1e-6))
            w_sum = float(np.sum(wts))
            est_g = (float(np.dot(wts, d_g)) + shrink_m * pg) / (w_sum + shrink_m)
            est_w = (float(np.dot(wts, d_w)) + shrink_m * pw) / (w_sum + shrink_m)
            out[out_r, 2 * s_i] = np.float32(est_g - pg)
            out[out_r, 2 * s_i + 1] = np.float32(est_w - pw)

        # Immediate left (max id < q_id) and right (min id > q_id) neighbors
        pos = int(np.searchsorted(d_ids, q_id))
        left_i = pos - 1 if pos > 0 else -1
        right_i = pos if pos < len(d_ids) else -1

        base_c = 2 * n_sig
        left_g_dev = 0.0
        right_g_dev = 0.0
        lr_w_vals: list[float] = []
        lr_w_weights: list[float] = []
        same_sv_w_vals: list[float] = []
        min_dist = 999.0

        if left_i >= 0:
            dl = max(float(q_id - d_ids[left_i]), 1.0)
            min_dist = min(min_dist, dl)
            decay = float(np.exp(-dl / 4.0))
            left_g_dev = decay * (float(d_g[left_i]) - pg)
            lr_w_vals.append(float(d_w[left_i]) - pw)
            lr_w_weights.append(decay)
            if d_sv[left_i] == q_sv:
                same_sv_w_vals.append(decay * (float(d_w[left_i]) - pw))

        if right_i >= 0:
            dr = max(float(d_ids[right_i] - q_id), 1.0)
            min_dist = min(min_dist, dr)
            decay = float(np.exp(-dr / 4.0))
            right_g_dev = decay * (float(d_g[right_i]) - pg)
            lr_w_vals.append(float(d_w[right_i]) - pw)
            lr_w_weights.append(decay)
            if d_sv[right_i] == q_sv:
                same_sv_w_vals.append(decay * (float(d_w[right_i]) - pw))

        lr_mean_w = (
            float(np.dot(lr_w_weights, lr_w_vals) / (sum(lr_w_weights) + 0.5))
            if lr_w_vals
            else 0.0
        )
        same_sv_w = float(np.mean(same_sv_w_vals)) if same_sv_w_vals else 0.0
        out[out_r, base_c] = np.float32(left_g_dev)
        out[out_r, base_c + 1] = np.float32(right_g_dev)
        out[out_r, base_c + 2] = np.float32(lr_mean_w)
        out[out_r, base_c + 3] = np.float32(np.log1p(min(min_dist, 200.0)))
        out[out_r, base_c + 4] = np.float32(same_sv_w)

    return out, feat_names


def _compute_oof_cat_te_block(
    cats_all: dict[str, np.ndarray],
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    shrink_m: float = 5.0,
) -> tuple[np.ndarray, list[str]]:
    """Smoothed Empirical-Bayes OOF target encoding for categorical keys (100% in-fold)."""
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    y_fit = y_train_all[fit_idx]
    g_fit = (y_fit.astype(np.float64) - 1.0) / 4.0
    w_fit = (y_fit > 1).astype(np.float64)
    pg = float(np.mean(g_fit)) if len(g_fit) else 0.35
    pw = float(np.mean(w_fit)) if len(w_fit) else 0.60

    cols: list[np.ndarray] = []
    names: list[str] = []
    for kname, arr in cats_all.items():
        sum_g: dict[str, float] = {}
        sum_w: dict[str, float] = {}
        cnt: dict[str, int] = {}
        for lpos, gidx in enumerate(fit_idx):
            key = str(arr[gidx])
            sum_g[key] = sum_g.get(key, 0.0) + float(g_fit[lpos])
            sum_w[key] = sum_w.get(key, 0.0) + float(w_fit[lpos])
            cnt[key] = cnt.get(key, 0) + 1

        eg = np.empty(len(eval_idx), dtype=np.float32)
        ew = np.empty(len(eval_idx), dtype=np.float32)
        for o_i, qidx in enumerate(eval_idx):
            key = str(arr[qidx])
            c = cnt.get(key, 0)
            eg[o_i] = np.float32((sum_g.get(key, 0.0) + shrink_m * pg) / (c + shrink_m))
            ew[o_i] = np.float32((sum_w.get(key, 0.0) + shrink_m * pw) / (c + shrink_m))
        cols.extend([eg, ew])
        names.extend([f"v11_te_{kname}_gain", f"v11_te_{kname}_worth"])
    return np.column_stack(cols).astype(np.float32), names


def _compute_oof_arxiv_cats_linear(
    arxiv_cats_text_all: np.ndarray,
    ids_train_all: np.ndarray,
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    w_lt713: float = 0.50,
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """In-fold TF-IDF + Ridge/LogReg over arXiv multi-category tokens."""
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    fit_txt = [str(arxiv_cats_text_all[i] or "") for i in fit_idx]
    eval_txt = [str(arxiv_cats_text_all[i] or "") for i in eval_idx]
    y_fit = y_train_all[fit_idx]
    g_fit = (y_fit.astype(np.float64) - 1.0) / 4.0
    w_fit = (y_fit > 1).astype(np.int64)
    sw = np.where(ids_train_all[fit_idx] >= 713, 1.0, float(w_lt713))

    nonempty = sum(1 for t in fit_txt if t.strip())
    names = ["v11_oof_arxiv_cats_ridge", "v11_oof_arxiv_cats_logreg"]
    if nonempty < 20 or len(np.unique(w_fit)) < 2:
        out = np.column_stack(
            [
                np.full(len(eval_idx), float(np.mean(g_fit)), dtype=np.float32),
                np.full(len(eval_idx), float(np.mean(w_fit)), dtype=np.float32),
            ]
        )
        return out, names

    vec = TfidfVectorizer(token_pattern=r"[A-Za-z0-9._-]+", ngram_range=(1, 2), min_df=2, max_features=400)
    X_fit = vec.fit_transform(fit_txt)
    X_ev = vec.transform(eval_txt)

    ridge = Ridge(alpha=10.0, random_state=seed)
    ridge.fit(X_fit, g_fit, sample_weight=sw)
    pred_g = np.clip(ridge.predict(X_ev), 0.0, 1.0).astype(np.float32)

    clf = LogisticRegression(C=0.5, max_iter=500, random_state=seed)
    clf.fit(X_fit, w_fit, sample_weight=sw)
    pred_w = np.clip(clf.predict_proba(X_ev)[:, 1], 0.0, 1.0).astype(np.float32)
    return np.column_stack([pred_g, pred_w]).astype(np.float32), names


def compute_v11_fold_features(
    v5_all: pd.DataFrame,
    sub_venues_all: np.ndarray,
    ids_train_all: np.ndarray,
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    cfg_v11: dict[str, Any],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute all v11 in-fold features for (fit_idx, va_idx, te_idx) with 0 validation-label leakage."""
    ids_all = v5_all["id"].to_numpy(dtype=np.int64)
    venues_all = v5_all["venue"].fillna("unknown").astype(str).str.lower().to_numpy(dtype=object)
    years_all = v5_all["year"].fillna(-1).to_numpy(dtype=np.int64)
    sigmas = tuple(float(s) for s in cfg_v11.get("idlag_sigmas", [1.5, 4.0]))
    shrink_m = float(cfg_v11.get("idlag_shrink_m", 0.5))
    active_venues = tuple(str(v).lower() for v in cfg_v11.get("idlag_active_venues", ["kr", "lpnmr", "cav"]))
    te_m = float(cfg_v11.get("te_shrink_m", 5.0))
    w_lt713 = float(cfg_v11.get("w_lt713", 0.50))

    # Label-free structural numeric columns (13 cols)
    static_cols = [
        "page_count",
        "has_page_count",
        "is_short_paper_lt8p",
        "is_full_paper_ge15p",
        "log1p_ref_count",
        "cit_per_ref_ratio",
        "pub_month",
        "has_arxiv",
        "has_arxiv_cat",
        "is_arxiv_cs_ai_lg",
        "is_arxiv_cs_lo_only",
        "n_arxiv_cats",
        "has_colon_tool_style",
        "is_short_or_demo_title",
        "is_invited_or_tutorial_title",
        "is_cavs_2019",
        "is_cavs_2020",
        "is_s2_url_doi",
    ]
    X_stat_all = v5_all[static_cols].to_numpy(dtype=np.float32)
    static_names = [f"v11_{c}" for c in static_cols]

    # Categorical TE keys
    cats_all = {
        "arxiv_pcat": v5_all["arxiv_primary_cat"].fillna("none").astype(str).to_numpy(dtype=object),
        "arxiv_pcat_venue": (
            v5_all["arxiv_primary_cat"].fillna("none").astype(str) + "|" + v5_all["venue"].fillna("u").astype(str)
        ).to_numpy(dtype=object),
        "page_bucket_venue": (
            v5_all["page_bucket_cat"].fillna("missing").astype(str) + "|" + v5_all["venue"].fillna("u").astype(str)
        ).to_numpy(dtype=object),
        "oa_type_venue": (
            v5_all["oa_type_cat"].fillna("missing").astype(str) + "|" + v5_all["venue"].fillna("u").astype(str)
        ).to_numpy(dtype=object),
    }
    arx_txt_all = v5_all["arxiv_cats_text"].fillna("").astype(str).to_numpy(dtype=object)

    # 1. Venue-aware ID-Lag
    lag_tr, lag_names = compute_venue_aware_idlag_for_fold(
        ids_all, venues_all, years_all, sub_venues_all, y_train_all, fit_idx, fit_idx,
        sigmas=sigmas, shrink_m=shrink_m, active_venues=active_venues,
    )
    lag_va, _ = compute_venue_aware_idlag_for_fold(
        ids_all, venues_all, years_all, sub_venues_all, y_train_all, fit_idx, va_idx,
        sigmas=sigmas, shrink_m=shrink_m, active_venues=active_venues,
    )
    lag_te, _ = compute_venue_aware_idlag_for_fold(
        ids_all, venues_all, years_all, sub_venues_all, y_train_all, fit_idx, te_idx,
        sigmas=sigmas, shrink_m=shrink_m, active_venues=active_venues,
    )

    # 2. Categorical OOF TE (5-fold stratified inner OOF inside fit_idx to prevent LOO target inversion!)
    te_va, te_names = _compute_oof_cat_te_block(cats_all, y_train_all, fit_idx, va_idx, shrink_m=te_m)
    te_te, _ = _compute_oof_cat_te_block(cats_all, y_train_all, fit_idx, te_idx, shrink_m=te_m)
    te_tr = np.zeros((len(fit_idx), len(te_names)), dtype=np.float32)
    y_fit = y_train_all[fit_idx]
    n_in_folds = 5
    skf_te = StratifiedKFold(n_splits=n_in_folds, shuffle=True, random_state=int(seed) + 17)
    for itr_rel, iva_rel in skf_te.split(np.zeros(len(fit_idx)), y_fit):
        te_part, _ = _compute_oof_cat_te_block(
            cats_all, y_train_all, fit_idx[itr_rel], fit_idx[iva_rel], shrink_m=te_m
        )
        te_tr[iva_rel] = te_part

    # 3. arXiv multi-category TF-IDF linear OOF (5-fold stratified inner OOF for fit_idx)
    arx_va, arx_names = _compute_oof_arxiv_cats_linear(
        arx_txt_all, ids_train_all, y_train_all, fit_idx, va_idx, w_lt713=w_lt713, seed=seed
    )
    arx_te, _ = _compute_oof_arxiv_cats_linear(
        arx_txt_all, ids_train_all, y_train_all, fit_idx, te_idx, w_lt713=w_lt713, seed=seed
    )
    arx_tr = np.zeros((len(fit_idx), 2), dtype=np.float32)
    for k_in, (itr_rel, iva_rel) in enumerate(skf_te.split(np.zeros(len(fit_idx)), y_fit)):
        pred_in, _ = _compute_oof_arxiv_cats_linear(
            arx_txt_all, ids_train_all, y_train_all, fit_idx[itr_rel], fit_idx[iva_rel], w_lt713=w_lt713, seed=seed + k_in
        )
        arx_tr[iva_rel] = pred_in

    X_tr_new = np.hstack([X_stat_all[fit_idx], lag_tr, te_tr, arx_tr]).astype(np.float32)
    X_va_new = np.hstack([X_stat_all[va_idx], lag_va, te_va, arx_va]).astype(np.float32)
    X_te_new = np.hstack([X_stat_all[te_idx], lag_te, te_te, arx_te]).astype(np.float32)
    all_names = static_names + lag_names + te_names + arx_names
    return X_tr_new, X_va_new, X_te_new, all_names


def build_or_load_dm_v11_caches(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session18_dm.yaml",
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load DM v11 pure-tabular feature caches (l1, l2_legacy, l2_true; <=340 cols, 0 Block A, 0 LLM)."""
    eff_cfg = cfg or load_config(config_path)
    s18 = load_session18_dm_settings(eff_cfg, config_path=config_path)
    s18_dir = Path(s18["artifacts_s18_dir"])
    s18_dir.mkdir(parents=True, exist_ok=True)
    cfg_v11 = s18["dm_v11_features"]
    audit_path = s18_dir / "dm_v11_feature_audit.json"
    p_l1 = s18_dir / "dm_v11_features_l1.npz"
    p_l2l = s18_dir / "dm_v11_features_l2_legacy.npz"
    p_l2t = s18_dir / "dm_v11_features_l2_true.npz"

    if p_l1.exists() and p_l2l.exists() and p_l2t.exists() and audit_path.exists() and not force_rebuild:
        return json.loads(audit_path.read_text(encoding="utf-8"))

    art1 = Path(s18["artifacts_dir"])
    train_df = pd.read_parquet(art1 / "train_clean.parquet")
    test_df = pd.read_parquet(art1 / "test_clean.parquet")
    doi_tr = pd.read_parquet(art1 / "doi_forensics_train.parquet")
    doi_te = pd.read_parquet(art1 / "doi_forensics_test.parquet")

    with resource_monitor("s18_wp1_openalex_v5_and_arxiv_fetch", _LOGGER):
        v5_df, v5_audit = build_or_load_deep_scholarly_v5_struct(
            eff_cfg, s18, train_df, test_df, doi_tr, doi_te, force_rebuild=force_rebuild
        )

    n_tr = len(train_df)
    n_te = len(test_df)
    ids_tr = train_df["id"].to_numpy(dtype=np.int64)
    y_tr = train_df["Label"].to_numpy(dtype=np.int64)
    ge_mask = ids_tr >= int(s18["id_threshold"])
    te_idx = np.arange(n_tr, n_tr + n_te, dtype=np.int64)
    sub_venues_all = np.concatenate(
        [
            doi_tr["sub_venue"].fillna("unknown").astype(str).to_numpy(dtype=object),
            doi_te["sub_venue"].fillna("unknown").astype(str).to_numpy(dtype=object),
        ]
    )

    max_total_cols = int(cfg_v11.get("max_total_cols", 340))
    seed = int(s18["seed"])

    v10_paths = {
        "l1": _resolve_path(s18["project_root"], cfg_v11.get("dm_v10_l1_path", "artifacts/session17_dm/dm_v10_features_l1.npz")),
        "l2_legacy": _resolve_path(s18["project_root"], cfg_v11.get("dm_v10_l2_legacy_path", "artifacts/session17_dm/dm_v10_features_l2_legacy.npz")),
        "l2_true": _resolve_path(s18["project_root"], cfg_v11.get("dm_v10_l2_true_path", "artifacts/session17_dm/dm_v10_features_l2_true.npz")),
    }
    out_paths = {"l1": p_l1, "l2_legacy": p_l2l, "l2_true": p_l2t}

    layer_stats: dict[str, dict[str, Any]] = {}
    new_feat_names_ref: list[str] = []
    oof_new_by_layer: dict[str, np.ndarray] = {}

    for layer_name in ("l1", "l2_legacy", "l2_true"):
        z10 = np.load(v10_paths[layer_name], allow_pickle=True)
        n_folds = int(np.asarray(z10["n_folds"]).ravel()[0])
        base_names = [str(x) for x in z10["feature_names"].tolist()]

        # Compute v11 new features for every fold
        fold_new_tr: list[np.ndarray] = []
        fold_new_va: list[np.ndarray] = []
        fold_new_te: list[np.ndarray] = []
        fold_tr_idx_list: list[np.ndarray] = []
        fold_va_idx_list: list[np.ndarray] = []

        oof_sum = np.zeros((n_tr, 1), dtype=np.float64)
        oof_cnt = np.zeros(n_tr, dtype=np.float64)
        new_names: list[str] = []

        for f_i in range(n_folds):
            tr_idx = z10[f"train_idx_{f_i}"].astype(np.int64)
            va_idx = z10[f"val_idx_{f_i}"].astype(np.int64)
            fold_tr_idx_list.append(tr_idx)
            fold_va_idx_list.append(va_idx)
            xtr_n, xva_n, xte_n, new_names = compute_v11_fold_features(
                v5_df, sub_venues_all, ids_tr, y_tr, tr_idx, va_idx, te_idx, cfg_v11, seed=seed + f_i
            )
            fold_new_tr.append(xtr_n)
            fold_new_va.append(xva_n)
            fold_new_te.append(xte_n)
            if oof_sum.shape[1] != xva_n.shape[1]:
                oof_sum = np.zeros((n_tr, xva_n.shape[1]), dtype=np.float64)
            oof_sum[va_idx] += xva_n.astype(np.float64)
            oof_cnt[va_idx] += 1.0

        new_feat_names_ref = list(new_names)
        oof_new_avg = (oof_sum / np.maximum(oof_cnt[:, None], 1.0)).astype(np.float32)
        oof_new_by_layer[layer_name] = oof_new_avg

        # Prune zero-variance or lowest-signal non-OOF legacy base cols if needed to stay <= max_total_cols
        n_new = len(new_names)
        max_base = max_total_cols - n_new
        xtr_0_base = z10["X_tr_0"].astype(np.float32)
        stds = np.nanstd(xtr_0_base, axis=0)
        stds = np.where(np.isfinite(stds), stds, 0.0)
        keep_mask = stds > 1e-8
        keep_idx = np.flatnonzero(keep_mask)
        if len(keep_idx) > max_base:
            # Always protect v8/v9/v10/oof/dv/cit/car columns (never drop cosine/OOF signals by small raw std!)
            protected_prefixes = ("v8_", "v9_", "v10_", "oof_", "dv_", "cit_", "car_")
            priority = np.array(
                [
                    1 if any(base_names[j].startswith(p) for p in protected_prefixes) else 0
                    for j in keep_idx
                ],
                dtype=np.int64,
            )
            tr0_idx = fold_tr_idx_list[0]
            y_bin_tr0 = (y_tr[tr0_idx] > 1).astype(np.int64)
            sig_scores = np.zeros(len(keep_idx), dtype=np.float64)
            for pos_k, j_col in enumerate(keep_idx):
                col_v = np.nan_to_num(xtr_0_base[:, int(j_col)], nan=0.0, posinf=0.0, neginf=0.0)
                if np.std(col_v) > 1e-10:
                    try:
                        sig_scores[pos_k] = abs(float(roc_auc_score(y_bin_tr0, col_v)) - 0.5)
                    except Exception:
                        sig_scores[pos_k] = 0.0
            order = np.lexsort((-sig_scores, -priority))
            keep_idx = np.sort(keep_idx[order[:max_base]])

        kept_base_names = [base_names[int(j)] for j in keep_idx]
        final_names = kept_base_names + new_names
        assert len(final_names) <= max_total_cols

        # Extend native cat_features with arxiv_primary_cat, oa_type_cat, page_bucket_cat
        v5_tr_df = v5_df.iloc[:n_tr].reset_index(drop=True)
        v5_te_df = v5_df.iloc[n_tr:].reset_index(drop=True)
        extra_cat_names = ["arxiv_primary_cat", "oa_type_cat", "page_bucket_cat"]
        extra_cat_tr = np.column_stack(
            [v5_tr_df[c].fillna("missing").astype(str).to_numpy(dtype=object) for c in extra_cat_names]
        )
        extra_cat_te = np.column_stack(
            [v5_te_df[c].fillna("missing").astype(str).to_numpy(dtype=object) for c in extra_cat_names]
        )
        cat_names_10 = [str(x) for x in z10["cat_feature_names"].tolist()]
        cat_tr_11 = np.hstack([z10["cat_tr"].astype(object), extra_cat_tr])
        cat_te_11 = np.hstack([z10["cat_te"].astype(object), extra_cat_te])
        cat_names_11 = cat_names_10 + extra_cat_names

        # Update text_features with HTML-unescaped title + arxiv_cats_text
        text_names_10 = [str(x) for x in z10["text_feature_names"].tolist()]
        text_tr_11 = z10["text_tr"].astype(object).copy()
        text_te_11 = z10["text_te"].astype(object).copy()
        if len(text_names_10) > 0 and "title" in text_names_10[0].lower():
            text_tr_11[:, 0] = v5_tr_df["title_unescaped"].fillna("").astype(str).to_numpy(dtype=object)
            text_te_11[:, 0] = v5_te_df["title_unescaped"].fillna("").astype(str).to_numpy(dtype=object)

        save_dict: dict[str, Any] = {
            "layer": np.array(layer_name, dtype=object),
            "n_folds": np.array([n_folds], dtype=np.int64),
            "feature_names": np.asarray(final_names, dtype=object),
            "ids_all": z10["ids_all"],
            "y_all": z10["y_all"],
            "global_to_ge": z10["global_to_ge"],
            "train_ids": ids_tr,
            "test_ids": test_df["id"].to_numpy(dtype=np.int64),
            "cat_feature_names": np.asarray(cat_names_11, dtype=object),
            "cat_tr": cat_tr_11,
            "cat_te": cat_te_11,
            "text_feature_names": np.asarray(text_names_10, dtype=object),
            "text_tr": text_tr_11,
            "text_te": text_te_11,
        }
        for f_i in range(n_folds):
            xb_tr = z10[f"X_tr_{f_i}"][:, keep_idx].astype(np.float32)
            xb_va = z10[f"X_va_{f_i}"][:, keep_idx].astype(np.float32)
            xb_te = z10[f"X_te_{f_i}"][:, keep_idx].astype(np.float32)
            save_dict[f"X_tr_{f_i}"] = np.hstack([xb_tr, fold_new_tr[f_i]]).astype(np.float32)
            save_dict[f"X_va_{f_i}"] = np.hstack([xb_va, fold_new_va[f_i]]).astype(np.float32)
            save_dict[f"X_te_{f_i}"] = np.hstack([xb_te, fold_new_te[f_i]]).astype(np.float32)
            save_dict[f"train_idx_{f_i}"] = fold_tr_idx_list[f_i]
            save_dict[f"val_idx_{f_i}"] = fold_va_idx_list[f_i]
            if f"fold_idx_{f_i}" in z10:
                save_dict[f"fold_idx_{f_i}"] = z10[f"fold_idx_{f_i}"]
            if f"repeat_idx_{f_i}" in z10:
                save_dict[f"repeat_idx_{f_i}"] = z10[f"repeat_idx_{f_i}"]
        np.savez_compressed(out_paths[layer_name], **save_dict)

        layer_stats[layer_name] = {
            "n_folds": n_folds,
            "n_base_kept": len(kept_base_names),
            "n_v11_new": n_new,
            "n_total_cols": len(final_names),
            "cache_path": str(out_paths[layer_name]),
        }

    # Strict Zero-Leakage Label-Perturbation Invariance Audit + LICS Lag==0 Check
    z_l1 = np.load(p_l1, allow_pickle=True)
    tr0 = z_l1["train_idx_0"].astype(np.int64)
    va0 = z_l1["val_idx_0"].astype(np.int64)
    _, xva_orig, xte_orig, nms = compute_v11_fold_features(
        v5_df, sub_venues_all, ids_tr, y_tr, tr0, va0, te_idx, cfg_v11, seed=seed
    )
    y_pert = y_tr.copy()
    y_pert[va0] = 6 - y_pert[va0]
    _, xva_pert, xte_pert, _ = compute_v11_fold_features(
        v5_df, sub_venues_all, ids_tr, y_pert, tr0, va0, te_idx, cfg_v11, seed=seed
    )
    max_diff_va = float(np.max(np.abs(xva_orig - xva_pert)))
    max_diff_te = float(np.max(np.abs(xte_orig - xte_pert)))

    # Verify LICS ID-Lag is identically 0.0
    lag_col_idx = [i for i, nm in enumerate(nms) if "idlag" in nm or "nearest_" in nm or "min_id_dist" in nm or "same_subvenue_lr" in nm]
    lics_va_mask = v5_df.iloc[va0]["venue"].astype(str).str.lower().to_numpy() == "lics"
    lics_te_mask = v5_df.iloc[te_idx]["venue"].astype(str).str.lower().to_numpy() == "lics"
    lics_max_abs_va = float(np.max(np.abs(xva_orig[lics_va_mask][:, lag_col_idx]))) if np.any(lics_va_mask) else 0.0
    lics_max_abs_te = float(np.max(np.abs(xte_orig[lics_te_mask][:, lag_col_idx]))) if np.any(lics_te_mask) else 0.0

    # Standalone Block OOF AUC Audit on ge713 (L1 & L2_true)
    biblio_cols = [i for i, nm in enumerate(nms) if any(k in nm for k in ("page", "ref_count", "cit_per_ref", "pub_month", "oa_type", "colon_tool", "short_or_demo", "invited_or_tutorial", "cavs_", "s2_url"))]
    arxiv_cols = [i for i, nm in enumerate(nms) if "arxiv" in nm]
    idlag_cols = lag_col_idx

    y_ge = y_tr[ge_mask]
    v_ge = train_df.loc[ge_mask, "venue"].fillna("u").astype(str).str.lower().to_numpy()
    standalone_aucs: dict[str, dict[str, float]] = {}
    for bname, cidx in (
        ("block_biblio_pages_struct", biblio_cols),
        ("block_arxiv_cats", arxiv_cols),
        ("block_venue_aware_idlag", idlag_cols),
        ("all_v11_new_blocks", list(range(len(nms)))),
    ):
        X_l1_ge = oof_new_by_layer["l1"][ge_mask][:, cidx]
        X_l2t_ge = oof_new_by_layer["l2_true"][ge_mask][:, cidx]
        a_l1 = float(_standalone_block_oof_auc(X_l1_ge, y_ge, seed=seed))
        a_l2t = float(_standalone_block_oof_auc(X_l2t_ge, y_ge, seed=seed))
        rec_b: dict[str, float] = {
            "n_cols": len(cidx),
            "l1_auc": round(a_l1, 5),
            "l2_true_auc": round(a_l2t, 5),
        }
        if bname == "block_venue_aware_idlag":
            for vn in ("kr", "lpnmr", "cav", "lics"):
                mv = v_ge == vn
                if np.sum(mv) >= 20 and len(np.unique(y_ge[mv] > 1)) == 2:
                    rec_b[f"l1_auc_{vn}"] = round(float(_standalone_block_oof_auc(X_l1_ge[mv], y_ge[mv], seed=seed)), 5)
        standalone_aucs[bname] = rec_b

    # Verify zero Block A columns in dm_v11
    all_final_names = [str(x) for x in z_l1["feature_names"].tolist()]
    block_a_hits = [nm for nm in all_final_names if any(tok in nm.lower() for tok in ("llm_", "ft_bge", "ft_ce", "ft_cross", "ft_deberta"))]

    audit = {
        "session": "session18_dm",
        "v5_struct_audit": v5_audit,
        "layers": layer_stats,
        "v11_new_feature_names": new_feat_names_ref,
        "standalone_block_aucs": standalone_aucs,
        "zero_block_a_cols": bool(len(block_a_hits) == 0),
        "block_a_hits": block_a_hits,
        "zero_leakage_label_perturbation_max_diff_va": max_diff_va,
        "zero_leakage_label_perturbation_max_diff_te": max_diff_te,
        "lics_idlag_max_abs_va": lics_max_abs_va,
        "lics_idlag_max_abs_te": lics_max_abs_te,
    }
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 18 WP1: OpenAlex v5 Struct + arXiv Cats + Venue-Aware ID-Lag -> DM v11")
    parser.add_argument("--config", type=str, default="configs/session18_dm.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    audit = build_or_load_dm_v11_caches(config_path=args.config, force_rebuild=args.force_rebuild)
    print(
        f"[S18 WP1] DM v11 ready | cols(L1/L2l/L2t)={audit['layers']['l1']['n_total_cols']}/"
        f"{audit['layers']['l2_legacy']['n_total_cols']}/{audit['layers']['l2_true']['n_total_cols']} | "
        f"parity_max={audit['v5_struct_audit']['max_parity_diff_pp']:.2f}pp (PASS={audit['v5_struct_audit']['parity_gate_passed']}) | "
        f"html_fixed(tr/te)={audit['v5_struct_audit']['html_unescaped_train']}/{audit['v5_struct_audit']['html_unescaped_test']} | "
        f"leak_va={audit['zero_leakage_label_perturbation_max_diff_va']} | "
        f"lics_lag={audit['lics_idlag_max_abs_va']} | "
        f"aucs={json.dumps(audit['standalone_block_aucs'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

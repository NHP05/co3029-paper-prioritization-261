"""Session 16 WP1: OpenAlex v4 Symmetric Enrichment (Institutions/Labs, FWCI, Keywords, Cited-Paper Titles)
& Pure Data Mining v9 Feature Engineering (<= 315 cols, 0 Block A, 0 LLM, Strict Zero-Leakage).

Builds & caches permanently:
1. ``data/external/v4_cache/oa_v4_works.jsonl`` & ``oa_v4_ref_titles.jsonl``
2. ``data/external/deep_scholarly_v4.parquet`` & ``data/external/deep_scholarly_v4_audit.json``
3. ``artifacts/session16_dm/dm_v9_features_{l1,l2_legacy,l2_true}.npz``
4. ``artifacts/session16_dm/dm_v9_feature_audit.json``
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import yaml

from src.features.dm_v8_entity_graph_and_tracks import (
    _align_split_df,
    _norm_oa_id,
    build_dm_v8_context,
    load_session15_dm_settings,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.io_cleaner import normalize_str_sequence
from src.utils.hardware_runtime import resource_monitor

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _resolve_path(root: Path, val: str | Path) -> Path:
    p = Path(val)
    return p if p.is_absolute() else (root / p)


def load_session16_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
) -> dict[str, Any]:
    """Load Session 16 DM v9 YAML settings and resolve all paths."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yp = _resolve_path(root, config_path)
    if not yp.exists():
        raise FileNotFoundError(f"Session 16 config not found: {yp}")
    raw = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _p(key: str, default: str) -> Path:
        return _resolve_path(root, raw.get(key, paths_cfg.get(key, default)))

    model_search_dirs = [
        _p("models_s16_dir", "artifacts/session16_dm/models"),
        _p("models_s15_dir", "artifacts/session15_dm/models"),
        _p("models_s14_dir", "artifacts/session14_m5/models"),
        _p("models_s13_dir", "artifacts/session13_m5/models"),
        _p("models_s12_dir", "artifacts/session12_m5/models"),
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
        "models_s15_dir": _p("models_s15_dir", "artifacts/session15_dm/models"),
        "models_s16_dir": _p("models_s16_dir", "artifacts/session16_dm/models"),
        "model_search_dirs": model_search_dirs,
        "external_enrichment_path": _p("external_enrichment_path", "data/external/scholarly_enrichment.parquet"),
        "deep_enrichment_v3_path": _p("deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"),
        "deep_enrichment_v4_path": _p("deep_enrichment_v4_path", "data/external/deep_scholarly_v4.parquet"),
        "deep_enrichment_v4_audit_path": _p("deep_enrichment_v4_audit_path", "data/external/deep_scholarly_v4_audit.json"),
        "v3_cache_dir": _p("v3_cache_dir", "data/external/v3_cache"),
        "v4_cache_dir": _p("v4_cache_dir", "data/external/v4_cache"),
        "dm_v9_features": dict(raw.get("dm_v9_features", {}) or {}),
        "dm_v9_models": dict(raw.get("dm_v9_models", {}) or {}),
        "optimization_s16_dm": dict(raw.get("optimization_s16_dm", {}) or {}),
    }


def _norm_inst_id(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s or s.lower() in {"none", "nan", "null"}:
        return ""
    if "/" in s:
        s = s.rstrip("/").split("/")[-1]
    return s.upper()


def _openalex_batch_get(
    ids: Sequence[str],
    select_fields: str,
    mailto: str,
    *,
    retries: int = 4,
) -> list[dict[str, Any]]:
    if not ids:
        return []
    filt = "|".join(ids)
    params = urllib.parse.urlencode(
        {
            "filter": f"openalex:{filt}",
            "select": select_fields,
            "per-page": str(max(len(ids), 50)),
            "mailto": mailto,
        }
    )
    url = f"https://api.openalex.org/works?{params}"
    headers = {"User-Agent": f"CO3029PaperRanker/1.6 (mailto:{mailto})"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return list(payload.get("results", []) or [])
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            wait_s = min(8.0, 0.8 * (2**attempt))
            _LOGGER.warning("OpenAlex batch retry %d/%d after %s (sleep %.1fs)", attempt + 1, retries, exc, wait_s)
            time.sleep(wait_s)
    return []


def _load_jsonl_dict(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = str(rec.get(key_field, "")).strip()
            if k:
                out[k] = rec
    return out


def fetch_or_load_deep_scholarly_v4(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    s16: dict[str, Any],
    *,
    force_refetch: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Symmetrically fetch OpenAlex v4 institutions/FWCI/keywords/concepts & top-3500 cited titles and cache offline."""
    v4_parquet = Path(s16["deep_enrichment_v4_path"])
    v4_audit_p = Path(s16["deep_enrichment_v4_audit_path"])
    v4_cache_dir = Path(s16["v4_cache_dir"])
    cfg_v9 = dict(s16["dm_v9_features"])

    if (not force_refetch) and v4_parquet.exists() and v4_audit_p.exists():
        _LOGGER.info("Loaded cached OpenAlex v4 enrichment from %s (0 network calls)", v4_parquet)
        return pd.read_parquet(v4_parquet), json.loads(v4_audit_p.read_text(encoding="utf-8"))

    offline_flag = str(os.environ.get("HF_HUB_OFFLINE", "")).strip().lower() in {"1", "true", "yes"}
    v4_cache_dir.mkdir(parents=True, exist_ok=True)
    works_jsonl = v4_cache_dir / "oa_v4_works.jsonl"
    reftitles_jsonl = v4_cache_dir / "oa_v4_ref_titles.jsonl"

    se_df = pd.read_parquet(Path(s16["external_enrichment_path"]))
    batch_sz = int(cfg_v9.get("batch_size", 50))
    mailto = str(cfg_v9.get("mailto", "co3029-research@example.org"))
    top_k_refs = int(cfg_v9.get("top_ref_titles_count", 3500))
    max_insts = int(cfg_v9.get("max_insts_per_paper", 8))
    max_titles = int(cfg_v9.get("max_cited_titles_per_paper", 40))

    # 1. Batch fetch main 3,090 papers' OpenAlex metadata
    works_map = _load_jsonl_dict(works_jsonl, "oa_id")
    all_oa_ids = sorted({_norm_oa_id(x) for x in se_df["openalex_id"].fillna("") if _norm_oa_id(x)})
    missing_works = [wid for wid in all_oa_ids if wid not in works_map]
    if missing_works and not offline_flag:
        _LOGGER.info("Fetching OpenAlex v4 works metadata for %d papers (%d batches)...", len(missing_works), (len(missing_works) + batch_sz - 1) // batch_sz)
        sel = "id,authorships,keywords,fwci,citation_normalized_percentile,concepts"
        with works_jsonl.open("a", encoding="utf-8") as fh:
            for i in range(0, len(missing_works), batch_sz):
                chunk = missing_works[i : i + batch_sz]
                results = _openalex_batch_get(chunk, sel, mailto)
                got = set()
                for r in results:
                    wid = _norm_oa_id(r.get("id"))
                    if not wid:
                        continue
                    got.add(wid)
                    insts: list[str] = []
                    inst_seen: set[str] = set()
                    ccs: list[str] = []
                    cc_seen: set[str] = set()
                    first_inst = ""
                    last_inst = ""
                    auths = list(r.get("authorships") or [])
                    for a_idx, auth in enumerate(auths):
                        a_insts = [_norm_inst_id(inst.get("id")) for inst in (auth.get("institutions") or []) if _norm_inst_id(inst.get("id"))]
                        if a_idx == 0 and a_insts:
                            first_inst = a_insts[0]
                        if a_idx == len(auths) - 1 and a_insts:
                            last_inst = a_insts[0]
                        for iid in a_insts:
                            if iid not in inst_seen and len(insts) < max_insts:
                                inst_seen.add(iid)
                                insts.append(iid)
                        for cc in (auth.get("countries") or []):
                            cc_s = str(cc or "").strip().upper()
                            if cc_s and cc_s not in cc_seen:
                                cc_seen.add(cc_s)
                                ccs.append(cc_s)
                        for inst in (auth.get("institutions") or []):
                            cc_s = str(inst.get("country_code") or "").strip().upper()
                            if cc_s and cc_s not in cc_seen:
                                cc_seen.add(cc_s)
                                ccs.append(cc_s)
                    if not first_inst and insts:
                        first_inst = insts[0]
                    if not last_inst and insts:
                        last_inst = insts[-1]
                    kws = [str(k.get("display_name") or "").strip() for k in (r.get("keywords") or []) if str(k.get("display_name") or "").strip()]
                    cnp = r.get("citation_normalized_percentile") or {}
                    concepts = [
                        [_norm_inst_id(c.get("id")), round(float(c.get("score") or 0.0), 4)]
                        for c in (r.get("concepts") or [])
                        if _norm_inst_id(c.get("id")) and float(c.get("score") or 0.0) >= 0.20
                    ][:8]
                    rec = {
                        "oa_id": wid,
                        "institution_oa_ids": insts,
                        "first_inst_oa_id": first_inst,
                        "last_inst_oa_id": last_inst,
                        "country_codes": ccs[:6],
                        "paper_keywords": kws[:12],
                        "fwci": float(r["fwci"]) if r.get("fwci") is not None else None,
                        "cit_norm_pctl": float(cnp["value"]) if cnp.get("value") is not None else None,
                        "is_top10pct_cit": int(bool(cnp.get("is_in_top_10_percent", False))),
                        "is_top1pct_cit": int(bool(cnp.get("is_in_top_1_percent", False))),
                        "top_concepts": concepts,
                    }
                    works_map[wid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                # Record empty stubs for unresolved IDs to avoid re-querying
                for wid in chunk:
                    if wid not in got:
                        rec = {"oa_id": wid, "missing": True}
                        works_map[wid] = rec
                        fh.write(json.dumps(rec) + "\n")
                time.sleep(0.11)

    # 2. Batch fetch Top-3500 most-cited referenced_works titles
    ref_counts: Counter[str] = Counter()
    row_ref_wids: list[list[str]] = []
    for raw_s in se_df["canonical_refs_json"].fillna("[]"):
        try:
            refs = json.loads(raw_s) if isinstance(raw_s, str) else normalize_str_sequence(raw_s)
        except Exception:
            refs = []
        wids = []
        for r in refs:
            rs = str(r).strip()
            if rs.startswith("OA:W"):
                wid = rs[3:].upper()
                wids.append(wid)
        row_ref_wids.append(wids)
        ref_counts.update(set(wids))

    top_ref_ids = [wid for wid, _ in ref_counts.most_common(top_k_refs)]
    reftitles_map = _load_jsonl_dict(reftitles_jsonl, "oa_id")
    missing_refs = [wid for wid in top_ref_ids if wid not in reftitles_map]
    if missing_refs and not offline_flag:
        _LOGGER.info("Fetching OpenAlex v4 titles for Top-%d cited works (%d batches)...", len(missing_refs), (len(missing_refs) + batch_sz - 1) // batch_sz)
        with reftitles_jsonl.open("a", encoding="utf-8") as fh:
            for i in range(0, len(missing_refs), batch_sz):
                chunk = missing_refs[i : i + batch_sz]
                results = _openalex_batch_get(chunk, "id,title", mailto)
                got = set()
                for r in results:
                    wid = _norm_oa_id(r.get("id"))
                    if not wid:
                        continue
                    got.add(wid)
                    title = str(r.get("title") or "").strip()
                    rec = {"oa_id": wid, "title": title}
                    reftitles_map[wid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                for wid in chunk:
                    if wid not in got:
                        rec = {"oa_id": wid, "title": ""}
                        reftitles_map[wid] = rec
                        fh.write(json.dumps(rec) + "\n")
                time.sleep(0.11)

    # 3. Assemble aligned deep_scholarly_v4.parquet across all 3,090 rows
    rows_out: list[dict[str, Any]] = []
    for row_i, (_, row) in enumerate(se_df.iterrows()):
        wid = _norm_oa_id(row.get("openalex_id"))
        wrec = works_map.get(wid, {}) if wid else {}
        insts = list(wrec.get("institution_oa_ids") or [])
        ccs = list(wrec.get("country_codes") or [])
        kws = list(wrec.get("paper_keywords") or [])
        concepts = list(wrec.get("top_concepts") or [])
        wids = row_ref_wids[row_i]
        # Order matched cited titles by corpus frequency (highest-signal canonical refs first)
        matched_titles: list[str] = []
        seen_t: set[str] = set()
        for rwid in sorted(set(wids), key=lambda z: -ref_counts.get(z, 0)):
            t_str = str((reftitles_map.get(rwid) or {}).get("title") or "").strip()
            if t_str and t_str.lower() not in seen_t:
                seen_t.add(t_str.lower())
                matched_titles.append(t_str)
                if len(matched_titles) >= max_titles:
                    break
        rows_out.append(
            {
                "split": str(row["split"]),
                "row_idx": int(row["row_idx"]),
                "id": int(row["id"]),
                "oa_id": wid,
                "institution_oa_ids_json": json.dumps(insts),
                "first_inst_oa_id": str(wrec.get("first_inst_oa_id") or "MISSING_INST"),
                "last_inst_oa_id": str(wrec.get("last_inst_oa_id") or "MISSING_INST"),
                "country_codes_json": json.dumps(ccs),
                "first_country_code": str(ccs[0] if ccs else "MISSING_CC"),
                "paper_keywords": "; ".join(kws),
                "n_keywords": int(len(kws)),
                "n_institutions": int(len(insts)),
                "has_institution": int(len(insts) > 0),
                "fwci": float(wrec["fwci"]) if wrec.get("fwci") is not None else np.nan,
                "has_fwci": int(wrec.get("fwci") is not None),
                "cit_norm_pctl": float(wrec["cit_norm_pctl"]) if wrec.get("cit_norm_pctl") is not None else np.nan,
                "is_top10pct_cit": int(wrec.get("is_top10pct_cit", 0)),
                "is_top1pct_cit": int(wrec.get("is_top1pct_cit", 0)),
                "top_concepts_json": json.dumps(concepts),
                "cited_titles_concat": " | ".join(matched_titles),
                "n_cited_titles_matched": int(len(matched_titles)),
                "has_cited_titles": int(len(matched_titles) > 0),
            }
        )

    v4_df = pd.DataFrame(rows_out)
    v4_parquet.parent.mkdir(parents=True, exist_ok=True)
    v4_df.to_parquet(v4_parquet, index=False)

    # 4. Parity Audit Gate (Train ge713 vs Test)
    id_thresh = int(s16["id_threshold"])
    tr_v4 = _align_split_df(train_df, v4_df, "train")
    te_v4 = _align_split_df(test_df, v4_df, "test")
    ge_m = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh

    parity: dict[str, dict[str, float | bool]] = {}
    max_gap = 0.0
    for col in ("has_institution", "has_cited_titles", "has_fwci"):
        tr_cov = float(tr_v4.loc[ge_m, col].mean()) * 100.0
        te_cov = float(te_v4[col].mean()) * 100.0
        gap = abs(tr_cov - te_cov)
        max_gap = max(max_gap, gap)
        parity[col] = {
            "train_ge713_pct": round(tr_cov, 3),
            "test_pct": round(te_cov, 3),
            "abs_gap_pp": round(gap, 3),
            "passes_3pp_gate": bool(gap <= float(cfg_v9.get("parity_max_gap_pp", 3.0))),
        }
    kw_tr = float((tr_v4.loc[ge_m, "n_keywords"] > 0).mean()) * 100.0
    kw_te = float((te_v4["n_keywords"] > 0).mean()) * 100.0
    kw_gap = abs(kw_tr - kw_te)
    max_gap = max(max_gap, kw_gap)
    parity["has_keywords"] = {
        "train_ge713_pct": round(kw_tr, 3),
        "test_pct": round(kw_te, 3),
        "abs_gap_pp": round(kw_gap, 3),
        "passes_3pp_gate": bool(kw_gap <= float(cfg_v9.get("parity_max_gap_pp", 3.0))),
    }

    audit = {
        "n_rows_total": int(len(v4_df)),
        "n_works_cached": int(len(works_map)),
        "n_ref_titles_cached": int(sum(1 for v in reftitles_map.values() if v.get("title"))),
        "max_parity_gap_pp": round(max_gap, 3),
        "all_parity_passed": bool(all(v["passes_3pp_gate"] for v in parity.values())),
        "parity": parity,
    }
    v4_audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    _LOGGER.info("Saved OpenAlex v4 enrichment (%d rows, max_gap=%.2fpp, passed=%s)", len(v4_df), max_gap, audit["all_parity_passed"])
    return v4_df, audit


def build_dm_v9_context(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    v4_df: pd.DataFrame,
    s16: dict[str, Any],
) -> dict[str, Any]:
    """Precompute unlabeled structures for Session 16 DM v9 (institutions, tripartite graph, cited-titles TF-IDF/SVD)."""
    cfg_v9 = dict(s16["dm_v9_features"])
    tr_v4 = _align_split_df(train_df, v4_df, "train")
    te_v4 = _align_split_df(test_df, v4_df, "test")
    n_tr = len(train_df)
    n_te = len(test_df)
    n_all = n_tr + n_te

    # Reuse WP0-fixed author entities from dm_v8 context for Paper <-> Institution <-> Author Tripartite LP
    s15 = load_session15_dm_settings(config_path="configs/session15_dm.yaml")
    ctx_v8 = build_dm_v8_context(train_df, test_df, s15)
    author_entities: list[list[str]] = ctx_v8["author_entities"]

    venues_all = np.concatenate(
        [
            train_df["venue"].fillna("unknown").astype(str).str.lower().to_numpy(),
            test_df["venue"].fillna("unknown").astype(str).str.lower().to_numpy(),
        ]
    )

    inst_lists: list[list[str]] = []
    cc_lists: list[list[str]] = []
    first_insts: list[str] = []
    last_insts: list[str] = []
    first_ccs: list[str] = []
    cited_titles_all: list[str] = []
    keywords_all: list[str] = []
    concept_dicts: list[dict[str, float]] = []

    comb_v4 = pd.concat([tr_v4, te_v4], ignore_index=True)
    for _, r in comb_v4.iterrows():
        insts = json.loads(r["institution_oa_ids_json"]) if isinstance(r["institution_oa_ids_json"], str) else []
        ccs = json.loads(r["country_codes_json"]) if isinstance(r["country_codes_json"], str) else []
        cpts = json.loads(r["top_concepts_json"]) if isinstance(r["top_concepts_json"], str) else []
        inst_lists.append([str(x) for x in insts if str(x)])
        cc_lists.append([str(x) for x in ccs if str(x)])
        first_insts.append(str(r["first_inst_oa_id"] or "MISSING_INST"))
        last_insts.append(str(r["last_inst_oa_id"] or "MISSING_INST"))
        first_ccs.append(str(r["first_country_code"] or "MISSING_CC"))
        cited_titles_all.append(str(r["cited_titles_concat"] or ""))
        keywords_all.append(str(r["paper_keywords"] or ""))
        concept_dicts.append({str(k): float(v) for k, v in cpts if str(k)})

    inst_freq = Counter(i for lst in inst_lists for i in lst)
    unlab_inst = np.zeros((n_all, 14), dtype=np.float32)
    for i in range(n_all):
        il = inst_lists[i]
        freqs = [inst_freq[x] for x in il]
        fw = float(comb_v4.at[i, "fwci"]) if pd.notna(comb_v4.at[i, "fwci"]) else np.nan
        cnp = float(comb_v4.at[i, "cit_norm_pctl"]) if pd.notna(comb_v4.at[i, "cit_norm_pctl"]) else np.nan
        unlab_inst[i, 0] = float(len(il))
        unlab_inst[i, 1] = 1.0 if il else 0.0
        unlab_inst[i, 2] = float(np.log1p(max(freqs))) if freqs else 0.0
        unlab_inst[i, 3] = float(np.log1p(np.mean(freqs))) if freqs else 0.0
        unlab_inst[i, 4] = float(np.log1p(max(0.0, fw))) if np.isfinite(fw) else np.nan
        unlab_inst[i, 5] = cnp if np.isfinite(cnp) else np.nan
        unlab_inst[i, 6] = float(comb_v4.at[i, "is_top10pct_cit"])
        unlab_inst[i, 7] = float(comb_v4.at[i, "is_top1pct_cit"])
        unlab_inst[i, 8] = float(comb_v4.at[i, "n_keywords"])
        unlab_inst[i, 9] = 1.0 if int(comb_v4.at[i, "n_keywords"]) > 0 else 0.0
        unlab_inst[i, 10] = float(len(cc_lists[i]))
        unlab_inst[i, 11] = 1.0 if len(cc_lists[i]) >= 2 else 0.0
        unlab_inst[i, 12] = float(comb_v4.at[i, "has_cited_titles"])
        unlab_inst[i, 13] = float(np.log1p(int(comb_v4.at[i, "n_cited_titles_matched"])))
    unlab_inst_names = [
        "v9_n_institutions",
        "v9_has_institution",
        "v9_inst_log_max_freq",
        "v9_inst_log_mean_freq",
        "v9_fwci_log1p",
        "v9_cit_norm_pctl",
        "v9_is_top10pct_cit",
        "v9_is_top1pct_cit",
        "v9_n_keywords",
        "v9_has_keywords",
        "v9_n_countries",
        "v9_is_multi_country",
        "v9_has_cited_titles",
        "v9_log1p_n_cited_titles",
    ]

    # Build Paper <-> Institution <-> Author Tripartite Normalized Adjacency (df >= 2 entities)
    tri_df: Counter[str] = Counter()
    tri_rows: list[list[tuple[str, float]]] = []
    for i in range(n_all):
        ents: list[tuple[str, float]] = []
        for iid in inst_lists[i]:
            ents.append((f"INST:{iid}", 1.25))
        for aid in author_entities[i]:
            ents.append((f"AUTH:{aid}", 1.0))
        for cc in cc_lists[i]:
            ents.append((f"CC:{cc}", 0.35))
        tri_rows.append(ents)
        for k, _ in ents:
            tri_df[k] += 1

    tri_vocab = {k: idx for idx, k in enumerate(k for k, c in sorted(tri_df.items()) if c >= 2)}
    n_ent = len(tri_vocab)
    r_idx, c_idx, vals = [], [], []
    for i, ents in enumerate(tri_rows):
        for k, w in ents:
            j = tri_vocab.get(k)
            if j is not None:
                idf = 1.0 / np.sqrt(float(tri_df[k]))
                r_idx.append(i)
                c_idx.append(j)
                vals.append(w * idf)
    B = sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(n_all, max(1, n_ent)), dtype=np.float64)
    # Row-normalize P->E and E->P so S_tri = D_p^{-1} B D_e^{-1} B^T is row-stochastic on Paper nodes
    deg_p = np.asarray(B.sum(axis=1)).ravel()
    deg_e = np.asarray(B.sum(axis=0)).ravel()
    inv_dp = sparse.diags(np.where(deg_p > 0, 1.0 / np.maximum(deg_p, 1e-12), 0.0))
    inv_de = sparse.diags(np.where(deg_e > 0, 1.0 / np.maximum(deg_e, 1e-12), 0.0))
    P_pe = inv_dp @ B
    P_ep = inv_de @ B.T
    S_tri = (P_pe @ P_ep).tocsr()
    S_tri.setdiag(0.0)
    S_tri.eliminate_zeros()
    rs = np.asarray(S_tri.sum(axis=1)).ravel()
    S_tri = sparse.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ S_tri

    # Cited-Titles TF-IDF (unsupervised corpus structure, 0 labels touched) + 12-dim SVD
    vec_rt = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        max_features=int(cfg_v9.get("reftitle_max_features", 12000)),
        sublinear_tf=True,
        stop_words="english",
    )
    X_rt_tfidf = vec_rt.fit_transform(cited_titles_all)
    svd_dim = min(int(cfg_v9.get("reftitle_svd_dim", 12)), max(2, X_rt_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=svd_dim, random_state=int(s16["seed"]))
    rt_svd = svd.fit_transform(X_rt_tfidf).astype(np.float32)
    rt_svd_names = [f"v9_reftitle_svd_{d}" for d in range(rt_svd.shape[1])]

    # Keywords TF-IDF (unsupervised)
    vec_kw = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        max_features=4000,
        sublinear_tf=True,
    )
    X_kw_tfidf = vec_kw.fit_transform(keywords_all)

    # Concepts weighted sparse matrix (unsupervised)
    cpt_df = Counter(k for d in concept_dicts for k in d)
    cpt_vocab = {k: idx for idx, k in enumerate(k for k, c in sorted(cpt_df.items()) if c >= 2)}
    cr, cc_i, cv = [], [], []
    for i, d in enumerate(concept_dicts):
        for k, sc in d.items():
            j = cpt_vocab.get(k)
            if j is not None:
                cr.append(i)
                cc_i.append(j)
                cv.append(sc)
    X_cpt = sparse.csr_matrix((cv, (cr, cc_i)), shape=(n_all, max(1, len(cpt_vocab))), dtype=np.float64)

    # Also precompute fast Title+Abstract TF-IDF for L2_true parity upgrade
    tr_titles = train_df["clean_title"].fillna("").astype(str).tolist()
    te_titles = test_df["clean_title"].fillna("").astype(str).tolist()
    se_df = pd.read_parquet(Path(s16["external_enrichment_path"]))
    se_tr = _align_split_df(train_df, se_df, "train")
    se_te = _align_split_df(test_df, se_df, "test")
    abs_all = (
        [f"{t} {a}" for t, a in zip(tr_titles, se_tr["abstract"].fillna("").astype(str).tolist())]
        + [f"{t} {a}" for t, a in zip(te_titles, se_te["abstract"].fillna("").astype(str).tolist())]
    )
    vec_ta = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True, stop_words="english")
    X_ta_tfidf = vec_ta.fit_transform(abs_all)

    return {
        "n_tr": n_tr,
        "n_te": n_te,
        "n_all": n_all,
        "venues_all": venues_all,
        "inst_lists": inst_lists,
        "cc_lists": cc_lists,
        "first_insts": first_insts,
        "last_insts": last_insts,
        "first_ccs": first_ccs,
        "cited_titles_all": cited_titles_all,
        "keywords_all": keywords_all,
        "unlab_inst": unlab_inst,
        "unlab_inst_names": unlab_inst_names,
        "rt_svd": rt_svd,
        "rt_svd_names": rt_svd_names,
        "S_tri": S_tri,
        "n_tri_entities": int(n_ent),
        "X_rt_tfidf": X_rt_tfidf,
        "X_kw_tfidf": X_kw_tfidf,
        "X_cpt": X_cpt,
        "X_ta_tfidf": X_ta_tfidf,
        "author_entities": author_entities,
    }


def _compute_inst_te_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    cfg_v9: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly leak-free Institution, Inst x Venue, and Country target encodings (LOO on train_idx)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)
    inst_lists = ctx["inst_lists"]
    cc_lists = ctx["cc_lists"]
    first_insts = ctx["first_insts"]
    last_insts = ctx["last_insts"]
    venues = ctx["venues_all"]

    y_tr = y_all[train_idx]
    g_tr = _GAINS[y_tr - 1]
    w_tr = (y_tr > 1).astype(np.float64)
    prior_g = float(np.mean(g_tr))
    prior_w = float(np.mean(w_tr))
    ms = [float(x) for x in cfg_v9.get("inst_te_ms", [3.0, 10.0])]
    m_iv = float(cfg_v9.get("inst_venue_te_m", 5.0))
    m_cc = float(cfg_v9.get("country_te_m", 10.0))

    # Aggregate sums & counts strictly over train_idx
    inst_g: defaultdict[str, float] = defaultdict(float)
    inst_w: defaultdict[str, float] = defaultdict(float)
    inst_c: defaultdict[str, float] = defaultdict(float)
    iv_g: defaultdict[tuple[str, str], float] = defaultdict(float)
    iv_w: defaultdict[tuple[str, str], float] = defaultdict(float)
    iv_c: defaultdict[tuple[str, str], float] = defaultdict(float)
    cc_g: defaultdict[str, float] = defaultdict(float)
    cc_w: defaultdict[str, float] = defaultdict(float)
    cc_c: defaultdict[str, float] = defaultdict(float)

    for pos, r_i in enumerate(train_idx):
        gi, wi, vi = float(g_tr[pos]), float(w_tr[pos]), str(venues[r_i])
        for iid in inst_lists[r_i]:
            inst_g[iid] += gi
            inst_w[iid] += wi
            inst_c[iid] += 1.0
            iv_g[(iid, vi)] += gi
            iv_w[(iid, vi)] += wi
            iv_c[(iid, vi)] += 1.0
        for cc in cc_lists[r_i]:
            cc_g[cc] += gi
            cc_w[cc] += wi
            cc_c[cc] += 1.0

    tr_set = set(int(i) for i in train_idx)

    def _enc(idxs: np.ndarray, is_tr: bool) -> np.ndarray:
        out = np.zeros((len(idxs), 16), dtype=np.float32)
        m0, m1 = ms[0], ms[1]
        for k, r_i in enumerate(idxs):
            ri = int(r_i)
            sub_g = float(_GAINS[y_all[ri] - 1]) if (is_tr and ri in tr_set) else 0.0
            sub_w = float(y_all[ri] > 1) if (is_tr and ri in tr_set) else 0.0
            sub_c = 1.0 if (is_tr and ri in tr_set) else 0.0
            vi = str(venues[ri])

            def _i_te(iid: str, m: float) -> tuple[float, float]:
                if not iid or iid == "MISSING_INST":
                    return prior_g, prior_w
                c = max(0.0, inst_c[iid] - sub_c)
                sg = inst_g[iid] - sub_g
                sw = inst_w[iid] - sub_w
                return (sg + m * prior_g) / (c + m), (sw + m * prior_w) / (c + m)

            il = inst_lists[ri]
            if il:
                g0 = [_i_te(iid, m0)[0] for iid in il]
                w0 = [_i_te(iid, m0)[1] for iid in il]
                g1 = [_i_te(iid, m1)[0] for iid in il]
                w1 = [_i_te(iid, m1)[1] for iid in il]
                out[k, 0], out[k, 1] = max(g0), float(np.mean(g0))
                out[k, 2], out[k, 3] = max(w0), float(np.mean(w0))
                out[k, 4], out[k, 5] = max(g1), float(np.mean(g1))
                out[k, 6], out[k, 7] = max(w1), float(np.mean(w1))
                iv_gs, iv_ws = [], []
                for iid in il:
                    c = max(0.0, iv_c[(iid, vi)] - sub_c)
                    iv_gs.append((iv_g[(iid, vi)] - sub_g + m_iv * prior_g) / (c + m_iv))
                    iv_ws.append((iv_w[(iid, vi)] - sub_w + m_iv * prior_w) / (c + m_iv))
                out[k, 12] = float(np.mean(iv_gs))
                out[k, 13] = float(np.mean(iv_ws))
            else:
                out[k, 0:8] = [prior_g, prior_g, prior_w, prior_w, prior_g, prior_g, prior_w, prior_w]
                out[k, 12], out[k, 13] = prior_g, prior_w

            fg, fw = _i_te(first_insts[ri], m0)
            lg, lw = _i_te(last_insts[ri], m0)
            out[k, 8], out[k, 9] = fg, fw
            out[k, 10], out[k, 11] = lg, lw

            cl = cc_lists[ri]
            if cl:
                cgs, cws = [], []
                for cc in cl:
                    c = max(0.0, cc_c[cc] - sub_c)
                    cgs.append((cc_g[cc] - sub_g + m_cc * prior_g) / (c + m_cc))
                    cws.append((cc_w[cc] - sub_w + m_cc * prior_w) / (c + m_cc))
                out[k, 14] = float(np.mean(cgs))
                out[k, 15] = float(np.mean(cws))
            else:
                out[k, 14], out[k, 15] = prior_g, prior_w
        return out

    names = [
        "v9_inst_te_gain_m3_max",
        "v9_inst_te_gain_m3_mean",
        "v9_inst_te_worth_m3_max",
        "v9_inst_te_worth_m3_mean",
        "v9_inst_te_gain_m10_max",
        "v9_inst_te_gain_m10_mean",
        "v9_inst_te_worth_m10_max",
        "v9_inst_te_worth_m10_mean",
        "v9_inst_te_gain_m3_first",
        "v9_inst_te_worth_m3_first",
        "v9_inst_te_gain_m3_last",
        "v9_inst_te_worth_m3_last",
        "v9_inst_x_venue_te_gain_m5_mean",
        "v9_inst_x_venue_te_worth_m5_mean",
        "v9_country_te_gain_m10_mean",
        "v9_country_te_worth_m10_mean",
    ]
    return _enc(train_idx, True), _enc(val_idx, False), _enc(test_idx, False), names


def _run_tripartite_lp(
    S: sparse.csr_matrix,
    seed_idx: np.ndarray,
    y_seed: np.ndarray,
    *,
    steps: int = 6,
    alpha: float = 0.60,
) -> np.ndarray:
    n = S.shape[0]
    counts = np.bincount(y_seed, minlength=6)[1:6].astype(np.float64)
    prior = counts / max(1.0, float(np.sum(counts)))
    Y0 = np.tile(prior[None, :], (n, 1))
    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seed_idx] = True
    Y0[seed_idx] = 0.0
    Y0[seed_idx, y_seed - 1] = 1.0
    F = Y0.copy()
    for _ in range(steps):
        F = alpha * (S @ F) + (1.0 - alpha) * Y0
        F[seed_mask] = Y0[seed_mask]
    F = np.clip(F, 1e-6, None)
    F /= np.sum(F, axis=1, keepdims=True)
    return F


def _compute_tripartite_lp_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    cfg_v9: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Paper <-> Institution <-> Author Tripartite LP (inner-5-fold OOF on train_idx, full train_idx for val/test)."""
    S = ctx["S_tri"]
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)
    steps = int(cfg_v9.get("tripartite_lp_steps", 6))
    alpha = float(cfg_v9.get("tripartite_lp_alpha", 0.60))

    def _to_feats(P: np.ndarray) -> np.ndarray:
        return np.column_stack([P, P @ _GAINS, 1.0 - P[:, 0]]).astype(np.float32)

    F_full = _run_tripartite_lp(S, train_idx, y_all[train_idx], steps=steps, alpha=alpha)
    X_va = _to_feats(F_full[val_idx])
    X_te = _to_feats(F_full[test_idx])

    X_tr = np.zeros((len(train_idx), 7), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for itr, iva in skf.split(train_idx, y_all[train_idx]):
        F_in = _run_tripartite_lp(S, train_idx[itr], y_all[train_idx[itr]], steps=steps, alpha=alpha)
        X_tr[iva] = _to_feats(F_in[train_idx[iva]])

    names = [f"v9_tri_lp_p{c}" for c in range(1, 6)] + ["v9_tri_lp_gain", "v9_tri_lp_worth"]
    return X_tr, X_va, X_te, names


def _fit_sparse_oof_models(
    X_sp: sparse.csr_matrix,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y_all: np.ndarray,
    *,
    prefix: str,
    ridge_alpha: float,
    logreg_C: float,
    include_ord_and_cos: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly leak-free inner-5-fold OOF linear/cosine models on a sparse matrix."""

    def _fit_predict(tr_i: np.ndarray, ev_list: list[np.ndarray]) -> list[np.ndarray]:
        Xtr = X_sp[tr_i]
        ytr = y_all[tr_i]
        gtr = _GAINS[ytr - 1]
        wtr = (ytr > 1).astype(np.int64)
        rg = Ridge(alpha=ridge_alpha, random_state=seed)
        rg.fit(Xtr, gtr)
        lr = LogisticRegression(C=logreg_C, max_iter=400, random_state=seed)
        lr.fit(Xtr, wtr)

        ord_clfs: list[LogisticRegression] = []
        nb_w = None
        nb_b = 0.0
        c_l5 = c_l45 = c_l1 = None
        if include_ord_and_cos:
            for th in (1, 2, 3, 4):
                c_th = LogisticRegression(C=logreg_C, max_iter=400, random_state=seed + th)
                c_th.fit(Xtr, (ytr > th).astype(np.int64))
                ord_clfs.append(c_th)
            # NBSVM log-count ratio
            pos_sum = np.asarray(Xtr[wtr == 1].sum(axis=0)).ravel() + 1.0
            neg_sum = np.asarray(Xtr[wtr == 0].sum(axis=0)).ravel() + 1.0
            r_vec = np.log((pos_sum / pos_sum.sum()) / (neg_sum / neg_sum.sum()))
            Xtr_nb = Xtr.multiply(r_vec)
            lr_nb = LogisticRegression(C=logreg_C, max_iter=400, random_state=seed + 19)
            lr_nb.fit(Xtr_nb, wtr)
            nb_w = (r_vec, lr_nb)
            # Class prototype cosine differences
            def _proto(mask: np.ndarray) -> np.ndarray:
                if not np.any(mask):
                    return np.zeros(Xtr.shape[1], dtype=np.float64)
                v = np.asarray(Xtr[mask].mean(axis=0)).ravel()
                nm = float(np.linalg.norm(v))
                return v / max(nm, 1e-12)
            c_l5 = _proto(ytr == 5)
            c_l45 = _proto(ytr >= 4)
            c_l1 = _proto(ytr == 1)

        outs: list[np.ndarray] = []
        for ev_i in ev_list:
            Xev = X_sp[ev_i]
            cols = [rg.predict(Xev), lr.predict_proba(Xev)[:, 1]]
            if include_ord_and_cos:
                pgt = np.column_stack([c.predict_proba(Xev)[:, 1] for c in ord_clfs])
                ord_mu = 0.25 * np.sum(pgt, axis=1)
                r_vec, lr_nb = nb_w  # type: ignore[misc]
                nb_p = lr_nb.predict_proba(Xev.multiply(r_vec))[:, 1]
                cos_l5_l1 = np.asarray(Xev @ (c_l5 - c_l1)).ravel()
                cos_l45_l1 = np.asarray(Xev @ (c_l45 - c_l1)).ravel()
                cols.extend([ord_mu, nb_p, cos_l5_l1, cos_l45_l1])
            outs.append(np.column_stack(cols).astype(np.float32))
        return outs

    X_va, X_te = _fit_predict(train_idx, [val_idx, test_idx])
    n_cols = X_va.shape[1]
    X_tr = np.zeros((len(train_idx), n_cols), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for itr, iva in skf.split(train_idx, y_all[train_idx]):
        [p_in] = _fit_predict(train_idx[itr], [train_idx[iva]])
        X_tr[iva] = p_in

    names = [f"{prefix}_ridge_gain", f"{prefix}_logreg_worth"]
    if include_ord_and_cos:
        names.extend(
            [
                f"{prefix}_ord_mu",
                f"{prefix}_nbsvm_worth",
                f"{prefix}_cos_L5_minus_L1",
                f"{prefix}_cos_L45_minus_L1",
            ]
        )
    return X_tr, X_va, X_te, names


def compute_dm_v9_new_blocks_for_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    cfg_v9: dict[str, Any],
    *,
    include_ta_text_oof: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, list[str]]]:
    """Compute all Session 16 DM v9 feature blocks strictly for one fold (0 leakage)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)

    # Unlabeled blocks
    u_tr, u_va, u_te = ctx["unlab_inst"][train_idx], ctx["unlab_inst"][val_idx], ctx["unlab_inst"][test_idx]
    s_tr, s_va, s_te = ctx["rt_svd"][train_idx], ctx["rt_svd"][val_idx], ctx["rt_svd"][test_idx]

    # Block 1: Institution/Lab TE + Tripartite LP + Concepts
    ite_tr, ite_va, ite_te, ite_names = _compute_inst_te_fold(ctx, train_idx, val_idx, y_all, cfg_v9)
    lp_tr, lp_va, lp_te, lp_names = _compute_tripartite_lp_fold(ctx, train_idx, val_idx, y_all, cfg_v9, seed=seed)
    cp_tr, cp_va, cp_te, cp_names = _fit_sparse_oof_models(
        ctx["X_cpt"],
        train_idx,
        val_idx,
        test_idx,
        y_all,
        prefix="v9_oof_concept",
        ridge_alpha=float(cfg_v9.get("concept_ridge_alpha", 12.0)),
        logreg_C=float(cfg_v9.get("concept_logreg_C", 0.60)),
        include_ord_and_cos=False,
        seed=seed + 31,
    )

    # Block 2: Cited-Reference-Titles & Keywords OOF
    rt_tr, rt_va, rt_te, rt_names = _fit_sparse_oof_models(
        ctx["X_rt_tfidf"],
        train_idx,
        val_idx,
        test_idx,
        y_all,
        prefix="v9_oof_reftitle",
        ridge_alpha=float(cfg_v9.get("reftitle_ridge_alpha", 12.0)),
        logreg_C=float(cfg_v9.get("reftitle_logreg_C", 0.60)),
        include_ord_and_cos=True,
        seed=seed + 73,
    )
    kw_tr, kw_va, kw_te, kw_names = _fit_sparse_oof_models(
        ctx["X_kw_tfidf"],
        train_idx,
        val_idx,
        test_idx,
        y_all,
        prefix="v9_oof_kw",
        ridge_alpha=float(cfg_v9.get("kw_ridge_alpha", 15.0)),
        logreg_C=float(cfg_v9.get("kw_logreg_C", 0.50)),
        include_ord_and_cos=False,
        seed=seed + 109,
    )

    tr_parts = [u_tr, ite_tr, lp_tr, cp_tr, s_tr, rt_tr, kw_tr]
    va_parts = [u_va, ite_va, lp_va, cp_va, s_va, rt_va, kw_va]
    te_parts = [u_te, ite_te, lp_te, cp_te, s_te, rt_te, kw_te]

    b1_cols = list(ctx["unlab_inst_names"]) + ite_names + lp_names + cp_names
    b2_cols = list(ctx["rt_svd_names"]) + rt_names + kw_names
    all_names = b1_cols + b2_cols
    groups = {
        "block1_institutions_tripartite": list(ctx["unlab_inst_names"][:12]) + ite_names + lp_names,
        "block2_reftitles_keywords": list(ctx["unlab_inst_names"][12:]) + b2_cols,
        "block3_fwci_concepts": ["v9_fwci_log1p", "v9_cit_norm_pctl", "v9_is_top10pct_cit", "v9_is_top1pct_cit"] + cp_names + kw_names,
    }

    if include_ta_text_oof:
        ta_tr, ta_va, ta_te, ta_names = _fit_sparse_oof_models(
            ctx["X_ta_tfidf"],
            train_idx,
            val_idx,
            test_idx,
            y_all,
            prefix="v9_oof_title_abs",
            ridge_alpha=10.0,
            logreg_C=0.60,
            include_ord_and_cos=True,
            seed=seed + 151,
        )
        tr_parts.append(ta_tr)
        va_parts.append(ta_va)
        te_parts.append(ta_te)
        all_names = all_names + ta_names

    return (
        np.hstack(tr_parts).astype(np.float32),
        np.hstack(va_parts).astype(np.float32),
        np.hstack(te_parts).astype(np.float32),
        all_names,
        groups,
    )


def _select_base_keep_indices(v8_npz: Any, max_base_cols: int) -> tuple[np.ndarray, list[str]]:
    """Select up to max_base_cols non-constant columns from dm_v8 (prioritizing all v8_* and highest-variance cols)."""
    fn = [str(x) for x in v8_npz["feature_names"]]
    X0 = v8_npz["X_tr_0"]
    stds = np.nanstd(np.nan_to_num(X0, nan=0.0), axis=0)
    non_const = [i for i, s in enumerate(stds) if float(s) > 1e-8]
    if len(non_const) <= max_base_cols:
        return np.asarray(non_const, dtype=np.int64), [fn[i] for i in non_const]

    # Always keep all v8_* and oof_* columns first, then drop lowest-signal redundant svd/static cols
    must_keep = [i for i in non_const if fn[i].startswith(("v8_", "oof_", "dv_", "cit_", "is_"))]
    rest = [i for i in non_const if i not in set(must_keep)]
    # Sort rest deterministically: prefer non-svd or lower svd index
    rest.sort(key=lambda i: (1 if "_svd_" in fn[i] else 0, i))
    chosen = sorted(must_keep[:max_base_cols] + rest[: max(0, max_base_cols - len(must_keep))])[:max_base_cols]
    return np.asarray(chosen, dtype=np.int64), [fn[i] for i in chosen]


def _standalone_block_oof_auc(X_oof: np.ndarray, y_ge: np.ndarray, seed: int = 42) -> float:
    """5-fold Ridge/LogReg OOF AUC on a feature block."""
    X_clean = np.nan_to_num(X_oof, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    mu = np.mean(X_clean, axis=0)
    sd = np.std(X_clean, axis=0) + 1e-8
    Xz = np.clip((X_clean - mu) / sd, -6.0, 6.0)
    yb = (y_ge >= 4).astype(np.int64)
    oof = np.zeros(len(y_ge), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, va in skf.split(Xz, yb):
        clf = LogisticRegression(C=0.25, max_iter=400, random_state=seed)
        clf.fit(Xz[tr], yb[tr])
        oof[va] = clf.predict_proba(Xz[va])[:, 1]
    return float(roc_auc_score(yb, oof))


def build_or_load_dm_v9_caches(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load Session 16 DM v9 caches (L1, L2_legacy, L2_true) and zero-leakage audit."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s16 = load_session16_dm_settings(active_cfg, config_path=config_path)
    s16_dir = Path(s16["artifacts_s16_dir"])
    s16_dir.mkdir(parents=True, exist_ok=True)
    audit_p = s16_dir / "dm_v9_feature_audit.json"
    p_l1 = s16_dir / "dm_v9_features_l1.npz"
    p_l2l = s16_dir / "dm_v9_features_l2_legacy.npz"
    p_l2t = s16_dir / "dm_v9_features_l2_true.npz"

    if (not force_rebuild) and audit_p.exists() and p_l1.exists() and p_l2l.exists() and p_l2t.exists():
        _LOGGER.info("Loaded cached Session 16 DM v9 feature matrices from %s", s16_dir)
        return json.loads(audit_p.read_text(encoding="utf-8"))

    s1_dir = Path(s16["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s16["id_threshold"])
    ge_mask = ids_all >= id_thresh
    y_ge = y_all[ge_mask]
    cfg_v9 = dict(s16["dm_v9_features"])
    max_total_cols = int(cfg_v9.get("max_total_cols", 315))
    seed = int(s16["seed"])

    with resource_monitor("s16_wp1_fetch_openalex_v4", _LOGGER):
        v4_df, v4_audit = fetch_or_load_deep_scholarly_v4(train_df, test_df, s16, force_refetch=False)

    with resource_monitor("s16_wp1_build_dm_v9_context", _LOGGER):
        ctx = build_dm_v9_context(train_df, test_df, v4_df, s16)

    # Extended cat & text arrays for CatBoost v9
    s15_dir = Path(s16["artifacts_s15_dir"])
    v8_l1 = np.load(s15_dir / "dm_v8_features_l1.npz", allow_pickle=True)
    v8_l2l = np.load(s15_dir / "dm_v8_features_l2_legacy.npz", allow_pickle=True)
    v8_l2t = np.load(s15_dir / "dm_v8_features_l2_true.npz", allow_pickle=True)

    n_tr, n_te = len(train_df), len(test_df)
    base_cat_names = [str(x) for x in v8_l1["cat_feature_names"]]
    new_cat_names = ["first_inst_cat", "last_inst_cat", "country_cat"]
    cat_names = base_cat_names + new_cat_names
    cat_tr = np.column_stack(
        [
            v8_l1["cat_tr"],
            np.array(ctx["first_insts"][:n_tr], dtype=object),
            np.array(ctx["last_insts"][:n_tr], dtype=object),
            np.array(ctx["first_ccs"][:n_tr], dtype=object),
        ]
    )
    cat_te = np.column_stack(
        [
            v8_l1["cat_te"],
            np.array(ctx["first_insts"][n_tr:], dtype=object),
            np.array(ctx["last_insts"][n_tr:], dtype=object),
            np.array(ctx["first_ccs"][n_tr:], dtype=object),
        ]
    )

    text_names = ["clean_title", "cited_titles_top_text", "paper_keywords", "author_career_topics_summary"]
    v8_t_names = [str(x) for x in v8_l1["text_feature_names"]]
    idx_title = v8_t_names.index("clean_title") if "clean_title" in v8_t_names else 0
    idx_auth_top = v8_t_names.index("author_career_topics_summary") if "author_career_topics_summary" in v8_t_names else 1
    text_tr = np.column_stack(
        [
            v8_l1["text_tr"][:, idx_title],
            np.array([s[:1200] for s in ctx["cited_titles_all"][:n_tr]], dtype=object),
            np.array(ctx["keywords_all"][:n_tr], dtype=object),
            v8_l1["text_tr"][:, idx_auth_top],
        ]
    )
    text_te = np.column_stack(
        [
            v8_l1["text_te"][:, idx_title],
            np.array([s[:1200] for s in ctx["cited_titles_all"][n_tr:]], dtype=object),
            np.array(ctx["keywords_all"][n_tr:], dtype=object),
            v8_l1["text_te"][:, idx_auth_top],
        ]
    )

    # Label perturbation zero-leakage check on fold 0
    tr0 = v8_l1["train_idx_0"].astype(np.int64)
    va0 = v8_l1["val_idx_0"].astype(np.int64)
    _, va_orig, te_orig, new_names_ref, block_groups = compute_dm_v9_new_blocks_for_fold(
        ctx, tr0, va0, y_all, cfg_v9, include_ta_text_oof=False, seed=seed
    )
    y_pert = y_all.copy()
    y_pert[va0] = 6 - y_pert[va0]
    _, va_pert, te_pert, _, _ = compute_dm_v9_new_blocks_for_fold(
        ctx, tr0, va0, y_pert, cfg_v9, include_ta_text_oof=False, seed=seed
    )
    leak_va = float(np.max(np.abs(np.nan_to_num(va_orig, nan=0.0) - np.nan_to_num(va_pert, nan=0.0))))
    leak_te = float(np.max(np.abs(np.nan_to_num(te_orig, nan=0.0) - np.nan_to_num(te_pert, nan=0.0))))
    if leak_va != 0.0 or leak_te != 0.0:
        raise RuntimeError(f"DM v9 zero-leakage check FAILED: va={leak_va}, te={leak_te}")

    n_new_std = len(new_names_ref)
    max_base_for_std = max_total_cols - n_new_std

    def _build_layer(
        v8_src: Any,
        layer_name: str,
        out_path: Path,
        *,
        include_ta_oof: bool = False,
    ) -> tuple[np.ndarray, list[str], int]:
        n_folds = int(np.asarray(v8_src["n_folds"]).ravel()[0])
        g2ge = v8_src["global_to_ge"].astype(np.int64)
        n_ge = int(np.sum(g2ge >= 0))
        extra_cnt = 6 if include_ta_oof else 0
        keep_idx, base_names = _select_base_keep_indices(v8_src, max_total_cols - n_new_std - extra_cnt)

        save_dict: dict[str, Any] = {
            "layer": np.array([layer_name]),
            "n_folds": np.array([n_folds], dtype=np.int64),
            "cat_feature_names": np.array(cat_names, dtype=object),
            "text_feature_names": np.array(text_names, dtype=object),
            "cat_tr": cat_tr,
            "cat_te": cat_te,
            "text_tr": text_tr,
            "text_te": text_te,
            "ids_all": ids_all,
            "y_all": y_all,
            "global_to_ge": g2ge,
        }
        oof_new_sum = np.zeros((n_ge, n_new_std + extra_cnt), dtype=np.float64)
        oof_new_cnt = np.zeros(n_ge, dtype=np.float64)
        final_new_names: list[str] = []

        for fi in range(n_folds):
            tr_i = v8_src[f"train_idx_{fi}"].astype(np.int64)
            va_i = v8_src[f"val_idx_{fi}"].astype(np.int64)
            n_tr_f, n_va_f, n_te_f, n_names, _ = compute_dm_v9_new_blocks_for_fold(
                ctx, tr_i, va_i, y_all, cfg_v9, include_ta_text_oof=include_ta_oof, seed=seed + 17 * fi
            )
            final_new_names = n_names
            Xtr_b = v8_src[f"X_tr_{fi}"][:, keep_idx].astype(np.float32)
            Xva_b = v8_src[f"X_va_{fi}"][:, keep_idx].astype(np.float32)
            Xte_b = v8_src[f"X_te_{fi}"][:, keep_idx].astype(np.float32)

            save_dict[f"train_idx_{fi}"] = tr_i
            save_dict[f"val_idx_{fi}"] = va_i
            save_dict[f"X_tr_{fi}"] = np.hstack([Xtr_b, n_tr_f]).astype(np.float32)
            save_dict[f"X_va_{fi}"] = np.hstack([Xva_b, n_va_f]).astype(np.float32)
            save_dict[f"X_te_{fi}"] = np.hstack([Xte_b, n_te_f]).astype(np.float32)
            if f"repeat_idx_{fi}" in v8_src:
                save_dict[f"repeat_idx_{fi}"] = v8_src[f"repeat_idx_{fi}"]
            if f"fold_idx_{fi}" in v8_src:
                save_dict[f"fold_idx_{fi}"] = v8_src[f"fold_idx_{fi}"]

            va_ge = g2ge[va_i]
            oof_new_sum[va_ge] += np.nan_to_num(n_va_f, nan=0.0)
            oof_new_cnt[va_ge] += 1.0

        all_feat_names = base_names + final_new_names
        # Guarantee zero Block A / LLM leakage columns
        for fn_c in all_feat_names:
            fl = fn_c.lower()
            if fl.startswith(("s2_", "llm_", "ft_")) or "block_a" in fl:
                raise RuntimeError(f"Forbidden Block A/LLM column detected in pure DM v9: {fn_c}")
        save_dict["feature_names"] = np.array(all_feat_names, dtype=object)
        np.savez_compressed(out_path, **save_dict)
        oof_new_avg = oof_new_sum / np.maximum(oof_new_cnt[:, None], 1.0)
        return oof_new_avg, final_new_names, len(all_feat_names)

    with resource_monitor("s16_wp1_assemble_3_layers", _LOGGER):
        oof_new_l1, new_names_l1, n_cols_l1 = _build_layer(v8_l1, "l1", p_l1, include_ta_oof=False)
        _, _, n_cols_l2l = _build_layer(v8_l2l, "l2_legacy", p_l2l, include_ta_oof=False)
        oof_new_l2t, new_names_l2t, n_cols_l2t = _build_layer(v8_l2t, "l2_true_author_group", p_l2t, include_ta_oof=True)

    # Compute Standalone OOF AUCs on BOTH L1 and L2_true_author_group
    name_to_idx_l1 = {n: i for i, n in enumerate(new_names_l1)}
    name_to_idx_l2t = {n: i for i, n in enumerate(new_names_l2t)}
    standalone_l1: dict[str, float] = {}
    standalone_l2t: dict[str, float] = {}
    for g_name, g_cols in block_groups.items():
        idx1 = [name_to_idx_l1[c] for c in g_cols if c in name_to_idx_l1]
        idx2 = [name_to_idx_l2t[c] for c in g_cols if c in name_to_idx_l2t]
        standalone_l1[g_name] = round(_standalone_block_oof_auc(oof_new_l1[:, idx1], y_ge, seed=seed), 5)
        standalone_l2t[g_name] = round(_standalone_block_oof_auc(oof_new_l2t[:, idx2], y_ge, seed=seed), 5)
    standalone_l1["all_new_dm_v9_blocks"] = round(_standalone_block_oof_auc(oof_new_l1, y_ge, seed=seed), 5)
    standalone_l2t["all_new_dm_v9_blocks"] = round(_standalone_block_oof_auc(oof_new_l2t[:, : len(new_names_l1)], y_ge, seed=seed), 5)

    # Top-15 univariate AUCs on L1 and L2_true
    yb = (y_ge >= 4).astype(np.int64)
    uni_l1 = []
    for i, c in enumerate(new_names_l1):
        v = np.nan_to_num(oof_new_l1[:, i], nan=0.0)
        if np.std(v) > 1e-12:
            a = float(roc_auc_score(yb, v))
            uni_l1.append((c, round(max(a, 1.0 - a), 5)))
    uni_l1.sort(key=lambda t: -t[1])

    uni_l2t = []
    for i, c in enumerate(new_names_l1):
        v = np.nan_to_num(oof_new_l2t[:, i], nan=0.0)
        if np.std(v) > 1e-12:
            a = float(roc_auc_score(yb, v))
            uni_l2t.append((c, round(max(a, 1.0 - a), 5)))
    uni_l2t.sort(key=lambda t: -t[1])

    audit_payload = {
        "session": "session16_dm_v9",
        "n_l1_total_cols": int(n_cols_l1),
        "n_l2_legacy_total_cols": int(n_cols_l2l),
        "n_l2_true_total_cols": int(n_cols_l2t),
        "n_new_dm_v9_cols": int(len(new_names_l1)),
        "zero_block_a_cols": True,
        "zero_leakage_label_perturbation_max_diff_va": leak_va,
        "zero_leakage_label_perturbation_max_diff_te": leak_te,
        "n_tripartite_entities_df2": int(ctx["n_tri_entities"]),
        "openalex_v4_audit": v4_audit,
        "block_standalone_oof_auc_l1": standalone_l1,
        "block_standalone_oof_auc_l2_true": standalone_l2t,
        "top15_univariate_aucs_l1": uni_l1[:15],
        "top15_univariate_aucs_l2_true": uni_l2t[:15],
    }
    audit_p.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    _LOGGER.info(
        "DM v9 built cleanly: L1=%d cols, L2_true=%d cols | Standalone L1=%s | L2_true=%s",
        n_cols_l1,
        n_cols_l2t,
        standalone_l1,
        standalone_l2t,
    )
    return audit_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Session 16 WP1: OpenAlex v4 & DM v9 Feature Builder.")
    parser.add_argument("--config", type=str, default="configs/session16_dm.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    out = build_or_load_dm_v9_caches(config_path=args.config, force_rebuild=args.force_rebuild)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

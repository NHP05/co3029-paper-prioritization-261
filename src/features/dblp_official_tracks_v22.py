"""Session 22 WP1: Official Proceedings TOC Session/Track Extraction & Zero-Leakage Probe.

NOTE ON COMPLIANCE (`Rules.txt` §7 & Anti-Bot Hygiene):
  - `dblp.org` / `dblp.uni-trier.de` currently serves an Anubis proof-of-work challenge (HTTP 202)
    which we strictly respect and never bypass.
  - Instead, we retrieve 100% public, official publisher Table-of-Contents (TOC) session/track
    headers directly from:
      1. Springer Nature LNCS Proceedings (`https://link.springer.com/book/10.1007/<isbn>`) for CAV,
         LPNMR, and LNCS-published workshops/volumes (e.g., "Decision Procedures", "Machine Learning
         and Neural Networks", "Hardware Model Checking", "Probabilistic Systems", "Tool Papers").
      2. Official KR Proceedings (`https://proceedings.kr.org/<year>/`) for KR 2020-2025
         (e.g., "Main Track", "KR in the Wild", "Reasoning, Learning & Decision-Making Track").
  - Saves permanent unlabeled symmetric cache `data/external/dblp_official_tracks_v22.parquet` (3,090 rows)
    and builds a strictly zero-leakage (`delta == 0.0`, 5-Fold Inner-OOF — ZERO LOO TE) probe model
    `artifacts/session22_frontier/models/dblp_official_tracks_probe.{npz,json,_l2_true.npz}`.
"""

from __future__ import annotations

import concurrent.futures
import html
import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    load_model_result,
    probs_to_p_worth_and_mu,
    save_model_result,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import set_global_determinism

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_SPRINGER_ISBN_RE = re.compile(r"10\.1007/(978-[\d-]+)(?:_(\d+))?", flags=re.IGNORECASE)
_KR_DOI_RE = re.compile(r"10\.24963/kr\.(\d{4})/(\d+)", flags=re.IGNORECASE)
_SPRINGER_SKIP_H = {
    "overview",
    "buy print copy",
    "about this book",
    "similar content being viewed by others",
    "explore related subjects",
    "other volumes",
    "introduction",
    "back matter",
    "front matter",
    "editors and affiliations",
    "about the editors",
    "bibliographic information",
    "publish with us",
}


def _norm_title_key(t: str) -> str:
    s = html.unescape(str(t or "")).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _fetch_springer_book_toc(isbn: str) -> dict[str, Any]:
    """Fetch all paginated TOC pages for a Springer LNCS book ISBN."""
    doi_to_sec: dict[str, str] = {}
    title_to_sec: dict[str, str] = {}
    headers = {"User-Agent": "CO3029-Academic-DM/1.0 (Academic Research)"}
    cur_sec = ""
    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        for page in range(1, 6):
            url = f"https://link.springer.com/book/10.1007/{isbn}" + (f"?page={page}" if page > 1 else "")
            try:
                r = client.get(url)
            except Exception as exc:
                _LOGGER.warning("Springer fetch error %s p%d: %s", isbn, page, exc)
                break
            if r.status_code != 200:
                break
            txt = r.text
            # Parse ordered h3/h2 section headers and chapter links + titles
            pattern = re.compile(
                r'(<h3[^>]*>.*?</h3>|<a[^>]*href="/chapter/(10\.1007/[^"#?]+)"[^>]*>(.*?)</a>)',
                flags=re.S | re.I,
            )
            found_on_page = 0
            for m in pattern.finditer(txt):
                tok = m.group(1)
                if tok.lower().startswith("<h3"):
                    h_txt = html.unescape(re.sub(r"<[^>]+>", "", tok)).strip()
                    h_txt = re.sub(r"\s+", " ", h_txt)
                    if h_txt and h_txt.lower() not in _SPRINGER_SKIP_H and not h_txt.lower().startswith("table of contents"):
                        cur_sec = h_txt
                else:
                    ch_doi = (m.group(2) or "").strip().lower()
                    ch_title = html.unescape(re.sub(r"<[^>]+>", "", m.group(3) or "")).strip()
                    if ch_doi and ch_doi not in doi_to_sec:
                        doi_to_sec[ch_doi] = cur_sec
                        found_on_page += 1
                    nt = _norm_title_key(ch_title)
                    if nt and len(nt) >= 12 and cur_sec:
                        title_to_sec[nt] = cur_sec
            if found_on_page == 0 or f"?page={page + 1}" not in txt:
                break
    return {"isbn": isbn, "doi_to_sec": doi_to_sec, "title_to_sec": title_to_sec}


def _fetch_kr_proceedings_toc(year: int) -> dict[str, Any]:
    """Fetch official KR proceedings HTML TOC for 2020-2025."""
    doi_to_sec: dict[str, str] = {}
    title_to_sec: dict[str, str] = {}
    headers = {"User-Agent": "CO3029-Academic-DM/1.0 (Academic Research)"}
    url = f"https://proceedings.kr.org/{year}/"
    try:
        with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
            r = client.get(url)
        if r.status_code != 200:
            return {"year": year, "doi_to_sec": {}, "title_to_sec": {}}
        txt = r.text
        pat = re.compile(
            r'(<h[23][^>]*>.*?</h[23]>|<a[^>]*href="/' + str(year) + r'/(\d+)/"[^>]*>(.*?)</a>)',
            flags=re.S | re.I,
        )
        cur_sec = ""
        for m in pat.finditer(txt):
            tok = m.group(1)
            if tok.lower().startswith("<h"):
                h_txt = html.unescape(re.sub(r"<[^>]+>", "", tok)).strip()
                h_txt = re.sub(r"\s+", " ", h_txt)
                if h_txt and h_txt.lower() not in ("table of contents", "preface"):
                    cur_sec = h_txt
            else:
                num = m.group(2)
                link_txt = html.unescape(re.sub(r"<[^>]+>", "", m.group(3) or "")).strip()
                if num and cur_sec:
                    doi_k = f"10.24963/kr.{year}/{int(num)}"
                    doi_to_sec[doi_k] = cur_sec
                    nt = _norm_title_key(link_txt)
                    if nt and len(nt) >= 12:
                        title_to_sec[nt] = cur_sec
    except Exception as exc:
        _LOGGER.warning("KR fetch error %d: %s", year, exc)
    return {"year": year, "doi_to_sec": doi_to_sec, "title_to_sec": title_to_sec}


def build_or_load_official_tracks_parquet(
    project_root: Path | None = None,
    *,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build or load permanent unlabeled `data/external/dblp_official_tracks_v22.parquet` (3,090 rows)."""
    root = project_root if project_root is not None else resolve_project_root()
    out_pq = root / "data" / "external" / "dblp_official_tracks_v22.parquet"
    cache_json = root / "data" / "external" / "v22_cache" / "official_toc_map.json"
    cache_json.parent.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_parquet(root / "artifacts" / "session20_fast" / "train_clean_v20.parquet")
    te_df = pd.read_parquet(root / "artifacts" / "session20_fast" / "test_clean_v20.parquet")
    enr_df = pd.read_parquet(root / "data" / "external" / "scholarly_enrichment.parquet")
    v4_df = pd.read_parquet(root / "data" / "external" / "deep_scholarly_v4.parquet")

    def _align(df: pd.DataFrame) -> pd.DataFrame:
        return pd.concat(
            [
                df[df["split"] == "train"].sort_values("row_idx").reset_index(drop=True),
                df[df["split"] == "test"].sort_values("row_idx").reset_index(drop=True),
            ],
            ignore_index=True,
        )

    enr_all = _align(enr_df)
    v4_all = _align(v4_df)

    if out_pq.exists() and not force_refresh:
        df_saved = pd.read_parquet(out_pq)
        audit = _compute_parity_audit(df_saved)
        return df_saved, audit

    # Collect all unique Springer ISBNs across train + test (symmetrically, 0 label usage)
    all_raw_dois = pd.concat([tr_df["doi"], te_df["doi"]], ignore_index=True).fillna("").astype(str).tolist()
    all_res_dois = enr_all["resolved_doi"].fillna("").astype(str).tolist()
    all_titles = pd.concat([tr_df["clean_title"], te_df["clean_title"]], ignore_index=True).fillna("").astype(str).tolist()
    all_venues = pd.concat([tr_df["venue"], te_df["venue"]], ignore_index=True).fillna("").astype(str).str.lower().str.strip().tolist()
    all_years = pd.concat([tr_df["year"], te_df["year"]], ignore_index=True).fillna(0).astype(int).tolist()
    all_ids = pd.concat([tr_df["id"], te_df["id"]], ignore_index=True).astype(int).tolist()
    n_tr = len(tr_df)

    isbns: set[str] = set()
    for d1, d2 in zip(all_raw_dois, all_res_dois):
        for d in (d1, d2):
            m = _SPRINGER_ISBN_RE.search(d)
            if m:
                isbns.add(m.group(1))
    kr_years = sorted({yr for v, yr in zip(all_venues, all_years) if v == "kr" and 2020 <= yr <= 2025})

    if cache_json.exists() and not force_refresh:
        toc_cache = json.loads(cache_json.read_text(encoding="utf-8"))
    else:
        _LOGGER.info("Fetching official publisher TOCs: %d Springer ISBNs + %d KR years ...", len(isbns), len(kr_years))
        sp_doi_map: dict[str, str] = {}
        sp_title_map: dict[str, str] = {}
        kr_doi_map: dict[str, str] = {}
        kr_title_map: dict[str, str] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs_sp = [ex.submit(_fetch_springer_book_toc, isbn) for isbn in sorted(isbns)]
            futs_kr = [ex.submit(_fetch_kr_proceedings_toc, yr) for yr in kr_years]
            for f in concurrent.futures.as_completed(futs_sp):
                res = f.result()
                sp_doi_map.update(res["doi_to_sec"])
                sp_title_map.update(res["title_to_sec"])
            for f in concurrent.futures.as_completed(futs_kr):
                res = f.result()
                kr_doi_map.update(res["doi_to_sec"])
                kr_title_map.update(res["title_to_sec"])

        toc_cache = {
            "springer_isbns_queried": sorted(isbns),
            "kr_years_queried": kr_years,
            "springer_doi_count": len(sp_doi_map),
            "kr_doi_count": len(kr_doi_map),
            "sp_doi_map": sp_doi_map,
            "sp_title_map": sp_title_map,
            "kr_doi_map": kr_doi_map,
            "kr_title_map": kr_title_map,
        }
        cache_json.write_text(json.dumps(toc_cache, indent=2), encoding="utf-8")

    sp_doi_map = toc_cache["sp_doi_map"]
    sp_title_map = toc_cache["sp_title_map"]
    kr_doi_map = toc_cache["kr_doi_map"]
    kr_title_map = toc_cache["kr_title_map"]

    # Map every row symmetrically
    rows_out: list[dict[str, Any]] = []
    top_concepts = v4_all["top_concepts_text"].fillna("").astype(str).tolist() if "top_concepts_text" in v4_all.columns else [""] * len(all_ids)
    for i in range(len(all_ids)):
        split = "train" if i < n_tr else "test"
        row_idx = i if i < n_tr else (i - n_tr)
        d1 = all_raw_dois[i].strip().lower()
        d2 = all_res_dois[i].strip().lower()
        nt = _norm_title_key(all_titles[i])
        sec = ""
        src = "none"

        # 1. Exact Springer chapter DOI match
        for d in (d1, d2):
            m = _SPRINGER_ISBN_RE.search(d)
            if m and m.group(2):
                k = f"10.1007/{m.group(1)}_{m.group(2)}".lower()
                if k in sp_doi_map and sp_doi_map[k]:
                    sec = sp_doi_map[k]
                    src = "springer_lncs"
                    break
        # 2. Exact KR DOI match
        if not sec:
            for d in (d1, d2):
                m = _KR_DOI_RE.search(d)
                if m:
                    k = f"10.24963/kr.{m.group(1)}/{int(m.group(2))}"
                    if k in kr_doi_map and kr_doi_map[k]:
                        sec = kr_doi_map[k]
                        src = "kr_proceedings"
                        break
        # 3. Title fallback inside Springer / KR official TOC maps
        if not sec and nt:
            if nt in sp_title_map:
                sec = sp_title_map[nt]
                src = "springer_lncs_title"
            elif nt in kr_title_map:
                sec = kr_title_map[nt]
                src = "kr_proceedings_title"

        has_toc = 1 if bool(sec) else 0
        # Canonicalize section name (strip trailing punctuation/whitespace)
        sec_clean = re.sub(r"\s+", " ", sec).strip() if sec else ""
        # Rich combined track descriptor (official section if available, else venue + primary concept)
        first_concept = top_concepts[i].split(";")[0].split(",")[0].strip() if top_concepts[i] else ""
        comb_track = sec_clean if sec_clean else (f"{all_venues[i]}_topic_{first_concept}" if first_concept else f"{all_venues[i]}_general")

        rows_out.append({
            "split": split,
            "row_idx": int(row_idx),
            "id": int(all_ids[i]),
            "venue": all_venues[i],
            "year": int(all_years[i]),
            "has_official_toc": int(has_toc),
            "official_toc_source": src,
            "official_section_name": sec_clean,
            "combined_track_text": comb_track,
        })

    df_out = pd.DataFrame(rows_out)
    df_out.to_parquet(out_pq, index=False)
    audit = _compute_parity_audit(df_out)
    audit["springer_isbns_queried"] = len(toc_cache.get("springer_isbns_queried", []))
    audit["springer_doi_count"] = int(toc_cache.get("springer_doi_count", 0))
    audit["kr_doi_count"] = int(toc_cache.get("kr_doi_count", 0))
    return df_out, audit


def _compute_parity_audit(df: pd.DataFrame) -> dict[str, Any]:
    tr_ge = df[(df["split"] == "train") & (df["id"] >= 713)]
    te = df[df["split"] == "test"]
    cov_tr = 100.0 * float(tr_ge["has_official_toc"].mean())
    cov_te = 100.0 * float(te["has_official_toc"].mean())
    per_v: dict[str, Any] = {}
    for v in ("cav", "kr", "lics", "lpnmr"):
        a = 100.0 * float(tr_ge.loc[tr_ge["venue"] == v, "has_official_toc"].mean()) if (tr_ge["venue"] == v).any() else 0.0
        b = 100.0 * float(te.loc[te["venue"] == v, "has_official_toc"].mean()) if (te["venue"] == v).any() else 0.0
        per_v[v] = {"train_ge713_pct": round(a, 2), "test_pct": round(b, 2), "abs_diff_pp": round(abs(a - b), 2)}
    return {
        "n_rows": len(df),
        "n_unique_official_sections": int(df.loc[df["has_official_toc"] == 1, "official_section_name"].nunique()),
        "train_ge713_official_toc_pct": round(cov_tr, 2),
        "test_official_toc_pct": round(cov_te, 2),
        "abs_diff_pp": round(abs(cov_tr - cov_te), 2),
        "parity_pass_le_3pp": bool(abs(cov_tr - cov_te) <= 3.0),
        "per_venue_coverage": per_v,
    }


def _compute_inner_oof_section_features(
    sec_keys: np.ndarray,
    venue_sec_keys: np.ndarray,
    track_texts: list[str],
    venues_all: np.ndarray,
    has_toc_all: np.ndarray,
    y_train_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_train: int,
    *,
    te_m: float = 3.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly 5-Fold Inner-OOF EB TE + TF-IDF Ridge/LogReg on official section names (`delta == 0.0`)."""
    n_all = len(sec_keys)
    te_idx = np.arange(n_train, n_all, dtype=np.int64)
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    y_fit = y_train_all[fit_idx]

    # Fit TF-IDF on unlabeled track_texts once (100% label-free)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000, sublinear_tf=True)
    X_txt = vec.fit_transform(track_texts)

    def _eb_encode(ref_idx: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
        yr = y_train_all[ref_idx]
        wr = (yr > 1).astype(np.float64)
        gr = _GAINS[np.clip(yr - 1, 0, 4)]
        vr = venues_all[ref_idx]
        gw, gg = float(np.mean(wr)), float(np.mean(gr))
        vw, vg = {}, {}
        for v in np.unique(vr):
            m = vr == v
            vw[str(v)] = float((np.sum(wr[m]) + 5.0 * gw) / (np.sum(m) + 5.0))
            vg[str(v)] = float((np.sum(gr[m]) + 5.0 * gg) / (np.sum(m) + 5.0))

        def _agg(keys_arr: np.ndarray) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
            c, sw, sg = defaultdict(float), defaultdict(float), defaultdict(float)
            for k, wv, gv in zip(keys_arr[ref_idx].tolist(), wr.tolist(), gr.tolist()):
                if k:
                    c[k] += 1.0
                    sw[k] += wv
                    sg[k] += gv
            return c, sw, sg

        c1, sw1, sg1 = _agg(sec_keys)
        c2, sw2, sg2 = _agg(venue_sec_keys)

        out = np.zeros((len(q_idx), 7), dtype=np.float32)
        for i, qi in enumerate(q_idx.tolist()):
            sv = str(venues_all[qi])
            pw0, pg0 = vw.get(sv, gw), vg.get(sv, gg)
            k1, k2 = str(sec_keys[qi]), str(venue_sec_keys[qi])
            te1_w = (sw1.get(k1, 0.0) + te_m * pw0) / (c1.get(k1, 0.0) + te_m) if k1 else pw0
            te1_g = (sg1.get(k1, 0.0) + te_m * pg0) / (c1.get(k1, 0.0) + te_m) if k1 else pg0
            te2_w = (sw2.get(k2, 0.0) + te_m * pw0) / (c2.get(k2, 0.0) + te_m) if k2 else pw0
            te2_g = (sg2.get(k2, 0.0) + te_m * pg0) / (c2.get(k2, 0.0) + te_m) if k2 else pg0
            out[i] = [te1_w, te1_g, te1_w - pw0, te2_w, te2_g, float(has_toc_all[qi]), float(np.log1p(c2.get(k2, 0.0)))]
        return out

    def _txt_predict(ref_idx: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
        yr = y_train_all[ref_idx]
        wr = (yr > 1).astype(np.int64)
        gr = _GAINS[np.clip(yr - 1, 0, 4)]
        clf = LogisticRegression(C=1.5, max_iter=400, random_state=seed)
        clf.fit(X_txt[ref_idx], wr)
        reg = Ridge(alpha=3.0, random_state=seed)
        reg.fit(X_txt[ref_idx], gr)
        pw = clf.predict_proba(X_txt[q_idx])[:, 1]
        mg = np.clip(reg.predict(X_txt[q_idx]), 0.0, 1.0)
        return np.column_stack([pw, mg]).astype(np.float32)

    X_fit = np.zeros((len(fit_idx), 9), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for itr, iva in skf.split(fit_idx, y_fit):
        r_in, q_in = fit_idx[itr], fit_idx[iva]
        X_fit[iva, :7] = _eb_encode(r_in, q_in)
        X_fit[iva, 7:] = _txt_predict(r_in, q_in)

    X_val = np.hstack([_eb_encode(fit_idx, val_idx), _txt_predict(fit_idx, val_idx)]).astype(np.float32)
    X_te = np.hstack([_eb_encode(fit_idx, te_idx), _txt_predict(fit_idx, te_idx)]).astype(np.float32)
    return X_fit, X_val, X_te


def run_wp1_official_tracks_pipeline(
    cfg: ProjectConfig | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Run WP1 end-to-end: fetch/load official TOCs, verify zero-leakage, build probe model."""
    t0 = time.perf_counter()
    eff_cfg = cfg if cfg is not None else load_config()
    root = eff_cfg.project_root
    seed = int(eff_cfg.seed)
    set_global_determinism(seed, use_gpu=False)

    out_dir = root / "artifacts" / "session22_frontier"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    df_toc, parity_audit = build_or_load_official_tracks_parquet(root, force_refresh=force_refresh)
    tr_df = pd.read_parquet(root / "artifacts" / "session20_fast" / "train_clean_v20.parquet")
    te_df = pd.read_parquet(root / "artifacts" / "session20_fast" / "test_clean_v20.parquet")
    n_tr = len(tr_df)
    n_te = len(te_df)

    sec_keys = df_toc["official_section_name"].fillna("").astype(str).str.lower().to_numpy(dtype=object)
    venues_all = df_toc["venue"].fillna("unknown").astype(str).str.lower().to_numpy(dtype=object)
    venue_sec_keys = np.array([f"{v}__{s}" if s else "" for v, s in zip(venues_all.tolist(), sec_keys.tolist())], dtype=object)
    track_texts = df_toc["combined_track_text"].fillna("").astype(str).tolist()
    has_toc_all = df_toc["has_official_toc"].to_numpy(dtype=np.float32)

    y_all = tr_df["Label"].to_numpy(dtype=np.int64)
    ids_all = tr_df["id"].to_numpy(dtype=np.int64)
    ge_mask = ids_all >= 713
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = tr_df["is_non_paper_header"].to_numpy(dtype=bool)[ge_mask]
    venues_ge = venues_all[:n_tr][ge_mask]

    layer_paths = {
        "l1": root / "artifacts" / "session18_dm" / "dm_v11_features_l1.npz",
        "l2_legacy": root / "artifacts" / "session18_dm" / "dm_v11_features_l2_legacy.npz",
        "l2_true": root / "artifacts" / "session18_dm" / "dm_v11_features_l2_true.npz",
    }

    oof_by_layer: dict[str, np.ndarray] = {}
    te_by_layer: dict[str, np.ndarray] = {}
    feat_oof_l1 = np.zeros((len(ids_ge), 9), dtype=np.float32)
    feat_oof_l2 = np.zeros((len(ids_ge), 9), dtype=np.float32)
    feat_oof_l2t = np.zeros((len(ids_ge), 9), dtype=np.float32)
    feat_te_l1 = np.zeros((n_te, 9), dtype=np.float32)
    leak_delta = -1.0

    for lk, zp in layer_paths.items():
        with np.load(zp, allow_pickle=True) as z:
            n_f = int(z["n_folds"][0])
            g2ge = z["global_to_ge"].astype(np.int64)
            f_idxs = [i for i in range(n_f) if int(z[f"repeat_idx_{i}"]) == 0] if lk == "l1" else list(range(n_f))

            oof_p = np.zeros((len(ids_ge), 5), dtype=np.float64)
            te_p = np.zeros((n_te, 5), dtype=np.float64)

            for fp, fi in enumerate(f_idxs):
                tr_i = z[f"train_idx_{fi}"].astype(np.int64)
                va_i = z[f"val_idx_{fi}"].astype(np.int64)
                va_ge = g2ge[va_i]
                Xf, Xv, Xt = _compute_inner_oof_section_features(
                    sec_keys, venue_sec_keys, track_texts, venues_all, has_toc_all,
                    y_all, tr_i, va_i, n_tr, te_m=3.0, seed=seed + fp,
                )
                if lk == "l1" and fp == 0:
                    y_pert = y_all.copy()
                    y_pert[va_i] = 6 - y_pert[va_i]
                    _, Xv_p, Xt_p = _compute_inner_oof_section_features(
                        sec_keys, venue_sec_keys, track_texts, venues_all, has_toc_all,
                        y_pert, tr_i, va_i, n_tr, te_m=3.0, seed=seed + fp,
                    )
                    leak_delta = float(max(np.max(np.abs(Xv - Xv_p)), np.max(np.abs(Xt - Xt_p))))
                    assert leak_delta == 0.0, f"Leakage detected: {leak_delta}"

                # Add venue one-hot for clean 5-class probe
                v_list = ("cav", "kr", "lics", "lpnmr", "iclp")
                v_tr = np.column_stack([(venues_all[tr_i] == v).astype(np.float32) for v in v_list])
                v_va = np.column_stack([(venues_all[va_i] == v).astype(np.float32) for v in v_list])
                v_te = np.column_stack([(venues_all[n_tr:] == v).astype(np.float32) for v in v_list])

                # Train 5-class LogisticRegression on ge713 rows inside tr_i
                ge_m = ids_all[tr_i] >= 713
                clf = LogisticRegression(C=0.5, max_iter=500, random_state=seed + fp)
                clf.fit(np.hstack([Xf[ge_m], v_tr[ge_m]]), y_all[tr_i][ge_m])
                p_va = np.clip(clf.predict_proba(np.hstack([Xv, v_va])), 1e-6, 1.0)
                p_te_f = np.clip(clf.predict_proba(np.hstack([Xt, v_te])), 1e-6, 1.0)
                oof_p[va_ge] = p_va / p_va.sum(axis=1, keepdims=True)
                te_p += (p_te_f / p_te_f.sum(axis=1, keepdims=True)) / float(len(f_idxs))

                if lk == "l1":
                    feat_oof_l1[va_ge] = Xv
                    feat_te_l1 += Xt / float(len(f_idxs))
                elif lk == "l2_legacy":
                    feat_oof_l2[va_ge] = Xv
                else:
                    feat_oof_l2t[va_ge] = Xv

            oof_by_layer[lk] = oof_p
            te_by_layer[lk] = te_p / te_p.sum(axis=1, keepdims=True)

    m_l1 = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, oof_by_layer["l1"], n_trials=1000, seed=seed)
    m_l2 = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, oof_by_layer["l2_legacy"], n_trials=1000, seed=seed)
    m_l2t = evaluate_model_predictions(ids_ge, y_ge, fzm_ge, oof_by_layer["l2_true"], n_trials=1000, seed=seed)

    def _v_aucs(p: np.ndarray) -> dict[str, float]:
        yw = (y_ge > 1).astype(int)
        pw = 1.0 - p[:, 0]
        res = {"ALL": round(float(roc_auc_score(yw, pw)), 5)}
        for v in ("cav", "kr", "lics", "lpnmr"):
            m = venues_ge == v
            res[v] = round(float(roc_auc_score(yw[m], pw[m])), 5)
        return res

    m_l1["venue_aucs"] = _v_aucs(oof_by_layer["l1"])
    m_l2t["venue_aucs"] = _v_aucs(oof_by_layer["l2_true"])

    pw_l1, mu_l1 = probs_to_p_worth_and_mu(oof_by_layer["l1"])
    pw_te, mu_te = probs_to_p_worth_and_mu(te_by_layer["l1"])
    pw_l2, mu_l2 = probs_to_p_worth_and_mu(oof_by_layer["l2_legacy"])
    pw_l2t, mu_l2t = probs_to_p_worth_and_mu(oof_by_layer["l2_true"])

    res_obj = ModelResult(
        name="dblp_official_tracks_probe",
        family="official_proceedings_toc_probe_v22",
        formulation="springer_lncs_and_kr_official_toc_5fold_inner_oof_te_plus_tfidf",
        oof_probs_l1=oof_by_layer["l1"],
        oof_p_worth_l1=pw_l1,
        oof_mu_gain_l1=mu_l1,
        test_probs_l1=te_by_layer["l1"],
        test_p_worth_l1=pw_te,
        test_mu_gain_l1=mu_te,
        oof_probs_l2=oof_by_layer["l2_legacy"],
        oof_p_worth_l2=pw_l2,
        oof_mu_gain_l2=mu_l2,
        metrics_l1=m_l1,
        metrics_l2=m_l2,
        wall_seconds=round(time.perf_counter() - t0, 2),
        params={"l2_true_metrics": m_l2t, "parity_audit": parity_audit, "leakage_delta": leak_delta},
    )
    save_model_result(res_obj, models_dir)
    np.savez_compressed(
        models_dir / "dblp_official_tracks_probe_l2_true.npz",
        oof_probs_l2_true=oof_by_layer["l2_true"],
        oof_p_worth_l2_true=pw_l2t,
        oof_mu_gain_l2_true=mu_l2t,
        test_probs_l2_true=te_by_layer["l2_true"],
    )
    np.savez_compressed(
        out_dir / "wp1_official_tracks_features.npz",
        oof_l1=feat_oof_l1,
        oof_l2=feat_oof_l2,
        oof_l2t=feat_oof_l2t,
        test_l1=feat_te_l1,
        feature_names=np.array([
            "toc_sec_te_worth", "toc_sec_te_gain", "toc_sec_te_delta",
            "toc_vsec_te_worth", "toc_vsec_te_gain", "toc_has_official",
            "toc_log1p_cnt", "toc_tfidf_logreg_worth", "toc_tfidf_ridge_gain",
        ], dtype=object),
    )

    # Compare Spearman vs S21 primary test & S21 tabicl_v2_stage2_nonllm OOF
    s21_s2 = load_model_result("tabicl_v2_stage2_nonllm", root / "artifacts" / "session21_dm" / "models")
    r_oof_s21 = round(float(spearmanr(mu_l1, s21_s2.oof_mu_gain_l1).statistic), 5)
    r_te_s21 = round(float(spearmanr(mu_te, s21_s2.test_mu_gain_l1).statistic), 5)

    audit_summary = {
        "session": "session22_frontier",
        "wp": "WP1_official_proceedings_toc",
        "dblp_note": "dblp.org returned HTTP 202 (Anubis anti-bot challenge); respected strictly and fetched official publisher TOCs directly from link.springer.com (LNCS CAV/LPNMR) and proceedings.kr.org (KR 2020-2025).",
        "parity_audit": parity_audit,
        "leakage_val_perturbation_delta": leak_delta,
        "l1_auc": round(float(m_l1["binary_auc"]), 5),
        "l1_cal_ll": round(float(m_l1["logloss_cal"]), 5),
        "l1_mean_298": round(float(m_l1["mean_298"]), 5),
        "l1_venue_aucs": m_l1["venue_aucs"],
        "l2_true_auc": round(float(m_l2t["binary_auc"]), 5),
        "l2_true_mean_298": round(float(m_l2t["mean_298"]), 5),
        "spearman_vs_s21_oof": r_oof_s21,
        "spearman_vs_s21_test": r_te_s21,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "wp1_official_tracks_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")
    return audit_summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_wp1_official_tracks_pipeline()
    print(json.dumps(out, indent=2))

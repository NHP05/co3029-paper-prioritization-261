"""Session 15 WP1: Data Mining Feature Engine v8 (0 API Calls, Strictly Zero-Leakage).

Extracts 4 pure Data Mining blocks from local disk caches:
1. Block 1 — Entity-Resolved Author & Lab Signal (``author_oa_ids`` -> ``s2_author_id`` ->
   fixed ``canonical_authors``): unlabeled entity-graph topology, multi-scale Empirical-Bayes
   Author Entity TE (m in {1.5, 4.0, 10.0}), exact in-fold history counts, and 2-hop
   Heterogeneous Graph Personalized PageRank (Paper <-> Author <-> Cited <-> Citing).
2. Block 2 — Co-Citation & Citing-Community Graph (``oc_citing_meta.jsonl`` + in-corpus reverse
   citations + citation-weighted ``s2_works_rich.jsonl`` citing-venue/field profiles) + joint
   Bibliographic-Coupling + Co-Citation linear meta-features.
3. Block 3 — Proceedings Track & Springer Chapter Forensics (``springer_chapter_num``,
   ``springer_isbn`` TE, ``(doi_prefix, venue, year)`` TE, and local chapter/KR-track k-NN
   with Empirical-Bayes shrinkage).
4. Block 4 — Clean Pure-Tabular v8 Matrix (<= 280 cols, 0 Block A / 0 LLM / 0 fine-tuned neural
   encoder cols), built for L1 (5x5), L2_legacy (5-fold), and L2_true_author_group (5-fold).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import yaml
from scipy.sparse import bmat, csr_matrix, diags, hstack
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize

from src.features.coauthor_graph import merge_recovered_authors_series
from src.features.dual_view_clean import (
    compute_clean_dual_view_block,
    prepare_clean_dual_view_context,
)
from src.features.itemset_rules import build_session3_itemset_matrices
from src.features.stage2_full2494_bridge import (
    _DEEP_V3_TE_STRING_COLS,
    _augment_itemset_matrices_with_deep_v3,
    _tokenize_comma_field,
    compute_deep_v3_te_fold_block,
    compute_upgraded_cars_fold_block,
)
from src.optimization.cv_splitter import (
    FoldSplit,
    _build_strata,
    build_layer1_splits,
    build_layer2_author_group_splits,
    build_true_author_group_splits,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import set_global_determinism
from src.utils.io_cleaner import (
    build_duplicate_group_ids,
    canonicalize_author,
    clean_dataframe,
    load_raw_datasets,
    normalize_str_sequence,
)

_LOGGER = logging.getLogger(__name__)

_GAINS_MAP = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_SPRINGER_CHAP_RE = re.compile(r"10\.1007/(978-[\d-]+)_(\d+)", flags=re.IGNORECASE)
_FORBIDDEN_BLOCK_A_PREFIXES: tuple[str, ...] = ("s2_enc_", "enc_", "ft_", "llm_")


def load_session15_dm_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 15 Data Mining YAML settings with path resolution."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session15_dm.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 15 config YAML not found: {yaml_path}")

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    model_search_dirs = [
        _res("models_s15_dir", "artifacts/session15_dm/models"),
        _res("models_s14_dir", "artifacts/session14_m5/models"),
        _res("models_s13_dir", "artifacts/session13_m5/models"),
        _res("models_s12_dir", "artifacts/session12_m5/models"),
        _res("models_s11_dir", "artifacts/session11/models"),
        _res("models_s10_dir", "artifacts/session10/models"),
        _res("models_s9_dir", "artifacts/session9/models"),
        _res("models_s8_dir", "artifacts/session8/models"),
        _res("models_s7_dir", "artifacts/session7/models"),
        _res("models_s6_dir", "artifacts/session6/models"),
        _res("models_s5_dir", "artifacts/session5/models"),
        _res("models_s4_dir", "artifacts/session4/models"),
        _res("models_s4_final_dir", "artifacts/session4/models_final"),
    ]

    return {
        "raw": raw,
        "config_path": str(yaml_path),
        "seed": int(raw.get("seed", 42)),
        "id_threshold": int(raw.get("id_threshold", 713)),
        "w_lt713": float(raw.get("w_lt713", 0.0)),
        "inner_val_frac": float(raw.get("inner_val_frac", 0.15)),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s7_dir": _res("artifacts_s7_dir", "artifacts/session7"),
        "artifacts_s10_dir": _res("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s13_dir": _res("artifacts_s13_dir", "artifacts/session13_m5"),
        "artifacts_s14_dir": _res("artifacts_s14_dir", "artifacts/session14_m5"),
        "artifacts_s14_5_dir": _res("artifacts_s14_5_dir", "artifacts/session14_5_m5"),
        "artifacts_s15_dir": _res("artifacts_s15_dir", "artifacts/session15_dm"),
        "models_s15_dir": _res("models_s15_dir", "artifacts/session15_dm/models"),
        "model_search_dirs": model_search_dirs,
        "external_enrichment_path": _res("external_enrichment_path", "data/external/scholarly_enrichment.parquet"),
        "deep_enrichment_v3_path": _res("deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"),
        "author_profiles_path": _res("author_profiles_path", "data/external/author_profiles.parquet"),
        "v3_cache_dir": _res("v3_cache_dir", "data/external/v3_cache"),
        "pure_tabular_v5_l1_path": _res("pure_tabular_v5_l1_path", "artifacts/session10/pure_tabular_v5_l1.npz"),
        "pure_tabular_v5_l2_path": _res("pure_tabular_v5_l2_path", "artifacts/session10/pure_tabular_v5_l2.npz"),
        "audit_xlsx_s15": _res("audit_xlsx_s15", "reports/tables/session15_dm_v8_audit.xlsx"),
        "s6_hedge_archive_path": _res("s6_hedge_archive_path", "submissions/archive/session6_hedge_065023.csv"),
        "s8_primary_archive_path": _res("s8_primary_archive_path", "submissions/archive/session8_primary_064504.csv"),
        "s8_hedge_archive_path": _res("s8_hedge_archive_path", "submissions/archive/session8_hedge_065108.csv"),
        "s9_primary_archive_path": _res("s9_primary_archive_path", "submissions/archive/session9_primary_065492.csv"),
        "s9_hedge_archive_path": _res("s9_hedge_archive_path", "submissions/archive/session9_hedge_065481.csv"),
        "s10_primary_archive_path": _res("s10_primary_archive_path", "submissions/archive/session10_primary_066370.csv"),
        "s10_hedge_archive_path": _res("s10_hedge_archive_path", "submissions/archive/session10_hedge_066528.csv"),
        "s11_primary_archive_path": _res("s11_primary_archive_path", "submissions/archive/session11_primary_066420.csv"),
        "s11_hedge_archive_path": _res("s11_hedge_archive_path", "submissions/archive/session11_hedge_066183.csv"),
        "s12_5_hedge_archive_path": _res("s12_5_hedge_archive_path", "submissions/archive/session12_5_hedge_066293.csv"),
        "s13_primary_archive_path": _res("s13_primary_archive_path", "submissions/archive/session13_primary_066553.csv"),
        "s13_hedge_archive_path": _res("s13_hedge_archive_path", "submissions/archive/session13_hedge_066876.csv"),
        "s14_primary_archive_path": _res("s14_primary_archive_path", "submissions/archive/session14_primary_066324.csv"),
        "s14_hedge_archive_path": _res("s14_hedge_archive_path", "submissions/archive/session14_hedge_066601.csv"),
        "s14_5_primary_archive_path": _res("s14_5_primary_archive_path", "submissions/archive/session14_5_primary_066201.csv"),
        "s14_5_hedge_archive_path": _res("s14_5_hedge_archive_path", "submissions/archive/session14_5_hedge_066509.csv"),
        "dm_v8_features": dict(raw.get("dm_v8_features", {}) or {}),
        "dm_v8_models": dict(raw.get("dm_v8_models", {}) or {}),
        "optimization_s15_dm": dict(raw.get("optimization_s15_dm", {}) or {}),
    }


def _norm_oa_id(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    s = s.replace("https://openalex.org/", "").replace("http://openalex.org/", "").strip()
    return s


def _norm_doi(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).strip().lower()
    for pfx in ("https://doi.org/", "http://doi.org/", "doi:"):
        if s.startswith(pfx):
            s = s[len(pfx):]
    return s.strip()


def _load_jsonl_map(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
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
            if not isinstance(rec, dict):
                continue
            k = str(rec.get(key_field, "")).strip()
            if k:
                out[k] = rec
    return out


def _align_split_df(df: pd.DataFrame, ext_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    sub = ext_df[ext_df["split"] == split_name].copy()
    if len(sub) == len(df) and "row_idx" in sub.columns:
        return sub.sort_values("row_idx").reset_index(drop=True)
    return sub.set_index("id", drop=False).reindex(df["id"].to_numpy()).reset_index(drop=True)


def build_dm_v8_context(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    s15: dict[str, Any],
) -> dict[str, Any]:
    """Build all unlabeled entity-resolution, graph, co-citation & proceedings-track structures."""
    n_tr = len(train_df)
    n_te = len(test_df)
    n_all = n_tr + n_te

    enr = pd.read_parquet(s15["external_enrichment_path"])
    enr_tr = _align_split_df(train_df, enr, "train")
    enr_te = _align_split_df(test_df, enr, "test")
    enr_all = pd.concat([enr_tr, enr_te], ignore_index=True)

    v3_dir = Path(s15["v3_cache_dir"])
    oa_works_raw = _load_jsonl_map(v3_dir / "oa_works_meta.jsonl", "oa_id")
    oa_works: dict[str, dict[str, Any]] = {}
    for k, v in oa_works_raw.items():
        oa_works[k] = v
        oa_works[_norm_oa_id(k)] = v
    s2_rich = _load_jsonl_map(v3_dir / "s2_works_rich.jsonl", "key")
    oc_citing = _load_jsonl_map(v3_dir / "oc_citing_meta.jsonl", "key")

    merged_canon_tr = merge_recovered_authors_series(train_df, enr_tr).tolist()
    merged_canon_te = merge_recovered_authors_series(test_df, enr_te).tolist()
    merged_canon_all = merged_canon_tr + merged_canon_te

    venues_all = (
        pd.concat([train_df["venue"], test_df["venue"]], ignore_index=True)
        .fillna("unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .tolist()
    )
    years_all = (
        pd.concat([train_df["year"], test_df["year"]], ignore_index=True)
        .fillna(0)
        .astype(int)
        .tolist()
    )
    dois_all = (
        pd.concat([train_df["doi"], test_df["doi"]], ignore_index=True)
        .fillna("")
        .astype(str)
        .tolist()
    )
    resolved_dois_all = enr_all["resolved_doi"].fillna("").astype(str).tolist()
    oa_ids_all = [_norm_oa_id(x) for x in enr_all["openalex_id"].tolist()]
    s2_ids_all = [str(x).strip() if pd.notna(x) else "" for x in enr_all["s2_paper_id"].tolist()]
    split_keys = [f"train:{int(r)}" for r in enr_tr["row_idx"].tolist()] + [
        f"test:{int(r)}" for r in enr_te["row_idx"].tolist()
    ]

    # --- Block 1: Entity-Resolved Authors (OA:A... -> S2:... -> CANON:...) ---
    author_entities: list[list[str]] = []
    author_source = np.zeros(n_all, dtype=np.int8)  # 3=OA, 2=S2, 1=CANON, 0=MISSING
    for idx in range(n_all):
        oa_rec = oa_works.get(oa_ids_all[idx]) if oa_ids_all[idx] else None
        s2_rec = s2_rich.get(split_keys[idx])
        oa_aids = normalize_str_sequence((oa_rec or {}).get("author_oa_ids"), dedup=True, lower=False)
        if oa_aids:
            ents = [f"OA:{_norm_oa_id(a)}" for a in oa_aids if _norm_oa_id(a)]
            author_entities.append(list(dict.fromkeys(ents)))
            author_source[idx] = 3
            continue
        s2_auths = (s2_rec or {}).get("s2_authors") or []
        s2_aids: list[str] = []
        if isinstance(s2_auths, list):
            for a_obj in s2_auths:
                if isinstance(a_obj, dict) and a_obj.get("author_id"):
                    s2_aids.append(f"S2:{str(a_obj['author_id']).strip()}")
        if s2_aids:
            author_entities.append(list(dict.fromkeys(s2_aids)))
            author_source[idx] = 2
            continue
        canon_a = merged_canon_all[idx]
        if canon_a:
            author_entities.append([f"CANON:{c}" for c in canon_a])
            author_source[idx] = 1
        else:
            author_entities.append([])
            author_source[idx] = 0

    # Build unlabeled Author Entity Co-Authorship Graph (3,090 papers)
    ent_freq: Counter[str] = Counter()
    ent_venue_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    G_ent = nx.Graph()
    for idx, ents in enumerate(author_entities):
        v_tok = venues_all[idx]
        for e in ents:
            ent_freq[e] += 1
            ent_venue_cnt[e][v_tok] += 1
            G_ent.add_node(e)
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                u, w_n = ents[i], ents[j]
                if G_ent.has_edge(u, w_n):
                    G_ent[u][w_n]["weight"] += 1.0
                else:
                    G_ent.add_edge(u, w_n, weight=1.0)

    pr_map = nx.pagerank(G_ent, weight="weight") if G_ent.number_of_nodes() > 0 else {}
    core_map = nx.core_number(G_ent) if G_ent.number_of_nodes() > 0 else {}
    comp_size_map: dict[str, int] = {}
    for comp in nx.connected_components(G_ent):
        sz = len(comp)
        for node in comp:
            comp_size_map[node] = sz

    try:
        comms = nx.community.louvain_communities(G_ent, weight="weight", seed=42)
    except Exception:
        comms = list(nx.connected_components(G_ent))
    comm_size_map: dict[str, int] = {}
    for cm in comms:
        sz = len(cm)
        for node in cm:
            comm_size_map[node] = sz

    unlab_b1 = np.zeros((n_all, 10), dtype=np.float32)
    for idx, ents in enumerate(author_entities):
        v_tok = venues_all[idx]
        if not ents:
            continue
        freqs = [float(ent_freq[e]) for e in ents]
        v_focus = [float(ent_venue_cnt[e][v_tok]) / max(1.0, float(ent_freq[e])) for e in ents]
        unlab_b1[idx, 0] = float(len(ents))
        unlab_b1[idx, 1] = 1.0 if author_source[idx] == 3 else 0.0
        unlab_b1[idx, 2] = max(freqs)
        unlab_b1[idx, 3] = float(np.mean(freqs))
        unlab_b1[idx, 4] = freqs[0]
        unlab_b1[idx, 5] = freqs[-1]
        unlab_b1[idx, 6] = max(v_focus)
        unlab_b1[idx, 7] = max(float(pr_map.get(e, 0.0)) for e in ents)
        unlab_b1[idx, 8] = max(float(core_map.get(e, 0.0)) for e in ents)
        unlab_b1[idx, 9] = math.log1p(max(float(comp_size_map.get(e, 0.0)) for e in ents))
    b1_unlab_names = [
        "v8_auth_n_entities",
        "v8_auth_has_oa_id",
        "v8_auth_corpus_freq_max",
        "v8_auth_corpus_freq_mean",
        "v8_auth_corpus_freq_first",
        "v8_auth_corpus_freq_last",
        "v8_auth_venue_focus_max",
        "v8_auth_pagerank_max",
        "v8_auth_kcore_max",
        "v8_auth_log_comp_size_max",
    ]

    # --- Block 2: Citation + Co-Citation + Citing-Community Matrices ---
    # Map paper identifiers to corpus index for exact in-corpus reverse citation edges
    paper_id_to_idx: dict[str, int] = {}
    for idx in range(n_all):
        if oa_ids_all[idx]:
            paper_id_to_idx[f"OA:{oa_ids_all[idx]}"] = idx
            paper_id_to_idx[oa_ids_all[idx]] = idx
        d_raw = _norm_doi(dois_all[idx])
        d_res = _norm_doi(resolved_dois_all[idx])
        if d_raw:
            paper_id_to_idx[f"DOI:{d_raw}"] = idx
        if d_res:
            paper_id_to_idx[f"DOI:{d_res}"] = idx
        if s2_ids_all[idx]:
            paper_id_to_idx[f"S2:{s2_ids_all[idx]}"] = idx

    bib_ref_lists: list[list[str]] = []
    incorp_citers: list[list[int]] = [[] for _ in range(n_all)]
    raw_refs_col = enr_all["canonical_refs_json"].tolist()
    for idx, r_raw in enumerate(raw_refs_col):
        refs = normalize_str_sequence(r_raw, dedup=True, lower=False)
        norm_refs: list[str] = []
        for r in refs:
            rn = r.strip()
            if rn.startswith("DOI:"):
                rn = "DOI:" + rn[4:].strip().lower()
            elif rn.startswith("OA:"):
                rn = "OA:" + _norm_oa_id(rn[3:])
            if rn:
                norm_refs.append(rn)
                tgt = paper_id_to_idx.get(rn)
                if tgt is not None and tgt != idx:
                    incorp_citers[tgt].append(idx)
        bib_ref_lists.append(list(dict.fromkeys(norm_refs)))

    # Build sparse Co-Citation + Citing-Community matrix & unlabeled citing stats
    cocit_token_weights: list[dict[str, float]] = []
    citing_work_lists_for_hppr: list[list[str]] = []
    unlab_b2 = np.zeros((n_all, 4), dtype=np.float32)
    for idx in range(n_all):
        tok_w: dict[str, float] = {}
        hppr_cits: list[str] = []
        # 1) Explicit OpenCitations / OpenAlex citing work IDs
        oc_wids = normalize_str_sequence((oc_citing.get(split_keys[idx]) or {}).get("citing_wids"), dedup=True, lower=False)
        for wid in oc_wids:
            w_tok = f"OCW:{_norm_oa_id(wid)}"
            tok_w[w_tok] = tok_w.get(w_tok, 0.0) + 2.0
            hppr_cits.append(w_tok)
        # 2) In-corpus reverse citations (exact citing papers in 3,090 corpus)
        for citer_idx in incorp_citers[idx]:
            c_tok = f"CORP_CITER:{citer_idx}"
            tok_w[c_tok] = tok_w.get(c_tok, 0.0) + 2.5
            hppr_cits.append(c_tok)
        # 3) Citation-weighted s2_citations citing-venue & citing-field tokens (85% train / 83% test)
        s2_cits = (s2_rich.get(split_keys[idx]) or {}).get("s2_citations") or []
        n_s2_cits = len(s2_cits) if isinstance(s2_cits, list) else 0
        sum_cites = 0.0
        max_cites = 0.0
        if isinstance(s2_cits, list):
            for c_obj in s2_cits:
                if not isinstance(c_obj, dict):
                    continue
                cc = float(c_obj.get("citation_count") or 0.0)
                sum_cites += max(0.0, cc)
                max_cites = max(max_cites, max(0.0, cc))
                w_cit = 1.0 + 0.35 * math.log1p(max(0.0, cc))
                c_venues = c_obj.get("venues") or []
                if isinstance(c_venues, list) and c_venues:
                    # Pick canonical shortest/first normalized venue alias
                    v0 = re.sub(r"[^a-z0-9]+", "_", str(c_venues[0]).strip().lower()).strip("_")
                    if v0 and len(v0) >= 2:
                        vt = f"CITV:{v0}"
                        tok_w[vt] = tok_w.get(vt, 0.0) + w_cit
                c_fields = c_obj.get("fields") or []
                if isinstance(c_fields, list):
                    for fl in c_fields:
                        fl_n = re.sub(r"[^a-z0-9]+", "_", str(fl).strip().lower()).strip("_")
                        if fl_n:
                            ft = f"CITF:{fl_n}"
                            tok_w[ft] = tok_w.get(ft, 0.0) + 0.5 * w_cit
        unlab_b2[idx, 0] = math.log1p(float(n_s2_cits))
        unlab_b2[idx, 1] = math.log1p(sum_cites)
        unlab_b2[idx, 2] = math.log1p(max_cites)
        unlab_b2[idx, 3] = float(len(incorp_citers[idx]))
        cocit_token_weights.append(tok_w)
        citing_work_lists_for_hppr.append(list(dict.fromkeys(hppr_cits)))

    b2_unlab_names = [
        "v8_cocit_log1p_n_s2_cit",
        "v8_cocit_log1p_sum_cites",
        "v8_cocit_log1p_max_cites",
        "v8_cocit_n_incorp_citers",
    ]

    def _build_tfidf_from_weighted_dicts(dicts: list[dict[str, float]], min_df: int = 2) -> csr_matrix:
        df_cnt: Counter[str] = Counter()
        for d in dicts:
            for k in d:
                df_cnt[k] += 1
        kept_keys = [k for k, c in sorted(df_cnt.items()) if c >= min_df]
        vocab = {k: i for i, k in enumerate(kept_keys)}
        if not vocab:
            return csr_matrix((len(dicts), 1), dtype=np.float32)
        rows_i: list[int] = []
        cols_i: list[int] = []
        vals_f: list[float] = []
        for r_idx, d in enumerate(dicts):
            for k, val in d.items():
                ci = vocab.get(k)
                if ci is not None:
                    rows_i.append(r_idx)
                    cols_i.append(ci)
                    vals_f.append(float(val))
        raw_mat = csr_matrix((vals_f, (rows_i, cols_i)), shape=(len(dicts), len(vocab)), dtype=np.float32)
        tfidf = TfidfTransformer(sublinear_tf=True, norm="l2").fit_transform(raw_mat)
        return tfidf.tocsr().astype(np.float32)

    cocit_tfidf = _build_tfidf_from_weighted_dicts(cocit_token_weights, min_df=2)
    bib_dicts = [{r: 1.0 for r in rlist} for rlist in bib_ref_lists]
    bib_tfidf = _build_tfidf_from_weighted_dicts(bib_dicts, min_df=2)
    joint_bib_cocit_tfidf = normalize(hstack([bib_tfidf, cocit_tfidf], format="csr"), norm="l2", axis=1).astype(np.float32)

    # --- Heterogeneous Graph Adjacency for 2-Hop PPR (Paper <-> Author <-> Cited <-> Citing) ---
    # Keep entities appearing in >= 2 papers to avoid dead-end singleton noise
    entity_df: Counter[str] = Counter()
    paper_het_edges: list[list[tuple[str, float]]] = []
    for idx in range(n_all):
        e_list: list[tuple[str, float]] = []
        for a in author_entities[idx]:
            tok = f"A|{a}"
            e_list.append((tok, 1.5))
            entity_df[tok] += 1
        for r in bib_ref_lists[idx]:
            tok = f"R|{r}"
            e_list.append((tok, 0.8))
            entity_df[tok] += 1
        for cw in citing_work_lists_for_hppr[idx]:
            tok = f"C|{cw}"
            e_list.append((tok, 1.0))
            entity_df[tok] += 1
        paper_het_edges.append(e_list)

    het_keys = [tok for tok, cnt in sorted(entity_df.items()) if cnt >= 2]
    het_vocab = {tok: i for i, tok in enumerate(het_keys)}
    n_het = len(het_vocab)
    hr, hc, hv = [], [], []
    for p_idx, e_list in enumerate(paper_het_edges):
        for tok, w_e in e_list:
            ci = het_vocab.get(tok)
            if ci is not None:
                hr.append(p_idx)
                hc.append(ci)
                hv.append(w_e)
    B_het = csr_matrix((hv, (hr, hc)), shape=(n_all, max(1, n_het)), dtype=np.float64)
    A_het = bmat([[None, B_het], [B_het.T, None]], format="csr")
    deg_het = np.asarray(A_het.sum(axis=1)).ravel()
    inv_sqrt_deg = np.where(deg_het > 0, 1.0 / np.sqrt(np.maximum(deg_het, 1e-12)), 0.0)
    D_inv_sqrt = diags(inv_sqrt_deg)
    S_het = (D_inv_sqrt @ A_het @ D_inv_sqrt).tocsr()

    # --- Block 3: Proceedings Track & Springer Chapter Forensics ---
    doi_tr_p = Path(s15["artifacts_dir"]) / "doi_forensics_train.parquet"
    doi_te_p = Path(s15["artifacts_dir"]) / "doi_forensics_test.parquet"
    doi_tr = pd.read_parquet(doi_tr_p)
    doi_te = pd.read_parquet(doi_te_p)
    doi_all_df = pd.concat([doi_tr, doi_te], ignore_index=True)

    springer_isbn_all = np.full(n_all, "none", dtype=object)
    springer_chap_all = np.full(n_all, -1.0, dtype=np.float64)
    kr_track_all = doi_all_df["kr_track_num"].fillna(-1).to_numpy(dtype=np.float64)
    doi_prefix_all = doi_all_df["doi_prefix"].fillna("none").astype(str).to_numpy(dtype=object)

    for idx in range(n_all):
        m = _SPRINGER_CHAP_RE.search(dois_all[idx]) or _SPRINGER_CHAP_RE.search(resolved_dois_all[idx])
        if m:
            springer_isbn_all[idx] = m.group(1).strip().lower()
            springer_chap_all[idx] = float(int(m.group(2)))
        else:
            isbn_fallback = str(doi_all_df["springer_isbn"].iloc[idx]).strip().lower()
            if isbn_fallback and isbn_fallback not in ("none", "nan", ""):
                springer_isbn_all[idx] = isbn_fallback

    # Compute relative chapter position inside each springer_isbn
    isbn_to_chaps: dict[str, list[float]] = defaultdict(list)
    for idx in range(n_all):
        if springer_isbn_all[idx] != "none" and springer_chap_all[idx] > 0:
            isbn_to_chaps[str(springer_isbn_all[idx])].append(float(springer_chap_all[idx]))
    isbn_max_chap = {k: max(v) for k, v in isbn_to_chaps.items()}
    isbn_counts = Counter(str(x) for x in springer_isbn_all if str(x) != "none")

    unlab_b3 = np.zeros((n_all, 4), dtype=np.float32)
    track_group_key = np.full(n_all, "", dtype=object)
    track_pos = np.full(n_all, -1.0, dtype=np.float64)
    prefix_vy_key = np.array(
        [f"{doi_prefix_all[i]}|{venues_all[i]}|{years_all[i]}" for i in range(n_all)], dtype=object
    )
    for idx in range(n_all):
        isbn = str(springer_isbn_all[idx])
        ch = float(springer_chap_all[idx])
        if isbn != "none" and ch > 0:
            unlab_b3[idx, 0] = 1.0
            unlab_b3[idx, 1] = ch
            unlab_b3[idx, 2] = ch / max(1.0, float(isbn_max_chap.get(isbn, ch)))
            unlab_b3[idx, 3] = float(isbn_counts.get(isbn, 0))
            track_group_key[idx] = f"ISBN:{isbn}"
            track_pos[idx] = ch
        elif venues_all[idx] == "kr" and kr_track_all[idx] > 0:
            track_group_key[idx] = f"KR:{years_all[idx]}"
            track_pos[idx] = float(kr_track_all[idx])

    b3_unlab_names = [
        "v8_has_springer_chapter",
        "v8_springer_chapter_num",
        "v8_springer_chapter_rel_pos",
        "v8_springer_isbn_n_papers",
    ]

    # Coverage parity diagnostics
    ge_mask_tr = train_df["id"].to_numpy(dtype=np.int64) >= int(s15["id_threshold"])
    tr_ge_cov = float(np.mean(author_source[:n_tr][ge_mask_tr] > 0))
    te_cov = float(np.mean(author_source[n_tr:] > 0))
    tr_ge_oa_cov = float(np.mean(author_source[:n_tr][ge_mask_tr] == 3))
    te_oa_cov = float(np.mean(author_source[n_tr:] == 3))

    return {
        "n_tr": n_tr,
        "n_te": n_te,
        "n_all": n_all,
        "author_entities": author_entities,
        "author_source": author_source,
        "venues_all": np.array(venues_all, dtype=object),
        "unlab_b1": unlab_b1,
        "b1_unlab_names": b1_unlab_names,
        "unlab_b2": unlab_b2,
        "b2_unlab_names": b2_unlab_names,
        "unlab_b3": unlab_b3,
        "b3_unlab_names": b3_unlab_names,
        "cocit_tfidf": cocit_tfidf,
        "bib_tfidf": bib_tfidf,
        "joint_bib_cocit_tfidf": joint_bib_cocit_tfidf,
        "S_het": S_het,
        "springer_isbn_all": springer_isbn_all,
        "prefix_vy_key": prefix_vy_key,
        "track_group_key": track_group_key,
        "track_pos": track_pos,
        "entity_graph_stats": {
            "n_nodes": int(G_ent.number_of_nodes()),
            "n_edges": int(G_ent.number_of_edges()),
            "n_components": int(nx.number_connected_components(G_ent)),
            "max_component_size": int(max(comp_size_map.values())) if comp_size_map else 0,
            "train_ge713_entity_coverage": round(tr_ge_cov, 5),
            "test_entity_coverage": round(te_cov, 5),
            "train_test_coverage_gap_pp": round(abs(tr_ge_cov - te_cov) * 100.0, 3),
            "train_ge713_oa_id_coverage": round(tr_ge_oa_cov, 5),
            "test_oa_id_coverage": round(te_oa_cov, 5),
            "n_het_entity_nodes_df2": int(n_het),
            "cocit_vocab_size": int(cocit_tfidf.shape[1]),
            "bib_vocab_size": int(bib_tfidf.shape[1]),
            "springer_chapter_train_ge_cov": round(float(np.mean(unlab_b3[:n_tr, 0][ge_mask_tr])), 5),
            "springer_chapter_test_cov": round(float(np.mean(unlab_b3[n_tr:, 0])), 5),
        },
    }


def _compute_author_entity_te_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    *,
    ms: Sequence[float] = (1.5, 4.0, 10.0),
    av_m: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly in-fold Author Entity TE + exact history counts (LOO on train_idx, fold-out on val/test)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)
    ents_all = ctx["author_entities"]
    venues_all = ctx["venues_all"]

    y_tr = y_all[train_idx].astype(np.int64)
    g_tr = _GAINS_MAP[y_tr - 1]
    w_tr = (y_tr > 1).astype(np.float64)
    prior_g = float(np.mean(g_tr))
    prior_w = float(np.mean(w_tr))

    # Accumulate statistics strictly on train_idx
    cnt_a: dict[str, int] = defaultdict(int)
    sum_g: dict[str, float] = defaultdict(float)
    sum_w: dict[str, float] = defaultdict(float)
    cnt_l5: dict[str, int] = defaultdict(int)
    cnt_l45: dict[str, int] = defaultdict(int)
    cnt_l1: dict[str, int] = defaultdict(int)

    cnt_av: dict[tuple[str, str], int] = defaultdict(int)
    sum_g_av: dict[tuple[str, str], float] = defaultdict(float)
    sum_w_av: dict[tuple[str, str], float] = defaultdict(float)

    for loc_i, r_idx in enumerate(train_idx.tolist()):
        yv = int(y_tr[loc_i])
        gv = float(g_tr[loc_i])
        wv = float(w_tr[loc_i])
        vt = str(venues_all[r_idx])
        for a in ents_all[r_idx]:
            cnt_a[a] += 1
            sum_g[a] += gv
            sum_w[a] += wv
            if yv == 5:
                cnt_l5[a] += 1
            if yv >= 4:
                cnt_l45[a] += 1
            if yv == 1:
                cnt_l1[a] += 1
            kv = (a, vt)
            cnt_av[kv] += 1
            sum_g_av[kv] += gv
            sum_w_av[kv] += wv

    tr_lookup = {int(r_idx): loc_i for loc_i, r_idx in enumerate(train_idx.tolist())}
    m0, m1, m2 = float(ms[0]), float(ms[1]), float(ms[2])
    col_names = [
        "v8_auth_te_gain_m1p5_max",
        "v8_auth_te_gain_m1p5_mean",
        "v8_auth_te_gain_m1p5_min",
        "v8_auth_te_gain_m1p5_first",
        "v8_auth_te_gain_m1p5_last",
        "v8_auth_te_worth_m1p5_max",
        "v8_auth_te_worth_m1p5_mean",
        "v8_auth_te_worth_m1p5_min",
        "v8_auth_te_worth_m1p5_first",
        "v8_auth_te_worth_m1p5_last",
        "v8_auth_te_gain_m4_max",
        "v8_auth_te_gain_m4_mean",
        "v8_auth_te_worth_m4_max",
        "v8_auth_te_worth_m4_mean",
        "v8_auth_te_gain_m10_max",
        "v8_auth_te_worth_m10_max",
        "v8_auth_max_cnt_L45",
        "v8_auth_max_cnt_L1",
        "v8_auth_sum_cnt_L45_minus_L1",
        "v8_auth_has_seen_L5",
        "v8_auth_has_seen_only_L1",
        "v8_auth_n_train_papers_max",
        "v8_auth_venue_te_gain_m3",
        "v8_auth_venue_te_worth_m3",
    ]
    n_cols = len(col_names)

    def _encode_indices(indices: np.ndarray, is_train_loo: bool) -> np.ndarray:
        out = np.zeros((len(indices), n_cols), dtype=np.float32)
        for out_i, r_idx in enumerate(indices.tolist()):
            ents = ents_all[r_idx]
            if not ents:
                out[out_i, :16] = np.array(
                    [prior_g] * 5 + [prior_w] * 5 + [prior_g] * 2 + [prior_w] * 2 + [prior_g, prior_w],
                    dtype=np.float32,
                )
                out[out_i, 22] = prior_g
                out[out_i, 23] = prior_w
                continue

            sub_y = 0
            sub_g = 0.0
            sub_w = 0.0
            if is_train_loo and r_idx in tr_lookup:
                li = tr_lookup[r_idx]
                sub_y = int(y_tr[li])
                sub_g = float(g_tr[li])
                sub_w = float(w_tr[li])

            vt = str(venues_all[r_idx])
            tg0, tw0, tg1, tw1, tg2, tw2 = [], [], [], [], [], []
            av_g, av_w = [], []
            max_l45, max_l1, sum_diff, max_n = 0.0, 0.0, 0.0, 0.0
            has_l5 = 0.0
            seen_any = False
            only_l1 = True

            for a in ents:
                c = cnt_a.get(a, 0) - (1 if sub_y > 0 else 0)
                sg = sum_g.get(a, 0.0) - sub_g
                sw = sum_w.get(a, 0.0) - sub_w
                c5 = cnt_l5.get(a, 0) - (1 if sub_y == 5 else 0)
                c45 = cnt_l45.get(a, 0) - (1 if sub_y >= 4 else 0)
                c1 = cnt_l1.get(a, 0) - (1 if sub_y == 1 else 0)

                c = max(0, c)
                c5 = max(0, c5)
                c45 = max(0, c45)
                c1 = max(0, c1)
                tg0.append((sg + m0 * prior_g) / (c + m0))
                tw0.append((sw + m0 * prior_w) / (c + m0))
                tg1.append((sg + m1 * prior_g) / (c + m1))
                tw1.append((sw + m1 * prior_w) / (c + m1))
                tg2.append((sg + m2 * prior_g) / (c + m2))
                tw2.append((sw + m2 * prior_w) / (c + m2))

                kv = (a, vt)
                cav = max(0, cnt_av.get(kv, 0) - (1 if sub_y > 0 else 0))
                sg_av = sum_g_av.get(kv, 0.0) - sub_g
                sw_av = sum_w_av.get(kv, 0.0) - sub_w
                av_g.append((sg_av + av_m * prior_g) / (cav + av_m))
                av_w.append((sw_av + av_m * prior_w) / (cav + av_m))

                if c > 0:
                    seen_any = True
                    if c1 < c:
                        only_l1 = False
                max_l45 = max(max_l45, float(c45))
                max_l1 = max(max_l1, float(c1))
                sum_diff += float(c45 - c1)
                max_n = max(max_n, float(c))
                if c5 > 0:
                    has_l5 = 1.0

            out[out_i, 0] = max(tg0)
            out[out_i, 1] = float(np.mean(tg0))
            out[out_i, 2] = min(tg0)
            out[out_i, 3] = tg0[0]
            out[out_i, 4] = tg0[-1]
            out[out_i, 5] = max(tw0)
            out[out_i, 6] = float(np.mean(tw0))
            out[out_i, 7] = min(tw0)
            out[out_i, 8] = tw0[0]
            out[out_i, 9] = tw0[-1]
            out[out_i, 10] = max(tg1)
            out[out_i, 11] = float(np.mean(tg1))
            out[out_i, 12] = max(tw1)
            out[out_i, 13] = float(np.mean(tw1))
            out[out_i, 14] = max(tg2)
            out[out_i, 15] = max(tw2)
            out[out_i, 16] = max_l45
            out[out_i, 17] = max_l1
            out[out_i, 18] = sum_diff
            out[out_i, 19] = has_l5
            out[out_i, 20] = 1.0 if (seen_any and only_l1) else 0.0
            out[out_i, 21] = max_n
            out[out_i, 22] = float(np.mean(av_g))
            out[out_i, 23] = float(np.mean(av_w))
        return out

    return (
        _encode_indices(train_idx, is_train_loo=True),
        _encode_indices(val_idx, is_train_loo=False),
        _encode_indices(test_idx, is_train_loo=False),
        col_names,
    )


def _run_hetero_ppr(
    S_het: csr_matrix,
    n_all: int,
    seed_idx: np.ndarray,
    y_seed: np.ndarray,
    *,
    steps: int = 8,
    alpha: float = 0.65,
) -> np.ndarray:
    """Propagate [p1..p5, gain, worth] from seed_idx on symmetric normalized heterogeneous graph."""
    n_nodes = S_het.shape[0]
    y_arr = y_seed.astype(np.int64)
    prior_probs = np.array([np.mean(y_arr == c) for c in range(1, 6)], dtype=np.float64)
    prior_g = float(np.mean(_GAINS_MAP[y_arr - 1]))
    prior_w = float(np.mean(y_arr > 1))
    prior_vec = np.concatenate([prior_probs, [prior_g, prior_w]])

    # 8th column is mass (indicator of seeded papers) so we normalize out degree bias
    Y0 = np.zeros((n_nodes, 8), dtype=np.float64)
    for loc_i, p_idx in enumerate(seed_idx.tolist()):
        yv = int(y_arr[loc_i])
        Y0[p_idx, yv - 1] = 1.0
        Y0[p_idx, 5] = float(_GAINS_MAP[yv - 1])
        Y0[p_idx, 6] = 1.0 if yv > 1 else 0.0
        Y0[p_idx, 7] = 1.0

    F = Y0.copy()
    for _ in range(int(steps)):
        F = alpha * (S_het @ F) + (1.0 - alpha) * Y0

    # Extract paper rows (0..n_all-1) and normalize by propagated mass with small prior damping
    F_p = F[:n_all, :]
    mass = F_p[:, 7:8]
    damp = 0.05
    out = (F_p[:, :7] + damp * prior_vec[None, :]) / (mass + damp)
    return out.astype(np.float32)


def _compute_hetero_ppr_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    *,
    steps: int = 8,
    alpha: float = 0.65,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly in-fold 2-hop Heterogeneous Graph PPR (inner 5-fold OOF on train_idx)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    n_all = ctx["n_all"]
    S_het = ctx["S_het"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)

    # Full-train propagation for val & test
    full_prop = _run_hetero_ppr(S_het, n_all, train_idx, y_all[train_idx], steps=steps, alpha=alpha)
    X_va = full_prop[val_idx]
    X_te = full_prop[test_idx]

    # Inner 5-fold OOF propagation for train_idx so X_tr never memorizes its own label
    X_tr = np.zeros((len(train_idx), 7), dtype=np.float32)
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    for itr_rel, iva_rel in skf_in.split(np.zeros(len(train_idx)), y_all[train_idx]):
        sub_prop = _run_hetero_ppr(
            S_het, n_all, train_idx[itr_rel], y_all[train_idx[itr_rel]], steps=steps, alpha=alpha
        )
        X_tr[iva_rel] = sub_prop[train_idx[iva_rel]]

    names = [
        "v8_hppr_p1",
        "v8_hppr_p2",
        "v8_hppr_p3",
        "v8_hppr_p4",
        "v8_hppr_p5",
        "v8_hppr_gain",
        "v8_hppr_worth",
    ]
    return X_tr, X_va, X_te, names


def _fit_sparse_cocit_block(
    mat_cocit: csr_matrix,
    mat_joint: csr_matrix,
    tr_idx: np.ndarray,
    eval_idx: np.ndarray,
    y_tr: np.ndarray,
    *,
    knn_k: int = 15,
    cocit_ridge_alpha: float = 12.0,
    cocit_logreg_C: float = 0.50,
    joint_ridge_alpha: float = 10.0,
    joint_logreg_C: float = 0.50,
    seed: int = 42,
) -> np.ndarray:
    """Fit Co-Citation & Joint Bib+CoCit models strictly on tr_idx and score eval_idx."""
    g_tr = _GAINS_MAP[y_tr - 1]
    w_tr = (y_tr > 1).astype(np.int64)
    prior_g = float(np.mean(g_tr))
    prior_w = float(np.mean(w_tr))

    Xc_tr = mat_cocit[tr_idx]
    Xc_ev = mat_cocit[eval_idx]
    Xj_tr = mat_joint[tr_idx]
    Xj_ev = mat_joint[eval_idx]

    n_ev = len(eval_idx)
    out = np.zeros((n_ev, 7), dtype=np.float32)

    # 1. Prototype cosine L5 - L1 on cocit_tfidf
    l5_mask = y_tr == 5
    l1_mask = y_tr == 1
    if np.any(l5_mask) and np.any(l1_mask):
        p5 = np.asarray(Xc_tr[l5_mask].mean(axis=0)).ravel()
        p1 = np.asarray(Xc_tr[l1_mask].mean(axis=0)).ravel()
        p5 /= float(np.linalg.norm(p5)) + 1e-12
        p1 /= float(np.linalg.norm(p1)) + 1e-12
        out[:, 0] = (Xc_ev @ p5 - Xc_ev @ p1).astype(np.float32)

    # 2. Cosine k-NN (k=15) gain & worth on cocit_tfidf
    sims = (Xc_ev @ Xc_tr.T).toarray()
    k_eff = min(int(knn_k), sims.shape[1])
    if k_eff > 0:
        top_idx = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
        row_ar = np.arange(n_ev)[:, None]
        top_sims = np.maximum(sims[row_ar, top_idx], 0.0)
        sim_sum = np.sum(top_sims, axis=1)
        damp = 0.25
        out[:, 1] = ((np.sum(top_sims * g_tr[top_idx], axis=1) + damp * prior_g) / (sim_sum + damp)).astype(np.float32)
        out[:, 2] = ((np.sum(top_sims * w_tr[top_idx], axis=1) + damp * prior_w) / (sim_sum + damp)).astype(np.float32)
    else:
        out[:, 1] = prior_g
        out[:, 2] = prior_w

    # 3. CoCit Ridge & LogReg
    rg_c = Ridge(alpha=float(cocit_ridge_alpha), random_state=int(seed))
    rg_c.fit(Xc_tr, g_tr)
    out[:, 3] = rg_c.predict(Xc_ev).astype(np.float32)

    lr_c = LogisticRegression(C=float(cocit_logreg_C), max_iter=1000, random_state=int(seed))
    lr_c.fit(Xc_tr, w_tr)
    out[:, 4] = lr_c.predict_proba(Xc_ev)[:, 1].astype(np.float32)

    # 4. Joint Bib + CoCit Ridge & LogReg
    rg_j = Ridge(alpha=float(joint_ridge_alpha), random_state=int(seed))
    rg_j.fit(Xj_tr, g_tr)
    out[:, 5] = rg_j.predict(Xj_ev).astype(np.float32)

    lr_j = LogisticRegression(C=float(joint_logreg_C), max_iter=1000, random_state=int(seed))
    lr_j.fit(Xj_tr, w_tr)
    out[:, 6] = lr_j.predict_proba(Xj_ev)[:, 1].astype(np.float32)
    return out


def _compute_cocitation_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    cfg_v8: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly in-fold Co-Citation & Joint Bib+CoCit features (inner 5-fold OOF on train_idx)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)
    kw = dict(
        knn_k=int(cfg_v8.get("cocit_knn_k", 15)),
        cocit_ridge_alpha=float(cfg_v8.get("cocit_ridge_alpha", 12.0)),
        cocit_logreg_C=float(cfg_v8.get("cocit_logreg_C", 0.50)),
        joint_ridge_alpha=float(cfg_v8.get("joint_bib_cocit_ridge_alpha", 10.0)),
        joint_logreg_C=float(cfg_v8.get("joint_bib_cocit_logreg_C", 0.50)),
        seed=int(seed),
    )

    ev_concat = np.concatenate([val_idx, test_idx])
    ev_pred = _fit_sparse_cocit_block(
        ctx["cocit_tfidf"], ctx["joint_bib_cocit_tfidf"], train_idx, ev_concat, y_all[train_idx], **kw
    )
    X_va = ev_pred[: len(val_idx)]
    X_te = ev_pred[len(val_idx) :]

    X_tr = np.zeros((len(train_idx), 7), dtype=np.float32)
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    for itr_rel, iva_rel in skf_in.split(np.zeros(len(train_idx)), y_all[train_idx]):
        X_tr[iva_rel] = _fit_sparse_cocit_block(
            ctx["cocit_tfidf"],
            ctx["joint_bib_cocit_tfidf"],
            train_idx[itr_rel],
            train_idx[iva_rel],
            y_all[train_idx[itr_rel]],
            **kw,
        )

    names = [
        "v8_oof_cocit_cos_L5_minus_L1",
        "v8_oof_cocit_knn_gain_k15",
        "v8_oof_cocit_knn_worth_k15",
        "v8_oof_cocit_ridge_gain",
        "v8_oof_cocit_logreg_worth",
        "v8_oof_bib_plus_cocit_joint_ridge",
        "v8_oof_bib_plus_cocit_joint_logreg",
    ]
    return X_tr, X_va, X_te, names


def _compute_springer_track_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    cfg_v8: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Strictly in-fold Springer ISBN TE, (doi_prefix, venue, year) TE & local session k-NN (LOO on train_idx)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)

    isbn_all = ctx["springer_isbn_all"]
    pvy_all = ctx["prefix_vy_key"]
    tg_all = ctx["track_group_key"]
    tpos_all = ctx["track_pos"]

    y_tr = y_all[train_idx].astype(np.int64)
    g_tr = _GAINS_MAP[y_tr - 1]
    w_tr = (y_tr > 1).astype(np.float64)
    prior_g = float(np.mean(g_tr))
    prior_w = float(np.mean(w_tr))

    m_isbn = float(cfg_v8.get("springer_isbn_te_m", 5.0))
    m_pvy = float(cfg_v8.get("prefix_vy_te_m", 5.0))
    ks = [int(k) for k in cfg_v8.get("springer_knn_ks", (2, 4, 6))]
    m_knn = float(cfg_v8.get("springer_knn_prior_m", 3.0))

    # Accumulate ISBN and prefix_vy stats on train_idx
    isbn_cnt: dict[str, int] = defaultdict(int)
    isbn_sg: dict[str, float] = defaultdict(float)
    isbn_sw: dict[str, float] = defaultdict(float)
    pvy_cnt: dict[str, int] = defaultdict(int)
    pvy_sg: dict[str, float] = defaultdict(float)
    pvy_sw: dict[str, float] = defaultdict(float)
    tg_members: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)

    tr_lookup = {int(r_idx): loc_i for loc_i, r_idx in enumerate(train_idx.tolist())}
    for loc_i, r_idx in enumerate(train_idx.tolist()):
        gv = float(g_tr[loc_i])
        wv = float(w_tr[loc_i])
        ib = str(isbn_all[r_idx])
        if ib != "none":
            isbn_cnt[ib] += 1
            isbn_sg[ib] += gv
            isbn_sw[ib] += wv
        pk = str(pvy_all[r_idx])
        pvy_cnt[pk] += 1
        pvy_sg[pk] += gv
        pvy_sw[pk] += wv
        tg = str(tg_all[r_idx])
        if tg and tpos_all[r_idx] > 0:
            tg_members[tg].append((r_idx, float(tpos_all[r_idx]), gv, wv))

    names = [
        "v8_oof_te_springer_isbn_gain_m5",
        "v8_oof_te_springer_isbn_worth_m5",
        "v8_oof_te_prefix_vy_gain_m5",
        "v8_oof_te_prefix_vy_worth_m5",
    ]
    for k_v in ks:
        names.extend([f"v8_oof_track_knn_gain_k{k_v}", f"v8_oof_track_knn_worth_k{k_v}"])

    def _encode(indices: np.ndarray, is_train_loo: bool) -> np.ndarray:
        out = np.zeros((len(indices), len(names)), dtype=np.float32)
        for out_i, r_idx in enumerate(indices.tolist()):
            sub_one = is_train_loo and (r_idx in tr_lookup)
            sub_g = float(g_tr[tr_lookup[r_idx]]) if sub_one else 0.0
            sub_w = float(w_tr[tr_lookup[r_idx]]) if sub_one else 0.0

            # 1. Springer ISBN TE
            ib = str(isbn_all[r_idx])
            if ib != "none":
                c = max(0, isbn_cnt.get(ib, 0) - (1 if sub_one else 0))
                out[out_i, 0] = (isbn_sg.get(ib, 0.0) - sub_g + m_isbn * prior_g) / (c + m_isbn)
                out[out_i, 1] = (isbn_sw.get(ib, 0.0) - sub_w + m_isbn * prior_w) / (c + m_isbn)
            else:
                out[out_i, 0] = prior_g
                out[out_i, 1] = prior_w

            # 2. (doi_prefix, venue, year) TE
            pk = str(pvy_all[r_idx])
            cp = max(0, pvy_cnt.get(pk, 0) - (1 if sub_one else 0))
            pvy_g_val = (pvy_sg.get(pk, 0.0) - sub_g + m_pvy * prior_g) / (cp + m_pvy)
            pvy_w_val = (pvy_sw.get(pk, 0.0) - sub_w + m_pvy * prior_w) / (cp + m_pvy)
            out[out_i, 2] = pvy_g_val
            out[out_i, 3] = pvy_w_val

            # 3. Local Proceedings Session k-NN (chapter distance or KR track distance)
            tg = str(tg_all[r_idx])
            pos = float(tpos_all[r_idx])
            mems = tg_members.get(tg, [])
            if tg and pos > 0 and mems:
                dists_g_w = [
                    (abs(pos - m_pos), m_g, m_w)
                    for m_idx, m_pos, m_g, m_w in mems
                    if not (sub_one and m_idx == r_idx)
                ]
                dists_g_w.sort(key=lambda t: t[0])
                for ki, k_v in enumerate(ks):
                    nbrs = dists_g_w[:k_v]
                    if nbrs:
                        ws_n = [1.0 / (1.0 + d) for d, _, _ in nbrs]
                        w_sum = float(sum(ws_n))
                        g_num = float(sum(wt * mg for wt, (_, mg, _) in zip(ws_n, nbrs)))
                        w_num = float(sum(wt * mw for wt, (_, _, mw) in zip(ws_n, nbrs)))
                        out[out_i, 4 + 2 * ki] = (g_num + m_knn * pvy_g_val) / (w_sum + m_knn)
                        out[out_i, 5 + 2 * ki] = (w_num + m_knn * pvy_w_val) / (w_sum + m_knn)
                    else:
                        out[out_i, 4 + 2 * ki] = pvy_g_val
                        out[out_i, 5 + 2 * ki] = pvy_w_val
            else:
                for ki in range(len(ks)):
                    out[out_i, 4 + 2 * ki] = pvy_g_val
                    out[out_i, 5 + 2 * ki] = pvy_w_val
        return out

    return (
        _encode(train_idx, is_train_loo=True),
        _encode(val_idx, is_train_loo=False),
        _encode(test_idx, is_train_loo=False),
        names,
    )


def compute_dm_v8_new_blocks_for_fold(
    ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    y_all: np.ndarray,
    cfg_v8: dict[str, Any],
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, list[str]]]:
    """Compute all 3 new Data Mining v8 feature blocks strictly for one fold (zero leakage)."""
    n_tr_tot = ctx["n_tr"]
    n_te = ctx["n_te"]
    test_idx = np.arange(n_tr_tot, n_tr_tot + n_te, dtype=np.int64)

    # Unlabeled blocks
    b1_u_tr, b1_u_va, b1_u_te = ctx["unlab_b1"][train_idx], ctx["unlab_b1"][val_idx], ctx["unlab_b1"][test_idx]
    b2_u_tr, b2_u_va, b2_u_te = ctx["unlab_b2"][train_idx], ctx["unlab_b2"][val_idx], ctx["unlab_b2"][test_idx]
    b3_u_tr, b3_u_va, b3_u_te = ctx["unlab_b3"][train_idx], ctx["unlab_b3"][val_idx], ctx["unlab_b3"][test_idx]

    # Supervised in-fold blocks
    b1_te_tr, b1_te_va, b1_te_te, b1_te_names = _compute_author_entity_te_fold(
        ctx,
        train_idx,
        val_idx,
        y_all,
        ms=tuple(float(x) for x in cfg_v8.get("author_te_ms", (1.5, 4.0, 10.0))),
        av_m=float(cfg_v8.get("author_venue_te_m", 3.0)),
    )
    b1_ppr_tr, b1_ppr_va, b1_ppr_te, b1_ppr_names = _compute_hetero_ppr_fold(
        ctx,
        train_idx,
        val_idx,
        y_all,
        steps=int(cfg_v8.get("ppr_steps", 8)),
        alpha=float(cfg_v8.get("ppr_alpha", 0.65)),
        seed=seed,
    )
    b2_oof_tr, b2_oof_va, b2_oof_te, b2_oof_names = _compute_cocitation_fold(
        ctx, train_idx, val_idx, y_all, cfg_v8, seed=seed + 100
    )
    b3_oof_tr, b3_oof_va, b3_oof_te, b3_oof_names = _compute_springer_track_fold(
        ctx, train_idx, val_idx, y_all, cfg_v8
    )

    X_tr = np.hstack([b1_u_tr, b1_te_tr, b1_ppr_tr, b2_u_tr, b2_oof_tr, b3_u_tr, b3_oof_tr]).astype(np.float32)
    X_va = np.hstack([b1_u_va, b1_te_va, b1_ppr_va, b2_u_va, b2_oof_va, b3_u_va, b3_oof_va]).astype(np.float32)
    X_te = np.hstack([b1_u_te, b1_te_te, b1_ppr_te, b2_u_te, b2_oof_te, b3_u_te, b3_oof_te]).astype(np.float32)

    b1_cols = list(ctx["b1_unlab_names"]) + b1_te_names + b1_ppr_names
    b2_cols = list(ctx["b2_unlab_names"]) + b2_oof_names
    b3_cols = list(ctx["b3_unlab_names"]) + b3_oof_names
    all_names = b1_cols + b2_cols + b3_cols
    return X_tr, X_va, X_te, all_names, {"block1_author_entity": b1_cols, "block2_cocitation": b2_cols, "block3_springer_track": b3_cols}


def _build_l2_true_clean_base_context(
    cfg: ProjectConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    v5_l2_npz: Any,
    keep_base_idx: list[int],
    keep_base_names: list[str],
    s15: dict[str, Any],
) -> dict[str, Any]:
    """Prepare clean label-free base matrices + fold-recomputable OOF helpers for L2_true_author_group."""
    # Identify which kept base features are strictly label-free (constant across folds of v5_l2)
    X_te_f0 = v5_l2_npz["X_te_0"][:, keep_base_idx]
    X_te_f1 = v5_l2_npz["X_te_1"][:, keep_base_idx]
    is_label_free = [
        (not nm.startswith(("oof_", "dv3_te_", "dv_"))) and (not ("_ridge_" in nm or "_logreg_" in nm))
        and bool(np.allclose(X_te_f0[:, i], X_te_f1[:, i], atol=1e-6, equal_nan=True))
        for i, nm in enumerate(keep_base_names)
    ]
    lf_idx = [i for i, ok in enumerate(is_label_free) if ok]
    lf_names = [keep_base_names[i] for i in lf_idx]

    # Reconstruct full (n_tr, len(lf_idx)) label-free train matrix from fold 0 train_idx + val_idx
    n_tr = len(train_df)
    X_lf_tr = np.zeros((n_tr, len(lf_idx)), dtype=np.float32)
    tr0 = v5_l2_npz["train_idx_0"].astype(np.int64)
    va0 = v5_l2_npz["val_idx_0"].astype(np.int64)
    X_lf_tr[tr0] = v5_l2_npz["X_tr_0"][:, keep_base_idx][:, lf_idx]
    X_lf_tr[va0] = v5_l2_npz["X_va_0"][:, keep_base_idx][:, lf_idx]
    # Fill any lt713 rows excluded from fold 0 train_idx using fold 1
    covered = np.zeros(n_tr, dtype=bool)
    covered[tr0] = True
    covered[va0] = True
    if not np.all(covered):
        tr1 = v5_l2_npz["train_idx_1"].astype(np.int64)
        X_lf_tr[tr1] = v5_l2_npz["X_tr_1"][:, keep_base_idx][:, lf_idx]
    X_lf_te = X_te_f0[:, lf_idx].astype(np.float32)

    # Prepare zero-leakage dual-view clean context (frozen embeddings -> fold-local OOF linear probes)
    s7_cfg_p = cfg.project_root / "configs" / "session7.yaml"
    dv_ctx = prepare_clean_dual_view_context(
        cfg=cfg,
        config_path=s7_cfg_p if s7_cfg_p.exists() else None,
        train_df=train_df,
        test_df=test_df,
    )
    v3_df = pd.read_parquet(s15["deep_enrichment_v3_path"])
    v3_tr = _align_split_df(train_df, v3_df, "train")
    v3_te = _align_split_df(test_df, v3_df, "test")

    te_cols = list(_DEEP_V3_TE_STRING_COLS)
    tr_tokens = {col: [_tokenize_comma_field(v) for v in v3_tr[col].tolist()] for col in te_cols}
    te_tokens = {col: [_tokenize_comma_field(v) for v in v3_te[col].tolist()] for col in te_cols}

    s1_dir = Path(s15["artifacts_dir"])
    doi_tr = pd.read_parquet(s1_dir / "doi_forensics_train.parquet")
    doi_te = pd.read_parquet(s1_dir / "doi_forensics_test.parquet")
    enr_all = pd.read_parquet(s15["external_enrichment_path"])
    struct_tr, struct_te, struct_names, tok_tr, tok_te, tok_names = build_session3_itemset_matrices(
        train_df, test_df, doi_tr, doi_te, enrichment_df=enr_all
    )
    struct_tr, struct_te, struct_names = _augment_itemset_matrices_with_deep_v3(
        struct_tr, struct_te, struct_names, v3_tr, v3_te
    )
    inner_groups = build_duplicate_group_ids(train_df)
    inner_strata = _build_strata(train_df)

    return {
        "X_lf_tr": X_lf_tr,
        "X_lf_te": X_lf_te,
        "lf_names": lf_names,
        "dv_ctx": dv_ctx,
        "tr_tokens": tr_tokens,
        "te_tokens": te_tokens,
        "te_cols": te_cols,
        "struct_tr": struct_tr,
        "struct_te": struct_te,
        "struct_names": struct_names,
        "tok_tr": tok_tr,
        "tok_te": tok_te,
        "tok_names": tok_names,
        "inner_groups": inner_groups,
        "inner_strata": inner_strata,
        "n_te": len(test_df),
    }


def _compute_l2_true_base_fold(
    base_ctx: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    train_weights: np.ndarray,
    y_all: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute strictly fold-local clean base OOF features for one L2_true_author_group fold."""
    X_lf_tr = base_ctx["X_lf_tr"][train_idx]
    X_lf_va = base_ctx["X_lf_tr"][val_idx]
    X_lf_te = base_ctx["X_lf_te"]
    test_idx_rel = np.arange(base_ctx["n_te"], dtype=np.int64)

    # 1. Dual-View Clean (strictly fold-local; inner 5-fold OOF for train_idx!)
    dv_batches, dv_names = compute_clean_dual_view_block(
        fit_idx=train_idx,
        fit_weights=train_weights,
        eval_idx_batches=[val_idx, test_idx_rel],
        is_test_batch=[False, True],
        ctx=base_ctx["dv_ctx"],
    )
    dv_va, dv_te = dv_batches[0], dv_batches[1]
    dv_tr = np.zeros((len(train_idx), len(dv_names)), dtype=np.float32)
    skf_in = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))
    for itr_rel, iva_rel in skf_in.split(np.zeros(len(train_idx)), y_all[train_idx]):
        sub_b, _ = compute_clean_dual_view_block(
            fit_idx=train_idx[itr_rel],
            fit_weights=train_weights[itr_rel],
            eval_idx_batches=[train_idx[iva_rel]],
            is_test_batch=[False],
            ctx=base_ctx["dv_ctx"],
        )
        dv_tr[iva_rel] = sub_b[0]

    # 2. Deep v3 TE fold block (handles inner-CV OOF on train_idx automatically)
    te_tr, te_evals, te_names = compute_deep_v3_te_fold_block(
        fit_idx=train_idx,
        fit_weights=train_weights,
        eval_batches=[val_idx, test_idx_rel],
        is_test_batch=[False, True],
        tr_tokens=base_ctx["tr_tokens"],
        te_tokens=base_ctx["te_tokens"],
        te_cols=base_ctx["te_cols"],
        y_all=y_all,
        inner_groups=base_ctx["inner_groups"],
        inner_strata=base_ctx["inner_strata"],
        te_m_smooth=10.0,
        inner_cv_folds=5,
        seed=int(seed),
    )
    te_va, te_te = te_evals[0], te_evals[1]

    # 3. Upgraded CARs fold block (handles inner-CV OOF on train_idx automatically)
    car_tr, car_va, car_te = compute_upgraded_cars_fold_block(
        fit_idx=train_idx,
        val_idx=val_idx,
        struct_tr=base_ctx["struct_tr"],
        struct_te=base_ctx["struct_te"],
        tok_tr=base_ctx["tok_tr"],
        tok_te=base_ctx["tok_te"],
        struct_names=base_ctx["struct_names"],
        tok_names=base_ctx["tok_names"],
        y_all=y_all,
        inner_groups=base_ctx["inner_groups"],
        inner_strata=base_ctx["inner_strata"],
        min_support=0.012,
        min_lift=1.18,
        max_len=3,
        top_terms=350,
        inner_cv_folds=5,
        seed=int(seed),
    )
    car_names = [
        "oof_car_l5_max_lift",
        "oof_car_l5_sum_sup_lift",
        "oof_car_l5_count",
        "oof_car_l1_max_lift",
        "oof_car_l1_sum_sup_lift",
        "oof_car_l1_count",
        "oof_car_net_lift_score",
    ]

    X_tr = np.hstack([X_lf_tr, dv_tr, te_tr, car_tr]).astype(np.float32)
    X_va = np.hstack([X_lf_va, dv_va, te_va, car_va]).astype(np.float32)
    X_te = np.hstack([X_lf_te, dv_te, te_te, car_te]).astype(np.float32)
    names = list(base_ctx["lf_names"]) + list(dv_names) + list(te_names) + car_names
    return X_tr, X_va, X_te, names


def _build_cat_and_text_arrays(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ctx: dict[str, Any],
    s15: dict[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Build CatBoost categorical (5) and text (4) arrays including springer_isbn & citing_venues_top5."""
    s1_dir = Path(s15["artifacts_dir"])
    doi_tr = pd.read_parquet(s1_dir / "doi_forensics_train.parquet")
    doi_te = pd.read_parquet(s1_dir / "doi_forensics_test.parquet")
    v3_df = pd.read_parquet(s15["deep_enrichment_v3_path"])
    v3_tr = _align_split_df(train_df, v3_df, "train")
    v3_te = _align_split_df(test_df, v3_df, "test")

    n_tr = len(train_df)
    cat_names = ["springer_isbn", "doi_prefix", "sub_venue", "venue", "auth_missing"]
    cat_tr = np.column_stack(
        [
            ctx["springer_isbn_all"][:n_tr].astype(str),
            doi_tr["doi_prefix"].fillna("none").astype(str).to_numpy(),
            doi_tr["sub_venue"].fillna("unknown").astype(str).to_numpy(),
            train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(),
            train_df["is_author_missing"].fillna(0).astype(int).astype(str).to_numpy(),
        ]
    )
    cat_te = np.column_stack(
        [
            ctx["springer_isbn_all"][n_tr:].astype(str),
            doi_te["doi_prefix"].fillna("none").astype(str).to_numpy(),
            doi_te["sub_venue"].fillna("unknown").astype(str).to_numpy(),
            test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(),
            test_df["is_author_missing"].fillna(0).astype(int).astype(str).to_numpy(),
        ]
    )

    text_names = ["clean_title", "author_career_topics_summary", "cited_venues_top5", "citing_venues_top5"]
    text_tr = np.column_stack(
        [
            train_df["clean_title"].fillna("").astype(str).to_numpy(),
            v3_tr["author_career_topics_summary"].fillna("").astype(str).to_numpy(),
            v3_tr["cited_venues_top5"].fillna("").astype(str).to_numpy(),
            v3_tr["citing_venues_top5"].fillna("").astype(str).to_numpy(),
        ]
    )
    text_te = np.column_stack(
        [
            test_df["clean_title"].fillna("").astype(str).to_numpy(),
            v3_te["author_career_topics_summary"].fillna("").astype(str).to_numpy(),
            v3_te["cited_venues_top5"].fillna("").astype(str).to_numpy(),
            v3_te["citing_venues_top5"].fillna("").astype(str).to_numpy(),
        ]
    )
    return cat_names, cat_tr, cat_te, text_names, text_tr, text_te


def build_or_load_dm_v8_caches(
    cfg: ProjectConfig | None = None,
    config_path: str | Path = "configs/session15_dm.yaml",
    *,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build (or load cached) DM v8 feature matrices for L1, L2_legacy, and L2_true_author_group."""
    eff_cfg = cfg if cfg is not None else load_config(config_path)
    s15 = load_session15_dm_settings(eff_cfg, config_path=config_path)
    cfg_v8 = dict(s15["dm_v8_features"])
    seed = int(s15["seed"])
    set_global_determinism(seed, use_gpu=False)

    out_dir = Path(s15["artifacts_s15_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    p_l1 = out_dir / "dm_v8_features_l1.npz"
    p_l2_leg = out_dir / "dm_v8_features_l2_legacy.npz"
    p_l2_true = out_dir / "dm_v8_features_l2_true.npz"
    p_audit = out_dir / "dm_v8_feature_audit.json"

    if (not force_rebuild) and p_l1.exists() and p_l2_leg.exists() and p_l2_true.exists() and p_audit.exists():
        _LOGGER.info("Loaded cached Session 15 DM v8 feature matrices from %s", out_dir)
        return {
            "l1_path": p_l1,
            "l2_legacy_path": p_l2_leg,
            "l2_true_path": p_l2_true,
            "audit_path": p_audit,
            "audit": json.loads(p_audit.read_text(encoding="utf-8")),
        }

    s1_dir = Path(s15["artifacts_dir"])
    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    test_df = pd.read_parquet(s1_dir / "test_clean.parquet")
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    id_thresh = int(s15["id_threshold"])
    ge_mask = ids_all >= id_thresh
    ge_indices = np.flatnonzero(ge_mask).astype(np.int64)
    global_to_ge = np.full(len(train_df), -1, dtype=np.int64)
    global_to_ge[ge_indices] = np.arange(len(ge_indices), dtype=np.int64)

    ctx = build_dm_v8_context(train_df, test_df, s15)
    cat_names, cat_tr, cat_te, text_names, text_tr, text_te = _build_cat_and_text_arrays(
        train_df, test_df, ctx, s15
    )

    v5_l1 = np.load(s15["pure_tabular_v5_l1_path"], allow_pickle=True)
    v5_l2 = np.load(s15["pure_tabular_v5_l2_path"], allow_pickle=True)
    v5_names = [str(x) for x in v5_l1["feature_names"]]
    drop_set = set(str(x) for x in cfg_v8.get("drop_broken_s1_coauth_cols", []))
    keep_base_idx = [i for i, nm in enumerate(v5_names) if nm not in drop_set]
    keep_base_names = [v5_names[i] for i in keep_base_idx]

    # Assert zero Block A / LLM / fine-tuned neural encoder cols in base
    for nm in keep_base_names:
        if any(nm.startswith(pfx) for pfx in _FORBIDDEN_BLOCK_A_PREFIXES):
            raise ValueError(f"Forbidden Block A / LLM feature detected in DM v8 base: {nm}")

    max_cols = int(cfg_v8.get("max_total_cols", 280))

    # --- 1. Build L1 (exact 25 folds aligned with pure_tabular_v5_l1.npz) ---
    n_l1_folds = int(np.asarray(v5_l1["n_folds"]).ravel()[0])
    l1_payload: dict[str, Any] = {
        "layer": np.array("l1"),
        "n_folds": np.array([n_l1_folds], dtype=np.int64),
        "cat_feature_names": np.array(cat_names, dtype=object),
        "text_feature_names": np.array(text_names, dtype=object),
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "ids_all": ids_all,
        "y_all": y_all,
        "global_to_ge": global_to_ge,
    }
    new_v8_names: list[str] = []
    block_map: dict[str, list[str]] = {}
    oof_new_sum = np.zeros((len(ge_indices), 1), dtype=np.float64)
    oof_new_cnt = np.zeros(len(ge_indices), dtype=np.float64)

    for fi in range(n_l1_folds):
        tr_idx = v5_l1[f"train_idx_{fi}"].astype(np.int64)
        va_idx = v5_l1[f"val_idx_{fi}"].astype(np.int64)
        tr_w = v5_l1[f"train_weights_{fi}"].astype(np.float32)
        rep_i = int(np.asarray(v5_l1[f"repeat_idx_{fi}"]).ravel()[0])
        fld_i = int(np.asarray(v5_l1[f"fold_idx_{fi}"]).ravel()[0])

        n_tr_b, n_va_b, n_te_b, n_names, bmap = compute_dm_v8_new_blocks_for_fold(
            ctx, tr_idx, va_idx, y_all, cfg_v8, seed=seed + 17 * fi
        )
        if fi == 0:
            new_v8_names = n_names
            block_map = bmap
            oof_new_sum = np.zeros((len(ge_indices), len(new_v8_names)), dtype=np.float64)
            # Cap base columns if needed to stay strictly <= max_total_cols
            avail_base = max_cols - len(new_v8_names)
            if len(keep_base_idx) > avail_base:
                keep_base_idx = keep_base_idx[:avail_base]
                keep_base_names = keep_base_names[:avail_base]

        X_tr_f = np.hstack([v5_l1[f"X_tr_{fi}"][:, keep_base_idx], n_tr_b]).astype(np.float32)
        X_va_f = np.hstack([v5_l1[f"X_va_{fi}"][:, keep_base_idx], n_va_b]).astype(np.float32)
        X_te_f = np.hstack([v5_l1[f"X_te_{fi}"][:, keep_base_idx], n_te_b]).astype(np.float32)

        l1_payload[f"repeat_idx_{fi}"] = np.array(rep_i, dtype=np.int64)
        l1_payload[f"fold_idx_{fi}"] = np.array(fld_i, dtype=np.int64)
        l1_payload[f"train_idx_{fi}"] = tr_idx
        l1_payload[f"val_idx_{fi}"] = va_idx
        l1_payload[f"train_weights_{fi}"] = tr_w
        l1_payload[f"X_tr_{fi}"] = X_tr_f
        l1_payload[f"X_va_{fi}"] = X_va_f
        l1_payload[f"X_te_{fi}"] = X_te_f

        va_ge = global_to_ge[va_idx]
        oof_new_sum[va_ge] += n_va_b.astype(np.float64)
        oof_new_cnt[va_ge] += 1.0

    full_l1_names = keep_base_names + new_v8_names
    assert len(full_l1_names) <= max_cols, f"DM v8 feature count {len(full_l1_names)} > {max_cols}"
    l1_payload["feature_names"] = np.array(full_l1_names, dtype=object)
    l1_payload["new_v8_feature_names"] = np.array(new_v8_names, dtype=object)
    np.savez_compressed(p_l1, **l1_payload)

    # --- 2. Build L2_legacy (exact 5 folds aligned with pure_tabular_v5_l2.npz) ---
    n_l2_leg = int(np.asarray(v5_l2["n_folds"]).ravel()[0])
    l2_leg_payload: dict[str, Any] = {
        "layer": np.array("l2_legacy"),
        "n_folds": np.array([n_l2_leg], dtype=np.int64),
        "feature_names": np.array(full_l1_names, dtype=object),
        "new_v8_feature_names": np.array(new_v8_names, dtype=object),
        "cat_feature_names": np.array(cat_names, dtype=object),
        "text_feature_names": np.array(text_names, dtype=object),
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "ids_all": ids_all,
        "y_all": y_all,
        "global_to_ge": global_to_ge,
    }
    for fi in range(n_l2_leg):
        tr_idx = v5_l2[f"train_idx_{fi}"].astype(np.int64)
        va_idx = v5_l2[f"val_idx_{fi}"].astype(np.int64)
        tr_w = v5_l2[f"train_weights_{fi}"].astype(np.float32)
        n_tr_b, n_va_b, n_te_b, _, _ = compute_dm_v8_new_blocks_for_fold(
            ctx, tr_idx, va_idx, y_all, cfg_v8, seed=seed + 500 + 17 * fi
        )
        l2_leg_payload[f"repeat_idx_{fi}"] = np.array(0, dtype=np.int64)
        l2_leg_payload[f"fold_idx_{fi}"] = np.array(fi, dtype=np.int64)
        l2_leg_payload[f"train_idx_{fi}"] = tr_idx
        l2_leg_payload[f"val_idx_{fi}"] = va_idx
        l2_leg_payload[f"train_weights_{fi}"] = tr_w
        l2_leg_payload[f"X_tr_{fi}"] = np.hstack([v5_l2[f"X_tr_{fi}"][:, keep_base_idx], n_tr_b]).astype(np.float32)
        l2_leg_payload[f"X_va_{fi}"] = np.hstack([v5_l2[f"X_va_{fi}"][:, keep_base_idx], n_va_b]).astype(np.float32)
        l2_leg_payload[f"X_te_{fi}"] = np.hstack([v5_l2[f"X_te_{fi}"][:, keep_base_idx], n_te_b]).astype(np.float32)
    np.savez_compressed(p_l2_leg, **l2_leg_payload)

    # --- 3. Build L2_true_author_group (entity-resolved 0% overlap splits, 100% fold-local OOF!) ---
    tr_author_ents = ctx["author_entities"][: len(train_df)]
    l2_true_ep_only = bool(cfg_v8.get("l2_true_endpoints_only", True))
    l2_true_splits, l2_true_stats = build_true_author_group_splits(
        train_df,
        author_entity_lists=tr_author_ents,
        n_splits=int(cfg_v8.get("n_splits", 5)),
        seed=seed,
        w_lt713=0.5,
        id_threshold=id_thresh,
        endpoints_only=l2_true_ep_only,
    )
    _, l2_true_all_auth_stats = build_true_author_group_splits(
        train_df,
        author_entity_lists=tr_author_ents,
        n_splits=int(cfg_v8.get("n_splits", 5)),
        seed=seed,
        w_lt713=0.5,
        id_threshold=id_thresh,
        endpoints_only=False,
    )

    base_l2t_ctx = _build_l2_true_clean_base_context(
        eff_cfg, train_df, test_df, v5_l2, keep_base_idx, keep_base_names, s15
    )
    l2_true_payload: dict[str, Any] = {
        "layer": np.array("l2_true_author_group"),
        "n_folds": np.array(len(l2_true_splits), dtype=np.int64),
        "new_v8_feature_names": np.array(new_v8_names, dtype=object),
        "cat_feature_names": np.array(cat_names, dtype=object),
        "text_feature_names": np.array(text_names, dtype=object),
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "ids_all": ids_all,
        "y_all": y_all,
        "global_to_ge": global_to_ge,
    }
    l2t_feat_names: list[str] = []
    for fi, sp in enumerate(l2_true_splits):
        b_tr, b_va, b_te, b_names = _compute_l2_true_base_fold(
            base_l2t_ctx, sp.train_idx, sp.val_idx, sp.train_weights, y_all, seed=seed + 900 + 17 * fi
        )
        n_tr_b, n_va_b, n_te_b, _, _ = compute_dm_v8_new_blocks_for_fold(
            ctx, sp.train_idx, sp.val_idx, y_all, cfg_v8, seed=seed + 1000 + 17 * fi
        )
        if fi == 0:
            l2t_feat_names = b_names + new_v8_names
        l2_true_payload[f"repeat_idx_{fi}"] = np.array(0, dtype=np.int64)
        l2_true_payload[f"fold_idx_{fi}"] = np.array(fi, dtype=np.int64)
        l2_true_payload[f"train_idx_{fi}"] = sp.train_idx
        l2_true_payload[f"val_idx_{fi}"] = sp.val_idx
        l2_true_payload[f"train_weights_{fi}"] = sp.train_weights
        l2_true_payload[f"X_tr_{fi}"] = np.hstack([b_tr, n_tr_b]).astype(np.float32)
        l2_true_payload[f"X_va_{fi}"] = np.hstack([b_va, n_va_b]).astype(np.float32)
        l2_true_payload[f"X_te_{fi}"] = np.hstack([b_te, n_te_b]).astype(np.float32)
    l2_true_payload["feature_names"] = np.array(l2t_feat_names, dtype=object)
    np.savez_compressed(p_l2_true, **l2_true_payload)

    # --- 4. Univariate AUC & Block Standalone Linear-Probe Audit (on ge713 OOF) ---
    oof_new_avg = oof_new_sum / np.maximum(oof_new_cnt[:, None], 1.0)
    y_ge = y_all[ge_indices]
    yb_ge = (y_ge > 1).astype(np.int64)
    univariate_aucs: dict[str, float] = {}
    for ci, nm in enumerate(new_v8_names):
        col = np.nan_to_num(oof_new_avg[:, ci], nan=0.0, posinf=0.0, neginf=0.0)
        if np.std(col) < 1e-12:
            auc_v = 0.5
        else:
            auc_raw = float(roc_auc_score(yb_ge, col))
            auc_v = max(auc_raw, 1.0 - auc_raw)
        univariate_aucs[nm] = round(auc_v, 5)

    top_univariate = sorted(univariate_aucs.items(), key=lambda kv: kv[1], reverse=True)

    # Standalone block OOF LogReg AUC (strictly 5-fold on ge713)
    block_standalone_auc: dict[str, float] = {}
    name_to_ci = {nm: i for i, nm in enumerate(new_v8_names)}
    skf_eval = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for b_label, b_cols in [
        *block_map.items(),
        ("all_new_dm_v8_blocks", new_v8_names),
    ]:
        c_idxs = [name_to_ci[c] for c in b_cols if c in name_to_ci]
        X_sub = np.nan_to_num(oof_new_avg[:, c_idxs], nan=0.0)
        mu_s = np.mean(X_sub, axis=0)
        sd_s = np.std(X_sub, axis=0) + 1e-8
        X_std = (X_sub - mu_s) / sd_s
        oof_p = np.zeros(len(yb_ge), dtype=np.float64)
        for itr, iva in skf_eval.split(X_std, yb_ge):
            clf = LogisticRegression(C=0.25, max_iter=1000, random_state=seed)
            clf.fit(X_std[itr], yb_ge[itr])
            oof_p[iva] = clf.predict_proba(X_std[iva])[:, 1]
        block_standalone_auc[b_label] = round(float(roc_auc_score(yb_ge, oof_p)), 5)

    # Verify zero-leakage invariance on Fold 0: mutate val_idx labels and assert delta == 0.0
    tr0 = v5_l1["train_idx_0"].astype(np.int64)
    va0 = v5_l1["val_idx_0"].astype(np.int64)
    y_mut = y_all.copy()
    y_mut[va0] = 6 - y_mut[va0]
    _, va_orig, te_orig, _, _ = compute_dm_v8_new_blocks_for_fold(ctx, tr0, va0, y_all, cfg_v8, seed=seed)
    _, va_mut, te_mut, _, _ = compute_dm_v8_new_blocks_for_fold(ctx, tr0, va0, y_mut, cfg_v8, seed=seed)
    max_leak_va = float(np.max(np.abs(va_orig - va_mut)))
    max_leak_te = float(np.max(np.abs(te_orig - te_mut)))

    audit_payload = {
        "session": "session15_dm_v8",
        "n_l1_total_cols": len(full_l1_names),
        "n_base_clean_cols": len(keep_base_names),
        "n_new_dm_v8_cols": len(new_v8_names),
        "n_l2_true_total_cols": len(l2t_feat_names),
        "zero_block_a_cols": True,
        "entity_graph_stats": ctx["entity_graph_stats"],
        "l2_true_author_group_stats_endpoints": l2_true_stats,
        "l2_true_author_group_stats_all_authors": l2_true_all_auth_stats,
        "zero_leakage_label_perturbation_max_diff_va": max_leak_va,
        "zero_leakage_label_perturbation_max_diff_te": max_leak_te,
        "block_standalone_oof_auc": block_standalone_auc,
        "top20_univariate_aucs": top_univariate[:20],
        "all_univariate_aucs": univariate_aucs,
        "block_feature_names": block_map,
    }
    p_audit.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    _LOGGER.info(
        "Built DM v8 caches: L1=%d cols, L2_true=%d cols | leak_delta=%.1e | block AUCs=%s",
        len(full_l1_names),
        len(l2t_feat_names),
        max(max_leak_va, max_leak_te),
        block_standalone_auc,
    )
    return {
        "l1_path": p_l1,
        "l2_legacy_path": p_l2_leg,
        "l2_true_path": p_l2_true,
        "audit_path": p_audit,
        "audit": audit_payload,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Session 15 Data Mining v8 Feature Caches (0 API calls).")
    parser.add_argument("--config", type=str, default="configs/session15_dm.yaml")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    cfg = load_config(args.config)
    res = build_or_load_dm_v8_caches(cfg=cfg, config_path=args.config, force_rebuild=args.force_rebuild)
    print(json.dumps(res["audit"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

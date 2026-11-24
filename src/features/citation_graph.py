"""Pillar 7: Citation graph, bibliographic coupling, and scholarly metadata OOF features (Session 3)."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

from src.features.oof_text_meta import (
    _fit_predict_nbsvm,
    _safe_fit_predict_logreg,
    _weighted_l2_centroid,
)
from src.features.text_mining import _pad_or_fit_svd
from src.utils.config import resolve_project_root

if TYPE_CHECKING:
    from src.utils.config import ProjectConfig

WITHIN_VENUE_CITATION_COLS: tuple[str, ...] = (
    "cit_pctl_in_vy",
    "cit_zscore_in_vy",
    "cit_infl_pctl_in_vy",
    "cit_refs_pctl_in_vy",
    "cit_pages_pctl_in_vy",
    "cit_recent2y_pctl_in_vy",
    "cit_is_top10pct_in_vy",
    "cit_is_zero_and_old",
    "cited_ai_ml_ratio",
)


def _load_citation_v2_cfg(cfg: ProjectConfig | None = None) -> dict[str, Any]:
    """Read `citation_v2` block from configs/session5.yaml with safe defaults."""
    defaults: dict[str, Any] = {
        "compact_svd_dim": 8,
        "full_svd_dim": 32,
        "univariate_auc_min": 0.56,
        "old_paper_min_age_years": 3,
        "reference_year": 2026,
        "zscore_clip": 4.0,
        "top10_pctl_threshold": 0.90,
    }
    root = getattr(cfg, "project_root", None) or resolve_project_root()
    s5_path = Path(root) / "configs" / "session5.yaml"
    if s5_path.exists():
        try:
            with s5_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            block = raw.get("citation_v2") or {}
            if isinstance(block, dict):
                defaults.update(block)
        except Exception:
            pass
    return defaults


def _identity_tokens(tokens: list[str]) -> list[str]:
    """Return pre-tokenized items unchanged for TfidfVectorizer."""
    return tokens


def _resolve_enrichment_path(cfg: ProjectConfig) -> Path:
    """Resolve scholarly_enrichment.parquet path from ProjectConfig."""
    raw_path = getattr(cfg, "external_enrichment_path", None)
    if not raw_path:
        raw_paths = getattr(cfg, "_raw_paths", {}) or {}
        raw_path = raw_paths.get(
            "external_enrichment_path",
            "data/external/scholarly_enrichment.parquet",
        )
    p = Path(raw_path)
    if not p.is_absolute():
        p = cfg.project_root / p
    return p


def _align_single_split(
    df: pd.DataFrame,
    enr_split: pd.DataFrame,
    split_name: str,
) -> pd.DataFrame:
    """Align enrichment rows for one split strictly by row_idx (and check id match)."""
    if len(df) == 0:
        return enr_split.iloc[:0].copy()

    enr_sorted = enr_split.sort_values("row_idx").reset_index(drop=True)
    if len(df) == len(enr_sorted):
        expected_idx = np.arange(len(df), dtype=np.int64)
        got_idx = enr_sorted["row_idx"].to_numpy(dtype=np.int64)
        if not np.array_equal(got_idx, expected_idx):
            raise ValueError(
                f"Enrichment split '{split_name}' row_idx mismatch: expected 0..{len(df) - 1}."
            )
        if "id" in df.columns and "id" in enr_sorted.columns:
            df_ids = df["id"].to_numpy(dtype=np.int64)
            enr_ids = enr_sorted["id"].to_numpy(dtype=np.int64)
            if not np.array_equal(df_ids, enr_ids):
                mismatch = int(np.flatnonzero(df_ids != enr_ids)[0])
                raise ValueError(
                    f"Enrichment split '{split_name}' ID mismatch at row {mismatch}: "
                    f"df.id={df_ids[mismatch]} vs enr.id={enr_ids[mismatch]}"
                )
        aligned = enr_sorted.copy()
        aligned.index = df.index
        return aligned

    # Subset support (e.g., unit tests on sliced train_df/test_df): align strictly by unique id.
    if "id" not in df.columns or "id" not in enr_sorted.columns:
        raise ValueError(
            f"Enrichment split '{split_name}' length mismatch ({len(df)} vs {len(enr_sorted)}) "
            "and missing 'id' column for subset alignment."
        )
    if not enr_sorted["id"].is_unique:
        raise ValueError(
            f"Enrichment split '{split_name}' has duplicate IDs; cannot align subset."
        )
    enr_indexed = enr_sorted.set_index("id", drop=False)
    req_ids = df["id"].to_numpy(dtype=np.int64)
    missing = [int(i) for i in req_ids if int(i) not in enr_indexed.index]
    if missing:
        raise ValueError(
            f"Enrichment split '{split_name}' missing {len(missing)} IDs (first={missing[0]})."
        )
    aligned = enr_indexed.loc[req_ids].copy()
    aligned.index = df.index
    return aligned


def load_enrichment_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load data/external/scholarly_enrichment.parquet aligned strictly by (split, row_idx) and id."""
    enr_path = _resolve_enrichment_path(cfg)
    if not enr_path.exists():
        raise FileNotFoundError(f"Scholarly enrichment parquet not found: {enr_path}")
    enr_df = pd.read_parquet(enr_path)
    return _resolve_enrichment_splits(train_df, test_df, enr_df, cfg)


def _resolve_enrichment_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load or align provided enrichment_df to (train_df, test_df)."""
    if enrichment_df is None:
        return load_enrichment_split(train_df, test_df, cfg)

    if "split" in enrichment_df.columns:
        enr_tr = enrichment_df[enrichment_df["split"] == "train"]
        enr_te = enrichment_df[enrichment_df["split"] == "test"]
        return (
            _align_single_split(train_df, enr_tr, "train"),
            _align_single_split(test_df, enr_te, "test"),
        )

    n_train = len(train_df)
    n_test = len(test_df)
    if len(enrichment_df) != n_train + n_test:
        raise ValueError(
            f"Expected enrichment_df of length {n_train + n_test} (or with 'split' column), "
            f"got {len(enrichment_df)}."
        )
    enr_tr = enrichment_df.iloc[:n_train].copy()
    enr_te = enrichment_df.iloc[n_train:].copy()
    if "id" in train_df.columns and "id" in enr_tr.columns:
        if not np.array_equal(
            train_df["id"].to_numpy(dtype=np.int64),
            enr_tr["id"].to_numpy(dtype=np.int64),
        ):
            raise ValueError("Provided enrichment_df train IDs do not match train_df.")
    if "id" in test_df.columns and "id" in enr_te.columns:
        if not np.array_equal(
            test_df["id"].to_numpy(dtype=np.int64),
            enr_te["id"].to_numpy(dtype=np.int64),
        ):
            raise ValueError("Provided enrichment_df test IDs do not match test_df.")
    enr_tr.index = train_df.index
    enr_te.index = test_df.index
    return enr_tr, enr_te


def _safe_json_list(raw: Any, *, lower: bool = False) -> list[str]:
    """Parse a JSON list string into deduplicated non-empty strings."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if isinstance(raw, (list, tuple)):
        items = raw
    else:
        s = str(raw).strip()
        if not s or s == "[]":
            return []
        try:
            items = json.loads(s)
        except json.JSONDecodeError:
            return []
        if not isinstance(items, list):
            return []
    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        if it is None:
            continue
        val = str(it).strip()
        if lower:
            val = val.lower()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _normalize_canonical_ref(ref: str) -> str:
    """Normalize canonical reference prefix/casing for exact lookup."""
    s = ref.strip()
    if s.startswith("DOI:"):
        return "DOI:" + s[4:].strip().lower()
    if s.startswith("OA:"):
        return "OA:" + s[3:].strip().upper()
    if s.startswith("S2:"):
        return "S2:" + s[3:].strip().lower()
    return s


def _safe_json_counts_by_year(raw: Any) -> dict[int, int]:
    """Parse counts_by_year_json into {year: count}."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        obj = raw
    else:
        s = str(raw).strip()
        if not s or s == "{}":
            return {}
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            return {}
        if not isinstance(obj, dict):
            return {}
    out: dict[int, int] = {}
    for k, v in obj.items():
        try:
            out[int(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def _build_token_list_tfidf(
    token_lists: list[list[str]],
    min_df: int = 2,
) -> csr_matrix:
    """Fit L2-normalized TfidfVectorizer over pre-tokenized string lists."""
    n_docs = len(token_lists)
    if n_docs == 0 or not any(token_lists):
        return csr_matrix((n_docs, 0), dtype=np.float32)

    eff_min_df = min_df if n_docs >= max(10, min_df) else 1
    for df_thresh in (eff_min_df, 1):
        vec = TfidfVectorizer(
            tokenizer=_identity_tokens,
            preprocessor=_identity_tokens,
            token_pattern=None,
            lowercase=False,
            min_df=df_thresh,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        try:
            mat = vec.fit_transform(token_lists).tocsr().astype(np.float32)
            if mat.shape[1] > 0:
                return normalize(mat, norm="l2", axis=1).astype(np.float32).tocsr()
        except ValueError:
            continue
    return csr_matrix((n_docs, 0), dtype=np.float32)


def _within_vy_pctl(values: np.ndarray, vy_groups: pd.Series) -> np.ndarray:
    """Compute within-(venue, year) percentile rank in [0, 1]."""
    s = pd.Series(values, dtype=np.float64)
    pctl = s.groupby(vy_groups, sort=False).rank(pct=True, method="average")
    return np.nan_to_num(pctl.to_numpy(dtype=np.float32), nan=0.5, posinf=1.0, neginf=0.0).astype(np.float32)


def _within_vy_zscore(values: np.ndarray, vy_groups: pd.Series, clip_val: float = 4.0) -> np.ndarray:
    """Compute within-(venue, year) z-score clipped to [-clip_val, clip_val]."""
    s = pd.Series(values, dtype=np.float64)
    grp = s.groupby(vy_groups, sort=False)
    mu = grp.transform("mean")
    sd = grp.transform("std").fillna(0.0)
    z = np.where(sd.to_numpy() > 1e-9, (s.to_numpy() - mu.to_numpy()) / np.maximum(sd.to_numpy(), 1e-9), 0.0)
    z = np.clip(np.nan_to_num(z, nan=0.0, posinf=clip_val, neginf=-clip_val), -clip_val, clip_val)
    return z.astype(np.float32)


def compute_within_venue_citation_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    cfg: ProjectConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly unlabeled within-(venue, year) citation features over train + test."""
    cit_cfg = _load_citation_v2_cfg(cfg)
    ref_year = int(cit_cfg.get("reference_year", 2026))
    old_min_age = int(cit_cfg.get("old_paper_min_age_years", 3))
    z_clip = float(cit_cfg.get("zscore_clip", 4.0))
    top10_thresh = float(cit_cfg.get("top10_pctl_threshold", 0.90))

    n_train = len(train_df)
    all_df = pd.concat([train_df.reset_index(drop=True), test_df.reset_index(drop=True)], ignore_index=True)
    all_enr = pd.concat([enr_tr.reset_index(drop=True), enr_te.reset_index(drop=True)], ignore_index=True)

    venues = all_df["venue"].fillna("unknown").astype(str).str.strip().str.lower()
    years = all_df["year"].fillna(ref_year).to_numpy(dtype=np.int64)
    vy_groups = venues + "_" + pd.Series(years).astype(str)

    cited_by = np.maximum(0.0, all_enr["cited_by_count"].fillna(0).to_numpy(dtype=np.float64))
    influential = np.maximum(0.0, all_enr["influential_citation_count"].fillna(0).to_numpy(dtype=np.float64))
    n_refs = np.maximum(0.0, all_enr["n_canonical_refs"].fillna(0).to_numpy(dtype=np.float64))

    biblio_raw = all_enr["biblio_pages"].fillna(-1).to_numpy(dtype=np.float64)
    biblio_pages = np.where(biblio_raw > 0.0, np.clip(biblio_raw, 0.0, 200.0), 0.0)

    cby_all = [_safe_json_counts_by_year(raw) for raw in all_enr["counts_by_year_json"].tolist()]
    recent_2y_min_yr = ref_year - 2
    recent_2y = np.array(
        [float(sum(cnt for yr, cnt in cby.items() if yr >= recent_2y_min_yr)) for cby in cby_all],
        dtype=np.float64,
    )

    cit_pctl = _within_vy_pctl(cited_by, vy_groups)
    cit_zscore = _within_vy_zscore(np.log1p(cited_by), vy_groups, clip_val=z_clip)
    infl_pctl = _within_vy_pctl(influential, vy_groups)
    refs_pctl = _within_vy_pctl(n_refs, vy_groups)
    pages_pctl = _within_vy_pctl(biblio_pages, vy_groups)
    recent2y_pctl = _within_vy_pctl(recent_2y, vy_groups)

    is_top10 = ((cit_pctl >= top10_thresh) & (cited_by > 0.0)).astype(np.float32)
    is_zero_old = (((ref_year - years) >= old_min_age) & (cited_by <= 0.0)).astype(np.float32)

    if "cited_ai_ml_ratio" in all_enr.columns:
        ai_ml_ratio = np.clip(
            np.nan_to_num(all_enr["cited_ai_ml_ratio"].to_numpy(dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        ).astype(np.float32)
    else:
        ai_ml_ratio = np.zeros(len(all_df), dtype=np.float32)

    wv_all = pd.DataFrame(
        {
            "cit_pctl_in_vy": cit_pctl,
            "cit_zscore_in_vy": cit_zscore,
            "cit_infl_pctl_in_vy": infl_pctl,
            "cit_refs_pctl_in_vy": refs_pctl,
            "cit_pages_pctl_in_vy": pages_pctl,
            "cit_recent2y_pctl_in_vy": recent2y_pctl,
            "cit_is_top10pct_in_vy": is_top10,
            "cit_is_zero_and_old": is_zero_old,
            "cited_ai_ml_ratio": ai_ml_ratio,
        },
        dtype=np.float32,
    ).replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)

    wv_tr = wv_all.iloc[:n_train].copy()
    wv_te = wv_all.iloc[n_train:].copy()
    wv_tr.index = train_df.index
    wv_te.index = test_df.index
    return wv_tr, wv_te


def select_session5_compact_citation_cols(
    all_cit_cols: list[str] | tuple[str, ...],
    oof_df: pd.DataFrame,
    y_ge: np.ndarray,
    auc_min: float = 0.56,
    compact_svd_dim: int = 8,
) -> list[str]:
    """Select compact Session 5 citation columns: cit_svd_0..7 + within-venue + OOF cols with AUC > auc_min."""
    y_arr = np.asarray(y_ge, dtype=np.int64)
    uniq = set(np.unique(y_arr).tolist())
    y_worth = y_arr if uniq <= {0, 1} else (y_arr > 1).astype(np.int64)
    has_two_classes = len(np.unique(y_worth)) > 1

    keep_svd = {f"cit_svd_{i}" for i in range(int(compact_svd_dim))}
    within_set = set(WITHIN_VENUE_CITATION_COLS)

    selected: list[str] = []
    seen: set[str] = set()
    for col in all_cit_cols:
        c = str(col)
        if c in seen:
            continue
        if c in keep_svd or c in within_set:
            seen.add(c)
            selected.append(c)
            continue
        if c.startswith("oof_cit_") and c in oof_df.columns and has_two_classes:
            vals = np.nan_to_num(oof_df[c].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if np.std(vals) > 1e-12:
                raw_auc = float(roc_auc_score(y_worth, vals))
                uni_auc = max(raw_auc, 1.0 - raw_auc)
                if uni_auc > float(auc_min):
                    seen.add(c)
                    selected.append(c)
    return selected


def prepare_citation_graph_context(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None,
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, csr_matrix, csr_matrix, dict[str, Any]]:
    """Build transductive unlabeled citation/bibliographic features and OOF lookup context.

    No target labels are read or used anywhere in this function.
    """
    seed = int(getattr(cfg, "seed", 42))
    enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)

    n_train = len(train_df)
    n_test = len(test_df)
    n_total = n_train + n_test

    all_enr = pd.concat([enr_tr, enr_te], ignore_index=True)
    all_years = np.concatenate(
        [
            train_df["year"].to_numpy(dtype=np.float64),
            test_df["year"].to_numpy(dtype=np.float64),
        ]
    )

    refs_all: list[list[str]] = [
        [_normalize_canonical_ref(r) for r in _safe_json_list(raw, lower=False)]
        for raw in all_enr["canonical_refs_json"].tolist()
    ]
    topics_all: list[list[str]] = [
        _safe_json_list(raw, lower=True) for raw in all_enr["topics_json"].tolist()
    ]
    insts_all: list[list[str]] = [
        _safe_json_list(raw, lower=True)
        for raw in all_enr["institutions_json"].tolist()
    ]
    cby_all: list[dict[int, int]] = [
        _safe_json_counts_by_year(raw)
        for raw in all_enr["counts_by_year_json"].tolist()
    ]

    # 1. L2-normalized TF-IDF over canonical_refs + TruncatedSVD(32)
    x_refs_l2 = _build_token_list_tfidf(refs_all, min_df=2)
    svd_emb, svd_var_explained = _pad_or_fit_svd(x_refs_l2, n_components=32, seed=seed)
    x_refs_l2_tr = x_refs_l2[:n_train].tocsr()
    x_refs_l2_te = x_refs_l2[n_train:].tocsr()

    # 2. L2-normalized sparse TF-IDF over topics + institutions
    ti_tokens = [
        [f"TOPIC:{t}" for t in ts] + [f"INST:{ins}" for ins in inss]
        for ts, inss in zip(topics_all, insts_all)
    ]
    x_ti = _build_token_list_tfidf(ti_tokens, min_df=2)
    x_topics_inst_tr = x_ti[:n_train].tocsr()
    x_topics_inst_te = x_ti[n_train:].tocsr()

    # 3. Unlabeled numeric columns (float32, zero NaNs)
    cited_by = np.maximum(
        0.0, all_enr["cited_by_count"].fillna(0).to_numpy(dtype=np.float64)
    )
    influential = np.maximum(
        0.0, all_enr["influential_citation_count"].fillna(0).to_numpy(dtype=np.float64)
    )
    n_canon_refs = np.maximum(
        0.0, all_enr["n_canonical_refs"].fillna(0).to_numpy(dtype=np.float64)
    )
    ref_cnt_api = np.maximum(
        0.0, all_enr["reference_count_api"].fillna(0).to_numpy(dtype=np.float64)
    )
    biblio_raw = all_enr["biblio_pages"].fillna(-1).to_numpy(dtype=np.float64)
    biblio_pages = np.where(biblio_raw > 0.0, np.clip(biblio_raw, 0.0, 200.0), 0.0)
    has_pages = (biblio_raw > 0.0).astype(np.float32)

    has_abstract = (
        all_enr["has_abstract"].fillna(0).to_numpy(dtype=np.float32) > 0
    ).astype(np.float32)
    has_tldr = (
        all_enr["has_tldr"].fillna(0).to_numpy(dtype=np.float32) > 0
    ).astype(np.float32)
    has_abs_or_tldr = (
        all_enr["has_abstract_or_tldr"].fillna(0).to_numpy(dtype=np.float32) > 0
    ).astype(np.float32)
    has_refs = (n_canon_refs > 0.0).astype(np.float32)

    rec_n_authors = np.maximum(
        0.0, all_enr["recovered_n_authors"].fillna(0).to_numpy(dtype=np.float32)
    )
    n_topics = np.array([float(len(ts)) for ts in topics_all], dtype=np.float32)
    n_insts = np.array([float(len(inss)) for inss in insts_all], dtype=np.float32)

    recent_2y_count = np.array(
        [float(sum(cnt for yr, cnt in cby.items() if yr >= 2024)) for cby in cby_all],
        dtype=np.float64,
    )
    recent_2y_share = recent_2y_count / np.maximum(1.0, cited_by)

    unlab_dict: dict[str, np.ndarray] = {
        f"cit_svd_{i}": svd_emb[:, i].astype(np.float32) for i in range(32)
    }
    unlab_dict.update(
        {
            "cit_log_cited_by": np.log1p(cited_by).astype(np.float32),
            "cit_citations_per_year": (
                cited_by / np.maximum(1.0, 2026.0 - all_years)
            ).astype(np.float32),
            "cit_influential_count": influential.astype(np.float32),
            "cit_influential_ratio": (
                influential / np.maximum(1.0, cited_by)
            ).astype(np.float32),
            "cit_log_n_refs": np.log1p(n_canon_refs).astype(np.float32),
            "cit_log_ref_count_api": np.log1p(ref_cnt_api).astype(np.float32),
            "cit_biblio_pages": biblio_pages.astype(np.float32),
            "cit_has_pages": has_pages,
            "cit_has_abstract": has_abstract,
            "cit_has_tldr": has_tldr,
            "cit_has_abstract_or_tldr": has_abs_or_tldr,
            "cit_has_refs": has_refs,
            "cit_recovered_n_authors": rec_n_authors,
            "cit_n_topics": n_topics,
            "cit_n_institutions": n_insts,
            "cit_recent_2y_count": recent_2y_count.astype(np.float32),
            "cit_recent_2y_share": recent_2y_share.astype(np.float32),
        }
    )

    unlab_all_df = (
        pd.DataFrame(unlab_dict, dtype=np.float32)
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
        .astype(np.float32)
    )
    X_cit_unlab_tr = unlab_all_df.iloc[:n_train].copy()
    X_cit_unlab_te = unlab_all_df.iloc[n_train:].copy()
    X_cit_unlab_tr.index = train_df.index
    X_cit_unlab_te.index = test_df.index

    wv_tr, wv_te = compute_within_venue_citation_features(train_df, test_df, enr_tr, enr_te, cfg=cfg)
    X_cit_unlab_tr = pd.concat([X_cit_unlab_tr, wv_tr], axis=1).astype(np.float32)
    X_cit_unlab_te = pd.concat([X_cit_unlab_te, wv_te], axis=1).astype(np.float32)

    # 4. Precompute exact paper-to-paper citation lookup tables (no self-loops)
    id_to_indices: defaultdict[str, list[int]] = defaultdict(list)
    dois = all_enr["resolved_doi"].fillna("").astype(str).tolist()
    oa_ids = all_enr["openalex_id"].fillna("").astype(str).tolist()
    s2_ids = all_enr["s2_paper_id"].fillna("").astype(str).tolist()

    for idx in range(n_total):
        d = dois[idx].strip().lower()
        if d:
            id_to_indices[f"DOI:{d}"].append(idx)
        oa = oa_ids[idx].strip().upper()
        if oa:
            id_to_indices[f"OA:{oa}"].append(idx)
        s2 = s2_ids[idx].strip().lower()
        if s2:
            id_to_indices[f"S2:{s2}"].append(idx)

    cites_sets: list[set[int]] = [set() for _ in range(n_total)]
    cited_by_sets: list[set[int]] = [set() for _ in range(n_total)]
    for u in range(n_total):
        for ref in refs_all[u]:
            for v in id_to_indices.get(ref, ()):
                if v != u:
                    cites_sets[u].add(v)
                    cited_by_sets[v].add(u)

    cites_tuple = [tuple(sorted(s)) for s in cites_sets]
    cited_by_tuple = [tuple(sorted(s)) for s in cited_by_sets]
    direct_neighbors = [
        tuple(sorted(cites_sets[u] | cited_by_sets[u])) for u in range(n_total)
    ]

    refs_norm_sq_tr = np.asarray(
        x_refs_l2_tr.multiply(x_refs_l2_tr).sum(axis=1), dtype=np.float32
    ).ravel()
    refs_norm_sq_te = np.asarray(
        x_refs_l2_te.multiply(x_refs_l2_te).sum(axis=1), dtype=np.float32
    ).ravel()

    y_all = (
        train_df["Label"].to_numpy(dtype=np.int32)
        if "Label" in train_df.columns
        else np.zeros(n_train, dtype=np.int32)
    )

    ctx: dict[str, Any] = {
        "seed": seed,
        "n_train": n_train,
        "n_test": n_test,
        "n_total": n_total,
        "y_all": y_all,
        "x_refs_l2_tr": x_refs_l2_tr,
        "x_refs_l2_te": x_refs_l2_te,
        "refs_norm_sq_tr": refs_norm_sq_tr,
        "refs_norm_sq_te": refs_norm_sq_te,
        "x_topics_inst_tr": x_topics_inst_tr,
        "x_topics_inst_te": x_topics_inst_te,
        "cites": cites_tuple,
        "cited_by": cited_by_tuple,
        "direct_neighbors": direct_neighbors,
        "id_to_indices": dict(id_to_indices),
        "topics_all": topics_all,
        "insts_all": insts_all,
        "refs_vocab_size": int(x_refs_l2.shape[1]),
        "topics_inst_vocab_size": int(x_ti.shape[1]),
        "refs_svd_var_explained": float(svd_var_explained),
        "n_internal_edges": int(sum(len(s) for s in cites_tuple)),
    }
    return X_cit_unlab_tr, X_cit_unlab_te, x_refs_l2_tr, x_refs_l2_te, ctx


def compute_citation_graph_oof_block(
    fit_idx: np.ndarray,
    fit_weights: np.ndarray,
    eval_idx_batches: list[np.ndarray],
    is_test_batch: list[bool],
    ctx: dict[str, Any],
) -> tuple[list[np.ndarray], list[str]]:
    """Compute strictly leak-free Pillar 7 citation-graph OOF features using ONLY fit_idx labels."""
    fit_i = np.asarray(fit_idx, dtype=np.int64)
    w_fit = np.asarray(fit_weights, dtype=np.float64)
    if len(fit_i) > 0 and float(np.sum(w_fit)) <= 0.0:
        w_fit = np.ones(len(fit_i), dtype=np.float64)

    n_train = int(ctx["n_train"])
    seed = int(ctx["seed"])
    y_all = ctx["y_all"]
    y_fit = y_all[fit_i].astype(np.int32)

    g_fit = ((y_fit - 1.0) / 4.0).astype(np.float64)
    worth_fit = (y_fit > 1).astype(np.int32)
    worth_fit_f = worth_fit.astype(np.float64)
    l5_fit = (y_fit == 5).astype(np.float64)
    l45_fit = (y_fit >= 4).astype(np.float64)
    l1_fit = (y_fit == 1).astype(np.float64)

    if len(fit_i) > 0:
        prior_gain = float(np.average(g_fit, weights=w_fit))
        prior_worth = float(np.average(worth_fit_f, weights=w_fit))
    else:
        prior_gain = 0.5
        prior_worth = 0.5

    # O(1) lookup from paper index in [0..n_total-1] -> position in fit_i
    fit_pos_map: dict[int, int] = {int(p): pos for pos, p in enumerate(fit_i.tolist())}

    # Pre-accumulate EB Target Encoding sums on fit_i for institutions and topics (m=10.0)
    topics_all: list[list[str]] = ctx["topics_all"]
    insts_all: list[list[str]] = ctx["insts_all"]
    inst_w: defaultdict[str, float] = defaultdict(float)
    inst_g: defaultdict[str, float] = defaultdict(float)
    inst_wo: defaultdict[str, float] = defaultdict(float)
    topic_w: defaultdict[str, float] = defaultdict(float)
    topic_g: defaultdict[str, float] = defaultdict(float)
    topic_wo: defaultdict[str, float] = defaultdict(float)

    for pos, p_idx in enumerate(fit_i.tolist()):
        wt = float(w_fit[pos])
        gv = float(g_fit[pos])
        wv = float(worth_fit_f[pos])
        for ins in insts_all[p_idx]:
            inst_w[ins] += wt
            inst_g[ins] += wt * gv
            inst_wo[ins] += wt * wv
        for top in topics_all[p_idx]:
            topic_w[top] += wt
            topic_g[top] += wt * gv
            topic_wo[top] += wt * wv

    x_refs_l2_tr: csr_matrix = ctx["x_refs_l2_tr"]
    x_refs_l2_te: csr_matrix = ctx["x_refs_l2_te"]
    refs_norm_sq_tr: np.ndarray = ctx["refs_norm_sq_tr"]
    refs_norm_sq_te: np.ndarray = ctx["refs_norm_sq_te"]

    x_refs_fit = x_refs_l2_tr[fit_i]
    n_fit = x_refs_fit.shape[0]
    n_ref_cols = x_refs_fit.shape[1]

    c_l5 = _weighted_l2_centroid(x_refs_fit, y_fit == 5, w_fit)
    c_l45 = _weighted_l2_centroid(x_refs_fit, y_fit >= 4, w_fit)
    c_l1 = _weighted_l2_centroid(x_refs_fit, y_fit == 1, w_fit)

    eval_x_refs: list[csr_matrix] = []
    eval_norm_sq: list[np.ndarray] = []
    eval_global_indices: list[list[int]] = []

    for ev_idx, is_te in zip(eval_idx_batches, is_test_batch):
        ev_arr = np.asarray(ev_idx, dtype=np.int64)
        if is_te:
            eval_x_refs.append(x_refs_l2_te[ev_arr])
            eval_norm_sq.append(refs_norm_sq_te[ev_arr])
            eval_global_indices.append([n_train + int(i) for i in ev_arr.tolist()])
        else:
            eval_x_refs.append(x_refs_l2_tr[ev_arr])
            eval_norm_sq.append(refs_norm_sq_tr[ev_arr])
            eval_global_indices.append([int(i) for i in ev_arr.tolist()])

    # OOF Sparse Linear on x_refs_l2
    if n_ref_cols > 0 and n_fit > 0:
        ridge = Ridge(alpha=6.0, random_state=seed)
        ridge.fit(x_refs_fit, g_fit, sample_weight=w_fit)
        ridge_preds = [ridge.predict(x).astype(np.float32) for x in eval_x_refs]
        logreg_preds = _safe_fit_predict_logreg(
            x_refs_fit, worth_fit, w_fit, eval_x_refs, c_val=0.5, seed=seed
        )
        nbsvm_preds = _fit_predict_nbsvm(
            x_refs_fit, worth_fit, w_fit, eval_x_refs, c_val=0.5, seed=seed
        )
    else:
        ridge_preds = [
            np.full(x.shape[0], prior_gain, dtype=np.float32) for x in eval_x_refs
        ]
        logreg_preds = [
            np.full(x.shape[0], prior_worth, dtype=np.float32) for x in eval_x_refs
        ]
        nbsvm_preds = [
            np.full(x.shape[0], prior_worth, dtype=np.float32) for x in eval_x_refs
        ]

    knn_ks = (3, 7, 15)
    col_names: list[str] = [
        "oof_cit_dir_count",
        "oof_cit_dir_n_l5",
        "oof_cit_dir_n_l45",
        "oof_cit_dir_n_l1",
        "oof_cit_dir_mean_gain",
        "oof_cit_dir_worth_rate",
        "oof_cit_dir_net_l45_l1",
        "oof_cit_cos_L5",
        "oof_cit_cos_L45",
        "oof_cit_cos_L1",
        "oof_cit_cos_L5_minus_L1",
        "oof_cit_cos_L45_minus_L1",
    ]
    for k in knn_ks:
        col_names.extend([f"oof_cit_knn_gain_k{k}", f"oof_cit_knn_worth_k{k}"])
    col_names.extend(
        [
            "oof_cit_ridge_gain",
            "oof_cit_logreg_worth",
            "oof_cit_nbsvm_worth",
            "oof_cit_te_inst_gain_max",
            "oof_cit_te_inst_gain_mean",
            "oof_cit_te_inst_worth_max",
            "oof_cit_te_inst_worth_mean",
            "oof_cit_te_topic_gain_max",
            "oof_cit_te_topic_gain_mean",
            "oof_cit_te_topic_worth_max",
            "oof_cit_te_topic_worth_mean",
        ]
    )

    direct_neighbors: list[tuple[int, ...]] = ctx["direct_neighbors"]
    g_fit_f32 = g_fit.astype(np.float32)
    worth_fit_f32 = worth_fit_f.astype(np.float32)
    te_m = 10.0

    outputs: list[np.ndarray] = []
    for b_idx, (x_ev, norm_sq_ev, g_indices) in enumerate(
        zip(eval_x_refs, eval_norm_sq, eval_global_indices)
    ):
        n_ev = len(g_indices)
        if n_ev == 0:
            outputs.append(np.zeros((0, len(col_names)), dtype=np.float32))
            continue

        # 1. Direct citation link signals (to papers in fit_idx, excluding self)
        dir_mat = np.empty((n_ev, 7), dtype=np.float32)
        te_mat = np.empty((n_ev, 8), dtype=np.float32)
        for r, u in enumerate(g_indices):
            d_w = 0.0
            d_l5 = 0.0
            d_l45 = 0.0
            d_l1 = 0.0
            d_g = 0.0
            d_wo = 0.0
            for v in direct_neighbors[u]:
                if v == u:
                    continue
                pos = fit_pos_map.get(v)
                if pos is None:
                    continue
                wt = float(w_fit[pos])
                d_w += wt
                d_l5 += wt * float(l5_fit[pos])
                d_l45 += wt * float(l45_fit[pos])
                d_l1 += wt * float(l1_fit[pos])
                d_g += wt * float(g_fit[pos])
                d_wo += wt * float(worth_fit_f[pos])

            dir_mat[r, 0] = np.float32(d_w)
            dir_mat[r, 1] = np.float32(d_l5)
            dir_mat[r, 2] = np.float32(d_l45)
            dir_mat[r, 3] = np.float32(d_l1)
            dir_mat[r, 4] = np.float32((d_g + 3.0 * prior_gain) / (d_w + 3.0))
            dir_mat[r, 5] = np.float32((d_wo + 3.0 * prior_worth) / (d_w + 3.0))
            dir_mat[r, 6] = np.float32((d_l45 - d_l1) / (d_w + 1.0))

            # 4. Empirical-Bayes TE (m=10.0) for institutions & topics
            inss = insts_all[u]
            if not inss:
                ig_max, ig_mean = prior_gain, prior_gain
                iw_max, iw_mean = prior_worth, prior_worth
            else:
                ig_vals = [
                    (inst_g[ins] + te_m * prior_gain) / (inst_w[ins] + te_m)
                    for ins in inss
                ]
                iw_vals = [
                    (inst_wo[ins] + te_m * prior_worth) / (inst_w[ins] + te_m)
                    for ins in inss
                ]
                ig_max = max(ig_vals)
                ig_mean = sum(ig_vals) / len(ig_vals)
                iw_max = max(iw_vals)
                iw_mean = sum(iw_vals) / len(iw_vals)

            tops = topics_all[u]
            if not tops:
                tg_max, tg_mean = prior_gain, prior_gain
                tw_max, tw_mean = prior_worth, prior_worth
            else:
                tg_vals = [
                    (topic_g[top] + te_m * prior_gain) / (topic_w[top] + te_m)
                    for top in tops
                ]
                tw_vals = [
                    (topic_wo[top] + te_m * prior_worth) / (topic_w[top] + te_m)
                    for top in tops
                ]
                tg_max = max(tg_vals)
                tg_mean = sum(tg_vals) / len(tg_vals)
                tw_max = max(tw_vals)
                tw_mean = sum(tw_vals) / len(tw_vals)

            te_mat[r, 0] = np.float32(ig_max)
            te_mat[r, 1] = np.float32(ig_mean)
            te_mat[r, 2] = np.float32(iw_max)
            te_mat[r, 3] = np.float32(iw_mean)
            te_mat[r, 4] = np.float32(tg_max)
            te_mat[r, 5] = np.float32(tg_mean)
            te_mat[r, 6] = np.float32(tw_max)
            te_mat[r, 7] = np.float32(tw_mean)

        # 2. Bibliographic coupling centroids & weighted cosine k-NN on x_refs_l2
        if n_ref_cols > 0:
            cos_l5 = np.asarray(x_ev @ c_l5, dtype=np.float32).ravel()
            cos_l45 = np.asarray(x_ev @ c_l45, dtype=np.float32).ravel()
            cos_l1 = np.asarray(x_ev @ c_l1, dtype=np.float32).ravel()
        else:
            cos_l5 = np.zeros(n_ev, dtype=np.float32)
            cos_l45 = np.zeros(n_ev, dtype=np.float32)
            cos_l1 = np.zeros(n_ev, dtype=np.float32)

        feats: list[np.ndarray] = [
            dir_mat,
            np.column_stack(
                [cos_l5, cos_l45, cos_l1, cos_l5 - cos_l1, cos_l45 - cos_l1]
            ).astype(np.float32),
        ]

        has_ref_norm = norm_sq_ev > 1e-12
        if n_ref_cols > 0 and n_fit > 0:
            sim_mat = (x_ev @ x_refs_fit.T).toarray().astype(np.float32)
            for k in knn_ks:
                k_eff = min(k, n_fit)
                if k_eff == n_fit:
                    top_idx = np.broadcast_to(
                        np.arange(n_fit, dtype=np.int64), (n_ev, n_fit)
                    )
                else:
                    top_idx = np.argpartition(-sim_mat, kth=k_eff - 1, axis=1)[
                        :, :k_eff
                    ]
                top_sims = np.take_along_axis(sim_mat, top_idx, axis=1)
                k_weights = np.maximum(top_sims, 0.0) * w_fit[top_idx]
                w_tot = k_weights.sum(axis=1)
                valid_mask = (w_tot > 1e-12) & has_ref_norm
                safe_denom = np.maximum(w_tot, 1e-12)
                knn_g = np.where(
                    valid_mask,
                    (k_weights * g_fit_f32[top_idx]).sum(axis=1) / safe_denom,
                    prior_gain,
                ).astype(np.float32)
                knn_w = np.where(
                    valid_mask,
                    (k_weights * worth_fit_f32[top_idx]).sum(axis=1) / safe_denom,
                    prior_worth,
                ).astype(np.float32)
                feats.append(np.column_stack([knn_g, knn_w]).astype(np.float32))
        else:
            for _k in knn_ks:
                feats.append(
                    np.column_stack(
                        [
                            np.full(n_ev, prior_gain, dtype=np.float32),
                            np.full(n_ev, prior_worth, dtype=np.float32),
                        ]
                    ).astype(np.float32)
                )

        # 3. Linear probes + 4. EB TE
        feats.append(
            np.column_stack(
                [ridge_preds[b_idx], logreg_preds[b_idx], nbsvm_preds[b_idx]]
            ).astype(np.float32)
        )
        feats.append(te_mat)

        out_mat = np.hstack(feats).astype(np.float32)
        out_mat = np.nan_to_num(out_mat, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        outputs.append(out_mat)

    return outputs, col_names

"""Shared pure-Python/NumPy utilities for zero-leakage feature engineering."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

_LATIN_TRANS = str.maketrans({
    "ł": "l", "Ł": "L",
    "ø": "o", "Ø": "O",
    "æ": "ae", "Æ": "AE",
    "ß": "ss", "đ": "d", "Đ": "D",
})

_PUBLISHER_DOI_PREFIXES = (
    "10.1007/",
    "10.24963/",
    "10.4230/",
    "10.1109/",
    "10.1145/",
    "10.1613/",
    "10.29007/",
    "10.4204/",
    "10.3233/",
    "10.1016/",
    "10.2168/",
)


def safe_str(val: Any) -> str:
    """Converts scalar metadata values to stripped strings, mapping null sentinels to ''."""
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(val).strip()
    if s.lower() in ("nan", "none", "null", "unknown", "<na>"):
        return ""
    return s


def norm_author(name: Any) -> str:
    """Normalizes an author name into lowercase ASCII form."""
    s_clean = safe_str(name)
    if not s_clean:
        return ""
    s = s_clean.translate(_LATIN_TRANS)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\s+", " ", s).strip().lower()
    if s in ("nan", "none", "null", "unknown"):
        return ""
    return s


def norm_author_first_last(name: Any) -> str:
    """Reduces an author name to 'first last' tokens to bridge middle-initial differences."""
    s = norm_author(name)
    if not s:
        return ""
    tokens = [t for t in re.split(r"[^a-z0-9]+", s) if t and t not in ("nan", "none", "null")]
    if len(tokens) >= 2:
        return f"{tokens[0]} {tokens[-1]}"
    return tokens[0] if tokens else ""


def parse_authors(authors_val: Any) -> List[str]:
    """Parses comma-separated author string into normalized non-empty author names."""
    s = safe_str(authors_val)
    if not s:
        return []
    parts = [p.strip() for p in s.split(",")]
    out: List[str] = []
    for part in parts:
        norm = norm_author(part)
        if norm:
            out.append(norm)
    return out


def get_effective_authors_raw(row: Dict[str, Any] | pd.Series) -> str:
    """Returns raw authors or enriched fallback authors for text/graph use without mutating authors_missing."""
    for col in ("authors", "authors_enriched", "recovered_authors"):
        val = safe_str(row.get(col, ""))
        if val:
            return val
    return ""


def extract_first_author_surname(authors_val: Any) -> Tuple[str, str]:
    """Returns (first_author_norm, surname_alpha) for DBLP block tracking."""
    authors = parse_authors(authors_val)
    if not authors:
        return "", ""
    fa = authors[0]
    tokens = [t for t in fa.replace("-", " ").split() if any(c.isalpha() for c in t)]
    if not tokens:
        return fa, ""
    surname = "".join(c for c in tokens[-1] if c.isalpha())
    return fa, surname


def classify_doi_regime(doi_val: Any) -> str:
    """Categorizes a DOI/URL into publisher main track, CEUR workshop, or S2/other."""
    d = safe_str(doi_val).lower()
    if any(p in d for p in _PUBLISHER_DOI_PREFIXES):
        return "publisher"
    if "ceur-ws" in d:
        return "ceur"
    return "s2_other"


def get_frontmatter_mask(df: pd.DataFrame) -> np.ndarray:
    """Returns boolean frontmatter mask using `is_frontmatter` or `paper_role`."""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if "is_frontmatter" in df.columns:
        return pd.to_numeric(df["is_frontmatter"], errors="coerce").fillna(0).to_numpy() != 0
    if "paper_role" in df.columns:
        return df["paper_role"].astype(str).str.upper().to_numpy() == "FRONTMATTER"
    return np.zeros(n, dtype=bool)


def get_authors_missing_mask(df: pd.DataFrame) -> np.ndarray:
    """Returns boolean mask indicating missing authorship metadata."""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if "authors_missing" in df.columns:
        return pd.to_numeric(df["authors_missing"], errors="coerce").fillna(0).to_numpy() != 0
    if "authors" not in df.columns:
        return np.ones(n, dtype=bool)
    return np.array([len(parse_authors(v)) == 0 for v in df["authors"].tolist()], dtype=bool)


def get_target_domain_mask(df: pd.DataFrame) -> np.ndarray:
    """Returns boolean mask identifying Target-domain papers."""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if "is_target_domain" in df.columns:
        return pd.to_numeric(df["is_target_domain"], errors="coerce").fillna(1).to_numpy() != 0
    return np.ones(n, dtype=bool)


def get_group_ids(df: pd.DataFrame, folds_df: Optional[pd.DataFrame] = None) -> np.ndarray:
    """Extracts group IDs aligned to `df` rows for strict group-isolated CV and LOO."""
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if "group_id" in df.columns:
        return pd.to_numeric(df["group_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    if folds_df is not None and "group_id" in folds_df.columns and "id" in folds_df.columns and "id" in df.columns:
        gmap = dict(zip(
            pd.to_numeric(folds_df["id"], errors="coerce").fillna(-1).astype(np.int64),
            pd.to_numeric(folds_df["group_id"], errors="coerce").fillna(-1).astype(np.int64),
        ))
        return np.array([gmap.get(int(pid), int(pid)) for pid in df["id"].to_numpy()], dtype=np.int64)
    if "id" in df.columns:
        return pd.to_numeric(df["id"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    return np.arange(n, dtype=np.int64)


def l2_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalizes 2D float array row-wise with zero-vector safety."""
    x = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim == 1:
        x = x[None, :]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (x / norms).astype(np.float32)


def sanitize_matrix(arr: np.ndarray) -> np.ndarray:
    """Replaces NaN/Inf with 0.0 and returns contiguous float32 array."""
    return np.ascontiguousarray(
        np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float32,
    )


def format_paper_text(row: Dict[str, Any] | pd.Series, include_meta: bool = True, max_abs_chars: int = 2400) -> str:
    """Formats clean scholarly paper representation for encoders and rerankers."""
    title = safe_str(row.get("title", ""))
    venue = safe_str(row.get("venue", "")).upper()
    year = safe_str(row.get("year", ""))
    role = safe_str(row.get("paper_role", ""))
    authors = get_effective_authors_raw(row)
    concepts = safe_str(row.get("concepts", "")).replace("_", " ")
    abstract = safe_str(row.get("abstract_or_tldr", ""))[:max_abs_chars]

    parts: List[str] = []
    if include_meta:
        meta_bits = []
        if venue:
            meta_bits.append(f"Venue: {venue}")
        if year:
            meta_bits.append(f"Year: {year}")
        if role:
            meta_bits.append(f"Role: {role}")
        header = f"[{' | '.join(meta_bits)}] " if meta_bits else ""
        parts.append(f"{header}Title: {title}")
        if authors:
            parts.append(f"Authors: {authors}")
        if concepts and concepts != "general theory":
            parts.append(f"Concepts: {concepts}")
        if abstract:
            parts.append(f"Abstract: {abstract}")
    else:
        parts.append(title)
        if abstract:
            parts.append(abstract)
    return "\n".join(parts) if parts else title


def make_internal_folds(
    y_binary: np.ndarray,
    group_ids: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Creates label-blind, LGO-invariant internal CV folds respecting group_ids."""
    del y_binary  # Partitioning MUST NOT depend on target labels (prevents LGO stratum leakage)
    n = len(group_ids)
    if n < 4:
        idx = np.arange(n)
        return [(idx, idx)]
    k_eff = min(n_splits, max(2, n // 4))
    unique_groups = np.unique(group_ids)
    k_eff = min(k_eff, len(unique_groups))
    if k_eff < 2:
        kf = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=seed)
        return list(kf.split(np.zeros(n)))

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(unique_groups))
    shuffled_groups = unique_groups[order]

    g_counts: Dict[int, int] = {int(g): 0 for g in unique_groups}
    for g in group_ids:
        g_counts[int(g)] += 1

    ranked_groups = sorted(shuffled_groups.tolist(), key=lambda g: -g_counts[int(g)])
    group_to_fold: Dict[int, int] = {}
    fold_sizes = np.zeros(k_eff, dtype=np.int64)
    for g in ranked_groups:
        f = int(np.argmin(fold_sizes))
        group_to_fold[int(g)] = f
        fold_sizes[f] += g_counts[int(g)]

    fold_assign = np.array([group_to_fold[int(g)] for g in group_ids], dtype=np.int64)
    all_idx = np.arange(n)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for f in range(k_eff):
        va_mask = fold_assign == f
        tr_idx = all_idx[~va_mask]
        va_idx = all_idx[va_mask]
        if len(va_idx) > 0 and len(tr_idx) > 0:
            splits.append((tr_idx, va_idx))
    if not splits:
        return [(all_idx, all_idx)]
    return splits

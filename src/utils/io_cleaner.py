"""Raw dataset loading, transparent RTF-CSV decoding, text/author cleaning, and duplicate grouping."""

from __future__ import annotations

import html
import io
import json
import re
import unicodedata
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.utils.config import ProjectConfig

CORRUPTED_CEUR_URL = "https://ceur-ws.org/Vol-3799/abstract2GDE24.pdf"

NON_PAPER_PATTERN = re.compile(
    r"(?:^proceedings\b|\bproceedings\s+of\b|,\s*proceedings\b|\bfront\s+matter\b|"
    r"\btable\s+of\s+contents\b|\bpreface\b|\bkrypto-tag\b|^introduction\.?$|"
    r"\bworkshop\s+proceedings\b|\bjoint\s+proceedings\b|"
    r"^\d+(?:st|nd|rd|th)\s+annual\s+acm/ieee\s+symposium\b|^lics\s+['’]\d{2}:)",
    flags=re.IGNORECASE,
)

_LATEX_ARG_MACRO_RE = re.compile(r"\\(?:mathsf|text|mathcal|mathrm|mathbf)\s*\{([^{}]*)\}")
_LATEX_BARE_MACRO_RE = re.compile(r"\\(?:mathsf|text|mathcal|mathrm|mathbf)\b")
_LEADING_SLASHES_RE = re.compile(r"^\s*//+\s*")
_TRAILING_STARS_RE = re.compile(r"[*∗✱]+(\.?)\s*$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_COMMA_NO_SPACE_RE = re.compile(r",(?=\S)")
_NON_ALPHA_SPACE_HYPHEN_RE = re.compile(r"[^a-zA-Z\s\-]")
_SPLIT_TOKEN_RE = re.compile(r"[\s\-]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_HYPHEN_NORMALIZATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bneuro-symbolic\b", re.IGNORECASE), "neurosymbolic"),
    (re.compile(r"\banswer-set\b", re.IGNORECASE), "answer set"),
    (re.compile(r"\bmodel-checking\b", re.IGNORECASE), "model checking"),
    (re.compile(r"\bcounter-example\b", re.IGNORECASE), "counterexample"),
    (re.compile(r"\bmulti-agent\b", re.IGNORECASE), "multiagent"),
)

_RTF_SPECIAL_CHAR_MAP = {
    "tab": "\t",
    "line": "\n",
    "par": "\n",
    "emdash": "\u2014",
    "endash": "\u2013",
    "lquote": "\u2018",
    "rquote": "\u2019",
    "ldblquote": "\u201c",
    "rdblquote": "\u201d",
    "bullet": "\u2022",
}


def _skip_rtf_replacement_chars(body: str, pos: int, count: int) -> int:
    """Advance index past `count` RTF fallback replacement characters after \\uN."""
    n = len(body)
    skipped = 0
    while skipped < count and pos < n:
        if body[pos] == "\\" and pos + 1 < n and body[pos + 1] == "'":
            # \'hh counts as one replacement character if followed by 2 hex chars
            if pos + 3 < n:
                pos += 4
                skipped += 1
                continue
        if body[pos] in ("{", "}"):
            break
        pos += 1
        skipped += 1
    return pos


def decode_rtf_csv_bytes(raw_bytes: bytes) -> str:
    """Decode RTF-wrapped CSV bytes or plain CSV bytes into clean UTF-8 text in memory."""
    stripped = raw_bytes.lstrip()
    if not stripped.startswith(b"{\\rtf"):
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                return raw_bytes.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw_bytes.decode("latin-1", errors="replace")

    # RTF files specify code page (e.g., \ansicpg1252); decode raw bytes as cp1252 first.
    text = raw_bytes.decode("cp1252", errors="replace")
    header_match = re.search(r"\\cf\d+\s*", text)
    if header_match is not None:
        body = text[header_match.end() :]
    else:
        body = text

    body = body.rstrip()
    if body.endswith("}"):
        body = body[:-1]

    out: list[str] = []
    n = len(body)
    i = 0
    uc = 1

    while i < n:
        ch = body[i]
        if ch == "\\":
            if i + 1 >= n:
                break
            nxt = body[i + 1]
            if nxt == "\r":
                out.append("\n")
                i += 3 if (i + 2 < n and body[i + 2] == "\n") else 2
                continue
            if nxt == "\n":
                out.append("\n")
                i += 2
                continue
            if nxt in ("\\", "{", "}"):
                out.append(nxt)
                i += 2
                continue
            if nxt == "'":
                if i + 3 < n:
                    hex_part = body[i + 2 : i + 4]
                    try:
                        b_val = bytes([int(hex_part, 16)])
                        out.append(b_val.decode("cp1252", errors="replace"))
                        i += 4
                        continue
                    except ValueError:
                        pass
                i += 2
                continue
            if nxt == "~":
                out.append(" ")
                i += 2
                continue
            if nxt == "-":
                i += 2
                continue
            if nxt == "_":
                out.append("-")
                i += 2
                continue
            if nxt.isalpha():
                j = i + 1
                while j < n and body[j].isalpha():
                    j += 1
                word = body[i + 1 : j]

                param_start = j
                if j < n and (body[j] == "-" or body[j].isdigit()):
                    if body[j] == "-":
                        j += 1
                    while j < n and body[j].isdigit():
                        j += 1
                param_str = body[param_start:j]

                # RTF consumes a single trailing space delimiter after a control word.
                if j < n and body[j] == " ":
                    j += 1

                if word == "uc" and param_str and param_str != "-":
                    uc = max(0, int(param_str))
                    i = j
                    continue
                if word == "u" and param_str and param_str != "-":
                    code = int(param_str)
                    if code < 0:
                        code += 65536
                    out.append(chr(code))
                    i = _skip_rtf_replacement_chars(body, j, uc)
                    continue
                if word in _RTF_SPECIAL_CHAR_MAP:
                    out.append(_RTF_SPECIAL_CHAR_MAP[word])
                    i = j
                    continue

                i = j
                continue

            # Other unknown single-char control symbol
            i += 2
            continue

        if ch in ("\r", "\n", "{", "}"):
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def load_raw_datasets(
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test (transparently decoding RTF if needed), and sample submission DataFrames."""
    train_text = decode_rtf_csv_bytes(cfg.train_path.read_bytes())
    test_text = decode_rtf_csv_bytes(cfg.test_path.read_bytes())
    sample_sub_text = decode_rtf_csv_bytes(cfg.sample_sub_path.read_bytes())

    train_df = pd.read_csv(io.StringIO(train_text))
    test_df = pd.read_csv(io.StringIO(test_text))
    sample_sub_df = pd.read_csv(io.StringIO(sample_sub_text))
    # Drop Test-only schema-skew column `authors_list` introduced in UTF-8 Test.csv refresh
    if "authors_list" in test_df.columns and "authors_list" not in train_df.columns:
        test_df = test_df.drop(columns=["authors_list"])
    return train_df, test_df, sample_sub_df


def symmetric_normalize_raw_text(s: object) -> str:
    """Symmetrically normalize raw title/authors strings across train and test.

    1. Double ``html.unescape`` removes residual HTML entities (e.g. 42 train titles).
    2. ``re.sub(r',(?=\\S)', ', ', text)`` restores comma spacing (34 test titles, 84.7% test authors).
    """
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    text = html.unescape(html.unescape(str(s)))
    text = _COMMA_NO_SPACE_RE.sub(", ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def clean_text(s: str) -> str:
    """Normalize HTML entities, comma spacing, Unicode NFKC, LaTeX macros, artifacts, and domain hyphens."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    text = html.unescape(html.unescape(str(s)))
    text = _COMMA_NO_SPACE_RE.sub(", ", text)
    text = unicodedata.normalize("NFKC", text)

    # Unwrap \mathsf{...}, \text{...}, etc., then remove bare macro commands.
    for _ in range(3):
        updated = _LATEX_ARG_MACRO_RE.sub(r"\1", text)
        if updated == text:
            break
        text = updated
    text = _LATEX_BARE_MACRO_RE.sub("", text)

    text = _LEADING_SLASHES_RE.sub("", text)
    text = _TRAILING_STARS_RE.sub(r"\1", text)

    for pattern, repl in _HYPHEN_NORMALIZATIONS:
        text = pattern.sub(repl, text)

    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def canonicalize_author(name: str) -> str:
    """Canonicalize an author name into a sorted first+last ASCII token key."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = html.unescape(str(name))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = _NON_ALPHA_SPACE_HYPHEN_RE.sub(" ", text).lower()
    tokens = [tok for tok in _SPLIT_TOKEN_RE.split(text) if len(tok) > 1]
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    return " ".join(sorted([tokens[0], tokens[-1]]))


def normalize_str_sequence(
    raw: Any,
    *,
    dedup: bool = True,
    lower: bool = False,
) -> list[str]:
    """Safely normalize list/tuple/np.ndarray/pd.Series/JSON-list/scalar into clean strings.

    Prevents PyArrow Parquet ``np.ndarray`` columns from being silently wiped out to ``[]``
    by naive ``isinstance(x, (list, tuple))`` checks.
    """
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        items: list[Any] = raw.tolist()
        if not isinstance(items, list):
            items = [items]
    elif isinstance(raw, pd.Series):
        items = raw.tolist()
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    elif isinstance(raw, (float, np.floating)):
        if np.isnan(raw):
            return []
        items = [raw]
    elif isinstance(raw, str):
        s = raw.strip()
        if not s or s == "[]":
            return []
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    items = parsed
                else:
                    items = [s]
            except json.JSONDecodeError:
                items = [s]
        else:
            items = [s]
    else:
        try:
            if pd.isna(raw):
                return []
        except (TypeError, ValueError):
            pass
        items = [raw]

    out: list[str] = []
    seen: set[str] = set()
    for it in items:
        if it is None:
            continue
        if isinstance(it, (float, np.floating)) and np.isnan(it):
            continue
        val = str(it).strip()
        if lower:
            val = val.lower()
        if not val:
            continue
        if dedup:
            if val in seen:
                continue
            seen.add(val)
        out.append(val)
    return out


def parse_authors_column(raw_authors: object) -> list[str]:
    """Parse a comma-separated authors field into deduplicated canonical author keys."""
    if raw_authors is None or (isinstance(raw_authors, float) and np.isnan(raw_authors)):
        return []
    raw_str = str(raw_authors).strip()
    if not raw_str:
        return []
    parsed: list[str] = []
    for part in raw_str.split(","):
        part_stripped = part.strip()
        if not part_stripped:
            continue
        canon = canonicalize_author(part_stripped)
        if canon:
            parsed.append(canon)
    return list(dict.fromkeys(parsed))


def is_non_paper_header(clean_title: str) -> int:
    """Return 1 if a cleaned title matches front-matter/proceedings/editorial headers, else 0."""
    if not clean_title:
        return 0
    return int(bool(NON_PAPER_PATTERN.search(clean_title.strip())))


def clean_dataframe(
    df: pd.DataFrame,
    is_train: bool = True,
    id_threshold: int = 713,
) -> pd.DataFrame:
    """Return a cleaned copy of train/test DataFrame with normalized text, authors, and metadata flags."""
    out = df.copy()
    if "authors_list" in out.columns:
        out = out.drop(columns=["authors_list"])

    raw_authors_series = out["authors"] if "authors" in out.columns else pd.Series("", index=out.index)
    is_missing_mask = raw_authors_series.isna() | (raw_authors_series.astype(str).str.strip() == "")
    raw_authors_str = raw_authors_series.fillna("").astype(str)

    out["is_author_missing"] = is_missing_mask.astype(int)
    out["has_leading_comma_author"] = (
        (~is_missing_mask) & raw_authors_str.str.lstrip().str.startswith(",")
    ).astype(int)
    out["is_all_caps_authors"] = (
        (~is_missing_mask)
        & raw_authors_str.str.contains(r"[A-Za-z]", regex=True)
        & (raw_authors_str == raw_authors_str.str.upper())
    ).astype(int)

    out["authors"] = raw_authors_str.map(symmetric_normalize_raw_text)
    out["title"] = out["title"].fillna("").astype(str).map(symmetric_normalize_raw_text)
    out["venue"] = out["venue"].fillna("").astype(str).str.strip()
    out["doi"] = out["doi"].fillna("").astype(str).str.strip()
    out["id"] = out["id"].astype(int)
    out["year"] = out["year"].astype(int)
    if is_train and "Label" in out.columns:
        out["Label"] = out["Label"].astype(int)

    out["clean_title"] = out["title"].map(clean_text)
    out["norm_title_key"] = out["clean_title"].str.lower().map(lambda s: _NON_ALNUM_RE.sub("", s))

    canonical_lists = raw_authors_series.map(parse_authors_column)
    out["canonical_authors"] = canonical_lists
    out["canonical_authors_str"] = canonical_lists.map(lambda xs: " | ".join(xs))

    doi_lower = out["doi"].str.lower()
    corrupted_mask = doi_lower == CORRUPTED_CEUR_URL.lower()
    out["is_corrupted_ceur_url"] = corrupted_mask.astype(int)
    out["is_non_paper_header"] = out["clean_title"].map(is_non_paper_header).astype(int)
    out["clean_doi"] = np.where(corrupted_mask, "", doi_lower)
    out["is_ge_713"] = (out["id"] >= int(id_threshold)).astype(int)

    return out


class _UnionFind:
    """Disjoint-set structure with path compression and union by rank."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _union_by_nonempty_keys(uf: _UnionFind, keys: Iterable[str], forbidden: set[str] | None = None) -> None:
    seen: dict[str, int] = {}
    blocked = forbidden or set()
    for idx, key in enumerate(keys):
        if not key or key in blocked:
            continue
        first_idx = seen.get(key)
        if first_idx is None:
            seen[key] = idx
        else:
            uf.union(first_idx, idx)


def build_duplicate_group_ids(df: pd.DataFrame) -> np.ndarray:
    """Assign deterministic duplicate group IDs via Union-Find on non-empty norm_title_key or clean_doi."""
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    uf = _UnionFind(n)
    if "norm_title_key" in df.columns:
        title_keys = df["norm_title_key"].fillna("").astype(str).tolist()
        _union_by_nonempty_keys(uf, title_keys)

    if "clean_doi" in df.columns:
        doi_keys = df["clean_doi"].fillna("").astype(str).str.lower().tolist()
        _union_by_nonempty_keys(
            uf,
            doi_keys,
            forbidden={CORRUPTED_CEUR_URL.lower()},
        )

    root_to_gid: dict[int, int] = {}
    group_ids = np.empty(n, dtype=np.int64)
    for i in range(n):
        root = uf.find(i)
        gid = root_to_gid.get(root)
        if gid is None:
            gid = len(root_to_gid)
            root_to_gid[root] = gid
        group_ids[i] = gid
    return group_ids

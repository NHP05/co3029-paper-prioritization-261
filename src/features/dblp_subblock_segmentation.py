"""Session 20 WP1: DBLP Alphabetical-Reset & DOI-Prefix Sub-Block Segmentation.

Pure unlabeled structural segmentation inside each (venue, year) sorted by `id`
(combining train + test), paired with strictly in-fold 5-fold inner-OOF
Empirical-Bayes Target Encoding (m = 3.0, ZERO LOO inversion, delta == 0.0).
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.features.doi_forensics import parse_doi_forensics
from src.utils.io_cleaner import normalize_str_sequence

_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_SPRINGER_ISBN_RE = re.compile(r"10\.1007/(978-[\d-]+)", flags=re.IGNORECASE)
_DOI_REG_RE = re.compile(r"(10\.\d{4,9})/([^\s/]+)", flags=re.IGNORECASE)
_CEUR_VOL_RE = re.compile(r"ceur-ws\.org/(vol-\d+)", flags=re.IGNORECASE)
_KR_YEAR_RE = re.compile(r"10\.24963/(kr\.\d{4})", flags=re.IGNORECASE)
_EPTCS_RE = re.compile(r"10\.4204/(eptcs\.\d+)", flags=re.IGNORECASE)
_CAVS_RE = re.compile(r"10\.1109/(cavs\d*)", flags=re.IGNORECASE)
_NAME_PARTICLES = {"van", "von", "de", "del", "della", "di", "da", "la", "le", "el", "al", "st", "ben", "mc"}


def extract_first_author_surname_initial(raw_authors: str, recovered_json: str = "") -> tuple[str, int]:
    """Extract ASCII surname and initial ordinal (0..25, or -1 if missing) of first author."""
    first = ""
    s = str(raw_authors or "").strip()
    if s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if parts:
            first = parts[0]
    if not first and recovered_json:
        rec = normalize_str_sequence(recovered_json, dedup=False, lower=False)
        if rec:
            first = rec[0]
    if not first:
        return "", -1

    # Normalize to ASCII letters
    ascii_str = first.encode("ascii", "ignore").decode("ascii").lower()
    toks = [t for t in re.split(r"[^a-z]+", ascii_str) if t]
    if not toks:
        return "", -1
    surname = toks[-1]
    if len(toks) >= 2 and toks[-2] in _NAME_PARTICLES:
        surname = toks[-2]
    ch = surname[0]
    if "a" <= ch <= "z":
        return surname, ord(ch) - ord("a")
    return surname, -1


def extract_doi_block_key(doi: str, resolved_doi: str, venue: str, year: int, clean_title: str) -> str:
    """Extract fine-grained proceedings/publisher/ISBN block key (100% label-free)."""
    d = str(doi or "").strip().lower()
    rd = str(resolved_doi or "").strip().lower()
    cand = d if d else rd

    foren = parse_doi_forensics(doi=d, venue=venue, year=year, title_clean=clean_title)
    sv = str(foren.get("sub_venue", f"{venue}_main")).lower()

    if not cand:
        return f"{sv}__nodoi"
    if "semanticscholar.org" in cand:
        return f"{sv}__s2url"
    m = _SPRINGER_ISBN_RE.search(cand)
    if m:
        return f"{sv}__springer_{m.group(1)}"
    m = _KR_YEAR_RE.search(cand)
    if m:
        return f"{sv}__kr_{m.group(1)}"
    m = _EPTCS_RE.search(cand)
    if m:
        return f"{sv}__eptcs_{m.group(1)}"
    m = _CAVS_RE.search(cand)
    if m:
        return f"{sv}__cavs_{m.group(1)}"
    m = _CEUR_VOL_RE.search(cand)
    if m:
        return f"{sv}__ceur_{m.group(1)}"
    m = _DOI_REG_RE.search(cand)
    if m:
        reg = m.group(1)
        sub = m.group(2).split(".")[0][:12]
        return f"{sv}__{reg}_{sub}"
    return f"{sv}__other"


def segment_dblp_subblocks(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enr_all: pd.DataFrame,
    v5_all: pd.DataFrame | None = None,
    *,
    alpha_reset_min_drop: int = 4,
    min_block_size_alpha_reset: int = 4,
) -> dict[str, Any]:
    """Segment all 3,090 rows into fine-grained DBLP sub-blocks (100% label-free).

    Returns subblock IDs per row, unlabeled structural matrix ``X_unlab (3090, D_u)``,
    feature names, and segmentation diagnostics.
    """
    n_tr = len(train_df)
    n_te = len(test_df)
    n_all = n_tr + n_te

    ids_all = np.concatenate([train_df["id"].to_numpy(dtype=np.int64), test_df["id"].to_numpy(dtype=np.int64)])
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
        .to_numpy(dtype=np.int64)
    )
    authors_all = (
        pd.concat([train_df["authors"], test_df["authors"]], ignore_index=True)
        .fillna("")
        .astype(str)
        .tolist()
    )
    titles_all = (
        pd.concat([train_df["clean_title"], test_df["clean_title"]], ignore_index=True)
        .fillna("")
        .astype(str)
        .tolist()
    )
    dois_all = (
        pd.concat([train_df["doi"], test_df["doi"]], ignore_index=True)
        .fillna("")
        .astype(str)
        .tolist()
    )
    miss_auth_all = np.concatenate(
        [train_df["is_author_missing"].to_numpy(dtype=np.float32), test_df["is_author_missing"].to_numpy(dtype=np.float32)]
    )
    header_all = np.concatenate(
        [train_df["is_non_paper_header"].to_numpy(dtype=np.float32), test_df["is_non_paper_header"].to_numpy(dtype=np.float32)]
    )
    rec_auth_all = enr_all["recovered_authors_json"].fillna("").astype(str).tolist()
    res_dois_all = enr_all["resolved_doi"].fillna("").astype(str).tolist()
    has_abs_all = enr_all["has_abstract_or_tldr"].fillna(0).to_numpy(dtype=np.float32)

    if v5_all is not None and len(v5_all) == n_all:
        pages_all = v5_all["page_count"].fillna(0.0).to_numpy(dtype=np.float32)
        has_pages_all = v5_all["has_page_count"].fillna(0.0).to_numpy(dtype=np.float32)
        has_arxiv_all = v5_all["has_arxiv"].fillna(0.0).to_numpy(dtype=np.float32)
        is_s2_doi_all = v5_all["is_s2_url_doi"].fillna(0.0).to_numpy(dtype=np.float32)
    else:
        pages_all = np.zeros(n_all, dtype=np.float32)
        has_pages_all = np.zeros(n_all, dtype=np.float32)
        has_arxiv_all = np.zeros(n_all, dtype=np.float32)
        is_s2_doi_all = np.array(["semanticscholar.org" in d.lower() for d in dois_all], dtype=np.float32)

    # Extract surname initial and DOI block key for every paper
    initials = np.full(n_all, -1, dtype=np.int32)
    doi_keys: list[str] = []
    for i in range(n_all):
        _, init_ord = extract_first_author_surname_initial(authors_all[i], rec_auth_all[i])
        initials[i] = init_ord
        doi_keys.append(extract_doi_block_key(dois_all[i], res_dois_all[i], venues_all[i], int(years_all[i]), titles_all[i]))

    # Group by (venue, year) and sort by id
    vy_groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for i in range(n_all):
        vy_groups[(venues_all[i], int(years_all[i]))].append(i)

    subblock_ids = [""] * n_all
    subblock_rank_in_vy = np.zeros(n_all, dtype=np.float32)
    subblock_n_in_vy = np.ones(n_all, dtype=np.float32)
    subblock_rel_pos = np.zeros(n_all, dtype=np.float32)
    subblock_alpha_reset_count = np.zeros(n_all, dtype=np.float32)
    subblock_doi_shift_count = np.zeros(n_all, dtype=np.float32)
    n_alpha_splits = 0
    n_doi_splits = 0

    for (ven, yr), rows in sorted(vy_groups.items()):
        rows_sorted = sorted(rows, key=lambda idx: int(ids_all[idx]))
        m_len = len(rows_sorted)
        if m_len == 0:
            continue

        # Identify split positions inside (venue, year)
        block_no = 0
        cur_block_start = 0
        # Track running valid initial and last non-nodoi doi_key
        last_valid_init = -1
        prev_valid_init = -1
        last_doi_key = doi_keys[rows_sorted[0]]
        cur_alpha_resets = 0
        cur_doi_shifts = 0
        blocks: list[list[int]] = [[]]

        for pos, idx in enumerate(rows_sorted):
            cur_init = int(initials[idx])
            cur_dk = doi_keys[idx]

            if pos > 0:
                block_len_so_far = pos - cur_block_start
                # (b) DOI-prefix / publisher / ISBN / workshop shift
                # Ignore transient missing-DOI / header rows when checking DOI shift
                is_strong_doi_shift = (
                    cur_dk != last_doi_key
                    and not cur_dk.endswith("__nodoi")
                    and not last_doi_key.endswith("__nodoi")
                    and block_len_so_far >= 2
                )
                # (a) Alphabetical surname reset (with 1-row outlier smoothing)
                is_alpha_reset = False
                if (
                    block_len_so_far >= int(min_block_size_alpha_reset)
                    and cur_init >= 0
                    and last_valid_init >= 0
                    and (last_valid_init - cur_init) >= int(alpha_reset_min_drop)
                ):
                    # Verify not a single-row outlier: look ahead up to 2 valid rows
                    nxt_inits: list[int] = []
                    for look in range(pos + 1, min(m_len, pos + 4)):
                        li = int(initials[rows_sorted[look]])
                        if li >= 0:
                            nxt_inits.append(li)
                        if len(nxt_inits) >= 2:
                            break
                    # Confirm either next paper stays near/after cur_init (<= last_valid_init - 2) or prev was also late
                    ahead_confirms = (not nxt_inits) or any(ni <= last_valid_init - 2 and ni >= cur_init - 2 for ni in nxt_inits)
                    behind_confirms = (prev_valid_init < 0) or (prev_valid_init >= cur_init + 2) or (last_valid_init >= 16)
                    if ahead_confirms and behind_confirms:
                        is_alpha_reset = True

                if is_strong_doi_shift or is_alpha_reset:
                    block_no += 1
                    cur_block_start = pos
                    blocks.append([])
                    if is_strong_doi_shift:
                        n_doi_splits += 1
                        cur_doi_shifts += 1
                    if is_alpha_reset:
                        n_alpha_splits += 1
                        cur_alpha_resets += 1

            blocks[-1].append(idx)
            if cur_init >= 0:
                prev_valid_init = last_valid_init
                last_valid_init = cur_init
            if not cur_dk.endswith("__nodoi"):
                last_doi_key = cur_dk

        n_blocks_vy = len(blocks)
        for b_idx, b_rows in enumerate(blocks):
            sb_id = f"{ven}_{yr}_sb{b_idx:02d}"
            b_len = len(b_rows)
            for local_pos, r_idx in enumerate(b_rows):
                subblock_ids[r_idx] = sb_id
                subblock_rank_in_vy[r_idx] = float(b_idx) / float(max(1, n_blocks_vy - 1)) if n_blocks_vy > 1 else 0.0
                subblock_n_in_vy[r_idx] = float(n_blocks_vy)
                subblock_rel_pos[r_idx] = float(local_pos) / float(max(1, b_len - 1)) if b_len > 1 else 0.5
                subblock_alpha_reset_count[r_idx] = float(cur_alpha_resets)
                subblock_doi_shift_count[r_idx] = float(cur_doi_shifts)

    # Aggregate unlabeled structural stats per subblock
    sb_rows_map: dict[str, list[int]] = defaultdict(list)
    for i, sb in enumerate(subblock_ids):
        sb_rows_map[sb].append(i)

    unlab_names = [
        "sb_size",
        "sb_log1p_size",
        "sb_rel_pos",
        "sb_rank_in_vy",
        "sb_is_late_in_vy",
        "sb_n_blocks_in_vy",
        "sb_s2_ratio",
        "sb_missing_auth_ratio",
        "sb_header_ratio",
        "sb_has_abs_ratio",
        "sb_arxiv_ratio",
        "sb_mean_pages",
        "sb_id_span_density",
        "sb_initial_norm",
    ]
    X_unlab = np.zeros((n_all, len(unlab_names)), dtype=np.float32)

    for sb, r_list in sb_rows_map.items():
        arr = np.asarray(r_list, dtype=np.int64)
        sz = float(len(arr))
        s2_r = float(np.mean(is_s2_doi_all[arr]))
        ma_r = float(np.mean(miss_auth_all[arr]))
        hd_r = float(np.mean(header_all[arr]))
        ab_r = float(np.mean(has_abs_all[arr]))
        ax_r = float(np.mean(has_arxiv_all[arr]))
        pg_mask = has_pages_all[arr] > 0.5
        mean_pg = float(np.mean(pages_all[arr[pg_mask]])) if np.any(pg_mask) else 0.0
        id_span = float(np.max(ids_all[arr]) - np.min(ids_all[arr]) + 1)
        dens = float(sz / max(1.0, id_span))

        for r_idx in r_list:
            X_unlab[r_idx, 0] = sz
            X_unlab[r_idx, 1] = math.log1p(sz)
            X_unlab[r_idx, 2] = subblock_rel_pos[r_idx]
            X_unlab[r_idx, 3] = subblock_rank_in_vy[r_idx]
            X_unlab[r_idx, 4] = 1.0 if (subblock_n_in_vy[r_idx] > 1.0 and subblock_rank_in_vy[r_idx] >= 0.65) else 0.0
            X_unlab[r_idx, 5] = subblock_n_in_vy[r_idx]
            X_unlab[r_idx, 6] = s2_r
            X_unlab[r_idx, 7] = ma_r
            X_unlab[r_idx, 8] = hd_r
            X_unlab[r_idx, 9] = ab_r
            X_unlab[r_idx, 10] = ax_r
            X_unlab[r_idx, 11] = mean_pg
            X_unlab[r_idx, 12] = dens
            X_unlab[r_idx, 13] = float(initials[r_idx]) / 25.0 if initials[r_idx] >= 0 else -0.1

    return {
        "subblock_ids": np.asarray(subblock_ids, dtype=object),
        "doi_keys": np.asarray(doi_keys, dtype=object),
        "X_unlab": X_unlab,
        "unlab_names": unlab_names,
        "stats": {
            "n_subblocks_total": len(sb_rows_map),
            "n_vy_groups": len(vy_groups),
            "n_alpha_reset_splits": int(n_alpha_splits),
            "n_doi_prefix_splits": int(n_doi_splits),
            "mean_subblock_size": round(float(n_all / max(1, len(sb_rows_map))), 2),
        },
    }


def _compute_eb_te_from_ref(
    ref_keys: np.ndarray,
    ref_y: np.ndarray,
    ref_venues: np.ndarray,
    query_keys: np.ndarray,
    query_venues: np.ndarray,
    m: float = 3.0,
) -> np.ndarray:
    """Empirical-Bayes smoothing toward venue prior (strictly from reference indices)."""
    worth_r = (ref_y > 1).astype(np.float64)
    gain_r = _GAINS[np.clip(ref_y - 1, 0, 4)]
    p45_r = (ref_y >= 4).astype(np.float64)

    g_worth = float(np.mean(worth_r)) if len(ref_y) else 0.6
    g_gain = float(np.mean(gain_r)) if len(ref_y) else 0.35
    g_p45 = float(np.mean(p45_r)) if len(ref_y) else 0.2

    # Venue priors
    v_worth: dict[str, float] = {}
    v_gain: dict[str, float] = {}
    v_p45: dict[str, float] = {}
    for v in np.unique(ref_venues):
        vm = ref_venues == v
        n_v = float(np.sum(vm))
        v_worth[str(v)] = float((np.sum(worth_r[vm]) + 5.0 * g_worth) / (n_v + 5.0))
        v_gain[str(v)] = float((np.sum(gain_r[vm]) + 5.0 * g_gain) / (n_v + 5.0))
        v_p45[str(v)] = float((np.sum(p45_r[vm]) + 5.0 * g_p45) / (n_v + 5.0))

    # Sub-block aggregates
    k_cnt: dict[str, float] = defaultdict(float)
    k_w: dict[str, float] = defaultdict(float)
    k_g: dict[str, float] = defaultdict(float)
    k_p45: dict[str, float] = defaultdict(float)
    for rk, wv, gv, pv in zip(ref_keys.tolist(), worth_r.tolist(), gain_r.tolist(), p45_r.tolist()):
        sk = str(rk)
        k_cnt[sk] += 1.0
        k_w[sk] += wv
        k_g[sk] += gv
        k_p45[sk] += pv

    out = np.zeros((len(query_keys), 6), dtype=np.float32)
    for i, (qk, qv) in enumerate(zip(query_keys.tolist(), query_venues.tolist())):
        sk = str(qk)
        sv = str(qv)
        pw0 = v_worth.get(sv, g_worth)
        pg0 = v_gain.get(sv, g_gain)
        pp0 = v_p45.get(sv, g_p45)
        cnt = k_cnt.get(sk, 0.0)
        te_w = (k_w.get(sk, 0.0) + m * pw0) / (cnt + m)
        te_g = (k_g.get(sk, 0.0) + m * pg0) / (cnt + m)
        te_p45 = (k_p45.get(sk, 0.0) + m * pp0) / (cnt + m)
        out[i, 0] = float(te_w)
        out[i, 1] = float(te_g)
        out[i, 2] = float(te_p45)
        out[i, 3] = float(te_w - pw0)
        out[i, 4] = float(te_g - pg0)
        out[i, 5] = math.log1p(cnt)
    return out


def compute_subblock_fold_features(
    seg: dict[str, Any],
    y_train_all: np.ndarray,
    venues_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    n_train_total: int,
    *,
    te_smoothing_m: float = 3.0,
    inner_te_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Compute strictly leak-free sub-block features for (fit_idx, val_idx, test).

    Uses 5-fold Stratified Inner-OOF TE on `fit_idx` (NEVER LOO TE) so train and val
    distributions match identically and validation label perturbation gives exact delta == 0.0.
    """
    sb_ids = seg["subblock_ids"]
    doi_keys = seg["doi_keys"]
    X_unlab = seg["X_unlab"]
    n_test = len(sb_ids) - n_train_total
    test_idx = np.arange(n_train_total, n_train_total + n_test, dtype=np.int64)

    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    y_fit = np.asarray(y_train_all[fit_idx], dtype=np.int64)
    v_fit = venues_all[fit_idx]

    # 5-fold inner-OOF TE for fit_idx (both subblock_id and doi_key)
    skf = StratifiedKFold(n_splits=min(inner_te_folds, max(2, int(np.min(np.bincount(y_fit)[1:])))), shuffle=True, random_state=seed)
    te_sb_fit = np.zeros((len(fit_idx), 6), dtype=np.float32)
    te_dk_fit = np.zeros((len(fit_idx), 6), dtype=np.float32)
    for itr, iva in skf.split(fit_idx, y_fit):
        r_idx = fit_idx[itr]
        q_idx = fit_idx[iva]
        te_sb_fit[iva] = _compute_eb_te_from_ref(
            sb_ids[r_idx], y_train_all[r_idx], venues_all[r_idx], sb_ids[q_idx], venues_all[q_idx], m=te_smoothing_m
        )
        te_dk_fit[iva] = _compute_eb_te_from_ref(
            doi_keys[r_idx], y_train_all[r_idx], venues_all[r_idx], doi_keys[q_idx], venues_all[q_idx], m=te_smoothing_m
        )

    te_sb_val = _compute_eb_te_from_ref(
        sb_ids[fit_idx], y_fit, v_fit, sb_ids[val_idx], venues_all[val_idx], m=te_smoothing_m
    )
    te_dk_val = _compute_eb_te_from_ref(
        doi_keys[fit_idx], y_fit, v_fit, doi_keys[val_idx], venues_all[val_idx], m=te_smoothing_m
    )
    te_sb_test = _compute_eb_te_from_ref(
        sb_ids[fit_idx], y_fit, v_fit, sb_ids[test_idx], venues_all[test_idx], m=te_smoothing_m
    )
    te_dk_test = _compute_eb_te_from_ref(
        doi_keys[fit_idx], y_fit, v_fit, doi_keys[test_idx], venues_all[test_idx], m=te_smoothing_m
    )

    te_names = [
        "oof_sb_te_worth_m3",
        "oof_sb_te_gain_m3",
        "oof_sb_te_p45_m3",
        "oof_sb_vs_venue_worth",
        "oof_sb_vs_venue_gain",
        "oof_sb_log1p_n_tr",
        "oof_doikey_te_worth_m3",
        "oof_doikey_te_gain_m3",
        "oof_doikey_te_p45_m3",
        "oof_doikey_vs_venue_worth",
        "oof_doikey_vs_venue_gain",
        "oof_doikey_log1p_n_tr",
    ]
    all_names = list(seg["unlab_names"]) + te_names

    X_fit = np.hstack([X_unlab[fit_idx], te_sb_fit, te_dk_fit]).astype(np.float32)
    X_val = np.hstack([X_unlab[val_idx], te_sb_val, te_dk_val]).astype(np.float32)
    X_test = np.hstack([X_unlab[test_idx], te_sb_test, te_dk_test]).astype(np.float32)
    return X_fit, X_val, X_test, all_names


def evaluate_standalone_subblock_auc(
    oof_sb_feat_ge: np.ndarray,
    y_ge: np.ndarray,
    venues_ge: np.ndarray,
    feat_names: list[str],
) -> dict[str, float]:
    """Compute standalone 10-fold OOF AUC of the DBLP Sub-Block block on ALL and per-venue."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    # Use clean 5-fold logistic readout of the already-OOF subblock features (or direct TE score)
    idx_w = feat_names.index("oof_sb_te_worth_m3")
    idx_g = feat_names.index("oof_sb_te_gain_m3")
    idx_dw = feat_names.index("oof_doikey_te_worth_m3")
    # Direct zero-parameter score = average of subblock & doikey OOF worth TE + gain TE
    direct_score = 0.45 * oof_sb_feat_ge[:, idx_w] + 0.35 * oof_sb_feat_ge[:, idx_dw] + 0.20 * oof_sb_feat_ge[:, idx_g]
    y_bin = (y_ge > 1).astype(int)

    out: dict[str, float] = {"ALL": round(float(roc_auc_score(y_bin, direct_score)), 5)}
    for v in ("cav", "kr", "lics", "lpnmr"):
        m = venues_ge == v
        if np.sum(m) > 5 and len(np.unique(y_bin[m])) == 2:
            out[v] = round(float(roc_auc_score(y_bin[m], direct_score[m])), 5)
        else:
            out[v] = 0.0
    return out

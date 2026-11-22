"""Leak-free out-of-fold Class Association Rule (CAR) mining via FP-Growth."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

from src.features.citation_graph import (
    _align_single_split,
    _normalize_canonical_ref,
    _safe_json_list,
)

if TYPE_CHECKING:
    from src.optimization.cv_splitter import FoldSplit
    from src.utils.config import ProjectConfig


_CAR_COLUMNS: list[str] = [
    "car_max_lift_high",
    "car_sum_conf_high",
    "car_n_rules_high",
    "car_max_lift_low",
    "car_sum_conf_low",
    "car_n_rules_low",
    "car_net_score",
]


def _align_enrichment_for_itemsets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align enrichment_df to concat(train_df, test_df) without requiring cfg."""
    if "split" in enrichment_df.columns:
        enr_tr = _align_single_split(
            train_df, enrichment_df[enrichment_df["split"] == "train"], "train"
        )
        enr_te = _align_single_split(
            test_df, enrichment_df[enrichment_df["split"] == "test"], "test"
        )
        return pd.concat([enr_tr, enr_te], ignore_index=True)

    n_total = len(train_df) + len(test_df)
    if len(enrichment_df) != n_total:
        raise ValueError(
            f"Expected enrichment_df of length {n_total} (or with 'split' column), "
            f"got {len(enrichment_df)}."
        )
    return enrichment_df.reset_index(drop=True)


def _build_structural_item_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build boolean matrices for VENUE=..., SUBVENUE=..., DOI=..., AUTH_MISS=..., plus optional TOPIC=/REF=..."""
    n_train = len(train_df)
    all_df = pd.DataFrame(
        {
            "venue": pd.concat(
                [train_df["venue"], test_df["venue"]], ignore_index=True
            )
            .fillna("unknown")
            .astype(str),
            "sub_venue": pd.concat(
                [doi_train_df["sub_venue"], doi_test_df["sub_venue"]],
                ignore_index=True,
            )
            .fillna("unknown")
            .astype(str),
            "doi_prefix": pd.concat(
                [doi_train_df["doi_prefix"], doi_test_df["doi_prefix"]],
                ignore_index=True,
            )
            .fillna("other")
            .astype(str),
            "auth_miss": pd.concat(
                [train_df["is_author_missing"], test_df["is_author_missing"]],
                ignore_index=True,
            )
            .fillna(0)
            .astype(int),
        }
    )

    cols: dict[str, np.ndarray] = {}
    for val in sorted(all_df["venue"].unique()):
        cols[f"VENUE={val}"] = (all_df["venue"] == val).to_numpy(dtype=bool)
    for val in sorted(all_df["sub_venue"].unique()):
        cols[f"SUBVENUE={val}"] = (all_df["sub_venue"] == val).to_numpy(dtype=bool)
    for val in sorted(all_df["doi_prefix"].unique()):
        cols[f"DOI={val}"] = (all_df["doi_prefix"] == val).to_numpy(dtype=bool)
    cols["AUTH_MISS=1"] = (all_df["auth_miss"] == 1).to_numpy(dtype=bool)
    cols["AUTH_MISS=0"] = (all_df["auth_miss"] == 0).to_numpy(dtype=bool)

    if enrichment_df is not None:
        all_enr = _align_enrichment_for_itemsets(train_df, test_df, enrichment_df)
        topic_cnt: Counter[str] = Counter()
        ref_cnt: Counter[str] = Counter()
        row_topics: list[set[str]] = []
        row_refs: list[set[str]] = []

        for raw_t, raw_r in zip(
            all_enr["topics_json"].tolist(),
            all_enr["canonical_refs_json"].tolist(),
        ):
            ts = set(_safe_json_list(raw_t, lower=True))
            rs = {
                _normalize_canonical_ref(r)
                for r in _safe_json_list(raw_r, lower=False)
            }
            row_topics.append(ts)
            row_refs.append(rs)
            for t in ts:
                topic_cnt[t] += 1
            for r in rs:
                ref_cnt[r] += 1

        freq_topics = [
            t
            for t, c in sorted(topic_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
            if c >= 25
        ][:60]
        freq_refs = [
            r
            for r, c in sorted(ref_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
            if c >= 25
        ][:80]

        for t in freq_topics:
            cols[f"TOPIC={t}"] = np.array([t in ts for ts in row_topics], dtype=bool)
        for r in freq_refs:
            cols[f"REF={r}"] = np.array([r in rs for rs in row_refs], dtype=bool)

    names = list(cols.keys())
    mat = np.column_stack([cols[name] for name in names]).astype(bool)
    return mat[:n_train], mat[n_train:], names


def _build_token_matrix(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[csr_matrix, csr_matrix, np.ndarray]:
    """Build unsupervised binary content-token matrix over clean titles."""
    n_train = len(train_df)
    titles = (
        pd.concat([train_df["clean_title"], test_df["clean_title"]], ignore_index=True)
        .fillna("")
        .astype(str)
        .tolist()
    )
    eff_min_df = 2 if len(titles) >= 10 else 1
    vec = CountVectorizer(
        binary=True,
        min_df=eff_min_df,
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z0-9]{3,}\b",
        stop_words="english",
        dtype=np.uint8,
    )
    try:
        tok_all = vec.fit_transform(titles).tocsr()
    except ValueError:
        vec = CountVectorizer(
            binary=True,
            min_df=1,
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
            dtype=np.uint8,
        )
        tok_all = vec.fit_transform(titles).tocsr()
    vocab = np.array([f"TERM={t}" for t in vec.get_feature_names_out()], dtype=object)
    return tok_all[:n_train], tok_all[n_train:], vocab


def _select_top_tokens_on_fold(
    x_tok_tr: csr_matrix,
    y_high: np.ndarray,
    y_low: np.ndarray,
    top_terms: int,
    min_support: float,
) -> np.ndarray:
    """Select top discriminative token indices strictly using training-fold labels."""
    n_rows, n_vocab = x_tok_tr.shape
    if n_vocab == 0 or n_rows == 0:
        return np.array([], dtype=np.int64)

    df_counts = np.asarray(x_tok_tr.sum(axis=0)).ravel()
    min_cnt = max(2, int(np.floor(min_support * n_rows * 0.5)))
    cand_idx = np.where(df_counts >= min_cnt)[0]
    if len(cand_idx) == 0:
        cand_idx = np.where(df_counts >= 1)[0]
    if len(cand_idx) == 0:
        return np.array([], dtype=np.int64)

    x_cand = x_tok_tr[:, cand_idx]
    scores = np.zeros(len(cand_idx), dtype=np.float64)

    if np.unique(y_high).size >= 2:
        chi_h, _ = chi2(x_cand, y_high)
        scores = np.maximum(scores, np.nan_to_num(chi_h, nan=0.0))
    if np.unique(y_low).size >= 2:
        chi_l, _ = chi2(x_cand, y_low)
        scores = np.maximum(scores, np.nan_to_num(chi_l, nan=0.0))

    if np.all(scores == 0.0):
        scores = df_counts[cand_idx].astype(np.float64)

    k = min(top_terms, len(cand_idx))
    top_rel = np.argpartition(-scores, kth=k - 1)[:k]
    top_rel = top_rel[np.argsort(-scores[top_rel])]
    return cand_idx[top_rel]


def _mine_and_score_fold(
    struct_tr: np.ndarray,
    tok_tr: csr_matrix,
    struct_names: list[str],
    tok_names: np.ndarray,
    y_tr: np.ndarray,
    eval_pairs: list[tuple[np.ndarray, csr_matrix]],
    min_support: float,
    min_lift: float,
    max_len: int,
    top_terms: int,
) -> tuple[
    list[np.ndarray],
    list[tuple[tuple[str, ...], float, float, float]],
    list[tuple[tuple[str, ...], float, float, float]],
]:
    """Mine CARs via FP-Growth on one training fold and score eval splits."""
    y_high = (y_tr >= 4).astype(bool)
    y_low = (y_tr == 1).astype(bool)

    sel_tok_idx = _select_top_tokens_on_fold(
        x_tok_tr=tok_tr,
        y_high=y_high,
        y_low=y_low,
        top_terms=top_terms,
        min_support=min_support,
    )

    n_tr = len(y_tr)
    min_item_cnt = max(2, int(np.ceil(min_support * n_tr)))

    # Keep only structural items meeting min_support on tr_idx for speed.
    struct_counts = struct_tr.sum(axis=0)
    keep_struct = np.where(struct_counts >= min_item_cnt)[0]

    tr_blocks: list[np.ndarray] = []
    col_names: list[str] = []
    if len(keep_struct) > 0:
        tr_blocks.append(struct_tr[:, keep_struct])
        col_names.extend([struct_names[i] for i in keep_struct])
    if len(sel_tok_idx) > 0:
        tr_blocks.append(tok_tr[:, sel_tok_idx].toarray().astype(bool))
        col_names.extend([str(tok_names[i]) for i in sel_tok_idx])

    tr_blocks.append(y_high.reshape(-1, 1))
    tr_blocks.append(y_low.reshape(-1, 1))
    col_names.extend(["TARGET_HIGH", "TARGET_LOW"])

    df_tr_bool = pd.DataFrame(np.hstack(tr_blocks), columns=col_names, dtype=bool)

    empty_scores = [
        np.zeros((ev_s.shape[0], len(_CAR_COLUMNS)), dtype=np.float32)
        for ev_s, _ in eval_pairs
    ]

    freq = fpgrowth(
        df_tr_bool,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    if freq is None or len(freq) == 0:
        return empty_scores, [], []

    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    if rules is None or len(rules) == 0:
        return empty_scores, [], []

    target_high_set = frozenset({"TARGET_HIGH"})
    target_low_set = frozenset({"TARGET_LOW"})

    high_rules: list[tuple[tuple[str, ...], float, float, float]] = []
    low_rules: list[tuple[tuple[str, ...], float, float, float]] = []

    for ant, con, sup, conf, lift in zip(
        rules["antecedents"],
        rules["consequents"],
        rules["support"],
        rules["confidence"],
        rules["lift"],
    ):
        if "TARGET_HIGH" in ant or "TARGET_LOW" in ant:
            continue
        ant_tuple = tuple(sorted(str(x) for x in ant))
        if con == target_high_set:
            high_rules.append((ant_tuple, float(sup), float(conf), float(lift)))
        elif con == target_low_set:
            low_rules.append((ant_tuple, float(sup), float(conf), float(lift)))

    if not high_rules and not low_rules:
        return empty_scores, [], []

    # Map item name -> index in evaluation matrix (structural + selected tokens)
    item_to_struct = {struct_names[i]: int(i) for i in keep_struct}
    item_to_tok = {
        str(tok_names[tok_i]): int(pos) for pos, tok_i in enumerate(sel_tok_idx)
    }

    fold_outputs: list[np.ndarray] = []
    for ev_struct, ev_tok_csr in eval_pairs:
        n_ev = ev_struct.shape[0]
        ev_tok_dense = (
            ev_tok_csr[:, sel_tok_idx].toarray().astype(bool)
            if len(sel_tok_idx) > 0
            else np.zeros((n_ev, 0), dtype=bool)
        )

        def _get_item_col(item: str) -> np.ndarray:
            if item in item_to_struct:
                return ev_struct[:, item_to_struct[item]]
            if item in item_to_tok:
                return ev_tok_dense[:, item_to_tok[item]]
            return np.zeros(n_ev, dtype=bool)

        # Cache single-item column lookups
        col_cache: dict[str, np.ndarray] = {}

        def _score_rule_group(
            group_rules: list[tuple[tuple[str, ...], float, float, float]],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            max_lift = np.zeros(n_ev, dtype=np.float32)
            sum_conf = np.zeros(n_ev, dtype=np.float32)
            n_matched = np.zeros(n_ev, dtype=np.float32)
            for ant_tuple, _sup, conf, lift in group_rules:
                matched = np.ones(n_ev, dtype=bool)
                for item in ant_tuple:
                    if item not in col_cache:
                        col_cache[item] = _get_item_col(item)
                    matched &= col_cache[item]
                    if not np.any(matched):
                        break
                if np.any(matched):
                    max_lift[matched] = np.maximum(max_lift[matched], np.float32(lift))
                    sum_conf[matched] += np.float32(conf)
                    n_matched[matched] += np.float32(1.0)
            return max_lift, sum_conf, n_matched

        max_l_h, sum_c_h, n_h = _score_rule_group(high_rules)
        max_l_l, sum_c_l, n_l = _score_rule_group(low_rules)
        net_score = (sum_c_h - sum_c_l).astype(np.float32)

        mat = np.column_stack(
            [max_l_h, sum_c_h, n_h, max_l_l, sum_c_l, n_l, net_score]
        ).astype(np.float32)
        fold_outputs.append(mat)

    return fold_outputs, high_rules, low_rules


def _summarize_top_rules(
    rule_stats: dict[tuple[str, ...], list[tuple[float, float, float]]],
    n_folds: int,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Summarize mined CAR rules aggregated across folds."""
    summary: list[dict[str, Any]] = []
    for ant, entries in rule_stats.items():
        sups = [e[0] for e in entries]
        confs = [e[1] for e in entries]
        lifts = [e[2] for e in entries]
        summary.append(
            {
                "antecedents": list(ant),
                "fold_count": len(entries),
                "fold_freq": round(len(entries) / max(1, n_folds), 4),
                "mean_support": round(float(np.mean(sups)), 4),
                "mean_confidence": round(float(np.mean(confs)), 4),
                "mean_lift": round(float(np.mean(lifts)), 4),
            }
        )
    summary.sort(key=lambda r: (r["fold_count"], r["mean_lift"]), reverse=True)
    return summary[:top_k]


def build_session3_itemset_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enrichment_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], csr_matrix, csr_matrix, np.ndarray]:
    """Build (struct_tr, struct_te, struct_names, tok_tr, tok_te, tok_names) for Session 3."""
    struct_tr, struct_te, struct_names = _build_structural_item_matrix(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
    )
    tok_tr, tok_te, tok_names = _build_token_matrix(train_df, test_df)
    return struct_tr, struct_te, struct_names, tok_tr, tok_te, tok_names


def build_oof_car_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    splits: list[FoldSplit],
    lt713_splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: ProjectConfig,
    enrichment_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build strictly leak-free OOF Class Association Rule (CAR) features."""
    min_support = float(
        getattr(cfg, "car_min_support", getattr(cfg, "min_support", 0.008))
    )
    min_lift = float(getattr(cfg, "car_min_lift", getattr(cfg, "min_lift", 1.4)))
    max_len = int(getattr(cfg, "car_max_len", getattr(cfg, "max_len", 3)))
    top_terms = int(getattr(cfg, "car_top_terms", getattr(cfg, "top_terms", 80)))

    struct_tr, struct_te, struct_names = _build_structural_item_matrix(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
    )
    tok_tr, tok_te, tok_names = _build_token_matrix(train_df, test_df)

    y_all = train_df["Label"].to_numpy(dtype=np.int32)
    n_train = len(train_df)
    n_test = len(test_df)
    n_cols = len(_CAR_COLUMNS)

    oof_sum = np.zeros((n_train, n_cols), dtype=np.float64)
    oof_cnt = np.zeros(n_train, dtype=np.int32)
    test_sum = np.zeros((n_test, n_cols), dtype=np.float64)
    test_cnt = 0

    high_rule_stats: dict[tuple[str, ...], list[tuple[float, float, float]]] = (
        defaultdict(list)
    )
    low_rule_stats: dict[tuple[str, ...], list[tuple[float, float, float]]] = (
        defaultdict(list)
    )
    fold_high_counts: list[int] = []
    fold_low_counts: list[int] = []

    # Layer 1 CV folds (id >= 713 + test)
    for sp in splits:
        tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
        va_idx = np.asarray(sp.val_idx, dtype=np.int64)

        outputs, h_rules, l_rules = _mine_and_score_fold(
            struct_tr=struct_tr[tr_idx],
            tok_tr=tok_tr[tr_idx],
            struct_names=struct_names,
            tok_names=tok_names,
            y_tr=y_all[tr_idx],
            eval_pairs=[
                (struct_tr[va_idx], tok_tr[va_idx]),
                (struct_te, tok_te),
            ],
            min_support=min_support,
            min_lift=min_lift,
            max_len=max_len,
            top_terms=top_terms,
        )
        oof_sum[va_idx] += outputs[0]
        oof_cnt[va_idx] += 1
        test_sum += outputs[1]
        test_cnt += 1

        fold_high_counts.append(len(h_rules))
        fold_low_counts.append(len(l_rules))
        for ant, sup, conf, lift in h_rules:
            high_rule_stats[ant].append((sup, conf, lift))
        for ant, sup, conf, lift in l_rules:
            low_rule_stats[ant].append((sup, conf, lift))

    # Internal CV strictly within id < 713
    for tr_idx_raw, va_idx_raw in lt713_splits:
        tr_idx = np.asarray(tr_idx_raw, dtype=np.int64)
        va_idx = np.asarray(va_idx_raw, dtype=np.int64)
        outputs, _, _ = _mine_and_score_fold(
            struct_tr=struct_tr[tr_idx],
            tok_tr=tok_tr[tr_idx],
            struct_names=struct_names,
            tok_names=tok_names,
            y_tr=y_all[tr_idx],
            eval_pairs=[(struct_tr[va_idx], tok_tr[va_idx])],
            min_support=min_support,
            min_lift=min_lift,
            max_len=max_len,
            top_terms=top_terms,
        )
        oof_sum[va_idx] += outputs[0]
        oof_cnt[va_idx] += 1

    oof_arr = (oof_sum / np.maximum(oof_cnt[:, None], 1)).astype(np.float32)
    test_arr = (test_sum / max(test_cnt, 1)).astype(np.float32)

    car_train_df = pd.DataFrame(oof_arr, index=train_df.index, columns=_CAR_COLUMNS)
    car_test_df = pd.DataFrame(test_arr, index=test_df.index, columns=_CAR_COLUMNS)

    car_train_df = (
        car_train_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)
    )
    car_test_df = (
        car_test_df.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)
    )

    n_layer1_folds = len(splits)
    metadata: dict[str, Any] = {
        "min_support": min_support,
        "min_lift": min_lift,
        "max_len": max_len,
        "top_terms": top_terms,
        "n_layer1_folds": n_layer1_folds,
        "mean_high_rules_per_fold": (
            float(np.mean(fold_high_counts)) if fold_high_counts else 0.0
        ),
        "mean_low_rules_per_fold": (
            float(np.mean(fold_low_counts)) if fold_low_counts else 0.0
        ),
        "unique_high_rules": len(high_rule_stats),
        "unique_low_rules": len(low_rule_stats),
        "top_rules_high": _summarize_top_rules(high_rule_stats, n_layer1_folds),
        "top_rules_low": _summarize_top_rules(low_rule_stats, n_layer1_folds),
    }
    return car_train_df, car_test_df, metadata


build_itemset_car_features = build_oof_car_features

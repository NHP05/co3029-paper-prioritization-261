"""Zero-Leakage Time-Decayed Co-Author Graph, Empirical Bayes, DBLP Block, and Metadata Miner."""

from __future__ import annotations

import collections
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.features._utils import (
    classify_doi_regime,
    extract_first_author_surname,
    extract_topic_tokens,
    get_authors_missing_mask,
    get_effective_authors_raw,
    get_frontmatter_mask,
    get_group_ids,
    get_target_domain_mask,
    make_internal_folds,
    norm_author_first_last,
    norm_author_initials,
    parse_authors,
    reconcile_author_initials,
    safe_str,
    sanitize_matrix,
)

_VENUES = ("cav", "lics", "kr", "lpnmr", "iclp")
_ROLES = (
    "THEORY_ALGO",
    "CORE_TOPIC_TOOL",
    "NONCORE_DOMAIN_TOOL",
    "SURVEY_SUMMARY",
    "SHORT_POSTER",
    "FRONTMATTER",
)


class GraphAuthorMiner:
    """Extracts strictly inside-fold co-author graph, DBLP sub-block, venue, and citation features.

    Every supervised statistic and within-(venue, year) normalization is fitted solely
    on `Train_Fold_k` (excluding frontmatter from label priors). Supervised target-encoded
    features for `Train_Fold_k` use strict label-blind Nested 5-Fold Internal LGO-Safe OOF
    (fit on `in_tr` != m, transform `in_va` == m) so self/twin labels `y_i` NEVER leak via
    LOO `S - y_i` subtraction, while validation/test average the 5 internal miners for parity.
    """

    def __init__(
        self,
        time_decay: float = 0.2,
        prop_alpha: float = 0.5,
        bayes_c: float = 3.0,
        venue_year_shrink: float = 8.0,
        _is_inner: bool = False,
    ) -> None:
        self.time_decay = float(time_decay)
        self.prop_alpha = float(prop_alpha)
        self.bayes_c = float(bayes_c)
        self.venue_year_shrink = float(venue_year_shrink)
        self._is_inner = bool(_is_inner)
        self._inner_miners: List[Tuple[np.ndarray, "GraphAuthorMiner"]] = []
        self._n_sup_cols: int = self._feature_names().index("meta_year")

        # Global priors (non-frontmatter Train_Fold_k)
        self.global_pos_rate: float = 0.60
        self.global_grade: float = 0.30
        self.global_elite_rate: float = 0.22
        self.global_super_rate: float = 0.10
        self.global_skip_rate: float = 0.36
        self._global_n: int = 0
        self._global_sum_pos: float = 0.0
        self._global_sum_grade: float = 0.0
        self._global_sum_elite: float = 0.0
        self._global_sum_super: float = 0.0

        # Training registry for LOO/LGO
        self.train_records: Dict[int, Dict[str, Any]] = {}
        self.group_to_pids: Dict[int, Set[int]] = collections.defaultdict(set)

        # Author & Co-author inverted lists: author_key -> list of paper records
        self.author_papers: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        self.author_fl_papers: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        self.author_initials_papers: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        self.pair_papers: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
        self._topic_idf: Dict[str, float] = {}

        # Year-indexed cached author propagation tables (computed lazily per query year)
        self._year_prop_cache: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._author_list: List[str] = []
        self._author_to_idx: Dict[str, int] = {}

        # Venue / (Venue, Year) / Subvenue records
        self.venue_records: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        self.vy_records: Dict[Tuple[str, int], List[Dict[str, Any]]] = collections.defaultdict(list)
        self.subvenue_records: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

        # DBLP sub-blocks built strictly from Train_Fold_k
        self.vy_blocks: Dict[Tuple[str, int], List[Dict[str, Any]]] = collections.defaultdict(list)
        self.vol_records: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        self.fa_vy_records: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = collections.defaultdict(list)

        # Within-(venue, year) citation/ref reference distributions (strictly Train_Fold_k)
        self.vy_cit2_vals: Dict[Tuple[str, int], np.ndarray] = {}
        self.vy_cit1_vals: Dict[Tuple[str, int], np.ndarray] = {}
        self.vy_ref_vals: Dict[Tuple[str, int], np.ndarray] = {}
        self.v_cit2_vals: Dict[str, np.ndarray] = {}
        self.v_cit1_vals: Dict[str, np.ndarray] = {}
        self.v_ref_vals: Dict[str, np.ndarray] = {}
        self.global_cit2_vals: np.ndarray = np.array([0.0], dtype=np.float32)
        self.global_cit1_vals: np.ndarray = np.array([0.0], dtype=np.float32)
        self.global_ref_vals: np.ndarray = np.array([0.0], dtype=np.float32)

        self.is_fitted: bool = False
        self._train_df_ref: Optional[pd.DataFrame] = None
        self._train_group_ids: Optional[np.ndarray] = None

    @staticmethod
    def _feature_names() -> List[str]:
        """Returns deterministic ordered feature names split into feature families."""
        names: List[str] = []
        # 1. Graph & Author EB + 1-hop / 2-hop propagation (prefixed graph_ / author_)
        names.extend([
            "author_first_eb_pos",
            "author_first_eb_grade",
            "author_first_eb_elite",
            "author_first_count_log",
            "author_last_eb_pos",
            "author_last_eb_grade",
            "author_last_eb_elite",
            "author_last_count_log",
            "author_any_mean_eb_pos",
            "author_any_mean_eb_grade",
            "author_any_max_eb_pos",
            "author_any_max_eb_grade",
            "author_any_max_eb_elite",
            "author_any_count_sum_log",
            "author_any_known_frac",
            "author_high_skip_flag",
            "author_coauthor_pair_eb_grade",
            "author_coauthor_pair_eb_pos",
            "author_coauthor_pair_count_log",
            "author_venue_prior_eb_pos",
            "author_venue_prior_eb_grade",
            "author_topic_affinity_mean",
            "author_topic_affinity_max",
            "author_is_first_known",
            "author_is_last_known",
            "graph_1hop_prop_grade",
            "graph_1hop_prop_pos",
            "graph_1hop_prop_elite",
            "graph_2hop_prop_grade",
            "graph_2hop_prop_pos",
            "graph_2hop_prop_elite",
            "graph_prop_delta_2hop_0hop",
            "graph_coauthor_degree_log",
        ])
        # 2. DBLP author-block & Venue/Year EB (prefixed dblp_ / venue_)
        names.extend([
            "dblp_blk_eb_pos",
            "dblp_blk_eb_grade",
            "dblp_blk_eb_elite",
            "dblp_blk_size_log",
            "dblp_fa_vy_eb_pos",
            "dblp_fa_vy_eb_grade",
            "dblp_fa_vy_twin_flag",
            "dblp_fa_vy_count_log",
            "dblp_id_kern2_grade",
            "dblp_id_kern6_grade",
            "dblp_id_kern2_pos",
            "dblp_vol_eb_grade",
            "dblp_vol_eb_pos",
            "venue_eb_pos",
            "venue_eb_grade",
            "venue_eb_elite",
            "venue_eb_super",
            "venue_year_eb_pos",
            "venue_year_eb_grade",
            "venue_year_eb_elite",
            "subvenue_eb_pos",
            "subvenue_eb_grade",
        ])
        # 3. Metadata & Year-bounded citation features (prefixed meta_ / cit_)
        names.extend([
            "meta_year",
            "meta_pub_age",
            "meta_title_char_len_log",
            "meta_title_word_cnt",
            "meta_title_has_colon",
            "meta_title_has_question",
            "meta_author_cnt",
            "meta_authors_missing",
            "meta_is_frontmatter",
            "meta_is_target_domain",
            "meta_is_verified_doi",
            "meta_is_placeholder_doi",
            "meta_doi_is_publisher",
            "meta_doi_is_ceur",
            "meta_doi_is_s2",
            "meta_has_abstract",
            "meta_abstract_len_log",
            "meta_reference_cnt_log",
            "meta_page_cnt_log",
            "meta_has_chapter_num",
            "meta_chapter_num_log",
        ])
        for v in _VENUES:
            names.append(f"meta_venue_{v}")
        for r in _ROLES:
            names.append(f"meta_role_{r.lower()}")
        names.extend([
            "cit_within_0y_log",
            "cit_within_1y_log",
            "cit_within_2y_log",
            "cit_growth_0_to_2y",
            "cit_1y_censored",
            "cit_2y_censored",
            "cit_missing_flag",
            "cit_within_2y_vy_z",
            "cit_within_2y_vy_pct",
            "cit_within_1y_vy_z",
            "cit_within_1y_vy_pct",
            "cit_ref_vy_z",
            "cit_ref_vy_pct",
        ])
        return names

    @property
    def feature_names(self) -> List[str]:
        """Ordered list of output column names."""
        return self._feature_names()

    def _clear_state(self) -> None:
        self.train_records.clear()
        self.group_to_pids.clear()
        self.author_papers.clear()
        self.author_fl_papers.clear()
        self.author_initials_papers.clear()
        self.pair_papers.clear()
        self._topic_idf.clear()
        self._year_prop_cache.clear()
        self._author_list.clear()
        self._author_to_idx.clear()
        self.venue_records.clear()
        self.vy_records.clear()
        self.subvenue_records.clear()
        self.vy_blocks.clear()
        self.vol_records.clear()
        self.fa_vy_records.clear()
        self.vy_cit2_vals.clear()
        self.vy_cit1_vals.clear()
        self.vy_ref_vals.clear()
        self.v_cit2_vals.clear()
        self.v_cit1_vals.clear()
        self.v_ref_vals.clear()
        self._inner_miners.clear()

    def _build_dblp_blocks(self, clean_records: List[Dict[str, Any]]) -> None:
        """Discovers contiguous DBLP sub-blocks purely from non-frontmatter Train_Fold_k records."""
        by_vy: Dict[Tuple[str, int], List[Dict[str, Any]]] = collections.defaultdict(list)
        for rec in clean_records:
            by_vy[(rec["venue"], rec["year"])].append(rec)

        for vy_key, recs in by_vy.items():
            recs_sorted = sorted(recs, key=lambda r: r["id"])
            blocks: List[List[Dict[str, Any]]] = []
            current_block: List[Dict[str, Any]] = []
            recent_surnames: List[str] = []
            block_has_publisher = False

            for idx, rec in enumerate(recs_sorted):
                is_new = False
                if idx == 0:
                    is_new = True
                else:
                    prev = recs_sorted[idx - 1]
                    # 1. Explicit publisher book volume boundary (when both have chapter numbers)
                    if (
                        rec["chapter_num"] > 0
                        and prev["chapter_num"] > 0
                        and rec["book_vol"] != prev["book_vol"]
                    ):
                        is_new = True
                    # 2. CEUR vs non-CEUR boundary
                    elif (rec["doi_regime"] == "ceur") != (prev["doi_regime"] == "ceur"):
                        is_new = True
                    # 3. Workshop S2 block transitioning into publisher main track
                    elif (
                        not block_has_publisher
                        and len(current_block) >= 4
                        and rec["doi_regime"] == "publisher"
                    ):
                        ln = rec["fa_surname"]
                        next_reg = recs_sorted[idx + 1]["doi_regime"] if idx + 1 < len(recs_sorted) else "publisher"
                        if next_reg == "publisher" or (ln and ln[0] <= "c"):
                            is_new = True
                    # 4. Alphabetical surname Z -> A reset
                    elif rec["fa_surname"] and len(recent_surnames) >= 3:
                        recent_ords = [ord(s[0]) for s in recent_surnames[-6:] if s]
                        if recent_ords:
                            ref_ord = float(np.percentile(recent_ords, 75))
                            curr_ord = ord(rec["fa_surname"][0])
                            next_ord = curr_ord
                            for k_next in range(idx + 1, min(len(recs_sorted), idx + 4)):
                                if recs_sorted[k_next]["fa_surname"]:
                                    next_ord = ord(recs_sorted[k_next]["fa_surname"][0])
                                    break
                            if ref_ord >= ord("o") and curr_ord <= ord("d") and next_ord <= ord("f"):
                                is_new = True

                if is_new and current_block:
                    blocks.append(current_block)
                    current_block = []
                    recent_surnames = []
                    block_has_publisher = False

                current_block.append(rec)
                if rec["doi_regime"] == "publisher":
                    block_has_publisher = True
                if rec["fa_surname"]:
                    recent_surnames.append(rec["fa_surname"])

            if current_block:
                blocks.append(current_block)

            for b_idx, blk in enumerate(blocks):
                ids = [r["id"] for r in blk]
                vols = {r["book_vol"] for r in blk if r["chapter_num"] > 0}
                self.vy_blocks[vy_key].append({
                    "block_idx": b_idx,
                    "id_min": min(ids),
                    "id_max": max(ids),
                    "vols": vols,
                    "records": blk,
                })

    def fit(
        self,
        train_df: pd.DataFrame,
        group_ids: Optional[np.ndarray] = None,
    ) -> "GraphAuthorMiner":
        """Fits author graph, DBLP blocks, venue priors, and citation cohorts on `train_df` only."""
        self._clear_state()
        self._train_df_ref = train_df
        gids = group_ids if group_ids is not None else get_group_ids(train_df)
        self._train_group_ids = np.asarray(gids, dtype=np.int64)

        fm_mask = get_frontmatter_mask(train_df)
        y_col = "Label" if "Label" in train_df.columns else "label"
        labels = pd.to_numeric(train_df[y_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)

        clean_records: List[Dict[str, Any]] = []
        cit2_by_vy: Dict[Tuple[str, int], List[float]] = collections.defaultdict(list)
        cit1_by_vy: Dict[Tuple[str, int], List[float]] = collections.defaultdict(list)
        ref_by_vy: Dict[Tuple[str, int], List[float]] = collections.defaultdict(list)
        cit2_by_v: Dict[str, List[float]] = collections.defaultdict(list)
        cit1_by_v: Dict[str, List[float]] = collections.defaultdict(list)
        ref_by_v: Dict[str, List[float]] = collections.defaultdict(list)
        all_cit2, all_cit1, all_ref = [], [], []

        for row_i, (_, row) in enumerate(train_df.iterrows()):
            pid = int(row.get("id", row_i))
            gid = int(self._train_group_ids[row_i])
            self.group_to_pids[gid].add(pid)

            if fm_mask[row_i]:
                # Keep registry so LOO still knows its group, but exclude from priors
                self.train_records[pid] = {
                    "id": pid,
                    "group_id": gid,
                    "is_fm": True,
                }
                continue

            y_val = float(labels[row_i])
            venue = safe_str(row.get("venue", "")).lower() or "unknown"
            year = int(pd.to_numeric(row.get("year", 2020), errors="coerce") or 2020)
            subvenue = safe_str(row.get("subvenue_type", f"{venue}_{year}")).lower()
            eff_auth_raw = get_effective_authors_raw(row)
            authors = parse_authors(eff_auth_raw)
            fa_norm, fa_surname = extract_first_author_surname(eff_auth_raw)
            doi = safe_str(row.get("doi", ""))
            book_vol = safe_str(row.get("book_volume_id", f"{venue}_{year}"))
            chap_num = int(pd.to_numeric(row.get("chapter_num", 0), errors="coerce") or 0)
            topic_toks = extract_topic_tokens(row)

            rec = {
                "id": pid,
                "group_id": gid,
                "is_fm": False,
                "year": year,
                "venue": venue,
                "subvenue": subvenue,
                "authors": authors,
                "fa_norm": fa_norm,
                "fa_surname": fa_surname,
                "doi_regime": classify_doi_regime(doi),
                "book_vol": book_vol,
                "chapter_num": chap_num,
                "topic_tokens": topic_toks,
                "label": y_val,
                "grade": (y_val - 1.0) / 4.0,
                "pos": float(y_val >= 2.0),
                "elite": float(y_val >= 4.0),
                "super": float(y_val >= 5.0),
                "skip": float(y_val == 1.0),
            }
            self.train_records[pid] = rec
            clean_records.append(rec)

            # Populate inverted indices
            for a in authors:
                rec_a = dict(rec)
                rec_a["author_norm"] = a
                self.author_papers[a].append(rec_a)
                fl = norm_author_first_last(a)
                if fl:
                    self.author_fl_papers[fl].append(rec_a)
                ini = norm_author_initials(a)
                if ini:
                    self.author_initials_papers[ini].append(rec_a)

            unique_auth = sorted(set(authors))
            for i in range(len(unique_auth)):
                for j in range(i + 1, len(unique_auth)):
                    self.pair_papers[(unique_auth[i], unique_auth[j])].append(rec)

            self.venue_records[venue].append(rec)
            self.vy_records[(venue, year)].append(rec)
            self.subvenue_records[subvenue].append(rec)
            if chap_num > 0 and book_vol:
                self.vol_records[book_vol].append(rec)
            if fa_norm:
                self.fa_vy_records[(venue, year, fa_norm)].append(rec)

            # Year-bounded citation / reference distributions
            c2 = float(np.log1p(max(0.0, float(pd.to_numeric(row.get("cites_within_2y", 0.0), errors="coerce") or 0.0))))
            c1 = float(np.log1p(max(0.0, float(pd.to_numeric(row.get("cites_within_1y", 0.0), errors="coerce") or 0.0))))
            rf = float(np.log1p(max(0.0, float(pd.to_numeric(row.get("reference_count", 0.0), errors="coerce") or 0.0))))
            cit2_by_vy[(venue, year)].append(c2)
            cit1_by_vy[(venue, year)].append(c1)
            ref_by_vy[(venue, year)].append(rf)
            cit2_by_v[venue].append(c2)
            cit1_by_v[venue].append(c1)
            ref_by_v[venue].append(rf)
            all_cit2.append(c2)
            all_cit1.append(c1)
            all_ref.append(rf)

        if clean_records:
            self._global_n = len(clean_records)
            self._global_sum_pos = float(sum(r["pos"] for r in clean_records))
            self._global_sum_grade = float(sum(r["grade"] for r in clean_records))
            self._global_sum_elite = float(sum(r["elite"] for r in clean_records))
            self._global_sum_super = float(sum(r["super"] for r in clean_records))
            self.global_pos_rate = self._global_sum_pos / self._global_n
            self.global_grade = self._global_sum_grade / self._global_n
            self.global_elite_rate = self._global_sum_elite / self._global_n
            self.global_super_rate = self._global_sum_super / self._global_n
            self.global_skip_rate = float(np.mean([r["skip"] for r in clean_records]))

            # Fit domain concept / topic TF-IDF dictionary strictly on non-frontmatter Train_Fold_k
            df_counts: collections.Counter[str] = collections.Counter()
            for rec in clean_records:
                for t in set(rec["topic_tokens"]):
                    df_counts[t] += 1
            n_docs = float(len(clean_records))
            self._topic_idf = {
                t: float(np.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0)
                for t, cnt in df_counts.items()
            }
            for rec in clean_records:
                rec["topic_vec"] = self._compute_topic_vec(rec["topic_tokens"])
                if "id" in rec and rec["id"] in self.train_records:
                    self.train_records[rec["id"]]["topic_vec"] = rec["topic_vec"]
        else:
            self._global_n = 0
            self._global_sum_pos = self._global_sum_grade = self._global_sum_elite = self._global_sum_super = 0.0

        self._author_list = sorted(self.author_papers.keys())
        self._author_to_idx = {a: idx for idx, a in enumerate(self._author_list)}

        self._build_dblp_blocks(clean_records)

        for k, vals in cit2_by_vy.items():
            self.vy_cit2_vals[k] = np.sort(np.asarray(vals, dtype=np.float32))
        for k, vals in cit1_by_vy.items():
            self.vy_cit1_vals[k] = np.sort(np.asarray(vals, dtype=np.float32))
        for k, vals in ref_by_vy.items():
            self.vy_ref_vals[k] = np.sort(np.asarray(vals, dtype=np.float32))
        for k, vals in cit2_by_v.items():
            self.v_cit2_vals[k] = np.sort(np.asarray(vals, dtype=np.float32))
        for k, vals in cit1_by_v.items():
            self.v_cit1_vals[k] = np.sort(np.asarray(vals, dtype=np.float32))
        for k, vals in ref_by_v.items():
            self.v_ref_vals[k] = np.sort(np.asarray(vals, dtype=np.float32))

        if all_cit2:
            self.global_cit2_vals = np.sort(np.asarray(all_cit2, dtype=np.float32))
            self.global_cit1_vals = np.sort(np.asarray(all_cit1, dtype=np.float32))
            self.global_ref_vals = np.sort(np.asarray(all_ref, dtype=np.float32))

        if (not self._is_inner) and len(train_df) >= 8 and self._train_group_ids is not None:
            pos_bin = (labels >= 2.0).astype(np.int64)
            inner_folds = make_internal_folds(pos_bin, self._train_group_ids, n_splits=5, seed=42)
            if len(inner_folds) >= 2:
                for in_tr, in_va in inner_folds:
                    sub = GraphAuthorMiner(
                        time_decay=self.time_decay,
                        prop_alpha=self.prop_alpha,
                        bayes_c=self.bayes_c,
                        venue_year_shrink=self.venue_year_shrink,
                        _is_inner=True,
                    )
                    sub.fit(
                        train_df.iloc[in_tr].reset_index(drop=True),
                        group_ids=self._train_group_ids[in_tr],
                    )
                    self._inner_miners.append((in_va, sub))

        self.is_fitted = True
        return self

    def _compute_topic_vec(self, tokens: List[str]) -> Dict[str, float]:
        """Computes L2-normalized sparse TF-IDF dictionary for given topic tokens."""
        if not tokens or not self._topic_idf:
            return {}
        counts: collections.Counter[str] = collections.Counter(tokens)
        n = float(len(tokens))
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for t, cnt in counts.items():
            idf = self._topic_idf.get(t, 1.0)
            tfidf = (cnt / n) * idf
            vec[t] = tfidf
            norm_sq += tfidf * tfidf
        if norm_sq > 0.0:
            norm = float(np.sqrt(norm_sq))
            return {t: v / norm for t, v in vec.items()}
        return {}

    def _get_author_recs(self, author_norm: str) -> List[Dict[str, Any]]:
        recs = self.author_papers.get(author_norm)
        if recs:
            return recs
        fl = norm_author_first_last(author_norm)
        if fl and fl in self.author_fl_papers:
            fl_recs = []
            seen_ids = set()
            for r in self.author_fl_papers[fl]:
                if reconcile_author_initials(author_norm, r.get("author_norm", "")):
                    rid = r.get("id")
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        fl_recs.append(r)
            if fl_recs:
                return fl_recs
        ini = norm_author_initials(author_norm)
        if ini and ini in self.author_initials_papers:
            ini_recs = []
            seen_ids = set()
            for r in self.author_initials_papers[ini]:
                if reconcile_author_initials(author_norm, r.get("author_norm", "")):
                    rid = r.get("id")
                    if rid not in seen_ids:
                        seen_ids.add(rid)
                        ini_recs.append(r)
            if ini_recs:
                return ini_recs
        return []

    def _compute_author_topic_affinity(
        self,
        authors: List[str],
        query_topic_vec: Dict[str, float],
        query_year: int,
        exclude_pids: Set[int],
    ) -> Tuple[float, float, float, float]:
        """Computes cosine similarity between author past concept profile and candidate paper concepts.

        Returns (affinity_mean, affinity_max, is_first_known, is_last_known).
        """
        if not authors:
            return 0.0, 0.0, 0.0, 0.0

        known_affinities: List[float] = []
        first_known = 0.0
        last_known = 0.0

        for idx, a in enumerate(authors):
            recs = self._get_author_recs(a)
            valid_recs = [r for r in recs if r["id"] not in exclude_pids]
            if not valid_recs:
                continue

            if idx == 0:
                first_known = 1.0
            if idx == len(authors) - 1:
                last_known = 1.0

            if not query_topic_vec:
                known_affinities.append(0.0)
                continue

            # Accumulate time-decayed author centroid topic vector
            centroid: Dict[str, float] = collections.defaultdict(float)
            w_sum = 0.0
            for r in valid_recs:
                r_vec = r.get("topic_vec") or self.train_records.get(r.get("id", -1), {}).get("topic_vec")
                if not r_vec:
                    continue
                dt = abs(query_year - r["year"])
                w = float(np.exp(-self.time_decay * dt))
                w_sum += w
                for t, val in r_vec.items():
                    centroid[t] += w * val

            if w_sum > 0.0 and centroid:
                norm_sq = sum(v * v for v in centroid.values())
                if norm_sq > 0.0:
                    norm = float(np.sqrt(norm_sq))
                    cos_sim = sum((v / norm) * query_topic_vec[t] for t, v in centroid.items() if t in query_topic_vec)
                    sim_val = float(np.clip(cos_sim, 0.0, 1.0))
                    known_affinities.append(sim_val)
                else:
                    known_affinities.append(0.0)
            else:
                known_affinities.append(0.0)

        if known_affinities:
            aff_mean = float(np.mean(known_affinities))
            aff_max = float(np.max(known_affinities))
        else:
            aff_mean = 0.0
            aff_max = 0.0

        return aff_mean, aff_max, first_known, last_known

    def _compute_venue_prior_eb(
        self,
        authors: List[str],
        venue: str,
        query_year: int,
        v_pos: float,
        v_grd: float,
        exclude_pids: Set[int],
    ) -> Tuple[float, float]:
        """Computes author posterior (pos, grade) smoothed toward venue-specific prior."""
        if not authors:
            return v_pos, v_grd

        eb_pos_list: List[float] = []
        eb_grd_list: List[float] = []
        c_vp = self.bayes_c

        for a in authors:
            recs = self._get_author_recs(a)
            valid_recs = [r for r in recs if r["id"] not in exclude_pids]
            if not valid_recs:
                eb_pos_list.append(v_pos)
                eb_grd_list.append(v_grd)
                continue

            pos_sum = 0.0
            grd_sum = 0.0
            w_sum = 0.0
            for r in valid_recs:
                dt = abs(query_year - r["year"])
                w = float(np.exp(-self.time_decay * dt))
                gamma = 1.0 if r["venue"] == venue else 0.85
                w_eff = w * gamma
                w_sum += w_eff
                pos_sum += w_eff * r["pos"]
                grd_sum += w_eff * r["grade"]

            denom = w_sum + c_vp
            eb_pos = (pos_sum + c_vp * v_pos) / denom
            eb_grd = (grd_sum + c_vp * v_grd) / denom
            eb_pos_list.append(eb_pos)
            eb_grd_list.append(eb_grd)

        return float(np.mean(eb_pos_list)), float(np.mean(eb_grd_list))

    def _lgo_global_priors(self, exclude_pids: Set[int]) -> Tuple[float, float, float, float]:
        """Returns global hierarchical priors with `exclude_pids` strictly removed."""
        if not exclude_pids or self._global_n <= 0:
            return (
                self.global_pos_rate,
                self.global_grade,
                self.global_elite_rate,
                self.global_super_rate,
            )
        n = self._global_n
        sp = self._global_sum_pos
        sg = self._global_sum_grade
        se = self._global_sum_elite
        ss = self._global_sum_super
        for ep in exclude_pids:
            rec = self.train_records.get(ep)
            if rec is not None and not rec.get("is_fm", False):
                n -= 1
                sp -= rec["pos"]
                sg -= rec["grade"]
                se -= rec["elite"]
                ss -= rec["super"]
        if n <= 0:
            return (
                self.global_pos_rate,
                self.global_grade,
                self.global_elite_rate,
                self.global_super_rate,
            )
        return sp / n, sg / n, se / n, ss / n

    def _compute_author_eb(
        self,
        recs: List[Dict[str, Any]],
        query_year: int,
        exclude_pids: Set[int],
        priors: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float, float, float, float]:
        """Computes time-decayed Empirical Bayes (pos, grade, elite, skip_rate, eff_count)."""
        w_sum = 0.0
        pos_sum = 0.0
        grade_sum = 0.0
        elite_sum = 0.0
        skip_sum = 0.0
        raw_cnt = 0

        for r in recs:
            if r["id"] in exclude_pids:
                continue
            dt = abs(query_year - r["year"])
            w = float(np.exp(-self.time_decay * dt))
            w_sum += w
            pos_sum += w * r["pos"]
            grade_sum += w * r["grade"]
            elite_sum += w * r["elite"]
            skip_sum += w * r["skip"]
            raw_cnt += 1

        p_pos, p_grd, p_eli = priors if priors is not None else (
            self.global_pos_rate, self.global_grade, self.global_elite_rate
        )
        c = self.bayes_c
        eb_pos = (pos_sum + c * p_pos) / (w_sum + c)
        eb_grade = (grade_sum + c * p_grd) / (w_sum + c)
        eb_elite = (elite_sum + c * p_eli) / (w_sum + c)
        skip_rate = (skip_sum / w_sum) if (raw_cnt >= 3 and w_sum > 0.0) else 0.0
        return eb_pos, eb_grade, eb_elite, skip_rate, float(raw_cnt)

    def _compute_1_2_hop_prop(
        self,
        authors: List[str],
        query_year: int,
        exclude_pids: Set[int],
        priors: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float, float, float, float, float, float]:
        """Computes exact LOO-safe time-decayed 1-hop & 2-hop co-author propagation (`alpha=0.5`)."""
        p_pos, p_grd, p_eli = priors if priors is not None else (
            self.global_pos_rate, self.global_grade, self.global_elite_rate
        )
        if not authors:
            return p_grd, p_pos, p_eli, p_grd, p_pos, p_eli, 0.0

        # Ensure year-level base graph tables exist (for non-excluded authors)
        h0_base, h1_base, adj_year = self._get_or_build_year_tables(query_year)
        alpha = self.prop_alpha

        # Compute exact LOO 0-hop cache for authors touched locally
        local_h0: Dict[str, Tuple[float, float, float]] = {}

        def get_h0(auth_key: str) -> Tuple[float, float, float]:
            if auth_key in local_h0:
                return local_h0[auth_key]
            if not exclude_pids and auth_key in self._author_to_idx:
                idx = self._author_to_idx[auth_key]
                res = (float(h0_base[0][idx]), float(h0_base[1][idx]), float(h0_base[2][idx]))
                local_h0[auth_key] = res
                return res
            recs = self._get_author_recs(auth_key)
            p, g, e, _, _ = self._compute_author_eb(recs, query_year, exclude_pids, priors=(p_pos, p_grd, p_eli))
            res = (g, p, e)
            local_h0[auth_key] = res
            return res

        def get_coauthor_edges(auth_key: str) -> Dict[str, float]:
            if not exclude_pids and auth_key in adj_year:
                return adj_year[auth_key]
            edges: Dict[str, float] = collections.defaultdict(float)
            for r in self._get_author_recs(auth_key):
                if r["id"] in exclude_pids:
                    continue
                w = float(np.exp(-self.time_decay * abs(query_year - r["year"])))
                for co in r["authors"]:
                    if co != auth_key:
                        edges[co] += w
            return edges

        def get_h1(auth_key: str) -> Tuple[float, float, float]:
            if not exclude_pids and auth_key in self._author_to_idx:
                idx = self._author_to_idx[auth_key]
                return float(h1_base[0][idx]), float(h1_base[1][idx]), float(h1_base[2][idx])
            g0, p0, e0 = get_h0(auth_key)
            edges = get_coauthor_edges(auth_key)
            if not edges:
                return g0, p0, e0
            w_tot = 0.0
            wg, wp, we = 0.0, 0.0, 0.0
            for nb, w in edges.items():
                ng, np_, ne = get_h0(nb)
                w_tot += w
                wg += w * ng
                wp += w * np_
                we += w * ne
            if w_tot <= 0.0:
                return g0, p0, e0
            return (
                alpha * g0 + (1.0 - alpha) * (wg / w_tot),
                alpha * p0 + (1.0 - alpha) * (wp / w_tot),
                alpha * e0 + (1.0 - alpha) * (we / w_tot),
            )

        h1_grades, h1_pos, h1_elite = [], [], []
        h2_grades, h2_pos, h2_elite = [], [], []
        degrees: Set[str] = set()

        for a in authors:
            g0, p0, e0 = get_h0(a)
            g1, p1, e1 = get_h1(a)
            h1_grades.append(g1)
            h1_pos.append(p1)
            h1_elite.append(e1)

            edges_a = get_coauthor_edges(a)
            degrees.update(edges_a.keys())
            if not edges_a:
                h2_grades.append(g1)
                h2_pos.append(p1)
                h2_elite.append(e1)
            else:
                w_tot = 0.0
                wg1, wp1, we1 = 0.0, 0.0, 0.0
                for b, w in edges_a.items():
                    bg1, bp1, be1 = get_h1(b)
                    w_tot += w
                    wg1 += w * bg1
                    wp1 += w * bp1
                    we1 += w * be1
                if w_tot > 0.0:
                    h2_grades.append(alpha * g0 + (1.0 - alpha) * (wg1 / w_tot))
                    h2_pos.append(alpha * p0 + (1.0 - alpha) * (wp1 / w_tot))
                    h2_elite.append(alpha * e0 + (1.0 - alpha) * (we1 / w_tot))
                else:
                    h2_grades.append(g1)
                    h2_pos.append(p1)
                    h2_elite.append(e1)

        return (
            float(np.mean(h1_grades)),
            float(np.mean(h1_pos)),
            float(np.mean(h1_elite)),
            float(np.mean(h2_grades)),
            float(np.mean(h2_pos)),
            float(np.mean(h2_elite)),
            float(np.log1p(len(degrees))),
        )

    def _get_or_build_year_tables(
        self, query_year: int
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, Dict[str, float]]]:
        """Caches full-fold (non-LOO) 0-hop & 1-hop author propagation vectors per query year."""
        if query_year in self._year_prop_cache:
            return self._year_prop_cache[query_year]  # type: ignore[return-value]

        n_auth = len(self._author_list)
        g0 = np.full(n_auth, self.global_grade, dtype=np.float64)
        p0 = np.full(n_auth, self.global_pos_rate, dtype=np.float64)
        e0 = np.full(n_auth, self.global_elite_rate, dtype=np.float64)
        adj_year: Dict[str, Dict[str, float]] = {}

        for idx, a in enumerate(self._author_list):
            recs = self.author_papers[a]
            p, g, e, _, _ = self._compute_author_eb(recs, query_year, set())
            g0[idx] = g
            p0[idx] = p
            e0[idx] = e
            edges: Dict[str, float] = collections.defaultdict(float)
            for r in recs:
                w = float(np.exp(-self.time_decay * abs(query_year - r["year"])))
                for co in r["authors"]:
                    if co != a:
                        edges[co] += w
            if edges:
                adj_year[a] = dict(edges)

        g1 = g0.copy()
        p1 = p0.copy()
        e1 = e0.copy()
        alpha = self.prop_alpha
        for idx, a in enumerate(self._author_list):
            edges = adj_year.get(a)
            if not edges:
                continue
            w_tot = sum(edges.values())
            if w_tot <= 0.0:
                continue
            wg = sum(w * g0[self._author_to_idx[nb]] for nb, w in edges.items() if nb in self._author_to_idx)
            wp = sum(w * p0[self._author_to_idx[nb]] for nb, w in edges.items() if nb in self._author_to_idx)
            we = sum(w * e0[self._author_to_idx[nb]] for nb, w in edges.items() if nb in self._author_to_idx)
            g1[idx] = alpha * g0[idx] + (1.0 - alpha) * (wg / w_tot)
            p1[idx] = alpha * p0[idx] + (1.0 - alpha) * (wp / w_tot)
            e1[idx] = alpha * e0[idx] + (1.0 - alpha) * (we / w_tot)

        bundle = ((g0, p0, e0), (g1, p1, e1), adj_year)
        self._year_prop_cache[query_year] = bundle  # type: ignore[assignment]
        return bundle

    @staticmethod
    def _eb_from_records(
        recs: List[Dict[str, Any]],
        prior_pos: float,
        prior_grade: float,
        prior_elite: float,
        prior_super: float,
        c: float,
        exclude_pids: Set[int],
    ) -> Tuple[float, float, float, float, int]:
        cnt = 0
        s_pos = s_grd = s_eli = s_sup = 0.0
        for r in recs:
            if r["id"] in exclude_pids:
                continue
            cnt += 1
            s_pos += r["pos"]
            s_grd += r["grade"]
            s_eli += r["elite"]
            s_sup += r["super"]
        denom = float(cnt) + c
        return (
            (s_pos + c * prior_pos) / denom,
            (s_grd + c * prior_grade) / denom,
            (s_eli + c * prior_elite) / denom,
            (s_sup + c * prior_super) / denom,
            cnt,
        )

    def _match_dblp_block(
        self,
        pid: int,
        venue: str,
        year: int,
        book_vol: str,
        chap_num: int,
    ) -> List[Dict[str, Any]]:
        blocks = self.vy_blocks.get((venue, year), [])
        if not blocks:
            return []
        if chap_num > 0 and book_vol:
            for blk in blocks:
                if book_vol in blk["vols"]:
                    return blk["records"]
        if len(blocks) == 1:
            return blocks[0]["records"]

        best_blk = blocks[0]
        best_dist = float("inf")
        for blk in blocks:
            if blk["id_min"] <= pid <= blk["id_max"]:
                return blk["records"]
            dist = min(abs(pid - blk["id_min"]), abs(pid - blk["id_max"]))
            if dist < best_dist:
                best_dist = dist
                best_blk = blk
        return best_blk["records"]

    def _cohort_z_pct(
        self,
        val: float,
        venue: str,
        year: int,
        vy_map: Dict[Tuple[str, int], np.ndarray],
        v_map: Dict[str, np.ndarray],
        global_arr: np.ndarray,
    ) -> Tuple[float, float]:
        arr = vy_map.get((venue, year))
        if arr is None or len(arr) < 3:
            arr = v_map.get(venue)
        if arr is None or len(arr) < 3:
            arr = global_arr
        if len(arr) <= 1:
            return 0.0, 0.5
        std = float(np.std(arr))
        z = float(np.clip((val - float(np.mean(arr))) / std, -3.0, 3.0)) if std > 1e-6 else 0.0
        pos_left = int(np.searchsorted(arr, val, side="left"))
        pos_right = int(np.searchsorted(arr, val, side="right"))
        pct = 0.5 * (pos_left + pos_right) / float(len(arr))
        return z, float(np.clip(pct, 0.0, 1.0))

    def transform_train_oof(self) -> np.ndarray:
        """Transforms the fitted `train_df` with Nested 5-Fold Internal LGO-Safe OOF."""
        if not self.is_fitted or self._train_df_ref is None:
            raise RuntimeError("GraphAuthorMiner must be fitted before transform_train_oof.")
        if not self._inner_miners:
            return self._transform_impl(self._train_df_ref, group_ids=self._train_group_ids, force_loo=True)

        out = self._transform_impl(
            self._train_df_ref,
            group_ids=None,
            force_loo=False,
            compute_sup=False,
            compute_unsup=True,
        )
        n_sup = self._n_sup_cols
        for in_va, sub in self._inner_miners:
            sub_df = self._train_df_ref.iloc[in_va].reset_index(drop=True)
            sub_mat = sub._transform_impl(
                sub_df,
                group_ids=None,
                force_loo=False,
                compute_sup=True,
                compute_unsup=False,
            )
            out[in_va, :n_sup] = sub_mat[:, :n_sup]
        return sanitize_matrix(out)

    def transform(self, query_df: pd.DataFrame) -> np.ndarray:
        """Transforms query DataFrame (`Val_Fold_k` or `Test`) matching inner-fold support scale."""
        if not self.is_fitted:
            raise RuntimeError("GraphAuthorMiner must be fitted before transform.")
        if not self._inner_miners:
            return self._transform_impl(query_df, group_ids=None, force_loo=False)

        out = self._transform_impl(
            query_df,
            group_ids=None,
            force_loo=False,
            compute_sup=False,
            compute_unsup=True,
        )
        n_sup = self._n_sup_cols
        if len(query_df) > 0:
            sup_acc = np.zeros((len(query_df), n_sup), dtype=np.float64)
            for _, sub in self._inner_miners:
                sub_mat = sub._transform_impl(
                    query_df,
                    group_ids=None,
                    force_loo=False,
                    compute_sup=True,
                    compute_unsup=False,
                )
                sup_acc += sub_mat[:, :n_sup].astype(np.float64)
            out[:, :n_sup] = (sup_acc / float(len(self._inner_miners))).astype(np.float32)
        return sanitize_matrix(out)

    def _transform_impl(
        self,
        df: pd.DataFrame,
        group_ids: Optional[np.ndarray],
        force_loo: bool,
        compute_sup: bool = True,
        compute_unsup: bool = True,
    ) -> np.ndarray:
        n = len(df)
        fnames = self._feature_names()
        n_sup = self._n_sup_cols
        out = np.zeros((n, len(fnames)), dtype=np.float32)
        if n == 0:
            return out

        fm_mask = get_frontmatter_mask(df)
        amiss_mask = get_authors_missing_mask(df)
        target_mask = get_target_domain_mask(df)
        gids = group_ids if group_ids is not None else get_group_ids(df)

        for i, (_, row) in enumerate(df.iterrows()):
            pid = int(row.get("id", i))
            gid = int(gids[i])

            venue = safe_str(row.get("venue", "")).lower() or "unknown"
            year = int(pd.to_numeric(row.get("year", 2020), errors="coerce") or 2020)
            eff_auth_raw = get_effective_authors_raw(row)
            authors = parse_authors(eff_auth_raw)
            doi = safe_str(row.get("doi", ""))
            doi_reg = classify_doi_regime(doi)

            if compute_sup:
                exclude_pids: Set[int] = set()
                if force_loo or pid in self.train_records:
                    exclude_pids.add(pid)
                    exclude_pids.update(self.group_to_pids.get(gid, set()))
                    if pid in self.train_records:
                        rec_gid = self.train_records[pid]["group_id"]
                        exclude_pids.update(self.group_to_pids.get(rec_gid, set()))

                subvenue = safe_str(row.get("subvenue_type", f"{venue}_{year}")).lower()
                book_vol = safe_str(row.get("book_volume_id", f"{venue}_{year}"))
                chap_num = int(pd.to_numeric(row.get("chapter_num", 0), errors="coerce") or 0)
                fa_norm, _ = extract_first_author_surname(eff_auth_raw)

                g_pos, g_grd, g_eli, g_sup = self._lgo_global_priors(exclude_pids)
                priors3 = (g_pos, g_grd, g_eli)

                # --- 1. Author EB stats (First, Last, Any) & Co-author pair ---
                if authors:
                    first_recs = self._get_author_recs(authors[0])
                    last_recs = self._get_author_recs(authors[-1])
                    f_pos, f_grd, f_eli, f_skp, f_cnt = self._compute_author_eb(first_recs, year, exclude_pids, priors=priors3)
                    l_pos, l_grd, l_eli, l_skp, l_cnt = self._compute_author_eb(last_recs, year, exclude_pids, priors=priors3)

                    any_pos, any_grd, any_eli = [], [], []
                    any_cnt_sum = 0.0
                    known_cnt = 0
                    high_skip = 1.0 if (f_skp >= 0.75 or l_skp >= 0.75) else 0.0
                    for a in authors:
                        a_recs = self._get_author_recs(a)
                        ap, ag, ae, askp, acnt = self._compute_author_eb(a_recs, year, exclude_pids, priors=priors3)
                        any_pos.append(ap)
                        any_grd.append(ag)
                        any_eli.append(ae)
                        any_cnt_sum += acnt
                        if acnt > 0:
                            known_cnt += 1
                        if askp >= 0.75:
                            high_skip = 1.0

                    any_mean_pos = float(np.mean(any_pos))
                    any_mean_grd = float(np.mean(any_grd))
                    any_max_pos = float(np.max(any_pos))
                    any_max_grd = float(np.max(any_grd))
                    any_max_eli = float(np.max(any_eli))
                    any_known_frac = float(known_cnt / len(authors))

                    pair_grades, pair_pos = [], []
                    pair_total_cnt = 0
                    u_auth = sorted(set(authors))
                    for ai in range(len(u_auth)):
                        for aj in range(ai + 1, len(u_auth)):
                            precs = self.pair_papers.get((u_auth[ai], u_auth[aj]), [])
                            if precs:
                                pp, pg, _, _, pcnt = self._compute_author_eb(precs, year, exclude_pids, priors=priors3)
                                if pcnt > 0:
                                    pair_grades.append(pg)
                                    pair_pos.append(pp)
                                    pair_total_cnt += int(pcnt)
                    cp_grd = float(np.mean(pair_grades)) if pair_grades else any_mean_grd
                    cp_pos = float(np.mean(pair_pos)) if pair_pos else any_mean_pos
                    cp_cnt_log = float(np.log1p(pair_total_cnt))
                else:
                    f_pos = l_pos = any_mean_pos = any_max_pos = cp_pos = g_pos
                    f_grd = l_grd = any_mean_grd = any_max_grd = cp_grd = g_grd
                    f_eli = l_eli = any_max_eli = g_eli
                    f_cnt = l_cnt = any_cnt_sum = 0.0
                    any_known_frac = 0.0
                    high_skip = 0.0
                    cp_cnt_log = 0.0

                # 1-hop & 2-hop propagation (alpha=0.5)
                g1, p1, e1, g2, p2, e2, deg_log = self._compute_1_2_hop_prop(authors, year, exclude_pids, priors=priors3)
                delta_2_0 = g2 - any_mean_grd

                # --- 2. Venue / (Venue, Year) / Subvenue EB ---
                v_pos, v_grd, v_eli, v_sup, _ = self._eb_from_records(
                    self.venue_records.get(venue, []),
                    g_pos, g_grd, g_eli, g_sup, self.venue_year_shrink, exclude_pids,
                )
                vy_pos, vy_grd, vy_eli, _, _ = self._eb_from_records(
                    self.vy_records.get((venue, year), []),
                    v_pos, v_grd, v_eli, g_sup, self.venue_year_shrink, exclude_pids,
                )
                sv_pos, sv_grd, _, _, _ = self._eb_from_records(
                    self.subvenue_records.get(subvenue, []),
                    v_pos, v_grd, v_eli, g_sup, self.bayes_c + 2.0, exclude_pids,
                )

                # --- 3. DBLP Author-Block stats ---
                blk_recs = self._match_dblp_block(pid, venue, year, book_vol, chap_num)
                blk_pos, blk_grd, blk_eli, _, blk_cnt = self._eb_from_records(
                    blk_recs, vy_pos, vy_grd, vy_eli, g_sup, self.bayes_c, exclude_pids
                )

                fa_recs = self.fa_vy_records.get((venue, year, fa_norm), []) if fa_norm else []
                fa_valid = [r for r in fa_recs if r["id"] not in exclude_pids]
                if fa_valid:
                    fa_pos, fa_grd, _, _, fa_cnt = self._eb_from_records(
                        fa_valid, blk_pos, blk_grd, blk_eli, g_sup, 1.0, set()
                    )
                    if all(r["skip"] > 0.5 for r in fa_valid):
                        fa_twin_flag = -1.0
                    elif all(r["label"] >= 3.0 for r in fa_valid):
                        fa_twin_flag = 1.0
                    elif all(r["pos"] > 0.5 for r in fa_valid):
                        fa_twin_flag = 0.5
                    else:
                        fa_twin_flag = 0.0
                else:
                    fa_pos, fa_grd, fa_twin_flag, fa_cnt = blk_pos, blk_grd, 0.0, 0

                blk_valid = [r for r in blk_recs if r["id"] not in exclude_pids]
                if blk_valid:
                    dists = np.array([abs(r["id"] - pid) for r in blk_valid], dtype=np.float64)
                    grades_b = np.array([r["grade"] for r in blk_valid], dtype=np.float64)
                    pos_b = np.array([r["pos"] for r in blk_valid], dtype=np.float64)
                    w2 = np.exp(-dists / 2.0)
                    w6 = np.exp(-dists / 6.0)
                    kern2_grd = float((np.sum(w2 * grades_b) + 1.0 * blk_grd) / (np.sum(w2) + 1.0))
                    kern6_grd = float((np.sum(w6 * grades_b) + 1.5 * blk_grd) / (np.sum(w6) + 1.5))
                    kern2_pos = float((np.sum(w2 * pos_b) + 1.0 * blk_pos) / (np.sum(w2) + 1.0))
                else:
                    kern2_grd = kern6_grd = blk_grd
                    kern2_pos = blk_pos

                vol_recs = self.vol_records.get(book_vol, []) if (chap_num > 0 and book_vol) else []
                vol_pos, vol_grd, _, _, _ = self._eb_from_records(
                    vol_recs, blk_pos, blk_grd, blk_eli, g_sup, self.bayes_c, exclude_pids
                )

                # --- 4. Venue-Prior Bayesian Smoothed Target Encoding & Author-Topic Affinity ---
                if fm_mask[i]:
                    vp_pos = 0.0
                    vp_grd = 0.0
                    aff_mean = 0.0
                    aff_max = 0.0
                    first_known = 0.0
                    last_known = 0.0
                else:
                    vp_pos, vp_grd = self._compute_venue_prior_eb(
                        authors, venue, year, v_pos, v_grd, exclude_pids
                    )
                    q_toks = extract_topic_tokens(row)
                    q_topic_vec = self._compute_topic_vec(q_toks)
                    aff_mean, aff_max, first_known, last_known = self._compute_author_topic_affinity(
                        authors, q_topic_vec, year, exclude_pids
                    )

                out[i, :n_sup] = [
                    f_pos, f_grd, f_eli, float(np.log1p(f_cnt)),
                    l_pos, l_grd, l_eli, float(np.log1p(l_cnt)),
                    any_mean_pos, any_mean_grd, any_max_pos, any_max_grd, any_max_eli,
                    float(np.log1p(any_cnt_sum)), any_known_frac, high_skip,
                    cp_grd, cp_pos, cp_cnt_log,
                    vp_pos, vp_grd, aff_mean, aff_max, first_known, last_known,
                    g1, p1, e1, g2, p2, e2, delta_2_0, deg_log,
                    blk_pos, blk_grd, blk_eli, float(np.log1p(blk_cnt)),
                    fa_pos, fa_grd, fa_twin_flag, float(np.log1p(fa_cnt)),
                    kern2_grd, kern6_grd, kern2_pos,
                    vol_grd, vol_pos,
                    v_pos, v_grd, v_eli, v_sup,
                    vy_pos, vy_grd, vy_eli,
                    sv_pos, sv_grd,
                ]

            if compute_unsup:
                title = safe_str(row.get("title", ""))
                role = safe_str(row.get("paper_role", "THEORY_ALGO")).upper() or "THEORY_ALGO"
                if fm_mask[i]:
                    role = "FRONTMATTER"
                chap_num = int(pd.to_numeric(row.get("chapter_num", 0), errors="coerce") or 0)
                abs_str = safe_str(row.get("abstract_or_tldr", ""))
                has_abs = 1.0 if len(abs_str) > 20 else 0.0
                abs_len_log = float(np.log1p(len(abs_str)))
                ref_raw = max(0.0, float(pd.to_numeric(row.get("reference_count", 0.0), errors="coerce") or 0.0))
                page_raw = max(0.0, float(pd.to_numeric(row.get("page_count", 0.0), errors="coerce") or 0.0))
                ref_log = float(np.log1p(ref_raw))
                page_log = float(np.log1p(page_raw))

                has_c0 = "cites_within_0y" in df.columns and not pd.isna(row.get("cites_within_0y"))
                has_c1 = "cites_within_1y" in df.columns and not pd.isna(row.get("cites_within_1y"))
                has_c2 = "cites_within_2y" in df.columns and not pd.isna(row.get("cites_within_2y"))

                c0_val = max(0.0, float(pd.to_numeric(row.get("cites_within_0y", 0.0), errors="coerce") or 0.0)) if has_c0 else 0.0
                c1_val = max(0.0, float(pd.to_numeric(row.get("cites_within_1y", 0.0), errors="coerce") or 0.0)) if has_c1 else 0.0
                c2_val = max(0.0, float(pd.to_numeric(row.get("cites_within_2y", 0.0), errors="coerce") or 0.0)) if has_c2 else 0.0
                c0_log, c1_log, c2_log = float(np.log1p(c0_val)), float(np.log1p(c1_val)), float(np.log1p(c2_val))

                if "cites_1y_censored" in df.columns:
                    c1_cens = float(pd.to_numeric(row.get("cites_1y_censored", 0.0), errors="coerce") or 0.0)
                else:
                    c1_cens = 1.0 if year >= 2025 else 0.0
                if "cites_2y_censored" in df.columns:
                    c2_cens = float(pd.to_numeric(row.get("cites_2y_censored", 0.0), errors="coerce") or 0.0)
                else:
                    c2_cens = 1.0 if year >= 2024 else 0.0
                if "cites_missing" in df.columns:
                    c_miss = float(pd.to_numeric(row.get("cites_missing", 0.0), errors="coerce") or 0.0)
                elif "citations_missing" in df.columns:
                    c_miss = float(pd.to_numeric(row.get("citations_missing", 0.0), errors="coerce") or 0.0)
                else:
                    c_miss = 0.0 if (has_c0 or has_c1 or has_c2) else 1.0

                c2_z, c2_pct = self._cohort_z_pct(c2_log, venue, year, self.vy_cit2_vals, self.v_cit2_vals, self.global_cit2_vals)
                c1_z, c1_pct = self._cohort_z_pct(c1_log, venue, year, self.vy_cit1_vals, self.v_cit1_vals, self.global_cit1_vals)
                rf_z, rf_pct = self._cohort_z_pct(ref_log, venue, year, self.vy_ref_vals, self.v_ref_vals, self.global_ref_vals)

                is_ver_doi = float(pd.to_numeric(row.get("is_verified_publisher_doi", 0.0), errors="coerce") or (1.0 if doi_reg == "publisher" else 0.0))
                is_imp_doi = float(pd.to_numeric(row.get("is_placeholder_doi", 0.0), errors="coerce") or 0.0)

                unsup_vec: List[float] = [
                    float(year),
                    float(max(0, 2025 - year)),
                    float(np.log1p(len(title))),
                    float(len(title.split())),
                    1.0 if ":" in title else 0.0,
                    1.0 if "?" in title else 0.0,
                    float(len(authors)),
                    1.0 if amiss_mask[i] else 0.0,
                    1.0 if fm_mask[i] else 0.0,
                    1.0 if target_mask[i] else 0.0,
                    is_ver_doi,
                    is_imp_doi,
                    1.0 if doi_reg == "publisher" else 0.0,
                    1.0 if doi_reg == "ceur" else 0.0,
                    1.0 if doi_reg == "s2_other" else 0.0,
                    has_abs,
                    abs_len_log,
                    ref_log,
                    page_log,
                    1.0 if chap_num > 0 else 0.0,
                    float(np.log1p(max(0, chap_num))),
                ]
                for v_name in _VENUES:
                    unsup_vec.append(1.0 if venue == v_name else 0.0)
                for r_name in _ROLES:
                    unsup_vec.append(1.0 if role == r_name else 0.0)
                unsup_vec.extend([
                    c0_log, c1_log, c2_log, c2_log - c0_log,
                    c1_cens, c2_cens, c_miss,
                    c2_z, c2_pct, c1_z, c1_pct, rf_z, rf_pct,
                ])
                out[i, n_sup:] = unsup_vec

        return sanitize_matrix(out)

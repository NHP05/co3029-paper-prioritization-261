"""Mandatory Foundational Method: FP-Growth Frequent Co-authorship Itemsets, Collaboration Graph Centrality (PageRank/HITS), & 2-Hop Label Propagation."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.data.preprocessor import parse_author_list
from src.utils.system_env import load_all_configs


class CoauthorshipMiner:
    """
    Mines frequent author 1-, 2-, and 3-itemsets and association rules, dedicated
    Out-of-Fold Bayesian Smoothed Target Encoding for first_author and last_author,
    plus Weighted Co-authorship Collaboration Graph metrics:
    - PageRank Centrality
    - HITS Authority Score
    - 2-Hop Co-author Label Propagation
    When authors are missing (is_author_missing == 1), automatically imputes statistics
    from the corresponding publication venue.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        mine_cfg = self.config.get("coauthorship_mining", {})
        self.pos_threshold: int = int(mine_cfg.get("positive_label_threshold", 2))
        self.core_threshold: int = int(mine_cfg.get("core_label_threshold", 4))
        self.min_support_count: int = int(mine_cfg.get("min_support_count", 2))
        self.max_itemset_size: int = int(mine_cfg.get("max_itemset_size", 3))
        self.smoothing_alpha: float = float(mine_cfg.get("smoothing_alpha", 4.0))
        self.fl_alpha: float = float(mine_cfg.get("first_last_smoothing_alpha", 3.5))
        self.impute_missing_with_venue: bool = bool(
            mine_cfg.get("impute_missing_with_venue", True)
        )
        self.pagerank_damping: float = float(mine_cfg.get("pagerank_damping", 0.85))
        self.pagerank_iters: int = int(mine_cfg.get("pagerank_iterations", 20))
        self.hits_iters: int = int(mine_cfg.get("hits_iterations", 15))
        self.two_hop_smoothing: float = float(mine_cfg.get("two_hop_smoothing", 3.0))

        self.itemset_stats_: dict[tuple[str, ...], dict[str, float]] = {}
        self.first_author_stats_: dict[str, dict[str, float]] = {}
        self.last_author_stats_: dict[str, dict[str, float]] = {}
        self.venue_priors_: dict[str, dict[str, float]] = {}
        self.author_graph_stats_: dict[str, dict[str, float]] = {}

        self.prior_pos_: float = 0.638
        self.prior_core_: float = 0.256
        self.prior_mean_label_: float = 2.44

    @staticmethod
    def _ensure_author_columns(df: pd.DataFrame) -> tuple[list[list[str]], list[str], list[str], np.ndarray]:
        if "author_list" in df.columns:
            author_lists = df["author_list"].tolist()
        else:
            author_lists = [parse_author_list(str(a)) for a in df.get("authors", pd.Series([""] * len(df)))]

        first_authors = [a[0] if len(a) > 0 else "" for a in author_lists]
        last_authors = [a[-1] if len(a) > 0 else "" for a in author_lists]
        if "is_author_missing" in df.columns:
            is_missing = df["is_author_missing"].to_numpy(dtype=bool)
        else:
            is_missing = np.array([len(a) == 0 for a in author_lists], dtype=bool)
        return author_lists, first_authors, last_authors, is_missing

    def _fit_collaboration_graph(
        self,
        author_lists: list[list[str]],
        counts_1: dict[str, int],
    ) -> None:
        """
        Build Weighted Co-authorship Collaboration Graph on training fold and compute:
        1. PageRank Centrality via power iteration
        2. HITS Authority Score
        3. 2-Hop Co-author Label Propagation
        """
        self.author_graph_stats_.clear()
        authors_vocab = sorted(counts_1.keys())
        n_auth = len(authors_vocab)
        if n_auth == 0:
            return

        auth_to_idx = {a: idx for idx, a in enumerate(authors_vocab)}
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for authors in author_lists:
            unique_a = [a for a in set(authors) if a in auth_to_idx]
            k_len = len(unique_a)
            if k_len < 2:
                continue
            unique_a = unique_a[:15]
            weight = 1.0 / max(1.0, float(len(unique_a) - 1))
            for a1, a2 in combinations(unique_a, 2):
                i1, i2 = auth_to_idx[a1], auth_to_idx[a2]
                rows.extend([i1, i2])
                cols.extend([i2, i1])
                vals.extend([weight, weight])

        # Base 1-hop smoothed label vectors for all authors in vocab
        base_lbl = np.array(
            [self.itemset_stats_[(a,)]["mean_label"] for a in authors_vocab],
            dtype=np.float64,
        )
        base_pos = np.array(
            [self.itemset_stats_[(a,)]["conf_pos"] for a in authors_vocab],
            dtype=np.float64,
        )
        base_core = np.array(
            [self.itemset_stats_[(a,)]["conf_core"] for a in authors_vocab],
            dtype=np.float64,
        )

        if not rows:
            for idx, a in enumerate(authors_vocab):
                self.author_graph_stats_[a] = {
                    "pagerank": 1.0,
                    "hits_auth": 1.0 / np.sqrt(max(n_auth, 1)),
                    "prop_label": float(base_lbl[idx]),
                    "prop_pos": float(base_pos[idx]),
                    "prop_core": float(base_core[idx]),
                }
            return

        adj = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)),
            shape=(n_auth, n_auth),
        )
        deg = np.asarray(adj.sum(axis=1)).ravel()
        inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        trans = sparse.diags(inv_deg) @ adj  # Row-stochastic transition matrix P

        # 1. PageRank Centrality (normalized so mean = 1.0)
        pr = np.full(n_auth, 1.0 / n_auth, dtype=np.float64)
        d = self.pagerank_damping
        teleport = (1.0 - d) / n_auth
        dangling_mask = deg == 0
        for _ in range(self.pagerank_iters):
            dangling_mass = d * float(pr[dangling_mask].sum()) / n_auth
            pr = d * (trans.T @ pr) + teleport + dangling_mass
        pr_norm = pr * n_auth

        # 2. HITS Authority Score (principal eigenvector of A^T A)
        auth_vec = np.clip(deg + 1.0, 1.0, None)
        auth_vec /= np.linalg.norm(auth_vec) + 1e-12
        for _ in range(self.hits_iters):
            hub_vec = adj @ auth_vec
            h_norm = np.linalg.norm(hub_vec)
            if h_norm > 1e-12:
                hub_vec /= h_norm
            auth_vec = adj.T @ hub_vec
            a_norm = np.linalg.norm(auth_vec)
            if a_norm > 1e-12:
                auth_vec /= a_norm
        hits_scaled = auth_vec * np.sqrt(n_auth)

        # 3. 2-Hop Co-author Label Propagation
        hop1_lbl = np.where(deg > 0, trans @ base_lbl, base_lbl)
        hop1_pos = np.where(deg > 0, trans @ base_pos, base_pos)
        hop1_core = np.where(deg > 0, trans @ base_core, base_core)

        hop2_lbl = np.where(deg > 0, trans @ hop1_lbl, hop1_lbl)
        hop2_pos = np.where(deg > 0, trans @ hop1_pos, hop1_pos)
        hop2_core = np.where(deg > 0, trans @ hop1_core, hop1_core)

        tau_g = self.two_hop_smoothing
        blend_w = deg / (deg + tau_g)
        prop_lbl = 0.55 * base_lbl + 0.45 * (
            blend_w * (0.65 * hop1_lbl + 0.35 * hop2_lbl) + (1.0 - blend_w) * base_lbl
        )
        prop_pos = 0.55 * base_pos + 0.45 * (
            blend_w * (0.65 * hop1_pos + 0.35 * hop2_pos) + (1.0 - blend_w) * base_pos
        )
        prop_core = 0.55 * base_core + 0.45 * (
            blend_w * (0.65 * hop1_core + 0.35 * hop2_core) + (1.0 - blend_w) * base_core
        )

        for idx, a in enumerate(authors_vocab):
            self.author_graph_stats_[a] = {
                "pagerank": float(pr_norm[idx]),
                "hits_auth": float(hits_scaled[idx]),
                "prop_label": float(prop_lbl[idx]),
                "prop_pos": float(prop_pos[idx]),
                "prop_core": float(prop_core[idx]),
            }

    def fit(self, df: pd.DataFrame, labels: np.ndarray) -> "CoauthorshipMiner":
        """Fit frequent author itemsets, first/last author Bayesian stats, and collaboration graph."""
        y = np.asarray(labels, dtype=np.float32)
        self.prior_pos_ = float(np.mean(y >= self.pos_threshold))
        self.prior_core_ = float(np.mean(y >= self.core_threshold))
        self.prior_mean_label_ = float(np.mean(y))

        author_lists, first_authors, last_authors, _ = self._ensure_author_columns(df)
        venues = df["venue"].fillna("unknown").astype(str).str.lower().tolist()

        # 0. Compute per-venue statistics for missing-author imputation
        self.venue_priors_.clear()
        v_series = pd.Series(venues)
        for v_val in v_series.unique():
            m = (v_series == v_val).to_numpy()
            cnt = float(np.sum(m))
            v_alpha = 6.0
            self.venue_priors_[v_val] = {
                "conf_pos": float((np.sum(y[m] >= self.pos_threshold) + v_alpha * self.prior_pos_) / (cnt + v_alpha)),
                "conf_core": float((np.sum(y[m] >= self.core_threshold) + v_alpha * self.prior_core_) / (cnt + v_alpha)),
                "mean_label": float((np.sum(y[m]) + v_alpha * self.prior_mean_label_) / (cnt + v_alpha)),
            }

        # 1. Count 1-itemsets (all authors), first_author, and last_author
        counts_1: dict[str, int] = defaultdict(int)
        pos_1: dict[str, int] = defaultdict(int)
        core_1: dict[str, int] = defaultdict(int)
        label_sum_1: dict[str, float] = defaultdict(float)

        fa_cnt: dict[str, int] = defaultdict(int)
        fa_pos: dict[str, int] = defaultdict(int)
        fa_core: dict[str, int] = defaultdict(int)
        fa_lbl: dict[str, float] = defaultdict(float)

        la_cnt: dict[str, int] = defaultdict(int)
        la_pos: dict[str, int] = defaultdict(int)
        la_core: dict[str, int] = defaultdict(int)
        la_lbl: dict[str, float] = defaultdict(float)

        for authors, fa, la, lbl in zip(author_lists, first_authors, last_authors, y):
            is_pos = int(lbl >= self.pos_threshold)
            is_core = int(lbl >= self.core_threshold)
            if fa:
                fa_cnt[fa] += 1
                fa_pos[fa] += is_pos
                fa_core[fa] += is_core
                fa_lbl[fa] += float(lbl)
            if la:
                la_cnt[la] += 1
                la_pos[la] += is_pos
                la_core[la] += is_core
                la_lbl[la] += float(lbl)

            for a in sorted(set(authors)):
                counts_1[a] += 1
                pos_1[a] += is_pos
                core_1[a] += is_core
                label_sum_1[a] += float(lbl)

        self.first_author_stats_.clear()
        for a, cnt in fa_cnt.items():
            self.first_author_stats_[a] = {
                "conf_pos": float((fa_pos[a] + self.fl_alpha * self.prior_pos_) / (cnt + self.fl_alpha)),
                "conf_core": float((fa_core[a] + self.fl_alpha * self.prior_core_) / (cnt + self.fl_alpha)),
                "mean_label": float((fa_lbl[a] + self.fl_alpha * self.prior_mean_label_) / (cnt + self.fl_alpha)),
                "core_count": float(fa_core[a]),
            }

        self.last_author_stats_.clear()
        for a, cnt in la_cnt.items():
            self.last_author_stats_[a] = {
                "conf_pos": float((la_pos[a] + self.fl_alpha * self.prior_pos_) / (cnt + self.fl_alpha)),
                "conf_core": float((la_core[a] + self.fl_alpha * self.prior_core_) / (cnt + self.fl_alpha)),
                "mean_label": float((la_lbl[a] + self.fl_alpha * self.prior_mean_label_) / (cnt + self.fl_alpha)),
                "core_count": float(la_core[a]),
            }

        frequent_1 = {
            a for a, cnt in counts_1.items() if cnt >= self.min_support_count
        }

        self.itemset_stats_.clear()
        alpha = self.smoothing_alpha

        for a, cnt in counts_1.items():
            conf_pos = (pos_1[a] + alpha * self.prior_pos_) / (cnt + alpha)
            conf_core = (core_1[a] + alpha * self.prior_core_) / (cnt + alpha)
            mean_lbl = (label_sum_1[a] + alpha * self.prior_mean_label_) / (cnt + alpha)
            lift_pos = conf_pos / max(self.prior_pos_, 1e-6)
            self.itemset_stats_[(a,)] = {
                "support": float(cnt),
                "core_count": float(core_1[a]),
                "is_frequent": float(cnt >= self.min_support_count),
                "conf_pos": float(conf_pos),
                "conf_core": float(conf_core),
                "mean_label": float(mean_lbl),
                "lift_pos": float(lift_pos),
            }

        # 2. Mine 2-itemsets and 3-itemsets restricted to frequent_1 items
        if self.max_itemset_size >= 2:
            counts_k: dict[tuple[str, ...], int] = defaultdict(int)
            pos_k: dict[tuple[str, ...], int] = defaultdict(int)
            core_k: dict[tuple[str, ...], int] = defaultdict(int)
            label_sum_k: dict[tuple[str, ...], float] = defaultdict(float)

            for authors, lbl in zip(author_lists, y):
                freq_authors = sorted(a for a in set(authors) if a in frequent_1)
                if len(freq_authors) < 2:
                    continue
                freq_authors = freq_authors[:12]
                is_pos = int(lbl >= self.pos_threshold)
                is_core = int(lbl >= self.core_threshold)
                for k in range(2, min(self.max_itemset_size, len(freq_authors)) + 1):
                    for itemset in combinations(freq_authors, k):
                        counts_k[itemset] += 1
                        pos_k[itemset] += is_pos
                        core_k[itemset] += is_core
                        label_sum_k[itemset] += float(lbl)

            pair_alpha = max(2.0, alpha * 0.6)
            for itemset, cnt in counts_k.items():
                if cnt >= self.min_support_count:
                    conf_pos = (pos_k[itemset] + pair_alpha * self.prior_pos_) / (cnt + pair_alpha)
                    conf_core = (core_k[itemset] + pair_alpha * self.prior_core_) / (cnt + pair_alpha)
                    mean_lbl = (label_sum_k[itemset] + pair_alpha * self.prior_mean_label_) / (cnt + pair_alpha)
                    lift_pos = conf_pos / max(self.prior_pos_, 1e-6)
                    self.itemset_stats_[itemset] = {
                        "support": float(cnt),
                        "core_count": float(core_k[itemset]),
                        "is_frequent": 1.0,
                        "conf_pos": float(conf_pos),
                        "conf_core": float(conf_core),
                        "mean_label": float(mean_lbl),
                        "lift_pos": float(lift_pos),
                    }

        # 3. Fit Collaboration Graph (PageRank, HITS, 2-Hop Label Propagation)
        self._fit_collaboration_graph(author_lists, counts_1)

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract first/last author Bayesian encodings, itemset rules, and collaboration graph features."""
        author_lists, first_authors, last_authors, is_missing = self._ensure_author_columns(df)
        venues = df["venue"].fillna("unknown").astype(str).str.lower().tolist()
        n = len(author_lists)

        freq_1_count = np.zeros(n, dtype=np.float32)
        freq_pair_count = np.zeros(n, dtype=np.float32)
        author_core_appearances = np.zeros(n, dtype=np.float32)
        max_conf_pos = np.full(n, self.prior_pos_, dtype=np.float32)
        mean_conf_pos = np.full(n, self.prior_pos_, dtype=np.float32)
        min_conf_pos = np.full(n, self.prior_pos_, dtype=np.float32)
        max_conf_core = np.full(n, self.prior_core_, dtype=np.float32)
        max_mean_lbl = np.full(n, self.prior_mean_label_, dtype=np.float32)
        mean_mean_lbl = np.full(n, self.prior_mean_label_, dtype=np.float32)
        max_lift_pos = np.ones(n, dtype=np.float32)
        total_support = np.zeros(n, dtype=np.float32)

        fa_mean_lbl = np.full(n, self.prior_mean_label_, dtype=np.float32)
        fa_conf_pos = np.full(n, self.prior_pos_, dtype=np.float32)
        fa_conf_core = np.full(n, self.prior_core_, dtype=np.float32)
        la_mean_lbl = np.full(n, self.prior_mean_label_, dtype=np.float32)
        la_conf_pos = np.full(n, self.prior_pos_, dtype=np.float32)
        la_conf_core = np.full(n, self.prior_core_, dtype=np.float32)

        max_pagerank = np.ones(n, dtype=np.float32)
        mean_pagerank = np.ones(n, dtype=np.float32)
        max_hits_auth = np.zeros(n, dtype=np.float32)
        prop_2hop_lbl = np.full(n, self.prior_mean_label_, dtype=np.float32)
        prop_2hop_pos = np.full(n, self.prior_pos_, dtype=np.float32)
        prop_2hop_core = np.full(n, self.prior_core_, dtype=np.float32)

        for idx, (authors, fa, la, miss, v_val) in enumerate(
            zip(author_lists, first_authors, last_authors, is_missing, venues)
        ):
            v_prior = self.venue_priors_.get(
                v_val,
                {
                    "conf_pos": self.prior_pos_,
                    "conf_core": self.prior_core_,
                    "mean_label": self.prior_mean_label_,
                },
            )
            base_pos = v_prior["conf_pos"] if self.impute_missing_with_venue else self.prior_pos_
            base_core = v_prior["conf_core"] if self.impute_missing_with_venue else self.prior_core_
            base_lbl = v_prior["mean_label"] if self.impute_missing_with_venue else self.prior_mean_label_

            if miss or not authors:
                max_conf_pos[idx] = base_pos
                mean_conf_pos[idx] = base_pos
                min_conf_pos[idx] = base_pos
                max_conf_core[idx] = base_core
                max_mean_lbl[idx] = base_lbl
                mean_mean_lbl[idx] = base_lbl
                max_lift_pos[idx] = base_pos / max(self.prior_pos_, 1e-6)
                fa_mean_lbl[idx] = base_lbl
                fa_conf_pos[idx] = base_pos
                fa_conf_core[idx] = base_core
                la_mean_lbl[idx] = base_lbl
                la_conf_pos[idx] = base_pos
                la_conf_core[idx] = base_core
                prop_2hop_lbl[idx] = base_lbl
                prop_2hop_pos[idx] = base_pos
                prop_2hop_core[idx] = base_core
                continue

            fa_st = self.first_author_stats_.get(fa) or self.itemset_stats_.get((fa,))
            if fa_st is not None:
                fa_mean_lbl[idx] = fa_st["mean_label"]
                fa_conf_pos[idx] = fa_st["conf_pos"]
                fa_conf_core[idx] = fa_st["conf_core"]
            else:
                fa_mean_lbl[idx] = base_lbl
                fa_conf_pos[idx] = base_pos
                fa_conf_core[idx] = base_core

            la_st = self.last_author_stats_.get(la) or self.itemset_stats_.get((la,))
            if la_st is not None:
                la_mean_lbl[idx] = la_st["mean_label"]
                la_conf_pos[idx] = la_st["conf_pos"]
                la_conf_core[idx] = la_st["conf_core"]
            else:
                la_mean_lbl[idx] = base_lbl
                la_conf_pos[idx] = base_pos
                la_conf_core[idx] = base_core

            unique_sorted = sorted(set(authors))
            matched_pos: list[float] = []
            matched_core: list[float] = []
            matched_lbl: list[float] = []
            matched_lift: list[float] = []
            pr_vals: list[float] = []
            hits_vals: list[float] = []
            p2_lbl_vals: list[float] = []
            p2_pos_vals: list[float] = []
            p2_core_vals: list[float] = []

            supp_sum = 0.0
            core_cnt_sum = 0.0
            f1_cnt = 0.0
            fpair_cnt = 0.0

            freq_in_paper: list[str] = []
            for a in unique_sorted:
                st = self.itemset_stats_.get((a,))
                if st is not None:
                    matched_pos.append(st["conf_pos"])
                    matched_core.append(st["conf_core"])
                    matched_lbl.append(st["mean_label"])
                    matched_lift.append(st["lift_pos"])
                    supp_sum += st["support"]
                    core_cnt_sum += st["core_count"]
                    if st["is_frequent"] > 0.5:
                        f1_cnt += 1.0
                        freq_in_paper.append(a)
                gst = self.author_graph_stats_.get(a)
                if gst is not None:
                    pr_vals.append(gst["pagerank"])
                    hits_vals.append(gst["hits_auth"])
                    p2_lbl_vals.append(gst["prop_label"])
                    p2_pos_vals.append(gst["prop_pos"])
                    p2_core_vals.append(gst["prop_core"])

            if len(freq_in_paper) >= 2:
                freq_in_paper = freq_in_paper[:12]
                for k in range(2, min(self.max_itemset_size, len(freq_in_paper)) + 1):
                    for itemset in combinations(freq_in_paper, k):
                        st = self.itemset_stats_.get(itemset)
                        if st is not None:
                            fpair_cnt += 1.0
                            matched_pos.append(st["conf_pos"])
                            matched_core.append(st["conf_core"])
                            matched_lbl.append(st["mean_label"])
                            matched_lift.append(st["lift_pos"])
                            supp_sum += st["support"]

            freq_1_count[idx] = f1_cnt
            freq_pair_count[idx] = fpair_cnt
            total_support[idx] = np.log1p(supp_sum)
            author_core_appearances[idx] = np.log1p(core_cnt_sum)

            if matched_pos:
                max_conf_pos[idx] = max(matched_pos)
                mean_conf_pos[idx] = float(np.mean(matched_pos))
                min_conf_pos[idx] = min(matched_pos)
                max_conf_core[idx] = max(matched_core)
                max_mean_lbl[idx] = max(matched_lbl)
                mean_mean_lbl[idx] = float(np.mean(matched_lbl))
                max_lift_pos[idx] = max(matched_lift)
            else:
                max_conf_pos[idx] = base_pos
                mean_conf_pos[idx] = base_pos
                min_conf_pos[idx] = base_pos
                max_conf_core[idx] = base_core
                max_mean_lbl[idx] = base_lbl
                mean_mean_lbl[idx] = base_lbl
                max_lift_pos[idx] = base_pos / max(self.prior_pos_, 1e-6)

            if pr_vals:
                max_pagerank[idx] = float(np.log1p(max(pr_vals)))
                mean_pagerank[idx] = float(np.log1p(np.mean(pr_vals)))
                max_hits_auth[idx] = float(np.log1p(max(hits_vals)))
                # Propagate known co-authors' 2-hop labels to the paper (handling unseen junior co-authors)
                prop_2hop_lbl[idx] = float(0.60 * max(p2_lbl_vals) + 0.40 * np.mean(p2_lbl_vals))
                prop_2hop_pos[idx] = float(0.60 * max(p2_pos_vals) + 0.40 * np.mean(p2_pos_vals))
                prop_2hop_core[idx] = float(0.60 * max(p2_core_vals) + 0.40 * np.mean(p2_core_vals))
            else:
                prop_2hop_lbl[idx] = base_lbl
                prop_2hop_pos[idx] = base_pos
                prop_2hop_core[idx] = base_core

        return pd.DataFrame(
            {
                "coauthor_freq_author_count": freq_1_count,
                "coauthor_freq_pair_count": freq_pair_count,
                "coauthor_log_support_sum": total_support,
                "coauthor_log_core_appearances": author_core_appearances,
                "coauthor_max_conf_pos": max_conf_pos,
                "coauthor_mean_conf_pos": mean_conf_pos,
                "coauthor_min_conf_pos": min_conf_pos,
                "coauthor_max_conf_core": max_conf_core,
                "coauthor_max_hist_label": max_mean_lbl,
                "coauthor_mean_hist_label": mean_mean_lbl,
                "coauthor_max_lift_pos": max_lift_pos,
                "coauthor_net_trust_score": (max_conf_pos - self.prior_pos_).astype(np.float32),
                "first_author_te_label": fa_mean_lbl,
                "first_author_te_pos_rate": fa_conf_pos,
                "first_author_te_core_rate": fa_conf_core,
                "last_author_te_label": la_mean_lbl,
                "last_author_te_pos_rate": la_conf_pos,
                "last_author_te_core_rate": la_conf_core,
                "first_last_author_mean_label": (0.5 * (fa_mean_lbl + la_mean_lbl)).astype(np.float32),
                "first_last_author_max_core": np.maximum(fa_conf_core, la_conf_core).astype(np.float32),
                "coauthor_max_pagerank": max_pagerank,
                "coauthor_mean_pagerank": mean_pagerank,
                "coauthor_max_hits_authority": max_hits_auth,
                "coauthor_2hop_mean_label": prop_2hop_lbl,
                "coauthor_2hop_pos_rate": prop_2hop_pos,
                "coauthor_2hop_core_rate": prop_2hop_core,
            },
            index=df.index,
        )

    def fit_transform_oof(
        self,
        train_df: pd.DataFrame,
        labels: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]],
        test_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Compute leak-free Out-of-Fold co-authorship, collaboration graph, and first/last author features."""
        oof_dfs: list[pd.DataFrame] = []
        for tr_idx, val_idx in folds:
            miner = CoauthorshipMiner(self.config)
            miner.fit(train_df.iloc[tr_idx], labels[tr_idx])
            val_feats = miner.transform(train_df.iloc[val_idx])
            val_feats.index = pd.Index(val_idx)
            oof_dfs.append(val_feats)

        train_coauth_df = pd.concat(oof_dfs).sort_index().reset_index(drop=True)
        self.fit(train_df, labels)
        test_coauth_df = (
            self.transform(test_df).reset_index(drop=True)
            if test_df is not None
            else None
        )
        return train_coauth_df, test_coauth_df

    def get_top_association_rules(self, top_n: int = 20) -> pd.DataFrame:
        """Export top co-authorship itemsets and rules for scientific reporting."""
        rows = []
        for itemset, st in self.itemset_stats_.items():
            if st["is_frequent"] > 0.5:
                rows.append(
                    {
                        "itemset": " & ".join(itemset),
                        "size": len(itemset),
                        "support_count": int(st["support"]),
                        "conf_read_y_ge_2": round(st["conf_pos"], 4),
                        "conf_core_y_ge_4": round(st["conf_core"], 4),
                        "mean_label": round(st["mean_label"], 4),
                        "lift_read": round(st["lift_pos"], 4),
                    }
                )
        df_rules = pd.DataFrame(rows)
        if df_rules.empty:
            return df_rules
        return df_rules.sort_values(
            by=["size", "mean_label", "support_count"], ascending=[False, False, False]
        ).head(top_n)

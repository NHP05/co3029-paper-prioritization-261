"""Author-Topic, Coauthor-Pair Bayesian Miner, and Proceedings Session Neighbor Miner.

Strict zero-leakage out-of-fold and Leave-One-Out (LOO) in-sample extraction of
historical author signals, coauthor pair expectations, and proceedings volume neighbor continuity.
"""

from __future__ import annotations
import re
from typing import Dict, Any, List, Tuple, Set, Optional
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.data.preprocessor import Preprocessor

logger = get_logger(__name__)


class AuthorBayesianMiner:
    """Computes Bayesian smoothed author and volume-neighbor signals strictly out-of-fold and Leave-One-Out in-sample."""

    def __init__(self, bayes_c: float = 3.0) -> None:
        self.bayes_c = bayes_c
        self.global_mean_label = 2.5
        self.global_read_rate = 0.5
        self.global_core_rate = 0.2

        # Author statistics: norm_name -> {count, sum_y, sum_read, sum_core, sum_skip}
        self.author_stats: Dict[str, Dict[str, float]] = {}
        # First-Last canonical fallback statistics: norm_first_last -> {count, sum_y, sum_read, sum_core, sum_skip}
        self.author_fl_stats: Dict[str, Dict[str, float]] = {}
        # Coauthor pair statistics: (a1, a2) sorted -> {count, sum_y, sum_skip}
        self.coauthor_stats: Dict[Tuple[str, str], Dict[str, float]] = {}
        # High-skip author set: author has >= 3 papers and skip rate >= 0.75
        self.all_skip_authors: Set[str] = set()
        # High-skip coauthor pair set
        self.all_skip_pairs: Set[Tuple[str, str]] = set()

        # Volume-level index: book_volume_id -> list of (chapter_num, id, label, clean_title)
        self.volume_index: Dict[str, List[Dict[str, Any]]] = {}

        # Leave-One-Out registry of training papers seen during fit(train_df): pid -> label
        self.train_paper_labels: Dict[int, float] = {}

        self.is_fitted = False

    @staticmethod
    def parse_normalized_authors(author_str: Any) -> List[str]:
        """Extracts list of normalized author strings."""
        if not isinstance(author_str, str) or not author_str.strip():
            return []
        parts = [a.strip() for a in author_str.split(",") if a.strip()]
        return [Preprocessor.norm_author(p) for p in parts if p]

    def fit(self, train_df: pd.DataFrame) -> "AuthorBayesianMiner":
        """Fits Bayesian parameters strictly using provided training split."""
        self.author_stats.clear()
        self.author_fl_stats.clear()
        self.coauthor_stats.clear()
        self.all_skip_authors.clear()
        self.all_skip_pairs.clear()
        self.volume_index.clear()
        self.train_paper_labels.clear()

        label_col = "Label" if "Label" in train_df.columns else "label"
        y_vals = train_df[label_col].values.astype(float)
        self.global_mean_label = float(np.mean(y_vals)) if len(y_vals) > 0 else 2.5
        self.global_read_rate = float(np.mean(y_vals >= 2)) if len(y_vals) > 0 else 0.5
        self.global_core_rate = float(np.mean(y_vals >= 4)) if len(y_vals) > 0 else 0.2

        for _, row in train_df.iterrows():
            # Skip frontmatter collisions and proceedings to avoid poisoning author profiles
            if row.get("is_frontmatter_collision", 0) == 1 or str(row.get("paper_role", "")) == "FRONTMATTER":
                continue

            y = float(row[label_col])
            authors = self.parse_normalized_authors(row.get("authors", ""))
            vol_id = str(row.get("book_volume_id", "")).strip()
            chap = float(row.get("chapter_num", -1))
            pid = int(row.get("id", -1))
            title = str(row.get("title", ""))

            if pid >= 0:
                self.train_paper_labels[pid] = y

            # Volume index
            if vol_id and vol_id != "unknown":
                if vol_id not in self.volume_index:
                    self.volume_index[vol_id] = []
                self.volume_index[vol_id].append({
                    "id": pid,
                    "chapter_num": chap,
                    "label": y,
                    "title": title,
                })

            # Author stats & First-Last canonical fallback stats
            for a in authors:
                if a not in self.author_stats:
                    self.author_stats[a] = {
                        "count": 0.0,
                        "sum_y": 0.0,
                        "sum_read": 0.0,
                        "sum_core": 0.0,
                        "sum_skip": 0.0,
                    }
                self.author_stats[a]["count"] += 1.0
                self.author_stats[a]["sum_y"] += y
                self.author_stats[a]["sum_read"] += float(y >= 2)
                self.author_stats[a]["sum_core"] += float(y >= 4)
                self.author_stats[a]["sum_skip"] += float(y == 1)

                fl_key = Preprocessor.norm_author_first_last(a)
                if fl_key:
                    if fl_key not in self.author_fl_stats:
                        self.author_fl_stats[fl_key] = {
                            "count": 0.0,
                            "sum_y": 0.0,
                            "sum_read": 0.0,
                            "sum_core": 0.0,
                            "sum_skip": 0.0,
                        }
                    self.author_fl_stats[fl_key]["count"] += 1.0
                    self.author_fl_stats[fl_key]["sum_y"] += y
                    self.author_fl_stats[fl_key]["sum_read"] += float(y >= 2)
                    self.author_fl_stats[fl_key]["sum_core"] += float(y >= 4)
                    self.author_fl_stats[fl_key]["sum_skip"] += float(y == 1)

            # Coauthor pair stats
            for i in range(len(authors)):
                for j in range(i + 1, len(authors)):
                    pair = tuple(sorted([authors[i], authors[j]]))
                    if pair not in self.coauthor_stats:
                        self.coauthor_stats[pair] = {"count": 0.0, "sum_y": 0.0, "sum_skip": 0.0}
                    self.coauthor_stats[pair]["count"] += 1.0
                    self.coauthor_stats[pair]["sum_y"] += y
                    self.coauthor_stats[pair]["sum_skip"] += float(y == 1)

        # Flag high skip authors: >= 3 papers and skip rate >= 0.75
        for a, s in self.author_stats.items():
            if s["count"] >= 3.0 and (s["sum_skip"] / s["count"]) >= 0.75:
                self.all_skip_authors.add(a)

        # Flag high skip pairs: >= 2 papers and skip rate >= 0.75
        for p, s in self.coauthor_stats.items():
            if s["count"] >= 2.0 and (s["sum_skip"] / s["count"]) >= 0.75:
                self.all_skip_pairs.add(p)

        self.is_fitted = True
        return self

    def extract_features(self, query_df: pd.DataFrame) -> np.ndarray:
        """Extracts 6 dense features for query papers using fitted Bayesian priors with Leave-One-Out de-leakage."""
        N = len(query_df)
        feat_matrix = np.zeros((N, 6), dtype=np.float32)

        for idx, (_, row) in enumerate(query_df.iterrows()):
            authors = self.parse_normalized_authors(row.get("authors", ""))
            vol_id = str(row.get("book_volume_id", "")).strip()
            chap = float(row.get("chapter_num", -1))
            pid = int(row.get("id", -1))

            in_train = pid in self.train_paper_labels
            self_y = self.train_paper_labels.get(pid, 0.0)

            # 1. Author-level smoothed metrics (strict Leave-One-Out when in_train is True)
            if authors:
                means, reads, cores = [], [], []
                has_skip = False
                for a in authors:
                    s = None
                    if a in self.author_stats:
                        s = self.author_stats[a]
                    else:
                        fl_key = Preprocessor.norm_author_first_last(a)
                        if fl_key and fl_key in self.author_fl_stats:
                            s = self.author_fl_stats[fl_key]

                    if s is not None:
                        c = self.bayes_c
                        if in_train:
                            cnt = max(0.0, s["count"] - 1.0)
                            sum_y = s["sum_y"] - self_y
                            sum_read = max(0.0, s["sum_read"] - float(self_y >= 2))
                            sum_core = max(0.0, s["sum_core"] - float(self_y >= 4))
                            sum_skip = max(0.0, s["sum_skip"] - float(self_y == 1))
                        else:
                            cnt = s["count"]
                            sum_y = s["sum_y"]
                            sum_read = s["sum_read"]
                            sum_core = s["sum_core"]
                            sum_skip = s["sum_skip"]

                        if cnt > 0.0:
                            m = (sum_y + c * self.global_mean_label) / (cnt + c)
                            r = (sum_read + c * self.global_read_rate) / (cnt + c)
                            cr = (sum_core + c * self.global_core_rate) / (cnt + c)
                            means.append(m)
                            reads.append(r)
                            cores.append(cr)
                            if cnt >= 3.0 and (sum_skip / cnt) >= 0.75:
                                has_skip = True
                        else:
                            means.append(self.global_mean_label)
                            reads.append(self.global_read_rate)
                            cores.append(self.global_core_rate)
                    else:
                        means.append(self.global_mean_label)
                        reads.append(self.global_read_rate)
                        cores.append(self.global_core_rate)

                mean_val = float(np.mean(means))
                read_val = float(np.mean(reads))
                core_val = float(np.mean(cores))
                skip_flag = 1.0 if has_skip else 0.0
            else:
                mean_val = self.global_mean_label
                read_val = self.global_read_rate
                core_val = self.global_core_rate
                skip_flag = 0.0

            # 2. Coauthor-pair smoothed gain (strict Leave-One-Out when in_train is True)
            pair_means = []
            for i in range(len(authors)):
                for j in range(i + 1, len(authors)):
                    pair = tuple(sorted([authors[i], authors[j]]))
                    if pair in self.coauthor_stats:
                        s = self.coauthor_stats[pair]
                        if in_train:
                            p_cnt = max(0.0, s["count"] - 1.0)
                            p_sum_y = s["sum_y"] - self_y
                            p_sum_skip = max(0.0, s["sum_skip"] - float(self_y == 1))
                        else:
                            p_cnt = s["count"]
                            p_sum_y = s["sum_y"]
                            p_sum_skip = s["sum_skip"]

                        if p_cnt > 0.0:
                            pm = (p_sum_y + 2.0 * self.global_mean_label) / (p_cnt + 2.0)
                            pair_means.append(pm)
                            if p_cnt >= 2.0 and (p_sum_skip / p_cnt) >= 0.75:
                                skip_flag = 1.0
            coauthor_gain = float(np.mean(pair_means)) if pair_means else mean_val

            # 3. Proceedings volume neighbor gain (already excludes vpaper["id"] == pid)
            neighbor_diffs = []
            if vol_id in self.volume_index:
                vol_papers = self.volume_index[vol_id]
                for vpaper in vol_papers:
                    if vpaper["id"] == pid:
                        continue
                    d_chap = abs(vpaper["chapter_num"] - chap) if (chap >= 0 and vpaper["chapter_num"] >= 0) else 999.0
                    d_id = abs(vpaper["id"] - pid)
                    if d_chap <= 2.0 or d_id <= 2:
                        neighbor_diffs.append(vpaper["label"] - self.global_mean_label)

            volume_neighbor_gain = float(np.mean(neighbor_diffs)) if neighbor_diffs else 0.0

            feat_matrix[idx, 0] = mean_val
            feat_matrix[idx, 1] = read_val
            feat_matrix[idx, 2] = core_val
            feat_matrix[idx, 3] = skip_flag
            feat_matrix[idx, 4] = coauthor_gain
            feat_matrix[idx, 5] = volume_neighbor_gain

        return feat_matrix

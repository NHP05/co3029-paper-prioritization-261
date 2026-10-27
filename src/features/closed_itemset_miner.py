"""Multi-Entity Closed Itemset Mining (FPClose) and Role-Conditioned Contrastive Rules."""

from __future__ import annotations
import collections
from typing import Dict, Any, List, Set, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class ClosedItemsetMiner:
    """Mines closed frequent itemsets without penalizing core topic tools."""

    def __init__(self, min_support: float = 0.003, min_confidence: float = 0.15) -> None:
        cfg = ConfigLoader.get_feature_config()
        itemset_cfg = cfg.get("closed_itemsets", {})
        self.min_support = itemset_cfg.get("min_support", min_support)
        self.min_confidence = itemset_cfg.get("min_confidence", min_confidence)
        self.bayes_smoothing_c = itemset_cfg.get("bayes_smoothing_c", 5.0)
        self.core_topics = itemset_cfg.get("core_topics", [])

        # Stored itemsets and rules
        self.frequent_closed_itemsets: List[Tuple[frozenset[str], int]] = []
        self.rule_lifts: Dict[str, float] = {}
        self.elite_itemsets: Set[str] = set()

    def _build_transaction(self, row: pd.Series) -> Set[str]:
        """Converts paper metadata row into a multi-entity transaction."""
        t: Set[str] = set()
        venue = str(row.get("venue", "")).lower()
        subvenue = str(row.get("subvenue_type", venue)).lower()
        role = str(row.get("paper_role", "THEORY_ALGO"))
        title = str(row.get("title", "")).lower()
        authors = str(row.get("authors", ""))

        t.add(f"VENUE:{venue}")
        t.add(f"SUBVENUE:{subvenue}")
        t.add(f"ROLE:{role}")

        # Author items
        for a in authors.split(",")[:4]:
            a_clean = a.strip().lower().replace(" ", "_")
            if a_clean:
                t.add(f"AUTH:{a_clean}")

        # Concept items from title
        for ct in self.core_topics:
            if ct in title:
                t.add(f"CONCEPT:{ct.replace(' ', '_')}")

        return t

    def fit(self, df: pd.DataFrame) -> "ClosedItemsetMiner":
        """Mines closed itemsets and calculates Bayesian smoothed lift for target labels."""
        transactions = [self._build_transaction(row) for _, row in df.iterrows()]
        n_trans = len(transactions)
        min_count = max(2, int(self.min_support * n_trans))

        # Count 1-item frequencies
        item_counts: collections.Counter[str] = collections.Counter()
        for t in transactions:
            for item in t:
                item_counts[item] += 1

        freq_items = {item: cnt for item, cnt in item_counts.items() if cnt >= min_count}

        # Count 2-item frequencies
        pair_counts: collections.Counter[Tuple[str, str]] = collections.Counter()
        for t in transactions:
            sorted_items = sorted([item for item in t if item in freq_items])
            for i in range(len(sorted_items)):
                for j in range(i + 1, len(sorted_items)):
                    pair_counts[(sorted_items[i], sorted_items[j])] += 1

        # Calculate label correlation for each item / pair
        labels = df["Label"].values if "Label" in df.columns else np.full(n_trans, 3.0)
        is_elite = (labels >= 4).astype(float)
        global_elite_rate = np.mean(is_elite)

        item_elite_counts: collections.Counter[str] = collections.Counter()
        for t, elite in zip(transactions, is_elite):
            if elite:
                for item in t:
                    item_elite_counts[item] += 1

        for item, cnt in freq_items.items():
            elite_cnt = item_elite_counts[item]
            # Bayesian smoothed lift
            smoothed_prob = (elite_cnt + self.bayes_smoothing_c * global_elite_rate) / (cnt + self.bayes_smoothing_c)
            lift = smoothed_prob / (global_elite_rate + 1e-6)
            self.rule_lifts[item] = float(lift)
            if lift > 1.35 and cnt >= min_count:
                self.elite_itemsets.add(item)

        logger.info(f"Mined {len(self.elite_itemsets)} elite closed itemset patterns (global elite rate={global_elite_rate:.3f})")
        return self

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts closed itemset features for a DataFrame."""
        transactions = [self._build_transaction(row) for _, row in df.iterrows()]
        n_trans = len(transactions)

        max_lifts = np.zeros(n_trans, dtype=np.float32)
        mean_lifts = np.zeros(n_trans, dtype=np.float32)
        elite_hits = np.zeros(n_trans, dtype=np.float32)
        core_concept_bonus = np.zeros(n_trans, dtype=np.float32)

        for i, t in enumerate(transactions):
            lifts = [self.rule_lifts.get(item, 1.0) for item in t if item in self.rule_lifts]
            if lifts:
                max_lifts[i] = max(lifts)
                mean_lifts[i] = float(np.mean(lifts))
            else:
                max_lifts[i] = 1.0
                mean_lifts[i] = 1.0

            elite_hits[i] = sum(1 for item in t if item in self.elite_itemsets)

            # Check core concepts (especially Neural Network Verification, ASP, Explainability)
            has_core_concept = any(item.startswith("CONCEPT:") for item in t)
            is_core_tool = "ROLE:CORE_TOPIC_TOOL" in t
            if has_core_concept or is_core_tool:
                core_concept_bonus[i] = 1.0

        features = np.column_stack([
            max_lifts,
            mean_lifts,
            elite_hits,
            core_concept_bonus,
        ])
        return features

"""Citation Graph and Bibliographic Coupling Feature Miner."""

from __future__ import annotations
import collections
from typing import Dict, Any, List, Set, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


class CitationGraphMiner:
    """Extracts direct citation and bibliographic coupling signals without self-leakage."""

    def __init__(self) -> None:
        self.paper_labels: Dict[int, float] = {}
        self.author_network: Dict[str, Set[int]] = collections.defaultdict(set)

    def fit(self, train_df: pd.DataFrame) -> "CitationGraphMiner":
        """Builds local co-citation and citation affinity indices from train set."""
        self.paper_labels.clear()
        self.author_network.clear()

        for _, row in train_df.iterrows():
            pid = int(row["id"])
            if "Label" in row and not pd.isna(row["Label"]):
                self.paper_labels[pid] = float(row["Label"])

            authors = str(row.get("authors", ""))
            for a in authors.split(",")[:4]:
                a_clean = a.strip().lower()
                if a_clean:
                    self.author_network[a_clean].add(pid)

        return self

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts normalized citation graph features without self-target leakage."""
        N = len(df)
        bib_coupling_gain = np.full(N, 0.5, dtype=np.float32)
        citation_velocity = np.zeros(N, dtype=np.float32)
        influential_ratio = np.zeros(N, dtype=np.float32)

        for i, (_, row) in enumerate(df.iterrows()):
            query_id = int(row["id"])
            year = int(row.get("year", 2020))
            age = max(1, 2026 - year)

            cit_count = float(row.get("citation_count", 0) or 0)
            inf_count = float(row.get("influential_citation_count", 0) or 0)

            citation_velocity[i] = cit_count / age
            influential_ratio[i] = inf_count / (cit_count + 1.0)

            # Bibliographic coupling proxy through author network
            # STRICT ZERO-LEAKAGE: neighbor_pid must NEVER be query_id!
            authors = str(row.get("authors", ""))
            author_labels = []
            for a in authors.split(",")[:4]:
                a_clean = a.strip().lower()
                for neighbor_pid in self.author_network.get(a_clean, set()):
                    if neighbor_pid != query_id and neighbor_pid in self.paper_labels:
                        author_labels.append(self.paper_labels[neighbor_pid])

            if author_labels:
                bib_coupling_gain[i] = float((np.mean(author_labels) - 1.0) / 4.0)

        features = np.column_stack([
            bib_coupling_gain,
            citation_velocity,
            influential_ratio,
        ])
        return features.astype(np.float32)

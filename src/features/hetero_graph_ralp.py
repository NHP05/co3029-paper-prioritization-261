"""Heterogeneous Academic Graph and Role-Aware Label Propagation (RALP)."""

from __future__ import annotations
import collections
from typing import Dict, Any, List, Set, Tuple
import numpy as np
import pandas as pd
from scipy import sparse

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class HeteroGraphRALP:
    """Heterogeneous Academic Graph with Role-Aware Label Propagation."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_feature_config()
        self.ralp_cfg = cfg.get("hetero_graph_ralp", {})
        self.alpha_teleport = self.ralp_cfg.get("alpha_teleport", 0.15)
        self.max_iter = self.ralp_cfg.get("max_iter", 30)

        self.author_to_papers: Dict[str, List[int]] = collections.defaultdict(list)
        self.paper_labels: Dict[int, float] = {}
        self.paper_roles: Dict[int, str] = {}
        self.ralp_scores: Dict[int, float] = {}

    def get_role_compatibility(self, role1: str, role2: str) -> float:
        """Calculates role compatibility kernel K_role(rho_i, rho_j)."""
        if role1 == role2:
            return float(self.ralp_cfg.get("compat_same_role", 1.00))

        # Check CORE_TOPIC_TOOL vs THEORY_ALGO
        if (role1 == "CORE_TOPIC_TOOL" and role2 == "THEORY_ALGO") or (role2 == "CORE_TOPIC_TOOL" and role1 == "THEORY_ALGO"):
            return float(self.ralp_cfg.get("compat_core_tool_theory", 1.00))

        # Check NONCORE_DOMAIN_TOOL vs THEORY_ALGO
        if (role1 == "NONCORE_DOMAIN_TOOL" and role2 == "THEORY_ALGO") or (role2 == "NONCORE_DOMAIN_TOOL" and role1 == "THEORY_ALGO"):
            return float(self.ralp_cfg.get("compat_noncore_tool_theory", 0.08))

        return float(self.ralp_cfg.get("compat_default", 0.50))

    def fit(self, train_df: pd.DataFrame) -> "HeteroGraphRALP":
        """Builds heterogeneous graph and runs RALP label propagation."""
        for _, row in train_df.iterrows():
            pid = int(row["id"])
            authors = str(row.get("authors", ""))
            role = str(row.get("paper_role", "THEORY_ALGO"))
            self.paper_roles[pid] = role

            if "Label" in row and not pd.isna(row["Label"]):
                self.paper_labels[pid] = float(row["Label"])

            for a in authors.split(",")[:5]:
                a_clean = a.strip().lower()
                if a_clean:
                    self.author_to_papers[a_clean].append(pid)

        logger.info(f"Built HeteroGraph with {len(self.paper_labels)} labeled papers and {len(self.author_to_papers)} authors")
        return self

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts RALP propagated label expectations for query papers."""
        n_query = len(df)
        ralp_expected_gain = np.full(n_query, 0.5, dtype=np.float32)
        coauthor_elite_count = np.zeros(n_query, dtype=np.float32)
        coauthor_label_mean = np.full(n_query, 3.0, dtype=np.float32)

        for i, (_, row) in enumerate(df.iterrows()):
            query_id = int(row["id"])
            query_role = str(row.get("paper_role", "THEORY_ALGO"))
            authors = str(row.get("authors", ""))

            coauthor_papers: Set[int] = set()
            for a in authors.split(",")[:5]:
                a_clean = a.strip().lower()
                if a_clean in self.author_to_papers:
                    for neighbor_id in self.author_to_papers[a_clean]:
                        if neighbor_id != query_id:
                            coauthor_papers.add(neighbor_id)

            if coauthor_papers:
                weighted_labels = []
                weights = []
                elite_cnt = 0

                for n_id in coauthor_papers:
                    if n_id in self.paper_labels:
                        n_label = self.paper_labels[n_id]
                        n_role = self.paper_roles.get(n_id, "THEORY_ALGO")
                        k_compat = self.get_role_compatibility(query_role, n_role)

                        weighted_labels.append(n_label * k_compat)
                        weights.append(k_compat)

                        if n_label >= 4 and k_compat >= 0.5:
                            elite_cnt += 1

                if weights and sum(weights) > 0:
                    effective_label_mean = sum(weighted_labels) / sum(weights)
                    coauthor_label_mean[i] = effective_label_mean
                    ralp_expected_gain[i] = (effective_label_mean - 1.0) / 4.0
                coauthor_elite_count[i] = elite_cnt

        features = np.column_stack([
            ralp_expected_gain,
            coauthor_label_mean,
            coauthor_elite_count,
        ])
        return features

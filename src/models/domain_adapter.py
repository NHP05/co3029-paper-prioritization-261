"""Domain adapter calculating Smart Domain & Relevance weights."""

from __future__ import annotations
from typing import Dict, Any, Set
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class DomainAdapter:
    """Calculates Smart Domain & Relevance weights across all 2,494 samples."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_stage1_config()
        self.weights_cfg = cfg.get("ordinal_gate", {}).get("smart_domain_weights", {})
        self.target_shared_authors: Set[str] = set()

    def fit(self, train_df: pd.DataFrame) -> "DomainAdapter":
        """Identifies authors appearing in target domain conferences (kr, lpnmr, cav, lics)."""
        target_df = train_df[train_df["id"] >= 713]
        for authors in target_df["authors"]:
            for a in str(authors).split(","):
                a_clean = a.strip().lower()
                if a_clean:
                    self.target_shared_authors.add(a_clean)
        return self

    def compute_sample_weights(self, df: pd.DataFrame) -> np.ndarray:
        """Calculates domain sample weights w_domain(i) for training.

        - id >= 713: 1.00
        - KR in id < 713 (2023-2025): 1.00
        - ICLP in id < 713 with shared coauthors or Label in {4, 5}: 1.00
        - Other ICLP: 0.80
        """
        N = len(df)
        weights = np.ones(N, dtype=np.float32)

        kr_weight = float(self.weights_cfg.get("kr_legacy_weight", 1.00))
        iclp_core_weight = float(self.weights_cfg.get("iclp_core_or_shared_weight", 1.00))
        iclp_other_weight = float(self.weights_cfg.get("iclp_other_weight", 0.80))

        for i, (_, row) in enumerate(df.iterrows()):
            pid = int(row.get("id", 0))
            if pid >= 713:
                weights[i] = 1.00
                continue

            venue = str(row.get("venue", "")).lower()
            label = float(row.get("Label", 3.0)) if "Label" in row and not pd.isna(row["Label"]) else 3.0

            if venue == "kr":
                weights[i] = kr_weight
            elif venue == "iclp":
                # Check shared authors
                authors = [a.strip().lower() for a in str(row.get("authors", "")).split(",") if a.strip()]
                has_shared_author = any(a in self.target_shared_authors for a in authors)

                if has_shared_author or label >= 4.0:
                    weights[i] = iclp_core_weight
                else:
                    weights[i] = iclp_other_weight
            else:
                weights[i] = 1.00

        logger.info(f"Calculated Smart Domain weights: min={weights.min():.2f}, max={weights.max():.2f}, mean={weights.mean():.3f}")
        return weights

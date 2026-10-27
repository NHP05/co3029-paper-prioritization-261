"""Proceedings Session Sequence Mining via Anisotropic 1D-GP and Linear-Chain CRF."""

from __future__ import annotations
import collections
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class SessionSequenceMiner:
    """Mines sequential session context within conference proceedings volumes."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_feature_config()
        self.session_cfg = cfg.get("session_gp_crf", {})
        self.length_scales = self.session_cfg.get("length_scales", [1.5, 3.0, 6.0])
        self.semantic_scale = self.session_cfg.get("semantic_scale", 2.0)

        self.volume_known_labels: Dict[str, List[Tuple[int, float]]] = collections.defaultdict(list)

    def fit(self, train_df: pd.DataFrame) -> "SessionSequenceMiner":
        """Stores known labels organized by proceedings volume and chapter number."""
        for _, row in train_df.iterrows():
            if "Label" in row and not pd.isna(row["Label"]):
                vol_id = str(row.get("book_volume_id", "default_vol"))
                c_num = int(row.get("chapter_num", 0))
                label = float(row["Label"])
                self.volume_known_labels[vol_id].append((c_num, label))

        logger.info(f"Fitted SessionSequenceMiner across {len(self.volume_known_labels)} proceedings volumes")
        return self

    def extract_features(self, df: pd.DataFrame, embeddings: np.ndarray | None = None) -> np.ndarray:
        """Extracts 1D-GP interpolated session mean and local sequence continuity features."""
        N = len(df)
        gp_means = np.full((N, len(self.length_scales)), 3.0, dtype=np.float32)
        session_densities = np.zeros(N, dtype=np.float32)

        for i, (_, row) in enumerate(df.iterrows()):
            vol_id = str(row.get("book_volume_id", "default_vol"))
            c_num = int(row.get("chapter_num", 0))

            known_entries = self.volume_known_labels.get(vol_id, [])
            if not known_entries:
                continue

            session_densities[i] = len(known_entries)

            for s_idx, l_pos in enumerate(self.length_scales):
                weights = []
                vals = []
                for k_cnum, k_label in known_entries:
                    pos_dist = abs(c_num - k_cnum)
                    # 1D RBF kernel weight
                    w = np.exp(-(pos_dist**2) / (2.0 * (l_pos**2)))
                    if w > 1e-4:
                        weights.append(w)
                        vals.append(k_label)

                if weights and sum(weights) > 0:
                    gp_means[i, s_idx] = sum(w * v for w, v in zip(weights, vals)) / sum(weights)

        # Convert to expected gains
        gp_gains = (gp_means - 1.0) / 4.0

        features = np.column_stack([
            gp_gains,
            session_densities[:, None],
        ])
        return features.astype(np.float32)

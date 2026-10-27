"""Proceedings Session Sequence Mining via Transductive Bilateral Kernel & Volume Proximity."""

from __future__ import annotations
import collections
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class SessionSequenceMiner:
    """Mines sequential session context and proceedings volume continuity.
    
    Implements Semantic-Gated Bilateral Kernel on proceedings sequences
    without target leakage: query papers never compute affinity against themselves.
    """

    def __init__(self) -> None:
        cfg = ConfigLoader.get_feature_config()
        self.session_cfg = cfg.get("session_gp_crf", {})
        self.bandwidths = [1.5, 3.0, 6.0, 10.0]

        # Stored training entries: list of dicts with (id, venue, year, volume, cnum, label, embed)
        self.known_papers: List[Dict[str, Any]] = []
        self.volume_to_indices: Dict[str, List[int]] = collections.defaultdict(list)
        self.venue_year_to_indices: Dict[Tuple[str, int], List[int]] = collections.defaultdict(list)

    def fit(self, train_df: pd.DataFrame, embeddings: np.ndarray | None = None) -> "SessionSequenceMiner":
        """Stores labeled training records strictly for fold-level non-leaking interpolation."""
        self.known_papers.clear()
        self.volume_to_indices.clear()
        self.venue_year_to_indices.clear()

        for idx, (_, row) in enumerate(train_df.iterrows()):
            pid = int(row["id"])
            v = str(row.get("venue", "")).lower()
            y = int(row.get("year", 2020))
            vol = str(row.get("book_volume_id", "default_vol"))
            cnum = int(row.get("chapter_num", 0))
            label = float(row.get("Label", 3.0)) if "Label" in row and not pd.isna(row["Label"]) else 3.0
            emb = embeddings[idx] if embeddings is not None and idx < len(embeddings) else None

            entry_idx = len(self.known_papers)
            self.known_papers.append({
                "id": pid,
                "venue": v,
                "year": y,
                "volume": vol,
                "chapter_num": cnum,
                "label": label,
                "embed": emb,
            })
            self.volume_to_indices[vol].append(entry_idx)
            self.venue_year_to_indices[(v, y)].append(entry_idx)

        logger.info(f"Fitted SessionSequenceMiner on {len(self.known_papers)} training papers across {len(self.volume_to_indices)} volumes")
        return self

    def extract_features(self, df: pd.DataFrame, embeddings: np.ndarray | None = None) -> np.ndarray:
        """Extracts strictly non-leaking proceedings session features for query papers."""
        N = len(df)
        n_bw = len(self.bandwidths)

        bilateral_means = np.full((N, n_bw), 0.5, dtype=np.float32)
        dist_to_must_read = np.full(N, 99.0, dtype=np.float32)
        dist_to_skip = np.full(N, 99.0, dtype=np.float32)
        local_must_read_ratio = np.full(N, 0.25, dtype=np.float32)
        session_density = np.zeros(N, dtype=np.float32)

        for i, (_, row) in enumerate(df.iterrows()):
            query_id = int(row["id"])
            query_venue = str(row.get("venue", "")).lower()
            query_year = int(row.get("year", 2020))
            query_vol = str(row.get("book_volume_id", "default_vol"))
            query_cnum = int(row.get("chapter_num", 0))
            query_emb = embeddings[i] if embeddings is not None and i < len(embeddings) else None

            # Get candidate neighbor indices in same (venue, year) or volume
            cand_indices = set(self.venue_year_to_indices.get((query_venue, query_year), []))
            if query_vol in self.volume_to_indices:
                cand_indices.update(self.volume_to_indices[query_vol])

            # Filter candidates: EXCLUDE query_id itself!
            valid_cands = [self.known_papers[idx] for idx in cand_indices if self.known_papers[idx]["id"] != query_id]

            if not valid_cands:
                continue

            session_density[i] = min(1.0, len(valid_cands) / 50.0)

            # Nearest distance to must-read (y >= 4.5) and skip (y <= 1.5) in same volume
            same_vol_cands = [c for c in valid_cands if c["volume"] == query_vol]
            min_dist_must = 99.0
            min_dist_skip = 99.0
            for c in same_vol_cands:
                d_id = abs(query_id - c["id"])
                if c["label"] >= 4.5:
                    if d_id < min_dist_must:
                        min_dist_must = float(d_id)
                elif c["label"] <= 1.5:
                    if d_id < min_dist_skip:
                        min_dist_skip = float(d_id)

            dist_to_must_read[i] = min(1.0, min_dist_must / 20.0)
            dist_to_skip[i] = min(1.0, min_dist_skip / 20.0)

            # Local window must-read ratio (d_id <= 5 in same venue/year)
            near_cands = [c for c in valid_cands if abs(query_id - c["id"]) <= 5]
            if near_cands:
                n_must = sum(1 for c in near_cands if c["label"] >= 4.0)
                n_skip = sum(1 for c in near_cands if c["label"] <= 1.5)
                local_must_read_ratio[i] = float(n_must / (n_must + n_skip + 1.0))

            # Bilateral kernel across bandwidths
            for b_idx, h in enumerate(self.bandwidths):
                weights = []
                values = []
                for c in valid_cands:
                    d_id = abs(query_id - c["id"])
                    # Spatial kernel
                    w_spatial = np.exp(-d_id / h)

                    # Volume boost
                    vol_bonus = 3.5 if c["volume"] == query_vol else 1.0

                    # Semantic gate
                    cos_sim = 0.5
                    if query_emb is not None and c["embed"] is not None:
                        dot = float(np.dot(query_emb, c["embed"]))
                        cos_sim = max(0.1, min(1.0, dot))

                    w_total = w_spatial * vol_bonus * (cos_sim ** 2)
                    if w_total > 1e-4:
                        weights.append(w_total)
                        # Normalize label to [0, 1] gain
                        values.append((c["label"] - 1.0) / 4.0)

                if weights and sum(weights) > 0:
                    bilateral_means[i, b_idx] = float(sum(w * v for w, v in zip(weights, values)) / sum(weights))

        features = np.column_stack([
            bilateral_means,
            dist_to_must_read[:, None],
            dist_to_skip[:, None],
            local_must_read_ratio[:, None],
            session_density[:, None],
        ])
        return features.astype(np.float32)

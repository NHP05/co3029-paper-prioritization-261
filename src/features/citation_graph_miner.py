"""Citation Graph and Bibliographic Coupling Feature Miner."""

from __future__ import annotations
import collections
import json
from typing import Dict, Any, List, Set, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.data.preprocessor import Preprocessor

logger = get_logger(__name__)


class CitationGraphMiner:
    """Extracts direct citation and bibliographic coupling signals without self-leakage."""

    def __init__(self) -> None:
        self.paper_labels: Dict[int, float] = {}
        self.author_network: Dict[str, Set[int]] = collections.defaultdict(set)
        self.paper_refs: Dict[int, Set[str]] = {}
        self.paper_cits: Dict[int, Set[str]] = {}
        self.elite_pids: Set[int] = set()

    def fit(self, train_df: pd.DataFrame) -> "CitationGraphMiner":
        """Builds local co-citation and citation affinity indices from train set."""
        self.paper_labels.clear()
        self.author_network.clear()
        self.paper_refs.clear()
        self.paper_cits.clear()
        self.elite_pids.clear()

        for _, row in train_df.iterrows():
            pid = int(row["id"])
            if "Label" in row and not pd.isna(row["Label"]):
                lbl = float(row["Label"])
                self.paper_labels[pid] = lbl
                if lbl >= 4.0:
                    self.elite_pids.add(pid)

            # Authors: index both literal lowercase and ASCII-normalized
            authors = str(row.get("authors", ""))
            for a in authors.split(",")[:5]:
                a_clean = a.strip().lower()
                if a_clean and a_clean != "unknown_author":
                    self.author_network[a_clean].add(pid)
                    a_norm = Preprocessor.norm_author(a)
                    if a_norm and a_norm != a_clean:
                        self.author_network[a_norm].add(pid)

            # References and citations
            refs: Set[str] = set()
            for col in ["referenced_works", "references_s2"]:
                val = row.get(col)
                if isinstance(val, str) and val.startswith("["):
                    try:
                        refs.update(str(x) for x in json.loads(val) if x)
                    except Exception:
                        pass
            if refs:
                self.paper_refs[pid] = refs

            cits: Set[str] = set()
            val_cits = row.get("citations_s2")
            if isinstance(val_cits, str) and val_cits.startswith("["):
                try:
                    cits.update(str(x) for x in json.loads(val_cits) if x)
                except Exception:
                    pass
            if cits:
                self.paper_cits[pid] = cits

        return self

    def extract_features(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts normalized citation graph features without self-target leakage."""
        N = len(df)
        bib_coupling_gain = np.full(N, 0.5, dtype=np.float32)
        citation_velocity = np.zeros(N, dtype=np.float32)
        influential_ratio = np.zeros(N, dtype=np.float32)
        bib_coupling_core = np.zeros(N, dtype=np.float32)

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
            for a in authors.split(",")[:5]:
                a_clean = a.strip().lower()
                a_norm = Preprocessor.norm_author(a)
                candidate_pids = self.author_network.get(a_clean, set()) | self.author_network.get(a_norm, set())
                for neighbor_pid in candidate_pids:
                    if neighbor_pid != query_id and neighbor_pid in self.paper_labels:
                        author_labels.append(self.paper_labels[neighbor_pid])

            if author_labels:
                bib_coupling_gain[i] = float((np.mean(author_labels) - 1.0) / 4.0)

            # Direct bibliographic coupling with elite papers (y >= 4)
            q_refs: Set[str] = set()
            for col in ["referenced_works", "references_s2"]:
                val = row.get(col)
                if isinstance(val, str) and val.startswith("["):
                    try:
                        q_refs.update(str(x) for x in json.loads(val) if x)
                    except Exception:
                        pass

            if q_refs and self.elite_pids:
                overlaps = []
                for e_pid in self.elite_pids:
                    if e_pid != query_id and e_pid in self.paper_refs:
                        e_refs = self.paper_refs[e_pid]
                        inter = len(q_refs & e_refs)
                        if inter > 0:
                            overlaps.append(inter / np.sqrt(len(q_refs) * len(e_refs) + 1.0))
                if overlaps:
                    bib_coupling_core[i] = float(np.max(overlaps))

        features = np.column_stack([
            bib_coupling_gain,
            citation_velocity,
            influential_ratio,
            bib_coupling_core,
        ])
        return features.astype(np.float32)

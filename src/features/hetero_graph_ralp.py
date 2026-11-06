"""Transductive Heterogeneous Academic Graph with 2-Hop Co-Authorship & Concept Bridge."""

from __future__ import annotations
import collections
from typing import Dict, Any, List, Set, Tuple
import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class HeteroGraphRALP:
    """Heterogeneous Academic Graph with Transductive 2-Hop Co-Authorship & Concept Bridge.
    
    Constructs an unsupervised bipartite graph over all 3,090 papers (Train + Test)
    connecting Papers to Authors and Technical Concept tokens.
    Label propagation is strictly Out-of-Fold: only training-fold papers receive initial labels.
    """

    def __init__(self) -> None:
        cfg = ConfigLoader.get_feature_config()
        self.ralp_cfg = cfg.get("hetero_graph_ralp", {})
        self.alpha_values = [0.50, 0.75, 0.90]

        # Bipartite structure on 3,090 papers
        self.paper_to_authors: Dict[int, List[str]] = collections.defaultdict(list)
        self.author_to_papers: Dict[str, List[int]] = collections.defaultdict(list)
        self.paper_to_concepts: Dict[int, List[str]] = collections.defaultdict(list)
        self.concept_to_papers: Dict[str, List[int]] = collections.defaultdict(list)
        self.paper_roles: Dict[int, str] = {}

        # Fold-specific labeled nodes
        self.train_paper_labels: Dict[int, float] = {}

    def get_role_compatibility(self, role1: str, role2: str) -> float:
        """Calculates role compatibility kernel K_role(rho_i, rho_j)."""
        if role1 == role2:
            return float(self.ralp_cfg.get("compat_same_role", 1.00))

        # Core topic tool vs theory
        if (role1 == "CORE_TOPIC_TOOL" and role2 == "THEORY_ALGO") or (role2 == "CORE_TOPIC_TOOL" and role1 == "THEORY_ALGO"):
            return float(self.ralp_cfg.get("compat_core_tool_theory", 1.00))

        # Noncore domain tool vs theory
        if (role1 == "NONCORE_DOMAIN_TOOL" and role2 == "THEORY_ALGO") or (role2 == "NONCORE_DOMAIN_TOOL" and role1 == "THEORY_ALGO"):
            return float(self.ralp_cfg.get("compat_noncore_tool_theory", 0.08))

        return float(self.ralp_cfg.get("compat_default", 0.50))

    def build_transductive_graph(self, all_papers_df: pd.DataFrame) -> "HeteroGraphRALP":
        """Builds unsupervised graph structure across all 3,090 papers (Train + Test)."""
        self.paper_to_authors.clear()
        self.author_to_papers.clear()
        self.paper_to_concepts.clear()
        self.concept_to_papers.clear()
        self.paper_roles.clear()

        for _, row in all_papers_df.iterrows():
            pid = int(row["id"])
            role = str(row.get("paper_role", "THEORY_ALGO"))
            self.paper_roles[pid] = role

            # Authors: index both original lowercase and ASCII-normalized forms
            authors = str(row.get("authors", ""))
            for a in authors.split(",")[:5]:
                a_clean = a.strip().lower()
                if a_clean and a_clean != "unknown_author":
                    self.paper_to_authors[pid].append(a_clean)
                    self.author_to_papers[a_clean].append(pid)
                    # Add normalized author key if distinct
                    from src.data.preprocessor import Preprocessor
                    a_norm = Preprocessor.norm_author(a)
                    if a_norm and a_norm != a_clean:
                        self.paper_to_authors[pid].append(a_norm)
                        self.author_to_papers[a_norm].append(pid)

            # Technical concept tokens from title
            title = str(row.get("title", "")).lower()
            tokens = [t.strip(".,;:()[]{}") for t in title.split() if len(t) >= 4]
            # Bigrams
            for i in range(len(tokens) - 1):
                bg = f"{tokens[i]}_{tokens[i+1]}"
                self.paper_to_concepts[pid].append(bg)
                self.concept_to_papers[bg].append(pid)

        logger.info(
            f"Built transductive graph on {len(all_papers_df)} papers, "
            f"{len(self.author_to_papers)} authors, and {len(self.concept_to_papers)} concept bigrams"
        )
        return self

    def set_fold_training_labels(self, train_df: pd.DataFrame) -> "HeteroGraphRALP":
        """Clamps labels strictly for the current training fold (all other papers remain 0)."""
        self.train_paper_labels.clear()
        for _, row in train_df.iterrows():
            # Skip frontmatter collisions to avoid poisoning heterogeneous graph nodes
            if row.get("is_frontmatter_collision", 0) == 1 or str(row.get("paper_role", "")) == "FRONTMATTER":
                continue
            pid = int(row["id"])
            if "Label" in row and not pd.isna(row["Label"]):
                self.train_paper_labels[pid] = float(row["Label"])
        return self

    def run_transductive_propagation(self) -> Dict[float, Dict[int, float]]:
        """Runs label propagation across 3 hops with damping alphas in {0.50, 0.75, 0.90}."""
        results: Dict[float, Dict[int, float]] = {}

        # Initial paper state: normalized gain in [0, 1] for train papers, 0.5 prior for others
        base_state: Dict[int, float] = {}
        for pid in self.paper_roles:
            if pid in self.train_paper_labels:
                base_state[pid] = (self.train_paper_labels[pid] - 1.0) / 4.0
            else:
                base_state[pid] = 0.50

        for alpha in self.alpha_values:
            curr_state = dict(base_state)

            for step in range(3):
                # 1. Propagate Paper -> Author
                author_scores: Dict[str, float] = {}
                for a, p_list in self.author_to_papers.items():
                    scs = [curr_state.get(p, 0.5) for p in p_list]
                    author_scores[a] = float(np.mean(scs)) if scs else 0.5

                # 2. Propagate Paper -> Concept
                concept_scores: Dict[str, float] = {}
                for c, p_list in self.concept_to_papers.items():
                    if len(p_list) >= 2:  # Only bridging concepts
                        scs = [curr_state.get(p, 0.5) for p in p_list]
                        concept_scores[c] = float(np.mean(scs)) if scs else 0.5

                # 3. Propagate Author & Concept -> Paper
                new_state: Dict[int, float] = {}
                for pid, role in self.paper_roles.items():
                    incoming: List[float] = []
                    # From authors
                    for a in self.paper_to_authors.get(pid, []):
                        if a in author_scores:
                            incoming.append(author_scores[a])
                    # From concepts
                    for c in self.paper_to_concepts.get(pid, []):
                        if c in concept_scores:
                            incoming.append(concept_scores[c])

                    agg = float(np.mean(incoming)) if incoming else 0.50

                    # Clamp / teleport for labeled training papers
                    if pid in self.train_paper_labels:
                        orig = (self.train_paper_labels[pid] - 1.0) / 4.0
                        new_state[pid] = (1.0 - alpha) * agg + alpha * orig
                    else:
                        new_state[pid] = agg

                curr_state = new_state

            results[alpha] = curr_state

        return results

    def extract_features(self, query_df: pd.DataFrame, prop_results: Dict[float, Dict[int, float]]) -> np.ndarray:
        """Extracts strictly non-leaking transductive graph features for query papers."""
        N = len(query_df)
        n_alphas = len(self.alpha_values)

        ralp_prop_scores = np.full((N, n_alphas), 0.5, dtype=np.float32)
        coauthor_label_mean = np.full(N, 0.5, dtype=np.float32)
        coauthor_elite_cnt = np.zeros(N, dtype=np.float32)

        for i, (_, row) in enumerate(query_df.iterrows()):
            query_id = int(row["id"])
            query_role = str(row.get("paper_role", "THEORY_ALGO"))

            # 1. Multi-alpha propagated expectations
            for a_idx, alpha in enumerate(self.alpha_values):
                if alpha in prop_results:
                    ralp_prop_scores[i, a_idx] = prop_results[alpha].get(query_id, 0.5)

            # 2. Direct 1-hop co-authors from training fold (EXCLUDING query_id)
            neighbor_pids: Set[int] = set()
            for a in self.paper_to_authors.get(query_id, []):
                for nb in self.author_to_papers.get(a, []):
                    if nb != query_id and nb in self.train_paper_labels:
                        neighbor_pids.add(nb)

            if neighbor_pids:
                weighted_gains = []
                elite_c = 0
                for nb in neighbor_pids:
                    lbl = self.train_paper_labels[nb]
                    nb_role = self.paper_roles.get(nb, "THEORY_ALGO")
                    k_role = self.get_role_compatibility(query_role, nb_role)
                    weighted_gains.append(((lbl - 1.0) / 4.0) * k_role)
                    if lbl >= 4.0 and k_role >= 0.5:
                        elite_c += 1

                if weighted_gains:
                    coauthor_label_mean[i] = float(np.mean(weighted_gains))
                coauthor_elite_cnt[i] = min(1.0, elite_c / 5.0)

        features = np.column_stack([
            ralp_prop_scores,
            coauthor_label_mean[:, None],
            coauthor_elite_cnt[:, None],
        ])
        return features.astype(np.float32)

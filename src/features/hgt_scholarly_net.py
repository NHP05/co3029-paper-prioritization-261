"""5-Node Heterogeneous Scholarly Graph with Relative Temporal Encoding (HGT-Scholarly-Net, Method-4 Tier 1B)."""

from __future__ import annotations
import json
from typing import Dict, Any, List, Tuple, Set
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.cluster import MiniBatchKMeans

from src.utils.logger import get_logger
from src.data.preprocessor import Preprocessor

logger = get_logger(__name__)


class HGTScholarlyNet:
    """5-Node Heterogeneous Graph Network with Relative Temporal Encoding (RTE) & OOF Meta-Path Passing.

    5 Node Types across all 3,090 papers (2,494 Train + 596 Test from data/processed/):
    1. Paper (3,090 nodes): Initialized with L2-normalized semantic vector z_i.
    2. Author (ASCII-NFKD norm_author): Connected via position-aware 'writes' edges
       (first_author: 1.35, last_author: 1.25, middle_author: 0.85).
    3. ProceedingVolume (book_volume_id with placeholder DOIs quarantined to missing_vol_{venue}_{year}):
       Chapter proximity edges exp(-|Delta_chapter| / sigma) for sigma in {1.5, 4.0}.
    4. ConceptCluster (OpenAlex Concepts + vMF spherical centroids): Connects topic-sharing papers.
    5. VenueTrack (subvenue_type x paper_role): Distinguishes CORE_TOPIC_TOOL, THEORY_ALGO,
       NONCORE_DOMAIN_TOOL, SURVEY_SUMMARY, FRONTMATTER.
    """

    FEATURE_NAMES = [
        "hgt_auth_pos_weighted_gain",
        "hgt_auth_pos_weighted_read_prob",
        "hgt_first_last_auth_gain",
        "hgt_rte_temporal_continuation",
        "hgt_vol_chapter_s15_gain",
        "hgt_vol_chapter_s40_gain",
        "hgt_concept_cluster_gain",
        "hgt_venuetrack_role_prior",
        "hgt_citation_metapath_gain",
        "hgt_2hop_metapath_gain",
        "hgt_semantic_metapath_drift",
        "hgt_author_all_skip_penalty",
        "hgt_structural_degree_log",
        "hgt_consensus_structural_score",
    ]

    def __init__(self, n_concept_clusters: int = 20) -> None:
        self.n_concept_clusters = n_concept_clusters
        self.all_ids: np.ndarray = np.array([], dtype=int)
        self.id_to_global_idx: Dict[int, int] = {}
        self.Z_global: np.ndarray = np.empty((0, 1), dtype=np.float32)

        # Graph incidence structures
        self.paper_authors_weighted: List[List[Tuple[str, float]]] = []
        self.author_to_papers: Dict[str, List[Tuple[int, float, int]]] = {}
        self.volume_to_papers: Dict[str, List[Tuple[int, int]]] = {}
        self.paper_concepts: List[List[str]] = []
        self.concept_to_papers: Dict[str, List[int]] = {}
        self.venuetrack_to_papers: Dict[str, List[int]] = {}
        self.paper_venuetrack: List[str] = []
        self.paper_years: np.ndarray = np.array([], dtype=int)
        self.paper_venues: np.ndarray = np.array([], dtype=str)
        self.paper_roles: np.ndarray = np.array([], dtype=str)
        self.paper_vols: List[str] = []
        self.paper_chaps: np.ndarray = np.array([], dtype=int)
        self.citation_neighbors: List[List[int]] = []
        self.Z_metapath_agg: np.ndarray = np.empty((0, 1), dtype=np.float32)

        # Fold-specific training state
        self.trn_label_map: Dict[int, float] = {}
        self.trn_gain_map: Dict[int, float] = {}
        self.trn_read_map: Dict[int, float] = {}
        self.global_prior_gain: float = 0.25
        self.global_prior_read: float = 0.62
        self.is_graph_built = False

    def build_transductive_graph(
        self,
        all_papers_df: pd.DataFrame,
        X_svd_all: np.ndarray | None = None,
    ) -> "HGTScholarlyNet":
        """Constructs the 5-node heterogeneous scholarly graph over all 3,090 papers (unsupervised)."""
        N = len(all_papers_df)
        self.all_ids = all_papers_df["id"].values.astype(int)
        self.id_to_global_idx = {int(pid): idx for idx, pid in enumerate(self.all_ids)}
        self.paper_years = all_papers_df.get("year", pd.Series(2020, index=all_papers_df.index)).values.astype(int)
        self.paper_venues = all_papers_df["venue"].astype(str).str.lower().values
        self.paper_roles = all_papers_df.get("paper_role", pd.Series("THEORY_ALGO", index=all_papers_df.index)).astype(str).values

        if X_svd_all is not None:
            self.Z_global = normalize(np.nan_to_num(X_svd_all, nan=0.0), norm="l2", axis=1).astype(np.float32)
        else:
            self.Z_global = np.zeros((N, 16), dtype=np.float32)

        # Fit unsupervised spherical k-means for ConceptCluster nodes
        km = MiniBatchKMeans(n_clusters=self.n_concept_clusters, random_state=42, batch_size=256, n_init=3)
        spherical_clusters = km.fit_predict(self.Z_global)

        self.paper_authors_weighted = []
        self.author_to_papers.clear()
        self.volume_to_papers.clear()
        self.paper_concepts = []
        self.concept_to_papers.clear()
        self.venuetrack_to_papers.clear()
        self.paper_venuetrack = []
        self.paper_vols = []
        self.paper_chaps = np.zeros(N, dtype=int)

        # S2 SHA and OpenAlex ID maps for Citation meta-paths
        s2_to_idx: Dict[str, int] = {}
        doi_to_idx: Dict[str, int] = {}
        for idx, (_, row) in enumerate(all_papers_df.iterrows()):
            sha = str(row.get("s2_sha", "")).strip().lower()
            if sha and len(sha) >= 10:
                s2_to_idx[sha] = idx
            doi = str(row.get("doi", "")).strip().lower()
            if doi and not Preprocessor.is_placeholder_doi(doi):
                doi_to_idx[doi] = idx

        for idx, (_, row) in enumerate(all_papers_df.iterrows()):
            year = int(self.paper_years[idx])
            venue = str(self.paper_venues[idx])
            role = str(self.paper_roles[idx])
            subvenue = str(row.get("subvenue_type", f"{venue}_{year}"))

            # Node Type 2: Author with position weights (first: 1.35, last: 1.25, middle: 0.85)
            auth_list = Preprocessor.extract_normalized_authors(str(row.get("authors", "")))
            weighted_auths: List[Tuple[str, float]] = []
            n_auth = len(auth_list)
            for pos_i, a_norm in enumerate(auth_list):
                if pos_i == 0:
                    w_pos = 1.35
                elif pos_i == n_auth - 1:
                    w_pos = 1.25
                else:
                    w_pos = 0.85
                weighted_auths.append((a_norm, w_pos))
                self.author_to_papers.setdefault(a_norm, []).append((idx, w_pos, year))
            self.paper_authors_weighted.append(weighted_auths)

            # Node Type 3: ProceedingVolume (quarantining placeholder DOIs)
            b_vol = str(row.get("book_volume_id", ""))
            c_num = int(row.get("chapter_num", 0))
            if not b_vol:
                b_vol, c_num = Preprocessor.extract_book_volume_and_chapter(row.get("doi", ""), venue, year)
            self.paper_vols.append(b_vol)
            self.paper_chaps[idx] = c_num
            self.volume_to_papers.setdefault(b_vol, []).append((idx, c_num))

            # Node Type 4: ConceptCluster (OpenAlex concepts + spherical cluster id)
            c_str = str(row.get("concepts", "general_theory")).lower()
            c_tokens = [f"oa_{t}" for t in c_str.split() if t and t != "general_theory"][:6]
            c_tokens.append(f"vmf_cluster_{spherical_clusters[idx]}")
            self.paper_concepts.append(c_tokens)
            for ct in c_tokens:
                self.concept_to_papers.setdefault(ct, []).append(idx)

            # Node Type 5: VenueTrack (subvenue_type x paper_role)
            vt_key = f"{subvenue}__{role}"
            self.paper_venuetrack.append(vt_key)
            self.venuetrack_to_papers.setdefault(vt_key, []).append(idx)

        # Build Citation edges (bidirectional scholarly coupling across the 3,090 papers)
        self.citation_neighbors = [[] for _ in range(N)]
        for idx, (_, row) in enumerate(all_papers_df.iterrows()):
            for col in ("references_s2", "citations_s2"):
                val = row.get(col, "[]")
                if isinstance(val, str) and val.startswith("["):
                    try:
                        ref_list = json.loads(val)
                        for r_sha in ref_list:
                            if isinstance(r_sha, str):
                                target_idx = s2_to_idx.get(r_sha.lower(), -1)
                                if target_idx >= 0 and target_idx != idx:
                                    self.citation_neighbors[idx].append(target_idx)
                                    self.citation_neighbors[target_idx].append(idx)
                    except Exception:
                        pass

        # Precompute unsupervised 1-hop meta-path semantic aggregation for every paper
        self.Z_metapath_agg = np.zeros_like(self.Z_global)
        for idx in range(N):
            nbr_indices: List[int] = []
            for a_norm, _ in self.paper_authors_weighted[idx]:
                for p_nbr, _, _ in self.author_to_papers.get(a_norm, []):
                    if p_nbr != idx:
                        nbr_indices.append(p_nbr)
            vol = self.paper_vols[idx]
            if not vol.startswith("missing_vol_"):
                for p_nbr, _ in self.volume_to_papers.get(vol, [])[:15]:
                    if p_nbr != idx:
                        nbr_indices.append(p_nbr)
            if nbr_indices:
                self.Z_metapath_agg[idx] = np.mean(self.Z_global[nbr_indices[:30]], axis=0)
            else:
                vt_nbrs = self.venuetrack_to_papers.get(self.paper_venuetrack[idx], [])[:25]
                self.Z_metapath_agg[idx] = np.mean(self.Z_global[vt_nbrs], axis=0) if vt_nbrs else self.Z_global[idx]

        self.Z_metapath_agg = normalize(self.Z_metapath_agg, norm="l2", axis=1).astype(np.float32)
        self.is_graph_built = True
        logger.info(
            f"Built 5-Node HGT-Scholarly-Net: Papers={N}, Authors={len(self.author_to_papers)}, "
            f"Volumes={len(self.volume_to_papers)}, ConceptClusters={len(self.concept_to_papers)}, "
            f"VenueTracks={len(self.venuetrack_to_papers)}"
        )
        return self

    def fit_fold_labels(self, train_df: pd.DataFrame) -> "HGTScholarlyNet":
        """Registers fold training labels for strictly Out-of-Fold Masked Label Passing."""
        self.trn_label_map.clear()
        self.trn_gain_map.clear()
        self.trn_read_map.clear()

        # Filter out frontmatter collisions to avoid poisoning heterogeneous graph nodes
        is_fm = (train_df.get("is_frontmatter_collision", 0) == 1) | (train_df.get("paper_role", "") == "FRONTMATTER")
        clean_df = train_df[~is_fm] if (~is_fm).any() else train_df

        y_vals = clean_df["Label"].values.astype(float)
        gains = (2.0 ** (y_vals - 1.0) - 1.0) / 15.0
        reads = (y_vals >= 2.0).astype(float)

        self.global_prior_gain = float(np.mean(gains)) if len(gains) > 0 else 0.28
        self.global_prior_read = float(np.mean(reads)) if len(reads) > 0 else 0.60

        for pid, y_v, g_v, r_v in zip(clean_df["id"].values.astype(int), y_vals, gains, reads):
            g_idx = self.id_to_global_idx.get(int(pid), -1)
            if g_idx >= 0:
                self.trn_label_map[g_idx] = float(y_v)
                self.trn_gain_map[g_idx] = float(g_v)
                self.trn_read_map[g_idx] = float(r_v)

        # Precompute 1-hop author-propagated OOF gain per paper for 2-hop meta-path passing
        self.paper_1hop_gain = np.full(len(self.all_ids), self.global_prior_gain, dtype=np.float32)
        for idx in range(len(self.all_ids)):
            num_g = 0.0
            den_w = 0.0
            for a_norm, w_pos in self.paper_authors_weighted[idx]:
                for p_nbr, w_nbr_pos, _ in self.author_to_papers.get(a_norm, []):
                    if p_nbr != idx and p_nbr in self.trn_gain_map:
                        w = w_pos * w_nbr_pos
                        num_g += w * self.trn_gain_map[p_nbr]
                        den_w += w
            if den_w > 0:
                self.paper_1hop_gain[idx] = float((num_g + 2.0 * self.global_prior_gain) / (den_w + 2.0))

        return self

    def extract_features(self, query_df: pd.DataFrame) -> np.ndarray:
        """Extracts 14 HGT structural & Relative Temporal Encoding (RTE) meta-path features (Zero-Leakage)."""
        if not self.is_graph_built:
            raise ValueError("HGTScholarlyNet graph not built.")

        N_q = len(query_df)
        out = np.zeros((N_q, len(self.FEATURE_NAMES)), dtype=np.float32)

        role_prior_map = {
            "CORE_TOPIC_TOOL": 0.62,
            "THEORY_ALGO": 0.28,
            "SURVEY_SUMMARY": 0.24,
            "SHORT_POSTER": 0.14,
            "NONCORE_DOMAIN_TOOL": 0.12,
            "FRONTMATTER": 0.0,
        }

        for i, (_, row) in enumerate(query_df.iterrows()):
            pid = int(row["id"])
            g_idx = self.id_to_global_idx.get(pid, -1)
            if g_idx < 0:
                continue

            q_year = int(self.paper_years[g_idx])
            q_chap = int(self.paper_chaps[g_idx])
            q_vol = self.paper_vols[g_idx]
            q_role = str(self.paper_roles[g_idx])

            # 1. Meta-Path: Paper -> Author -> Paper with Position Weights & Relative Temporal Encoding (RTE)
            auth_gain_num = 0.0
            auth_read_num = 0.0
            auth_w_den = 0.0
            first_last_gain_num = 0.0
            first_last_den = 0.0
            rte_continuation_score = 0.0
            total_auth_trn_papers = 0
            skip_auth_trn_papers = 0

            for a_norm, w_pos in self.paper_authors_weighted[g_idx]:
                for p_nbr, w_nbr_pos, nbr_year in self.author_to_papers.get(a_norm, []):
                    if p_nbr == g_idx or p_nbr not in self.trn_gain_map:
                        continue
                    total_auth_trn_papers += 1
                    if self.trn_label_map[p_nbr] == 1.0:
                        skip_auth_trn_papers += 1

                    # Relative Temporal Encoding (RTE): exp(-0.22 * |Delta_year|)
                    delta_year = q_year - nbr_year
                    rte_decay = float(np.exp(-0.22 * abs(delta_year)))
                    w_edge = w_pos * w_nbr_pos * rte_decay

                    nbr_g = self.trn_gain_map[p_nbr]
                    nbr_r = self.trn_read_map[p_nbr]

                    auth_gain_num += w_edge * nbr_g
                    auth_read_num += w_edge * nbr_r
                    auth_w_den += w_edge

                    if w_pos >= 1.20:
                        first_last_gain_num += w_edge * nbr_g
                        first_last_den += w_edge

                    # Direct continuation bonus: if query paper is 0..2 years after an author's y>=4 paper
                    if 0 <= delta_year <= 2 and self.trn_label_map[p_nbr] >= 4.0:
                        sem_sim = float(np.dot(self.Z_global[g_idx], self.Z_global[p_nbr]))
                        rte_continuation_score = max(
                            rte_continuation_score,
                            float(nbr_g * (0.5 + 0.5 * max(0.0, sem_sim)) * rte_decay),
                        )

            bayes_m = 2.5
            auth_pos_gain = (auth_gain_num + bayes_m * self.global_prior_gain) / (auth_w_den + bayes_m)
            auth_pos_read = (auth_read_num + bayes_m * self.global_prior_read) / (auth_w_den + bayes_m)
            first_last_gain = (first_last_gain_num + 2.0 * self.global_prior_gain) / (first_last_den + 2.0)

            # All-skip author penalty (e.g. Wałęga [1, 1, 1])
            if total_auth_trn_papers >= 2 and skip_auth_trn_papers == total_auth_trn_papers:
                author_all_skip_penalty = float(np.log1p(total_auth_trn_papers))
            elif total_auth_trn_papers > 0:
                author_all_skip_penalty = float((skip_auth_trn_papers / total_auth_trn_papers) * 0.5)
            else:
                author_all_skip_penalty = 0.0

            # 2. Meta-Path: Paper -> ProceedingVolume -> Paper with Chapter Proximity sigma in {1.5, 4.0}
            vol_s15_num, vol_s15_den = 0.0, 0.0
            vol_s40_num, vol_s40_den = 0.0, 0.0
            if not q_vol.startswith("missing_vol_"):
                for p_nbr, nbr_chap in self.volume_to_papers.get(q_vol, []):
                    if p_nbr == g_idx or p_nbr not in self.trn_gain_map:
                        continue
                    nbr_g = self.trn_gain_map[p_nbr]
                    if q_chap > 0 and nbr_chap > 0:
                        d_chap = abs(q_chap - nbr_chap)
                        w15 = float(np.exp(-d_chap / 1.5))
                        w40 = float(np.exp(-d_chap / 4.0))
                    else:
                        w15 = 0.25
                        w40 = 0.50
                    vol_s15_num += w15 * nbr_g
                    vol_s15_den += w15
                    vol_s40_num += w40 * nbr_g
                    vol_s40_den += w40

            vol_s15_gain = (vol_s15_num + 1.5 * self.global_prior_gain) / (vol_s15_den + 1.5)
            vol_s40_gain = (vol_s40_num + 2.0 * self.global_prior_gain) / (vol_s40_den + 2.0)

            # 3. Meta-Path: Paper -> ConceptCluster -> Paper
            cc_num, cc_den = 0.0, 0.0
            for ct in self.paper_concepts[g_idx]:
                nbrs = self.concept_to_papers.get(ct, [])
                idf_w = 1.0 / np.log2(len(nbrs) + 2.0)
                for p_nbr in nbrs:
                    if p_nbr != g_idx and p_nbr in self.trn_gain_map:
                        cc_num += idf_w * self.trn_gain_map[p_nbr]
                        cc_den += idf_w
            concept_cluster_gain = (cc_num + 3.0 * self.global_prior_gain) / (cc_den + 3.0)

            # 4. Meta-Path: Paper -> VenueTrack -> Paper
            vt_key = self.paper_venuetrack[g_idx]
            vt_num, vt_den = 0.0, 0.0
            for p_nbr in self.venuetrack_to_papers.get(vt_key, []):
                if p_nbr != g_idx and p_nbr in self.trn_gain_map:
                    vt_num += self.trn_gain_map[p_nbr]
                    vt_den += 1.0
            base_role_prior = role_prior_map.get(q_role, 0.25)
            venuetrack_prior = (vt_num + 4.0 * base_role_prior) / (vt_den + 4.0)

            # 5. Meta-Path: Paper -> Citation -> Paper + 2-Hop Meta-Path
            cit_num, cit_den = 0.0, 0.0
            for p_nbr in self.citation_neighbors[g_idx]:
                if p_nbr != g_idx and p_nbr in self.trn_gain_map:
                    cit_num += self.trn_gain_map[p_nbr]
                    cit_den += 1.0
            cit_metapath_gain = (cit_num + 1.5 * self.global_prior_gain) / (cit_den + 1.5)

            # 2-Hop Meta-Path (Paper -> Volume/Concept -> Paper -> Author -> Paper)
            hop2_vals = []
            if not q_vol.startswith("missing_vol_"):
                for p_nbr, _ in self.volume_to_papers.get(q_vol, [])[:20]:
                    if p_nbr != g_idx:
                        hop2_vals.append(self.paper_1hop_gain[p_nbr])
            hop2_gain = float(np.mean(hop2_vals)) if hop2_vals else float(concept_cluster_gain)

            # Semantic Meta-Path Drift & Structural Centrality
            sem_drift = float(np.dot(self.Z_global[g_idx], self.Z_metapath_agg[g_idx]))
            deg_log = float(np.log1p(
                len(self.paper_authors_weighted[g_idx]) * 2
                + len(self.citation_neighbors[g_idx])
                + len(self.paper_concepts[g_idx])
            ))

            consensus_structural = (
                0.35 * auth_pos_gain
                + 0.20 * first_last_gain
                + 0.15 * rte_continuation_score
                + 0.15 * vol_s15_gain
                + 0.15 * venuetrack_prior
                - 0.25 * author_all_skip_penalty
            )

            out[i] = [
                auth_pos_gain,
                auth_pos_read,
                first_last_gain,
                rte_continuation_score,
                vol_s15_gain,
                vol_s40_gain,
                concept_cluster_gain,
                venuetrack_prior,
                cit_metapath_gain,
                hop2_gain,
                sem_drift,
                author_all_skip_penalty,
                deg_log,
                consensus_structural,
            ]

        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

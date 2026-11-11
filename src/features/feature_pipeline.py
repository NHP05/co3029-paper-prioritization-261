"""End-to-end Feature Pipeline coordinating Method-4 HGT, Profile Cross-Encoder, Bipartite Spectral Co-Clustering & HUIM."""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy import sparse

from src.utils.logger import get_logger
from src.data.preprocessor import safe_str
from src.features.sparse_ortho_tfidf import SparseOrthoTFIDF
from src.features.ordinal_supcon_embedder import OrdinalSupConEmbedder
from src.features.vmf_clustering_miner import VonMisesFisherClustering
from src.features.closed_itemset_miner import ClosedItemsetMiner
from src.features.hetero_graph_ralp import HeteroGraphRALP
from src.features.session_sequence_miner import SessionSequenceMiner
from src.features.citation_graph_miner import CitationGraphMiner
from src.features.author_bayesian_miner import AuthorBayesianMiner
from src.features.profile_cross_encoder import ProfileCrossEncoder
from src.features.hgt_scholarly_net import HGTScholarlyNet
from src.features.spectral_coclustering_and_huim import SpectralCoClusteringAndHUIM
from src.features.dblp_block_miner import DBLPSubblockMiner

logger = get_logger(__name__)


class FeaturePipeline:
    """Coordinates multi-modal Method-4 feature extraction with strict zero-leakage out-of-fold guarantees."""

    def __init__(self) -> None:
        self.tfidf_miner = SparseOrthoTFIDF()
        self.supcon_embedder = OrdinalSupConEmbedder()
        self.vmf_miner = VonMisesFisherClustering(n_clusters=16)
        self.itemset_miner = ClosedItemsetMiner()
        self.ralp_miner = HeteroGraphRALP()
        self.session_miner = SessionSequenceMiner()
        self.citation_miner = CitationGraphMiner()
        self.author_miner = AuthorBayesianMiner(bayes_c=3.0)

        # Method-4 Tier 1 & Tier 2 Modules + DBLP Contiguous Sub-Volume Block Miner
        self.profile_cross_encoder = ProfileCrossEncoder(k_pos=5, k_neg=5, tau=0.07)
        self.hgt_net = HGTScholarlyNet(n_concept_clusters=20)
        self.spectral_huim = SpectralCoClusteringAndHUIM(
            k_pos_vmf=12, k_neg_vmf=8, n_spectral_dims=16, n_bipartite_clusters=24
        )
        self.dblp_block_miner = DBLPSubblockMiner(bayes_c=3.0)
        self.is_unsupervised_fitted = False

    @staticmethod
    def compute_within_vy_citation_stats(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes Within-(Venue, Year) Citation Quantile & Z-Score to eliminate publication-age bias."""
        from scipy import stats as sp_stats
        N = len(df)
        cits_s = df["citation_count"] if "citation_count" in df.columns else pd.Series(0.0, index=df.index)
        inf_s = df["influential_citation_count"] if "influential_citation_count" in df.columns else pd.Series(0.0, index=df.index)
        raw_cits = np.maximum(0.0, pd.to_numeric(cits_s, errors="coerce").fillna(0.0).values)
        raw_inf = np.maximum(0.0, pd.to_numeric(inf_s, errors="coerce").fillna(0.0).values)
        log_cits = np.log1p(raw_cits)

        venues = df["venue"].astype(str).str.lower().values if "venue" in df.columns else np.full(N, "kr")
        years = pd.to_numeric(df.get("year", 2020), errors="coerce").fillna(2020).values.astype(int)

        cit_pct = np.full(N, 0.5, dtype=np.float32)
        inf_pct = np.full(N, 0.5, dtype=np.float32)
        cit_z = np.zeros(N, dtype=np.float32)

        vy_keys = [f"{v}_{y}" for v, y in zip(venues, years)]
        unique_vy = set(vy_keys)
        vy_arr = np.array(vy_keys)

        for vy in unique_vy:
            mask = (vy_arr == vy)
            n_g = int(np.sum(mask))
            if n_g <= 1:
                continue
            c_sub = raw_cits[mask]
            i_sub = raw_inf[mask]
            lc_sub = log_cits[mask]

            if np.max(c_sub) > np.min(c_sub):
                ranks_c = sp_stats.rankdata(c_sub, method="average")
                cit_pct[mask] = ((ranks_c - 0.5) / float(n_g)).astype(np.float32)
                std_lc = float(np.std(lc_sub))
                if std_lc > 1e-6:
                    cit_z[mask] = np.clip((lc_sub - float(np.mean(lc_sub))) / std_lc, -2.5, 2.5).astype(np.float32)

            if np.max(i_sub) > np.min(i_sub):
                ranks_i = sp_stats.rankdata(i_sub, method="average")
                inf_pct[mask] = ((ranks_i - 0.5) / float(n_g)).astype(np.float32)

        return cit_pct, inf_pct, cit_z

    def _extract_tabular_basics(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts basic numerical and categorical metadata signals plus real scholarly features."""
        N = len(df)
        years = df["year"].values.astype(np.float32) if "year" in df.columns else np.full(N, 2020.0, dtype=np.float32)
        ages = np.maximum(1.0, 2026.0 - years)

        title_char_len = df["title"].str.len().values.astype(np.float32)
        title_word_cnt = df["title"].str.split().str.len().values.astype(np.float32)

        def _count_authors(a: Any) -> float:
            s = safe_str(a)
            if not s:
                return 0.0
            parts = [p.strip() for p in s.split(",") if p.strip() and p.strip().lower() not in ("nan", "none", "null")]
            return float(len(parts))

        author_cnt = df["authors"].apply(_count_authors).values.astype(np.float32)

        is_target = df["is_target_domain"].values.astype(np.float32) if "is_target_domain" in df.columns else np.ones(N, dtype=np.float32)
        is_verified_doi = df["is_verified_publisher_doi"].values.astype(np.float32) if "is_verified_publisher_doi" in df.columns else np.zeros(N, dtype=np.float32)
        is_kr_hw = df["is_kr_unverified_hardware_crypto"].values.astype(np.float32) if "is_kr_unverified_hardware_crypto" in df.columns else np.zeros(N, dtype=np.float32)
        is_frontmatter = df["is_frontmatter_collision"].values.astype(np.float32) if "is_frontmatter_collision" in df.columns else np.zeros(N, dtype=np.float32)

        # One-hot venues
        venue_series = df["venue"].str.lower()
        is_cav = (venue_series == "cav").values.astype(np.float32)
        is_lics = (venue_series == "lics").values.astype(np.float32)
        is_kr = (venue_series == "kr").values.astype(np.float32)
        is_lpnmr = (venue_series == "lpnmr").values.astype(np.float32)

        # One-hot roles
        role_series = df.get("paper_role", pd.Series(["THEORY_ALGO"] * N))
        is_core_tool = (role_series == "CORE_TOPIC_TOOL").values.astype(np.float32)
        is_noncore_tool = (role_series == "NONCORE_DOMAIN_TOOL").values.astype(np.float32)
        is_survey = (role_series == "SURVEY_SUMMARY").values.astype(np.float32)
        is_theory = (role_series == "THEORY_ALGO").values.astype(np.float32)

        # Real scholarly signals normalized strictly within (venue, year) to eliminate age bias
        raw_abs = df.get("abstract_or_tldr", pd.Series([""] * N)).apply(safe_str)
        has_real_abs = (raw_abs.str.len() > 20).values.astype(np.float32)
        abs_len = np.log1p(raw_abs.str.len().values).astype(np.float32)

        cit_within_vy_pct, inf_cit_within_vy_pct, cit_within_vy_z = self.compute_within_vy_citation_stats(df)

        ref_s = df["reference_count"] if "reference_count" in df.columns else pd.Series(0.0, index=df.index)
        raw_refs = pd.to_numeric(ref_s, errors="coerce").fillna(0.0).values
        refs = np.log1p(np.maximum(0.0, raw_refs)).astype(np.float32)

        features = np.column_stack([
            years,
            ages,
            title_char_len,
            title_word_cnt,
            author_cnt,
            is_target,
            is_verified_doi,
            is_kr_hw,
            is_frontmatter,
            is_cav,
            is_lics,
            is_kr,
            is_lpnmr,
            is_core_tool,
            is_noncore_tool,
            is_survey,
            is_theory,
            has_real_abs,
            abs_len,
            cit_within_vy_pct,
            inf_cit_within_vy_pct,
            refs,
            cit_within_vy_z,
        ])
        return features.astype(np.float32)

    def fit_unsupervised(self, all_papers_df: pd.DataFrame) -> Tuple[sparse.csr_matrix, np.ndarray]:
        """Fits unsupervised representations across all available papers (Train + Test from data/processed/)."""
        logger.info(f"Fitting Method-4 unsupervised pipeline on {len(all_papers_df)} total papers...")

        # 1. 54K+ sparse multi-modal TF-IDF and whitened 128-dim SVD + Pretrained Semantic Embeddings
        X_sp, X_svd_raw, polarity = self.tfidf_miner.fit_transform(all_papers_df)
        Z_pretrained = self.supcon_embedder.build_or_load_true_semantic_embeddings(all_papers_df, X_svd_raw)
        X_svd = self.supcon_embedder.fuse_orthogonal_semantics(X_svd_raw, Z_pretrained)

        # 2. Build transductive RALP & 5-Node HGT-Scholarly-Net & Bipartite Spectral Co-Clustering & DBLP Subblocks
        self.ralp_miner.build_transductive_graph(all_papers_df)
        self.hgt_net.build_transductive_graph(all_papers_df, X_svd_all=X_svd)
        self.spectral_huim.fit_unsupervised_bipartite(all_papers_df)
        self.dblp_block_miner.build_transductive_subblocks(all_papers_df)

        self.is_unsupervised_fitted = True
        logger.info(f"Unsupervised representations ready: Sparse {X_sp.shape}, Fused Semantic SVD {X_svd.shape}")
        return X_sp, X_svd

    def fit_fold_supervised(
        self,
        train_df: pd.DataFrame,
        X_sp_train: sparse.csr_matrix,
        X_svd_train: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        """Fits fold-supervised miners strictly using only the training split."""
        y_train = train_df["Label"].values.astype(float)

        # 1. Multi-alpha stackers on 54K+ sparse TF-IDF
        self.tfidf_miner.fit_fold_stackers(X_sp_train, y_train, sample_weights)

        # 1B. Ordinal Supervised Contrastive spherical projection adapter (strictly on fold training split)
        self.supcon_embedder.fit_transform(X_svd_train, labels=y_train, epochs=8, lr=1.5e-3)

        # 2. Set training labels on transductive RALP graph & run propagation
        self.ralp_miner.set_fold_training_labels(train_df)
        self.current_prop_results = self.ralp_miner.run_transductive_propagation()

        # 3. Proceedings session sequence miner
        self.session_miner.fit(train_df)

        # 4. Closed itemset miner
        self.itemset_miner.fit(train_df)

        # 5. Von Mises-Fisher spherical clustering
        self.vmf_miner.fit(X_svd_train, y=y_train)

        # 6. Citation graph miner
        self.citation_miner.fit(train_df)

        # 7. Author-topic and coauthor-pair Bayesian miner (strictly out-of-fold)
        self.author_miner.fit(train_df)

        # 8. Method-4 Tier 1A: Profile-Anchored Prototype Cross-Encoder
        self.profile_cross_encoder.fit(train_df, X_sp_train, X_svd_train)

        # 9. Method-4 Tier 1B: 5-Node HGT-Scholarly-Net OOF label passing
        self.hgt_net.fit_fold_labels(train_df)

        # 10. Method-4 Tier 2: Polarity vMF-EM, Bipartite Co-Clustering & HUIM / Emerging Patterns
        self.spectral_huim.fit_fold(train_df, X_svd_train)

        # 11. Method-4 Breakthrough 1: DBLP Alphabetical Reset & Contiguous Sub-Volume Block Miner (OOF)
        self.dblp_block_miner.fit(train_df)

    def extract_fold_features(
        self,
        query_df: pd.DataFrame,
        X_sp_query: sparse.csr_matrix,
        X_svd_query: np.ndarray,
    ) -> Tuple[np.ndarray, sparse.csr_matrix]:
        """Extracts dense feature representations for query fold using fitted fold miners."""
        # 1. Tabular basics (including real scholarly metadata signals)
        f_basics = self._extract_tabular_basics(query_df)

        # 2. SVD components (128-dim orthogonally fused semantic representation) & 64-dim Ordinal-SupCon spherical embedding
        f_svd = X_svd_query
        f_supcon = self.supcon_embedder.transform(X_svd_query)

        # 3. Multi-alpha stackers from 54K+ sparse TF-IDF
        f_stackers = self.tfidf_miner.predict_fold_stackers(X_sp_query)

        # 4. Transductive RALP graph features
        f_ralp = self.ralp_miner.extract_features(query_df, self.current_prop_results)

        # 5. Proceedings session sequence features
        f_session = self.session_miner.extract_features(query_df)

        # 6. Closed itemset features
        f_itemsets = self.itemset_miner.extract_features(query_df)

        # 7. vMF spherical clustering features
        f_vmf = self.vmf_miner.extract_features(X_svd_query)

        # 8. Citation graph features
        f_citation = self.citation_miner.extract_features(query_df)

        # 9. Author Bayesian signals
        f_author = self.author_miner.extract_features(query_df)

        # 10. Method-4 Tier 1A: Profile-Anchored Cross-Encoder (16 dims)
        f_profile = self.profile_cross_encoder.extract_features(query_df, X_sp_query, X_svd_query)

        # 11. Method-4 Tier 1B: 5-Node HGT-Scholarly-Net (14 dims)
        f_hgt = self.hgt_net.extract_features(query_df)

        # 12. Method-4 Tier 2: Polarity vMF-EM + Bipartite Spectral Co-Clustering + HUIM (28 dims)
        f_spec_huim = self.spectral_huim.extract_features(query_df, X_svd_query)

        # 13. Method-4 Breakthrough 1: DBLP Contiguous Sub-Volume Block & Twin-Author Miner (12 dims)
        f_dblp_block = self.dblp_block_miner.extract_features(query_df)

        # 14. Keyword polarity
        f_polarity = query_df["title"].apply(SparseOrthoTFIDF.compute_keyword_polarity).values[:, None]

        dense_features = np.column_stack([
            f_basics,
            f_svd,
            f_supcon,
            f_stackers,
            f_ralp,
            f_session,
            f_itemsets,
            f_vmf,
            f_citation,
            f_author,
            f_profile,
            f_hgt,
            f_spec_huim,
            f_dblp_block,
            f_polarity,
        ]).astype(np.float32)

        return np.nan_to_num(dense_features, nan=0.0, posinf=0.0, neginf=0.0), X_sp_query

    def fit_transform(
        self,
        df_train: pd.DataFrame,
        all_papers_df: pd.DataFrame | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, sparse.csr_matrix]:
        """Convenience method fitting pipeline on training data and returning dense + sparse matrices."""
        if all_papers_df is None:
            all_papers_df = df_train
        X_sp_all, X_svd_all = self.fit_unsupervised(all_papers_df)
        N_train = len(df_train)
        X_sp_train = X_sp_all[:N_train]
        X_svd_train = X_svd_all[:N_train]
        self.fit_fold_supervised(df_train, X_sp_train, X_svd_train, sample_weights=sample_weights)
        return self.extract_fold_features(df_train, X_sp_train, X_svd_train)

    def transform(self, df_query: pd.DataFrame) -> Tuple[np.ndarray, sparse.csr_matrix]:
        """Extracts features for query data (e.g. Test) using fitted pipeline."""
        X_sp_query, X_svd_raw, _ = self.tfidf_miner.transform(df_query)
        Z_pre_q = self.supcon_embedder.load_pretrained_embeddings(df_query, fallback_dense=X_svd_raw)
        X_svd_query = self.supcon_embedder.fuse_orthogonal_semantics(X_svd_raw, Z_pre_q)
        return self.extract_fold_features(df_query, X_sp_query, X_svd_query)

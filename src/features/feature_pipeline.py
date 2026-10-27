"""End-to-end Feature Pipeline coordinating sparse and dense representations."""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy import sparse

from src.utils.logger import get_logger
from src.features.sparse_ortho_tfidf import SparseOrthoTFIDF
from src.features.ordinal_supcon_embedder import OrdinalSupConEmbedder
from src.features.vmf_clustering_miner import VonMisesFisherClustering
from src.features.closed_itemset_miner import ClosedItemsetMiner
from src.features.hetero_graph_ralp import HeteroGraphRALP
from src.features.session_sequence_miner import SessionSequenceMiner
from src.features.citation_graph_miner import CitationGraphMiner

logger = get_logger(__name__)


class FeaturePipeline:
    """Coordinates multi-modal feature extraction across all Method 3 representations."""

    def __init__(self) -> None:
        self.tfidf_miner = SparseOrthoTFIDF()
        self.supcon_embedder = OrdinalSupConEmbedder()
        self.vmf_miner_16 = VonMisesFisherClustering(n_clusters=16)
        self.vmf_miner_32 = VonMisesFisherClustering(n_clusters=32)
        self.itemset_miner = ClosedItemsetMiner()
        self.ralp_miner = HeteroGraphRALP()
        self.session_miner = SessionSequenceMiner()
        self.citation_miner = CitationGraphMiner()
        self.is_fitted = False

    def _extract_tabular_basics(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts basic numerical and categorical metadata signals."""
        N = len(df)
        years = df["year"].values.astype(np.float32) if "year" in df.columns else np.full(N, 2020.0, dtype=np.float32)
        ages = np.maximum(1.0, 2026.0 - years)

        title_char_len = df["title"].str.len().values.astype(np.float32)
        title_word_cnt = df["title"].str.split().str.len().values.astype(np.float32)

        author_cnt = df["authors"].apply(lambda a: len(str(a).split(","))).values.astype(np.float32)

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
        ])
        return features

    def fit_transform(self, train_df: pd.DataFrame) -> Tuple[np.ndarray, sparse.csr_matrix]:
        """Fits all feature miners on train_df and returns dense features and sparse matrix."""
        logger.info(f"Fitting FeaturePipeline on {len(train_df)} training samples...")
        labels = train_df["Label"].values if "Label" in train_df.columns else None

        # 1. TF-IDF & SVD
        X_sparse, X_svd, polarity = self.tfidf_miner.fit_transform(train_df)

        # 2. Spherical Embeddings
        Z_spherical = self.supcon_embedder.fit_transform(X_svd, labels=labels)

        # 3. movMF Clustering
        self.vmf_miner_16.fit(Z_spherical, y=labels)
        vmf_feats_16 = self.vmf_miner_16.extract_features(Z_spherical)

        self.vmf_miner_32.fit(Z_spherical, y=labels)
        vmf_feats_32 = self.vmf_miner_32.extract_features(Z_spherical)

        # 4. Itemset Mining
        self.itemset_miner.fit(train_df)
        itemset_feats = self.itemset_miner.extract_features(train_df)

        # 5. RALP Graph Mining
        self.ralp_miner.fit(train_df)
        ralp_feats = self.ralp_miner.extract_features(train_df)

        # 6. Session Sequence Mining
        self.session_miner.fit(train_df)
        session_feats = self.session_miner.extract_features(train_df, embeddings=Z_spherical)

        # 7. Citation Mining
        self.citation_miner.fit(train_df)
        citation_feats = self.citation_miner.extract_features(train_df)

        # 8. Basic Tabular
        tabular_feats = self._extract_tabular_basics(train_df)

        # Combine all dense features
        X_dense = np.column_stack([
            tabular_feats,
            polarity.values[:, None],
            X_svd,
            Z_spherical,
            vmf_feats_16,
            vmf_feats_32,
            itemset_feats,
            ralp_feats,
            session_feats,
            citation_feats,
        ]).astype(np.float32)

        self.is_fitted = True
        logger.info(f"Feature extraction complete: Dense shape={X_dense.shape}, Sparse shape={X_sparse.shape}")
        return X_dense, X_sparse

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, sparse.csr_matrix]:
        """Transforms query DataFrame using fitted pipeline."""
        if not self.is_fitted:
            raise ValueError("FeaturePipeline is not fitted.")

        X_sparse, X_svd, polarity = self.tfidf_miner.transform(df)
        Z_spherical = self.supcon_embedder.transform(X_svd)

        vmf_feats_16 = self.vmf_miner_16.extract_features(Z_spherical)
        vmf_feats_32 = self.vmf_miner_32.extract_features(Z_spherical)

        itemset_feats = self.itemset_miner.extract_features(df)
        ralp_feats = self.ralp_miner.extract_features(df)
        session_feats = self.session_miner.extract_features(df, embeddings=Z_spherical)
        citation_feats = self.citation_miner.extract_features(df)
        tabular_feats = self._extract_tabular_basics(df)

        X_dense = np.column_stack([
            tabular_feats,
            polarity.values[:, None],
            X_svd,
            Z_spherical,
            vmf_feats_16,
            vmf_feats_32,
            itemset_feats,
            ralp_feats,
            session_feats,
            citation_feats,
        ]).astype(np.float32)

        return X_dense, X_sparse

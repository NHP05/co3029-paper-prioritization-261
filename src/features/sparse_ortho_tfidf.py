"""Sparse Multi-Modal TF-IDF and SVD representations with linear projections."""

from __future__ import annotations
import re
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge, LogisticRegression

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)

# Domain polarity dictionaries
POSITIVE_DOMAIN_KEYWORDS = [
    "neural network", "neural networks", "deep neural", "verification", "reachability",
    "imagestar", "marabou", "nnv", "answer set programming", "asp", "grounding",
    "solving", "explainability", "xai", "argumentation", "datalog", "ontology",
    "description logic", "sat solver", "smt solver", "model checking", "synthesis",
    "symbolic execution", "abstract interpretation", "knowledge compilation",
    "probabilistic inference", "markov decision process", "formal methods"
]

NEGATIVE_DOMAIN_KEYWORDS = [
    "chemical reaction", "approximate circuit", "traffic sign", "gazebo", "sumo",
    "side-channel", "fault attack", "power analysis", "fpga", "cmos", "puf",
    "block cipher", "key recovery", "krypto", "pointer attestor"
]


class SparseOrthoTFIDF:
    """Extracts ~40,000+ dimensional sparse TF-IDF and dense projections."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_feature_config()
        self.tfidf_cfg = cfg.get("tfidf", {})
        self.svd_cfg = cfg.get("svd", {})

        self.word_vec = TfidfVectorizer(
            ngram_range=tuple(self.tfidf_cfg.get("word_ngram_range", [1, 3])),
            min_df=self.tfidf_cfg.get("word_min_df", 2),
            max_features=self.tfidf_cfg.get("word_max_features", 25000),
            sublinear_tf=self.tfidf_cfg.get("sublinear_tf", True),
        )

        self.char_vec = TfidfVectorizer(
            ngram_range=tuple(self.tfidf_cfg.get("char_ngram_range", [3, 5])),
            analyzer="char_wb",
            min_df=self.tfidf_cfg.get("char_min_df", 3),
            max_features=self.tfidf_cfg.get("char_max_features", 18000),
            sublinear_tf=self.tfidf_cfg.get("sublinear_tf", True),
        )

        self.svd = TruncatedSVD(
            n_components=self.svd_cfg.get("n_components", 64),
            random_state=self.svd_cfg.get("random_state", 42),
        )

        self.is_fitted = False

    @staticmethod
    def compute_keyword_polarity(title: str) -> float:
        """Calculates net domain keyword polarity score."""
        t_lower = str(title).lower()
        pos_hits = sum(1 for kw in POSITIVE_DOMAIN_KEYWORDS if kw in t_lower)
        neg_hits = sum(1 for kw in NEGATIVE_DOMAIN_KEYWORDS if kw in t_lower)
        return float(pos_hits - 1.5 * neg_hits)

    def _prepare_corpus(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """Prepares text with venue and author interactions."""
        word_corpus = []
        char_corpus = []

        for _, row in df.iterrows():
            title = str(row.get("title", ""))
            venue = str(row.get("venue", ""))
            authors = str(row.get("authors", ""))
            role = str(row.get("paper_role", "THEORY_ALGO"))

            # Token interactions
            venue_tokens = f"__VENUE_{venue}__ __ROLE_{role}__"
            author_tokens = " ".join([f"__AUTH_{a.strip().replace(' ', '_')}__" for a in authors.split(",")[:4] if a.strip()])

            full_text = f"{title} {venue_tokens} {author_tokens}"
            word_corpus.append(full_text)
            char_corpus.append(title)

        return word_corpus, char_corpus

    def fit_transform(self, df: pd.DataFrame) -> Tuple[sparse.csr_matrix, np.ndarray, pd.Series]:
        """Fits vectorizers and transforms DataFrame to sparse matrix and SVD components."""
        word_corpus, char_corpus = self._prepare_corpus(df)

        X_word = self.word_vec.fit_transform(word_corpus)
        X_char = self.char_vec.fit_transform(char_corpus)

        X_sparse = sparse.hstack([X_word, X_char], format="csr")
        logger.info(f"Built sparse TF-IDF matrix: shape={X_sparse.shape} (dim={X_sparse.shape[1]})")

        X_svd = self.svd.fit_transform(X_sparse)
        # Whitening
        std_svd = np.std(X_svd, axis=0, keepdims=True) + 1e-8
        X_svd = X_svd / std_svd

        polarity = df["title"].apply(self.compute_keyword_polarity)
        self.is_fitted = True
        return X_sparse, X_svd, polarity

    def transform(self, df: pd.DataFrame) -> Tuple[sparse.csr_matrix, np.ndarray, pd.Series]:
        """Transforms DataFrame to sparse matrix and SVD components using fitted vectorizers."""
        if not self.is_fitted:
            raise ValueError("SparseOrthoTFIDF is not fitted yet.")

        word_corpus, char_corpus = self._prepare_corpus(df)
        X_word = self.word_vec.transform(word_corpus)
        X_char = self.char_vec.transform(char_corpus)

        X_sparse = sparse.hstack([X_word, X_char], format="csr")
        X_svd = self.svd.transform(X_sparse)
        std_svd = np.std(X_svd, axis=0, keepdims=True) + 1e-8
        X_svd = X_svd / std_svd

        polarity = df["title"].apply(self.compute_keyword_polarity)
        return X_sparse, X_svd, polarity

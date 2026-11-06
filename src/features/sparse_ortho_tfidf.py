"""Sparse Multi-Modal TF-IDF (54K+ dimensions) with Multi-Alpha Ridge and Logistic Stackers."""

from __future__ import annotations
import os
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
from src.data.preprocessor import safe_str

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
    """Extracts 54,000+ dimensional sparse TF-IDF and Out-of-Fold linear stackers."""

    def __init__(self) -> None:
        cfg = ConfigLoader.get_feature_config()
        self.tfidf_cfg = cfg.get("tfidf", {})
        self.svd_cfg = cfg.get("svd", {})

        # 1. Word n-grams across Title + Real Abstract + Concepts
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 3),
            min_df=2,
            max_features=26000,
            sublinear_tf=True,
        )

        # 2. Char-wb n-grams across Title + Abstract + Concepts
        self.char_vec = TfidfVectorizer(
            ngram_range=(3, 5),
            analyzer="char_wb",
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
        )

        # 3. Venue-conditioned word tokens
        self.venue_word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=8000,
            sublinear_tf=True,
        )

        # 4. Normalized Author tokens
        self.author_vec = TfidfVectorizer(
            token_pattern=r"(?u)\b[\w-]+\b",
            ngram_range=(1, 2),
            min_df=1,
            max_features=6000,
        )

        self.svd = TruncatedSVD(
            n_components=self.svd_cfg.get("n_components", 128),
            random_state=self.svd_cfg.get("random_state", 42),
        )

        # Multi-alpha stackers
        self.alphas = [0.3, 1.0, 3.0, 10.0]
        self.stacker_models: Dict[str, Any] = {}
        self.is_fitted = False

    @staticmethod
    def compute_keyword_polarity(title: str) -> float:
        """Calculates net domain keyword polarity score."""
        t_lower = str(title).lower()
        pos_hits = sum(1 for kw in POSITIVE_DOMAIN_KEYWORDS if kw in t_lower)
        neg_hits = sum(1 for kw in NEGATIVE_DOMAIN_KEYWORDS if kw in t_lower)
        return float(pos_hits - 1.5 * neg_hits)

    def _prepare_corpora(self, df: pd.DataFrame) -> Tuple[List[str], List[str], List[str], List[str]]:
        """Prepares text streams for the 4 sparse sub-matrices."""
        word_corpus = []
        char_corpus = []
        venue_corpus = []
        author_corpus = []

        from src.data.preprocessor import Preprocessor
        for _, row in df.iterrows():
            title = safe_str(row.get("title", ""))
            venue = safe_str(row.get("venue", "")).lower()
            authors = safe_str(row.get("authors", ""))
            role = safe_str(row.get("paper_role", "THEORY_ALGO")) or "THEORY_ALGO"
            abstract = safe_str(row.get("abstract_or_tldr", ""))
            concepts = safe_str(row.get("concepts", ""))

            parts = [title]
            if abstract:
                parts.append(abstract)
            if concepts:
                parts.append(concepts)
            rich_text = " | ".join(parts)
            word_corpus.append(f"{rich_text} __ROLE_{role}__")

            char_parts = [title]
            if abstract:
                char_parts.append(abstract[:250])
            if concepts:
                char_parts.append(concepts)
            char_corpus.append(" | ".join(char_parts))

            venue_parts = [f"{venue}__{title}"]
            if concepts:
                venue_parts.append(f"{venue}__{concepts}")
            venue_corpus.append(" ".join(venue_parts))

            raw_authors = [
                a.strip() for a in authors.split(",")
                if safe_str(a) and safe_str(a).lower() not in ("nan", "none", "null")
            ]
            author_raw = [
                f"auth__{a.replace(' ', '_')}"
                for a in raw_authors[:5]
                if safe_str(a) and safe_str(a).lower() not in ("nan", "none", "null")
            ]
            author_norm = [
                f"auth_norm__{Preprocessor.norm_author(a).replace(' ', '_')}"
                for a in raw_authors[:5]
                if Preprocessor.norm_author(a) and Preprocessor.norm_author(a) not in ("nan", "none", "null")
            ]
            all_auth = author_raw + [an for an in author_norm if an not in author_raw]
            author_tokens = " ".join(all_auth)
            author_corpus.append(author_tokens if author_tokens else "unknown_author")

        return word_corpus, char_corpus, venue_corpus, author_corpus

    def fit_transform(self, all_df: pd.DataFrame) -> Tuple[sparse.csr_matrix, np.ndarray, pd.Series]:
        """Fits vocabulary vectorizers on all_df (Train + Test unsupervised) and extracts 54K+ sparse matrix."""
        words, chars, venues, authors = self._prepare_corpora(all_df)

        X_word = self.word_vec.fit_transform(words)
        X_char = self.char_vec.fit_transform(chars)
        X_venue = self.venue_word_vec.fit_transform(venues)
        X_auth = self.author_vec.fit_transform(authors)

        X_sparse = sparse.hstack([X_word, X_char, X_venue, X_auth], format="csr")
        logger.info(f"Built 54K+ sparse TF-IDF matrix: shape={X_sparse.shape} (dim={X_sparse.shape[1]})")

        X_svd = self.svd.fit_transform(X_sparse)
        std_svd = np.std(X_svd, axis=0, keepdims=True) + 1e-8
        X_svd = X_svd / std_svd

        polarity = all_df["title"].apply(self.compute_keyword_polarity)
        self.is_fitted = True
        return X_sparse, X_svd, polarity

    def transform(self, df: pd.DataFrame) -> Tuple[sparse.csr_matrix, np.ndarray, pd.Series]:
        """Transforms query dataframe using fitted vocabulary."""
        if not self.is_fitted:
            raise ValueError("SparseOrthoTFIDF is not fitted.")

        words, chars, venues, authors = self._prepare_corpora(df)

        X_word = self.word_vec.transform(words)
        X_char = self.char_vec.transform(chars)
        X_venue = self.venue_word_vec.transform(venues)
        X_auth = self.author_vec.transform(authors)

        X_sparse = sparse.hstack([X_word, X_char, X_venue, X_auth], format="csr")
        X_svd = self.svd.transform(X_sparse)
        std_svd = np.std(X_svd, axis=0, keepdims=True) + 1e-8
        X_svd = X_svd / std_svd

        polarity = df["title"].apply(self.compute_keyword_polarity)
        return X_sparse, X_svd, polarity

    def fit_fold_stackers(
        self,
        X_sp_train: sparse.csr_matrix,
        y_train: np.ndarray,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        """Trains multi-alpha linear stackers strictly on the training fold."""
        self.stacker_models.clear()

        # Targets:
        targets = {
            "p_ge_2": (y_train >= 2).astype(int),
            "p_ge_3": (y_train >= 3).astype(int),
            "p_ge_4": (y_train >= 4).astype(int),
            "p_eq_5": (y_train == 5).astype(int),
        }

        # 1. Logistic classifiers across alphas for discrete targets
        for tgt_name, y_bin in targets.items():
            for alpha in self.alphas:
                c_val = 1.0 / alpha
                clf = LogisticRegression(C=c_val, max_iter=200, solver="lbfgs", random_state=42)
                clf.fit(X_sp_train, y_bin, sample_weight=sample_weights)
                self.stacker_models[f"logistic_{tgt_name}_{alpha}"] = clf

        # 2. Ridge regressors for exponential utility 2^{y-1}
        util_target = (2.0 ** (y_train - 1.0)) / 16.0
        for alpha in self.alphas:
            ridge = Ridge(alpha=alpha * 10.0, random_state=42)
            ridge.fit(X_sp_train, util_target, sample_weight=sample_weights)
            self.stacker_models[f"ridge_util_{alpha}"] = ridge

    def predict_fold_stackers(self, X_sp_query: sparse.csr_matrix) -> np.ndarray:
        """Predicts stacked feature representations for query fold."""
        features_list = []

        # Predict logistic probabilities
        for tgt_name in ["p_ge_2", "p_ge_3", "p_ge_4", "p_eq_5"]:
            for alpha in self.alphas:
                clf = self.stacker_models.get(f"logistic_{tgt_name}_{alpha}")
                if clf is not None:
                    p = clf.predict_proba(X_sp_query)[:, 1]
                    features_list.append(p)

        # Predict ridge utilities
        for alpha in self.alphas:
            ridge = self.stacker_models.get(f"ridge_util_{alpha}")
            if ridge is not None:
                u = ridge.predict(X_sp_query)
                features_list.append(u)

        if not features_list:
            return np.zeros((X_sp_query.shape[0], 0), dtype=np.float32)

        stack_matrix = np.column_stack(features_list).astype(np.float32)
        return stack_matrix

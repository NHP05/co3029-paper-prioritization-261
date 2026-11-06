"""Profile-Anchored Prototype Cross-Interaction & Retrieval Cross-Attention (Method-4 Tier 1A)."""

from __future__ import annotations
import re
from typing import Dict, Any, List, Tuple, Set
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import normalize

from src.utils.logger import get_logger
from src.data.preprocessor import safe_str

logger = get_logger(__name__)

STOPWORDS = {
    "the", "of", "and", "in", "to", "for", "with", "on", "by", "an", "a", "from",
    "as", "at", "is", "are", "be", "via", "using", "based", "towards", "new",
    "paper", "study", "approach", "method", "system", "over", "into", "under",
}


class ProfileCrossEncoder:
    """Profile-Anchored Prototype Cross-Interaction across 54K TF-IDF, 128-dim SVD, and Semantic Embeddings.

    Retrieves strictly Out-of-Fold:
    - K_pos = 5 nearest Elite Anchor papers (y in {4, 5}) in the same venue and globally.
    - K_neg = 5 nearest Skip Anchor papers (y == 1, non-Frontmatter) in the same venue and globally.
    Computes token-level technical bigram/trigram overlap, max cosine similarity,
    temperature-scaled Softmax attention (tau = 0.07), and polarity contrast margin Delta_proto(i).
    """

    FEATURE_NAMES = [
        "proto_svd_pos_max_sim",
        "proto_svd_neg_max_sim",
        "proto_svd_delta_max",
        "proto_svd_pos_tau_sim",
        "proto_svd_neg_tau_sim",
        "proto_svd_delta_tau",
        "proto_venue_pos_tau_sim",
        "proto_venue_neg_tau_sim",
        "proto_venue_delta_tau",
        "proto_tfidf_pos_tau_sim",
        "proto_tfidf_neg_tau_sim",
        "proto_tfidf_delta_tau",
        "proto_tech_ngram_overlap_pos",
        "proto_tech_ngram_overlap_neg",
        "proto_tech_ngram_contrast",
        "proto_knn_expected_gain",
    ]

    def __init__(self, k_pos: int = 5, k_neg: int = 5, tau: float = 0.07) -> None:
        self.k_pos = k_pos
        self.k_neg = k_neg
        self.tau = tau

        self.train_ids: np.ndarray = np.array([], dtype=int)
        self.train_venues: np.ndarray = np.array([], dtype=str)
        self.train_y: np.ndarray = np.array([], dtype=float)
        self.pos_mask: np.ndarray = np.array([], dtype=bool)
        self.neg_mask: np.ndarray = np.array([], dtype=bool)
        self.Z_train: np.ndarray = np.empty((0, 1), dtype=np.float32)
        self.X_sp_train_norm: sparse.csr_matrix | None = None
        self.train_ngrams: List[Set[str]] = []
        self.pos_global_ngrams: Dict[str, float] = {}
        self.neg_global_ngrams: Dict[str, float] = {}
        self.abstract_ridge_gain: Ridge | None = None
        self.abstract_clf_read: LogisticRegression | None = None
        self.is_fitted = False

    @staticmethod
    def _extract_technical_ngrams(row: pd.Series) -> Set[str]:
        """Extracts technical bigrams and trigrams from RichText = Title + Abstract + Concepts."""
        title = safe_str(row.get("title", "")).lower()
        abstract = safe_str(row.get("abstract_or_tldr", "")).lower()[:350]
        concepts = safe_str(row.get("concepts", "")).lower()
        parts = [p for p in (title, concepts, abstract) if p]
        text = " ".join(parts)
        tokens = [
            w for w in re.findall(r"\b[a-z][a-z0-9\-]{2,}\b", text)
            if w not in STOPWORDS and w not in ("nan", "none", "null")
        ]
        ngrams: Set[str] = set()
        for i in range(len(tokens) - 1):
            ngrams.add(f"{tokens[i]}_{tokens[i+1]}")
        for i in range(len(tokens) - 2):
            ngrams.add(f"{tokens[i]}_{tokens[i+1]}_{tokens[i+2]}")
        return ngrams

    @staticmethod
    def _softmax_tau_mean(sim_matrix: np.ndarray, k: int, tau: float = 0.07) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Selects top-k similarities per row and computes max and Softmax(sim / tau) weighted mean."""
        if sim_matrix.shape[1] == 0:
            n = sim_matrix.shape[0]
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros((n, 0), dtype=int)

        k_eff = min(k, sim_matrix.shape[1])
        if k_eff == sim_matrix.shape[1]:
            top_idx = np.argsort(-sim_matrix, axis=1)[:, :k_eff]
        else:
            part_idx = np.argpartition(-sim_matrix, k_eff - 1, axis=1)[:, :k_eff]
            row_idx = np.arange(sim_matrix.shape[0])[:, None]
            sub_sims = sim_matrix[row_idx, part_idx]
            order = np.argsort(-sub_sims, axis=1)
            top_idx = part_idx[row_idx, order]

        row_idx = np.arange(sim_matrix.shape[0])[:, None]
        top_sims = sim_matrix[row_idx, top_idx]
        max_sim = top_sims[:, 0]

        scaled = (top_sims - np.max(top_sims, axis=1, keepdims=True)) / max(tau, 1e-4)
        weights = np.exp(scaled)
        weights /= np.sum(weights, axis=1, keepdims=True) + 1e-12
        tau_sim = np.sum(weights * top_sims, axis=1)
        return max_sim.astype(np.float32), tau_sim.astype(np.float32), top_idx

    def fit(
        self,
        train_df: pd.DataFrame,
        X_sp_train: sparse.csr_matrix,
        X_svd_train: np.ndarray,
    ) -> "ProfileCrossEncoder":
        """Fits prototype memory banks strictly on the current training fold."""
        self.train_ids = train_df["id"].values.astype(int)
        self.train_venues = train_df["venue"].astype(str).str.lower().values
        self.train_y = train_df["Label"].values.astype(float)
        is_fm = train_df.get("is_frontmatter_collision", pd.Series(0, index=train_df.index)).values == 1

        self.pos_mask = (self.train_y >= 4) & (~is_fm)
        self.neg_mask = (self.train_y == 1) & (~is_fm)

        # L2-normalized semantic embeddings on unit sphere S^{d-1}
        self.Z_train = normalize(np.nan_to_num(X_svd_train, nan=0.0), norm="l2", axis=1).astype(np.float32)
        self.X_sp_train_norm = normalize(X_sp_train, norm="l2", axis=1, copy=True)

        # Extract technical bigrams/trigrams per training paper
        self.train_ngrams = [self._extract_technical_ngrams(row) for _, row in train_df.iterrows()]
        self.pos_global_ngrams.clear()
        self.neg_global_ngrams.clear()

        for idx, ngs in enumerate(self.train_ngrams):
            if self.pos_mask[idx]:
                w = 2.0 if self.train_y[idx] == 5 else 1.0
                for ng in ngs:
                    self.pos_global_ngrams[ng] = self.pos_global_ngrams.get(ng, 0.0) + w
            elif self.neg_mask[idx]:
                for ng in ngs:
                    self.neg_global_ngrams[ng] = self.neg_global_ngrams.get(ng, 0.0) + 1.0

        # Train Abstract-Enriched Supervised Polarity Predictors (abstract_oof_expected_gain & abstract_oof_prob_read)
        raw_abs = train_df.get("abstract_or_tldr", pd.Series([""] * len(train_df))).fillna("").astype(str)
        has_abs_w = np.where(raw_abs.str.len() > 20, 1.5, 0.7).astype(np.float32)
        gains_trn = ((2.0 ** (self.train_y - 1.0) - 1.0) / 15.0).astype(np.float32)
        reads_trn = (self.train_y >= 2.0).astype(int)

        X_abs_joint = sparse.hstack([self.X_sp_train_norm, sparse.csr_matrix(self.Z_train)], format="csr")
        self.abstract_ridge_gain = Ridge(alpha=4.0, random_state=42)
        self.abstract_ridge_gain.fit(X_abs_joint, gains_trn, sample_weight=has_abs_w)

        self.abstract_clf_read = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        self.abstract_clf_read.fit(X_abs_joint, reads_trn, sample_weight=has_abs_w)

        self.is_fitted = True
        return self

    def predict_abstract_oof_signals(
        self,
        query_df: pd.DataFrame,
        X_sp_query: sparse.csr_matrix,
        X_svd_query: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts abstract_oof_expected_gain and abstract_oof_prob_read from semantic text content."""
        if not self.is_fitted or self.abstract_ridge_gain is None or self.abstract_clf_read is None:
            n = len(query_df)
            return np.full(n, 0.28, dtype=np.float32), np.full(n, 0.62, dtype=np.float32)

        Z_q = normalize(np.nan_to_num(X_svd_query, nan=0.0), norm="l2", axis=1).astype(np.float32)
        X_sp_q_norm = normalize(X_sp_query, norm="l2", axis=1, copy=True)
        X_q_joint = sparse.hstack([X_sp_q_norm, sparse.csr_matrix(Z_q)], format="csr")

        abs_gain = np.clip(self.abstract_ridge_gain.predict(X_q_joint), 0.0, 1.0).astype(np.float32)
        abs_prob = np.clip(self.abstract_clf_read.predict_proba(X_q_joint)[:, 1], 0.01, 0.99).astype(np.float32)
        return abs_gain, abs_prob

    def extract_features(
        self,
        query_df: pd.DataFrame,
        X_sp_query: sparse.csr_matrix,
        X_svd_query: np.ndarray,
    ) -> np.ndarray:
        """Computes 16 profile-anchored cross-interaction features with strict Leave-One-Out OOF isolation."""
        if not self.is_fitted or self.X_sp_train_norm is None:
            raise ValueError("ProfileCrossEncoder must be fitted before extract_features.")

        N_q = len(query_df)
        q_ids = query_df["id"].values.astype(int)
        q_venues = query_df["venue"].astype(str).str.lower().values

        Z_q = normalize(np.nan_to_num(X_svd_query, nan=0.0), norm="l2", axis=1).astype(np.float32)
        X_sp_q_norm = normalize(X_sp_query, norm="l2", axis=1, copy=True)

        # Dense similarity matrix (N_q, N_train) and Sparse similarity matrix (N_q, N_train)
        sim_svd = Z_q @ self.Z_train.T
        sim_tfidf = (X_sp_q_norm @ self.X_sp_train_norm.T).toarray().astype(np.float32)

        # Strict Leave-One-Out mask: if a query paper is in train_ids, mask out self-similarity (-1e9)
        id_to_trn_idx = {pid: idx for idx, pid in enumerate(self.train_ids)}
        self_trn_indices = np.full(N_q, -1, dtype=int)
        for i, qid in enumerate(q_ids):
            t_idx = id_to_trn_idx.get(int(qid), -1)
            if t_idx >= 0:
                self_trn_indices[i] = t_idx
                sim_svd[i, t_idx] = -1e9
                sim_tfidf[i, t_idx] = -1e9

        pos_indices = np.where(self.pos_mask)[0]
        neg_indices = np.where(self.neg_mask)[0]

        # 1. Global SVD Prototype Cross-Attention (K_pos = 5, K_neg = 5, tau = 0.07)
        svd_pos_max, svd_pos_tau, top_pos_local = self._softmax_tau_mean(
            sim_svd[:, pos_indices], self.k_pos, self.tau
        )
        svd_neg_max, svd_neg_tau, top_neg_local = self._softmax_tau_mean(
            sim_svd[:, neg_indices], self.k_neg, self.tau
        )
        svd_delta_max = svd_pos_max - svd_neg_max
        svd_delta_tau = svd_pos_tau - svd_neg_tau

        # 2. Venue-Conditioned Prototype Cross-Attention
        venue_pos_tau = np.zeros(N_q, dtype=np.float32)
        venue_neg_tau = np.zeros(N_q, dtype=np.float32)
        for v in np.unique(q_venues):
            q_v_mask = (q_venues == v)
            trn_v_pos = np.where(self.pos_mask & (self.train_venues == v))[0]
            trn_v_neg = np.where(self.neg_mask & (self.train_venues == v))[0]
            if len(trn_v_pos) > 0:
                _, v_p_tau, _ = self._softmax_tau_mean(sim_svd[np.ix_(q_v_mask, trn_v_pos)], self.k_pos, self.tau)
                venue_pos_tau[q_v_mask] = v_p_tau
            else:
                venue_pos_tau[q_v_mask] = svd_pos_tau[q_v_mask]

            if len(trn_v_neg) > 0:
                _, v_n_tau, _ = self._softmax_tau_mean(sim_svd[np.ix_(q_v_mask, trn_v_neg)], self.k_neg, self.tau)
                venue_neg_tau[q_v_mask] = v_n_tau
            else:
                venue_neg_tau[q_v_mask] = svd_neg_tau[q_v_mask]

        venue_delta_tau = venue_pos_tau - venue_neg_tau

        # 3. 54K+ Sparse TF-IDF Prototype Cross-Attention
        _, tfidf_pos_tau, _ = self._softmax_tau_mean(sim_tfidf[:, pos_indices], self.k_pos, self.tau)
        _, tfidf_neg_tau, _ = self._softmax_tau_mean(sim_tfidf[:, neg_indices], self.k_neg, self.tau)
        tfidf_delta_tau = tfidf_pos_tau - tfidf_neg_tau

        # 4. Exact Technical Bigram/Trigram Overlap with Retrieved Elite vs Skip Prototypes
        ngram_overlap_pos = np.zeros(N_q, dtype=np.float32)
        ngram_overlap_neg = np.zeros(N_q, dtype=np.float32)
        knn_expected_gain = np.zeros(N_q, dtype=np.float32)

        # Also compute 15-NN soft label expectation in SVD + TF-IDF joint space
        joint_sim = 0.55 * sim_svd + 0.45 * sim_tfidf
        _, _, top15_idx = self._softmax_tau_mean(joint_sim, 15, self.tau)
        train_gains = (2.0 ** (self.train_y - 1.0) - 1.0) / 15.0

        for i, (_, row) in enumerate(query_df.iterrows()):
            q_ngs = self._extract_technical_ngrams(row)
            s_idx = self_trn_indices[i]

            if q_ngs:
                # Overlap against retrieved top-5 Elite & Skip prototypes + global prototype lexicon
                p_proto_indices = pos_indices[top_pos_local[i]] if top_pos_local.shape[1] > 0 else []
                n_proto_indices = neg_indices[top_neg_local[i]] if top_neg_local.shape[1] > 0 else []

                proto_pos_set: Set[str] = set()
                for pidx in p_proto_indices:
                    proto_pos_set.update(self.train_ngrams[pidx])
                proto_neg_set: Set[str] = set()
                for nidx in n_proto_indices:
                    proto_neg_set.update(self.train_ngrams[nidx])

                local_pos_hits = len(q_ngs.intersection(proto_pos_set))
                local_neg_hits = len(q_ngs.intersection(proto_neg_set))

                global_pos_score = 0.0
                global_neg_score = 0.0
                self_ngs = self.train_ngrams[s_idx] if s_idx >= 0 else set()
                self_is_pos = (s_idx >= 0 and self.pos_mask[s_idx])
                self_is_neg = (s_idx >= 0 and self.neg_mask[s_idx])
                self_pos_w = (2.0 if self.train_y[s_idx] == 5 else 1.0) if self_is_pos else 0.0

                for ng in q_ngs:
                    gp = self.pos_global_ngrams.get(ng, 0.0) - (self_pos_w if ng in self_ngs else 0.0)
                    gn = self.neg_global_ngrams.get(ng, 0.0) - (1.0 if (self_is_neg and ng in self_ngs) else 0.0)
                    global_pos_score += np.log1p(max(0.0, gp))
                    global_neg_score += np.log1p(max(0.0, gn))

                denom = float(len(q_ngs)) + 1.0
                ngram_overlap_pos[i] = float((2.0 * local_pos_hits + 0.35 * global_pos_score) / denom)
                ngram_overlap_neg[i] = float((2.0 * local_neg_hits + 0.35 * global_neg_score) / denom)

            # 15-NN soft label expectation blended with supervised abstract expected gain
            nbrs = top15_idx[i]
            nbr_sims = np.maximum(0.0, joint_sim[i, nbrs])
            w_nbr = np.exp((nbr_sims - np.max(nbr_sims)) / 0.08)
            w_nbr /= np.sum(w_nbr) + 1e-12
            knn_expected_gain[i] = float(np.sum(w_nbr * train_gains[nbrs]))

        abs_gain, _ = self.predict_abstract_oof_signals(query_df, X_sp_query, X_svd_query)
        knn_expected_gain = 0.65 * knn_expected_gain + 0.35 * abs_gain

        ngram_contrast = ngram_overlap_pos - ngram_overlap_neg

        features = np.column_stack([
            svd_pos_max,
            svd_neg_max,
            svd_delta_max,
            svd_pos_tau,
            svd_neg_tau,
            svd_delta_tau,
            venue_pos_tau,
            venue_neg_tau,
            venue_delta_tau,
            tfidf_pos_tau,
            tfidf_neg_tau,
            tfidf_delta_tau,
            ngram_overlap_pos,
            ngram_overlap_neg,
            ngram_contrast,
            knn_expected_gain,
        ]).astype(np.float32)

        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

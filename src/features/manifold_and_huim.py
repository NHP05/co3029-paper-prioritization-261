"""Manifold and High-Utility Itemset Mining (HUIM) for Method2:
1. Spherical von Mises-Fisher Mixture Clustering (vMF-EM) on Unit Sphere
2. Bipartite Spectral Co-Clustering (Paper - Term / DOI)
3. High-Utility Itemset Mining (HUIM) with Exponential Label Utility
4. KLIEP Covariate Shift Density Ratio Estimator
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class SphericalVMFMixture:
    """
    Spherical von Mises-Fisher (vMF) Mixture on the unit sphere S^{d-1}.
    Fits cluster centers mu_k on L2-normalized vectors and estimates concentrations kappa_k.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        kappa_init: float = 12.0,
        max_iter: int = 25,
        tol: float = 1e-4,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.kappa_init = kappa_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centers_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.kappas_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "SphericalVMFMixture":
        rng = np.random.RandomState(self.random_state)
        n_samples, d = X.shape
        
        # Ensure exact unit norm
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X_norm = X / norms

        k = min(self.n_clusters, n_samples)
        self.n_clusters = k
        init_indices = rng.choice(n_samples, size=k, replace=False)
        self.centers_ = X_norm[init_indices].copy()
        self.weights_ = np.full(k, 1.0 / k, dtype=np.float64)
        self.kappas_ = np.full(k, self.kappa_init, dtype=np.float64)

        for _ in range(self.max_iter):
            # E-step: compute log responsibilities
            # log p(x | mu_k, kappa_k) = kappa_k * (x . mu_k) + log C_d(kappa_k)
            # For moderate kappa, log C_d(kappa) ~ const + (d/2 - 1)*log(kappa) - kappa
            log_c_d = (d / 2.0 - 1.0) * np.log(np.maximum(self.kappas_, 1e-6)) - self.kappas_
            cos_sims = X_norm @ self.centers_.T  # (n_samples, k)
            log_probs = cos_sims * self.kappas_ + log_c_d + np.log(np.maximum(self.weights_, 1e-9))
            
            log_norm = logsumexp(log_probs, axis=1, keepdims=True)
            gamma = np.exp(log_probs - log_norm)  # responsibilities (n_samples, k)

            # M-step: update weights, centers, kappas
            n_k = gamma.sum(axis=0) + 1e-9
            self.weights_ = n_k / n_samples
            
            r_k = gamma.T @ X_norm  # (k, d)
            r_norm = np.linalg.norm(r_k, axis=1, keepdims=True)
            r_norm_safe = np.maximum(r_norm, 1e-9)
            
            new_centers = r_k / r_norm_safe
            r_bar = (r_norm.squeeze() / n_k)  # mean resultant length in [0, 1]
            r_bar = np.clip(r_bar, 0.01, 0.98)
            
            # Banerjee et al. approximation for kappa: kappa ~ (r_bar * d - r_bar^3) / (1 - r_bar^2)
            new_kappas = (r_bar * d - r_bar**3) / (1.0 - r_bar**2 + 1e-6)
            new_kappas = np.clip(new_kappas, 1.0, 50.0)

            diff = np.max(np.abs(self.centers_ - new_centers))
            self.centers_ = new_centers
            self.kappas_ = new_kappas
            if diff < self.tol:
                break

        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Compute mixture log likelihood for each sample."""
        if self.centers_ is None or self.weights_ is None or self.kappas_ is None:
            raise ValueError("Model is not fitted yet.")
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X_norm = X / norms
        d = X.shape[1]

        log_c_d = (d / 2.0 - 1.0) * np.log(np.maximum(self.kappas_, 1e-6)) - self.kappas_
        cos_sims = X_norm @ self.centers_.T
        log_probs = cos_sims * self.kappas_ + log_c_d + np.log(np.maximum(self.weights_, 1e-9))
        return logsumexp(log_probs, axis=1)

    def compute_cosine_features(self, X: np.ndarray) -> np.ndarray:
        """Return cosine similarities to all cluster centers."""
        if self.centers_ is None:
            raise ValueError("Model is not fitted yet.")
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X_norm = X / norms
        return X_norm @ self.centers_.T


class BipartiteSpectralCoClustering:
    """
    Bipartite Spectral Co-Clustering on Paper-Term/Entity Bipartite Matrix.
    Uses normalized Laplacian / singular vectors D_r^{-1/2} A D_c^{-1/2} = U Sigma V^T.
    """

    def __init__(self, n_components: int = 16, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.svd_: TruncatedSVD | None = None
        self.vectorizer_: TfidfVectorizer | None = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2500,
            sublinear_tf=True,
            min_df=2,
        )
        A = self.vectorizer_.fit_transform(texts)
        self.svd_ = TruncatedSVD(
            n_components=self.n_components,
            random_state=self.random_state,
        )
        U = self.svd_.fit_transform(A)
        # Normalize rows to unit length for spectral manifold coordinates
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (U / norms).astype(np.float32)

    def transform(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer_ is None or self.svd_ is None:
            raise ValueError("Model not fitted.")
        A = self.vectorizer_.transform(texts)
        U = self.svd_.transform(A)
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (U / norms).astype(np.float32)


class HighUtilityItemsetMiner:
    """
    High-Utility Itemset Mining (HUIM) with Exponential Label Utility:
        Positive utility: u+(y) = 2^(y-1) - 1 in {0, 1, 3, 7, 15}
        Negative utility: u-(y) = 8 * I(y == 1)
    Calculates positive utility match, negative utility penalty, and Contrastive Utility Ratio.
    """

    def __init__(self, min_utility: float = 3.0):
        self.min_utility = min_utility
        self.item_pos_utilities_: dict[str, float] = {}
        self.item_neg_utilities_: dict[str, float] = {}

    def fit(self, transactions: list[list[str]], labels: np.ndarray) -> "HighUtilityItemsetMiner":
        pos_u = np.power(2.0, labels - 1.0) - 1.0
        neg_u = np.where(labels == 1, 8.0, 0.0)

        item_pos_totals: dict[str, float] = {}
        item_neg_totals: dict[str, float] = {}
        item_counts: dict[str, int] = {}

        for tx, pu, nu in zip(transactions, pos_u, neg_u):
            unique_items = set(tx)
            for item in unique_items:
                item_pos_totals[item] = item_pos_totals.get(item, 0.0) + float(pu)
                item_neg_totals[item] = item_neg_totals.get(item, 0.0) + float(nu)
                item_counts[item] = item_counts.get(item, 0) + 1

        # Keep items with significant utility or frequency
        for item, count in item_counts.items():
            if count >= 2:
                self.item_pos_utilities_[item] = item_pos_totals[item] / count
                self.item_neg_utilities_[item] = item_neg_totals[item] / count

        return self

    def transform(self, transactions: list[list[str]]) -> np.ndarray:
        """
        Returns feature matrix: [pos_utility_sum, neg_utility_sum, contrastive_utility_ratio, top_utility_max].
        """
        feats = np.zeros((len(transactions), 4), dtype=np.float32)
        for i, tx in enumerate(transactions):
            pos_scores = [self.item_pos_utilities_.get(it, 0.0) for it in tx]
            neg_scores = [self.item_neg_utilities_.get(it, 0.0) for it in tx]

            pos_sum = sum(pos_scores)
            neg_sum = sum(neg_scores)
            cur = (pos_sum + 1.0) / (neg_sum + 1.0)
            max_pos = max(pos_scores) if pos_scores else 0.0

            feats[i, 0] = pos_sum
            feats[i, 1] = neg_sum
            feats[i, 2] = cur
            feats[i, 3] = max_pos
        return feats


class KLIEPDensityRatioEstimator:
    """
    Kullback-Leibler Importance Estimation Procedure (KLIEP) for Covariate Shift Adaptation.
    Estimates w(x) = p_test(x) / p_train(x) on conference-invariant semantic representation.
    """

    def __init__(self, n_centers: int = 50, w_min: float = 0.15, w_max: float = 1.80, random_state: int = 42):
        self.n_centers = n_centers
        self.w_min = w_min
        self.w_max = w_max
        self.random_state = random_state
        self.centers_: np.ndarray | None = None
        self.sigma_: float = 1.0
        self.alpha_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, X_test: np.ndarray) -> "KLIEPDensityRatioEstimator":
        rng = np.random.RandomState(self.random_state)
        n_test = len(X_test)
        c_idx = rng.choice(n_test, size=min(self.n_centers, n_test), replace=False)
        self.centers_ = X_test[c_idx].copy()

        # Median heuristic for RBF bandwidth
        dists = np.linalg.norm(self.centers_[:, None, :] - self.centers_[None, :, :], axis=-1)
        med_dist = float(np.median(dists[dists > 0]))
        self.sigma_ = max(med_dist, 0.5)

        # Compute kernel matrices
        # K_train: (n_train, n_centers)
        dist_train = np.linalg.norm(X_train[:, None, :] - self.centers_[None, :, :], axis=-1)
        K_train = np.exp(-0.5 * (dist_train / self.sigma_) ** 2)

        # K_test: (n_test, n_centers)
        dist_test = np.linalg.norm(X_test[:, None, :] - self.centers_[None, :, :], axis=-1)
        K_test = np.exp(-0.5 * (dist_test / self.sigma_) ** 2)

        # Gradient descent optimization for KLIEP objective
        b = K_test.mean(axis=0)  # constraint E_test[w(x)] = 1 => b^T alpha = 1
        alpha = np.ones(len(self.centers_), dtype=np.float64) / len(self.centers_)

        lr = 0.01
        for _ in range(100):
            # Gradient: E_test[ K_test / (K_test @ alpha) ] - K_train_mean
            denom = K_test @ alpha
            denom = np.maximum(denom, 1e-9)
            grad = (K_test / denom[:, None]).mean(axis=0) - K_train.mean(axis=0)

            alpha = alpha + lr * grad
            alpha = np.maximum(alpha, 0.0)
            # Project onto b^T alpha = 1
            dot = np.dot(b, alpha)
            if dot > 0:
                alpha = alpha / dot

        self.alpha_ = alpha
        return self

    def predict_weights(self, X: np.ndarray) -> np.ndarray:
        if self.centers_ is None or self.alpha_ is None:
            return np.ones(len(X), dtype=np.float32)
        dists = np.linalg.norm(X[:, None, :] - self.centers_[None, :, :], axis=-1)
        K = np.exp(-0.5 * (dists / self.sigma_) ** 2)
        w = K @ self.alpha_
        w_clipped = np.clip(w, self.w_min, self.w_max).astype(np.float32)
        # Normalize so mean is 1.0
        return w_clipped / (np.mean(w_clipped) + 1e-8)

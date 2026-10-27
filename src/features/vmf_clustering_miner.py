"""Mixture of von Mises-Fisher (movMF) spherical clustering miner."""

from __future__ import annotations
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class VonMisesFisherClustering:
    """EM algorithm for Mixture of von Mises-Fisher distributions on S^{d-1}."""

    def __init__(self, n_clusters: int = 16, max_iter: int = 40, tol: float = 1e-4) -> None:
        self.K = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.centers: np.ndarray | None = None  # (K, d)
        self.kappas: np.ndarray | None = None   # (K,)
        self.weights: np.ndarray | None = None  # (K,)
        self.cluster_gains: np.ndarray | None = None  # (K,)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "VonMisesFisherClustering":
        """Fits movMF model using Expectation-Maximization on L2-normalized vectors."""
        N, d = X.shape
        K = self.K

        # Initialize centers using spherical k-means++ style initialization
        rng = np.random.RandomState(42)
        center_indices = [rng.randint(N)]
        for _ in range(1, K):
            # Compute max cosine similarity to existing centers
            cur_centers = X[center_indices]
            sims = np.dot(X, cur_centers.T)
            max_sim = np.max(sims, axis=1)
            dist = 1.0 - max_sim
            dist = np.maximum(dist, 0.0)
            probs = dist / (np.sum(dist) + 1e-12)
            next_idx = rng.choice(N, p=probs)
            center_indices.append(next_idx)

        self.centers = X[center_indices].copy()  # (K, d)
        self.kappas = np.full(K, 5.0, dtype=np.float32)
        self.weights = np.full(K, 1.0 / K, dtype=np.float32)

        prev_ll = -np.inf

        for it in range(self.max_iter):
            # E-step: compute log responsibilities
            # log p(x_i | c_k) = kappa_k * (x_i . mu_k) + log_C_d(kappa_k) + log(weight_k)
            # Simplified C_d log approximation: (d/2 - 1)*log(kappa) - (d/2)*log(2*pi)
            dot_prods = np.dot(X, self.centers.T)  # (N, K)
            log_resp = dot_prods * self.kappas + np.log(self.weights + 1e-12)
            log_denom = logsumexp(log_resp, axis=1, keepdims=True)
            gamma = np.exp(log_resp - log_denom)  # (N, K)

            # M-step: update weights, centers, kappas
            N_k = np.sum(gamma, axis=0) + 1e-8  # (K,)
            self.weights = N_k / N

            # Weighted sum of vectors
            R_k_vec = np.dot(gamma.T, X)  # (K, d)
            R_k_norm = np.linalg.norm(R_k_vec, axis=1, keepdims=True) + 1e-8
            self.centers = R_k_vec / R_k_norm

            # Update concentration parameter kappa via Banerjee et al. approximation
            r_bar = (R_k_norm.squeeze() / N_k).clip(0.01, 0.99)
            self.kappas = (r_bar * (d - r_bar**2) / (1.0 - r_bar**2)).astype(np.float32)
            self.kappas = np.clip(self.kappas, 1.0, 50.0)

            cur_ll = np.sum(log_denom)
            if np.abs(cur_ll - prev_ll) < self.tol:
                break
            prev_ll = cur_ll

        # Compute cluster expected gains if labels are provided
        if y is not None:
            g = (y - 1.0) / 4.0
            gamma = self.predict_proba(X)
            N_k = np.sum(gamma, axis=0) + 1e-8
            self.cluster_gains = (np.dot(gamma.T, g) / N_k).astype(np.float32)
        else:
            self.cluster_gains = np.full(K, 0.5, dtype=np.float32)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Computes soft cluster posterior membership gamma_ik."""
        if self.centers is None or self.kappas is None or self.weights is None:
            raise ValueError("Model is not fitted.")
        dot_prods = np.dot(X, self.centers.T)
        log_resp = dot_prods * self.kappas + np.log(self.weights + 1e-12)
        log_denom = logsumexp(log_resp, axis=1, keepdims=True)
        return np.exp(log_resp - log_denom)

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """Extracts cluster posterior features: expected gain, entropy, elite vs reject diff."""
        gamma = self.predict_proba(X)  # (N, K)

        # 1. Expected gain
        exp_gain = np.dot(gamma, self.cluster_gains)  # (N,)

        # 2. Shannon entropy
        entropy = -np.sum(gamma * np.log(gamma + 1e-12), axis=1)  # (N,)

        # 3. Max cluster prob
        max_prob = np.max(gamma, axis=1)

        # 4. Elite cluster affinity vs reject cluster affinity
        elite_mask = self.cluster_gains >= 0.75
        reject_mask = self.cluster_gains <= 0.25
        elite_prob = np.sum(gamma[:, elite_mask], axis=1) if np.any(elite_mask) else max_prob
        reject_prob = np.sum(gamma[:, reject_mask], axis=1) if np.any(reject_mask) else (1.0 - max_prob)

        elite_reject_diff = elite_prob - reject_prob

        features = np.column_stack([
            exp_gain,
            entropy,
            max_prob,
            elite_prob,
            reject_prob,
            elite_reject_diff,
            gamma,  # full membership vector
        ])
        return features.astype(np.float32)

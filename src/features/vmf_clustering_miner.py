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
        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        N, d = X_norm.shape
        K = self.K

        # Initialize centers using spherical k-means++ style initialization
        rng = np.random.RandomState(42)
        center_indices = [rng.randint(N)]
        for _ in range(1, K):
            cur_centers = X_norm[center_indices]
            sims = np.dot(X_norm, cur_centers.T)
            max_sim = np.max(sims, axis=1)
            dist = np.maximum(0.0, 1.0 - max_sim)
            sum_dist = float(np.sum(dist))
            if sum_dist <= 1e-12:
                probs = np.full(N, 1.0 / N, dtype=np.float64)
            else:
                probs = (dist / sum_dist).astype(np.float64)
                probs = probs / np.sum(probs)
            next_idx = rng.choice(N, p=probs)
            center_indices.append(next_idx)

        self.centers = X_norm[center_indices].copy()  # (K, d)
        self.kappas = np.full(K, 5.0, dtype=np.float32)
        self.weights = np.full(K, 1.0 / K, dtype=np.float32)

        prev_ll = -np.inf

        for it in range(self.max_iter):
            dot_prods = np.dot(X_norm, self.centers.T)  # (N, K)
            log_resp = dot_prods * self.kappas + np.log(self.weights + 1e-12)
            log_denom = logsumexp(log_resp, axis=1, keepdims=True)
            gamma = np.exp(log_resp - log_denom)  # (N, K)

            # M-step: update weights, centers, kappas
            N_k = np.sum(gamma, axis=0) + 1e-12
            self.weights = (N_k / N).astype(np.float32)

            # Centers: weighted average normalized to unit length
            weighted_sums = np.dot(gamma.T, X_norm)  # (K, d)
            norms = np.linalg.norm(weighted_sums, axis=1, keepdims=True) + 1e-12
            self.centers = (weighted_sums / norms).astype(np.float32)

            r_bar = (norms.squeeze() / N_k).astype(np.float32)
            r_bar = np.clip(r_bar, 1e-4, 0.99)
            self.kappas = np.clip((r_bar * d - (r_bar ** 3)) / (1.0 - (r_bar ** 2)), 1.0, 50.0).astype(np.float32)

            cur_ll = float(np.sum(log_denom))
            if abs(cur_ll - prev_ll) < self.tol:
                break
            prev_ll = cur_ll

        if y is not None:
            dot_prods = np.dot(X_norm, self.centers.T)
            log_resp = dot_prods * self.kappas + np.log(self.weights + 1e-12)
            gamma = np.exp(log_resp - logsumexp(log_resp, axis=1, keepdims=True))

            gains = (y - 1.0) / 4.0
            cluster_sums = np.dot(gamma.T, gains)
            cluster_counts = np.sum(gamma, axis=0) + 1e-12
            self.cluster_gains = (cluster_sums / cluster_counts).astype(np.float32)
        else:
            self.cluster_gains = np.full(K, 0.5, dtype=np.float32)

        return self

    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """Extracts cluster posterior memberships and expected cluster gain features."""
        if self.centers is None:
            raise ValueError("VonMisesFisherClustering is not fitted.")

        X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        dot_prods = np.dot(X_norm, self.centers.T)
        log_resp = dot_prods * self.kappas + np.log(self.weights + 1e-12)
        gamma = np.exp(log_resp - logsumexp(log_resp, axis=1, keepdims=True))

        expected_gain = np.dot(gamma, self.cluster_gains[:, None])
        features = np.column_stack([gamma, expected_gain]).astype(np.float32)
        return features

"""Mandatory Foundational Method: Multi-Scale Polarity Prototype K-Means, Gaussian Mixture Models (GMM), & Semantic Cosine k-NN Miner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
import torch

from src.utils.system_env import detect_hardware, load_all_configs


class ClusteringMiner:
    """
    Multi-Scale Polarity Prototype Clustering & GMM Miner:
    - Coarse Polarity Prototypes: K_core = 6 on (y >= 4) and K_neg = 4 on (y == 1).
    - Fine Polarity Prototypes: K_core_fine = 12 on (y >= 4) and K_neg_fine = 8 on (y == 1).
    - Gaussian Mixture Model (GMM) soft posterior probabilities P(c_k | e_i) and Shannon Entropy.
    - Multi-scale Cosine k-NN neighborhood statistics on the L2-normalized unit sphere (k in {5, 8, 15, 20, 35}).
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        clust_cfg = self.config.get("clustering", {})
        self.high_label_threshold: int = int(clust_cfg.get("high_label_threshold", 4))
        self.low_label_value: int = int(clust_cfg.get("low_label_value", 1))
        self.n_clusters_high: int = int(clust_cfg.get("n_clusters_high", 6))
        self.n_clusters_high_fine: int = int(clust_cfg.get("n_clusters_high_fine", 12))
        self.n_clusters_low: int = int(clust_cfg.get("n_clusters_low", 4))
        self.n_clusters_low_fine: int = int(clust_cfg.get("n_clusters_low_fine", 8))
        self.n_clusters_all: int = int(clust_cfg.get("n_clusters_all", 12))
        self.gmm_components: int = int(clust_cfg.get("gmm_components", 6))
        self.knn_neighbors: list[int] = list(
            clust_cfg.get("knn_neighbors", [5, 8, 15, 20, 35])
        )
        self.random_state: int = int(clust_cfg.get("random_state", 42))
        self.max_iter: int = int(clust_cfg.get("max_iter", 300))
        self.device: str = detect_hardware()["device"]

        self.core_centroids_: np.ndarray | None = None
        self.core_fine_centroids_: np.ndarray | None = None
        self.neg_centroids_: np.ndarray | None = None
        self.neg_fine_centroids_: np.ndarray | None = None
        self.all_kmeans_: KMeans | None = None
        self.cluster_pos_rate_: np.ndarray | None = None
        self.cluster_core_rate_: np.ndarray | None = None
        self.cluster_mean_label_: np.ndarray | None = None

        self.gmm_: GaussianMixture | None = None
        self.gmm_dim_: int = 16
        self.gmm_pos_rate_: np.ndarray | None = None
        self.gmm_core_rate_: np.ndarray | None = None
        self.gmm_mean_label_: np.ndarray | None = None

        self.ref_embs_: np.ndarray | None = None
        self.ref_labels_: np.ndarray | None = None
        self.global_pos_prior_: float = 0.638
        self.global_core_prior_: float = 0.256
        self.global_mean_prior_: float = 2.44

    def _cosine_matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Compute matrix multiplication A @ B.T using CUDA tensor cores when available."""
        if self.device == "cuda" and torch.cuda.is_available() and len(A) * len(B) > 50000:
            with torch.no_grad():
                tA = torch.from_numpy(A).to(self.device)
                tB = torch.from_numpy(B).to(self.device)
                res = torch.mm(tA, tB.t()).cpu().numpy()
                del tA, tB
                return res
        return A @ B.T

    def fit(self, embeddings: np.ndarray, labels: np.ndarray) -> "ClusteringMiner":
        """Fit Multi-Scale Spherical K-Means Polarity Prototypes, global clusters, and GMM."""
        embs_norm = normalize(embeddings, norm="l2").astype(np.float32)
        y = np.asarray(labels, dtype=np.float32)

        self.ref_embs_ = embs_norm
        self.ref_labels_ = y
        self.global_pos_prior_ = float(np.mean(y >= 2))
        self.global_core_prior_ = float(np.mean(y >= self.high_label_threshold))
        self.global_mean_prior_ = float(np.mean(y))

        # 1. Core positive prototypes (y >= 4): Coarse K1=6 & Fine K1_fine=12
        core_mask = y >= self.high_label_threshold
        core_embs = (
            embs_norm[core_mask]
            if int(np.sum(core_mask)) >= self.n_clusters_high
            else embs_norm
        )
        k_high = min(self.n_clusters_high, len(core_embs))
        km_high = KMeans(
            n_clusters=k_high,
            random_state=self.random_state,
            n_init=10,
            max_iter=self.max_iter,
        )
        km_high.fit(core_embs)
        self.core_centroids_ = normalize(km_high.cluster_centers_, norm="l2").astype(
            np.float32
        )

        k_high_fine = min(self.n_clusters_high_fine, len(core_embs))
        km_high_fine = KMeans(
            n_clusters=k_high_fine,
            random_state=self.random_state + 11,
            n_init=10,
            max_iter=self.max_iter,
        )
        km_high_fine.fit(core_embs)
        self.core_fine_centroids_ = normalize(
            km_high_fine.cluster_centers_, norm="l2"
        ).astype(np.float32)

        # 2. Rejected negative prototypes (y == 1): Coarse K2=4 & Fine K2_fine=8
        neg_mask = y == self.low_label_value
        neg_embs = (
            embs_norm[neg_mask]
            if int(np.sum(neg_mask)) >= self.n_clusters_low
            else embs_norm
        )
        k_low = min(self.n_clusters_low, len(neg_embs))
        km_low = KMeans(
            n_clusters=k_low,
            random_state=self.random_state,
            n_init=10,
            max_iter=self.max_iter,
        )
        km_low.fit(neg_embs)
        self.neg_centroids_ = normalize(km_low.cluster_centers_, norm="l2").astype(
            np.float32
        )

        k_low_fine = min(self.n_clusters_low_fine, len(neg_embs))
        km_low_fine = KMeans(
            n_clusters=k_low_fine,
            random_state=self.random_state + 19,
            n_init=10,
            max_iter=self.max_iter,
        )
        km_low_fine.fit(neg_embs)
        self.neg_fine_centroids_ = normalize(
            km_low_fine.cluster_centers_, norm="l2"
        ).astype(np.float32)

        # 3. Global topic clusters across all papers
        k_all = min(self.n_clusters_all, len(embs_norm))
        self.all_kmeans_ = KMeans(
            n_clusters=k_all,
            random_state=self.random_state,
            n_init=10,
            max_iter=self.max_iter,
        )
        cluster_ids = self.all_kmeans_.fit_predict(embs_norm)
        self.cluster_pos_rate_ = np.full(k_all, self.global_pos_prior_, dtype=np.float32)
        self.cluster_core_rate_ = np.full(k_all, self.global_core_prior_, dtype=np.float32)
        self.cluster_mean_label_ = np.full(k_all, self.global_mean_prior_, dtype=np.float32)
        smoothing = 8.0
        for c in range(k_all):
            m = cluster_ids == c
            cnt = float(np.sum(m))
            if cnt > 0:
                pos_sum = float(np.sum(y[m] >= 2))
                core_sum = float(np.sum(y[m] >= self.high_label_threshold))
                lbl_sum = float(np.sum(y[m]))
                self.cluster_pos_rate_[c] = (
                    pos_sum + smoothing * self.global_pos_prior_
                ) / (cnt + smoothing)
                self.cluster_core_rate_[c] = (
                    core_sum + smoothing * self.global_core_prior_
                ) / (cnt + smoothing)
                self.cluster_mean_label_[c] = (
                    lbl_sum + smoothing * self.global_mean_prior_
                ) / (cnt + smoothing)

        # 4. Gaussian Mixture Model (GMM) soft clustering on compact semantic subspace
        self.gmm_dim_ = min(24, embs_norm.shape[1])
        k_gmm = min(self.gmm_components, max(2, len(embs_norm) // 10))
        self.gmm_ = GaussianMixture(
            n_components=k_gmm,
            covariance_type="diag",
            reg_covar=1e-3,
            random_state=self.random_state,
            max_iter=150,
        )
        X_gmm = embs_norm[:, : self.gmm_dim_]
        self.gmm_.fit(X_gmm)
        resp = self.gmm_.predict_proba(X_gmm).astype(np.float32)  # (N, K_gmm)

        y_pos_vec = (y >= 2.0).astype(np.float32)
        y_core_vec = (y >= self.high_label_threshold).astype(np.float32)
        resp_sum = resp.sum(axis=0) + smoothing
        self.gmm_pos_rate_ = (
            (resp.T @ y_pos_vec + smoothing * self.global_pos_prior_) / resp_sum
        ).astype(np.float32)
        self.gmm_core_rate_ = (
            (resp.T @ y_core_vec + smoothing * self.global_core_prior_) / resp_sum
        ).astype(np.float32)
        self.gmm_mean_label_ = (
            (resp.T @ y + smoothing * self.global_mean_prior_) / resp_sum
        ).astype(np.float32)

        return self

    def transform(self, embeddings: np.ndarray) -> pd.DataFrame:
        """Compute Multi-Scale Polarity Prototype similarities, GMM soft posteriors & entropy, and Cosine k-NN."""
        if (
            self.core_centroids_ is None
            or self.core_fine_centroids_ is None
            or self.neg_centroids_ is None
            or self.neg_fine_centroids_ is None
            or self.all_kmeans_ is None
            or self.gmm_ is None
            or self.ref_embs_ is None
            or self.ref_labels_ is None
        ):
            raise RuntimeError("ClusteringMiner must be fitted before transform.")

        embs_norm = normalize(embeddings, norm="l2").astype(np.float32)

        # Coarse Cosine similarities (K1=6, K2=4)
        sim_core = self._cosine_matmul(embs_norm, self.core_centroids_)
        sim_neg = self._cosine_matmul(embs_norm, self.neg_centroids_)

        sorted_core = np.sort(sim_core, axis=1)
        max_sim_core = sorted_core[:, -1]
        top2_sim_core = (
            sorted_core[:, -2:].mean(axis=1)
            if sim_core.shape[1] >= 2
            else max_sim_core
        )
        mean_sim_core = sim_core.mean(axis=1)
        std_sim_core = sim_core.std(axis=1)
        min_dist_core = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * max_sim_core))

        sorted_neg = np.sort(sim_neg, axis=1)
        max_sim_neg = sorted_neg[:, -1]
        mean_sim_neg = sim_neg.mean(axis=1)

        delta_sim = (max_sim_core - max_sim_neg).astype(np.float32)
        mean_delta_sim = (mean_sim_core - mean_sim_neg).astype(np.float32)

        # Fine-scale Cosine similarities (K1_fine=12, K2_fine=8)
        sim_core_fine = self._cosine_matmul(embs_norm, self.core_fine_centroids_)
        sim_neg_fine = self._cosine_matmul(embs_norm, self.neg_fine_centroids_)
        max_sim_core_fine = sim_core_fine.max(axis=1).astype(np.float32)
        max_sim_neg_fine = sim_neg_fine.max(axis=1).astype(np.float32)
        delta_sim_fine = (max_sim_core_fine - max_sim_neg_fine).astype(np.float32)

        cluster_ids = self.all_kmeans_.predict(embs_norm)
        assert (
            self.cluster_pos_rate_ is not None
            and self.cluster_core_rate_ is not None
            and self.cluster_mean_label_ is not None
            and self.gmm_pos_rate_ is not None
            and self.gmm_core_rate_ is not None
            and self.gmm_mean_label_ is not None
        )

        # GMM soft posteriors and Shannon Entropy
        X_gmm = embs_norm[:, : self.gmm_dim_]
        gmm_probs = self.gmm_.predict_proba(X_gmm).astype(np.float32)
        gmm_exp_pos = (gmm_probs @ self.gmm_pos_rate_).astype(np.float32)
        gmm_exp_core = (gmm_probs @ self.gmm_core_rate_).astype(np.float32)
        gmm_exp_lbl = (gmm_probs @ self.gmm_mean_label_).astype(np.float32)
        gmm_entropy = (
            -np.sum(gmm_probs * np.log(np.clip(gmm_probs, 1e-8, 1.0)), axis=1)
        ).astype(np.float32)

        # Semantic Cosine k-NN against reference fold embeddings
        sim_ref = self._cosine_matmul(embs_norm, self.ref_embs_)
        sim_ref = np.where(sim_ref > 0.9999, -1.0, sim_ref)

        ref_y = self.ref_labels_
        ref_pos = (ref_y >= 2.0).astype(np.float32)
        ref_core = (ref_y >= float(self.high_label_threshold)).astype(np.float32)

        features: dict[str, np.ndarray] = {
            "sim_to_core_cluster": max_sim_core.astype(np.float32),
            "top2_sim_to_core_cluster": top2_sim_core.astype(np.float32),
            "mean_sim_to_core_cluster": mean_sim_core.astype(np.float32),
            "std_sim_to_core_cluster": std_sim_core.astype(np.float32),
            "min_dist_to_core_cluster": min_dist_core.astype(np.float32),
            "max_sim_to_neg_cluster": max_sim_neg.astype(np.float32),
            "mean_sim_to_neg_cluster": mean_sim_neg.astype(np.float32),
            "polarity_delta_sim": delta_sim,
            "polarity_mean_delta_sim": mean_delta_sim,
            "core_minus_neg_cluster_sim": delta_sim,
            "core_ratio_neg_cluster_sim": (
                (max_sim_core + 1.0) / (max_sim_neg + 1.0)
            ).astype(np.float32),
            "sim_to_core_cluster_fine": max_sim_core_fine,
            "max_sim_to_neg_cluster_fine": max_sim_neg_fine,
            "polarity_delta_sim_fine": delta_sim_fine,
            "global_cluster_id": cluster_ids.astype(np.int32),
            "global_cluster_pos_rate": self.cluster_pos_rate_[cluster_ids].astype(np.float32),
            "global_cluster_core_rate": self.cluster_core_rate_[cluster_ids].astype(np.float32),
            "global_cluster_mean_label": self.cluster_mean_label_[cluster_ids].astype(np.float32),
            "gmm_expected_pos_rate": gmm_exp_pos,
            "gmm_expected_core_rate": gmm_exp_core,
            "gmm_expected_label": gmm_exp_lbl,
            "gmm_shannon_entropy": gmm_entropy,
        }

        max_k = min(max(self.knn_neighbors), sim_ref.shape[1])
        top_idx = np.argpartition(-sim_ref, kth=max_k - 1, axis=1)[:, :max_k]
        row_idx = np.arange(len(embs_norm))[:, None]
        top_sims = sim_ref[row_idx, top_idx]
        order_within = np.argsort(-top_sims, axis=1)
        sorted_nbr_idx = top_idx[row_idx, order_within]
        sorted_nbr_sims = np.maximum(0.0, top_sims[row_idx, order_within])

        for k_val in self.knn_neighbors:
            k_eff = min(k_val, max_k)
            idx_k = sorted_nbr_idx[:, :k_eff]
            w_k = sorted_nbr_sims[:, :k_eff] + 1e-4
            w_sum = w_k.sum(axis=1)
            features[f"knn_sem_mean_label_k{k_val}"] = (
                (w_k * ref_y[idx_k]).sum(axis=1) / w_sum
            ).astype(np.float32)
            features[f"knn_sem_pos_rate_k{k_val}"] = (
                (w_k * ref_pos[idx_k]).sum(axis=1) / w_sum
            ).astype(np.float32)
            features[f"knn_sem_core_rate_k{k_val}"] = (
                (w_k * ref_core[idx_k]).sum(axis=1) / w_sum
            ).astype(np.float32)
            features[f"knn_sem_density_k{k_val}"] = sorted_nbr_sims[:, :k_eff].mean(axis=1).astype(np.float32)

        for k in range(sim_core.shape[1]):
            features[f"sim_core_centroid_{k}"] = sim_core[:, k].astype(np.float32)
        for j in range(sim_neg.shape[1]):
            features[f"sim_neg_centroid_{j}"] = sim_neg[:, j].astype(np.float32)

        return pd.DataFrame(features)

    def fit_transform_oof(
        self,
        train_embeddings: np.ndarray,
        labels: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]],
        test_embeddings: np.ndarray | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Compute Out-of-Fold Polarity Prototype, GMM, & k-NN clustering features on train and full-fit on test."""
        oof_dfs: list[pd.DataFrame] = []
        for tr_idx, val_idx in folds:
            fold_miner = ClusteringMiner(self.config)
            fold_miner.fit(train_embeddings[tr_idx], labels[tr_idx])
            val_df = fold_miner.transform(train_embeddings[val_idx])
            val_df.index = pd.Index(val_idx)
            oof_dfs.append(val_df)

        train_clust_df = pd.concat(oof_dfs).sort_index().reset_index(drop=True)

        self.fit(train_embeddings, labels)
        test_clust_df = (
            self.transform(test_embeddings).reset_index(drop=True)
            if test_embeddings is not None
            else None
        )
        return train_clust_df, test_clust_df

    def compute_elbow_and_silhouette(
        self, embeddings: np.ndarray, labels: np.ndarray, k_values: list[int] | None = None
    ) -> pd.DataFrame:
        """Run K-Means across a range of K values on y >= 4 papers for Elbow & Silhouette analysis."""
        if k_values is None:
            k_values = [2, 4, 6, 8, 10, 12, 16]
        embs_norm = normalize(embeddings, norm="l2").astype(np.float32)
        core_embs = embs_norm[labels >= self.high_label_threshold]
        rows = []
        for k in k_values:
            if k >= len(core_embs):
                continue
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            preds = km.fit_predict(core_embs)
            sil = float(silhouette_score(core_embs, preds)) if k > 1 else 0.0
            rows.append(
                {
                    "k": k,
                    "inertia": float(km.inertia_),
                    "silhouette_score": round(sil, 4),
                }
            )
        return pd.DataFrame(rows)

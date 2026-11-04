"""Ordinal Supervised Contrastive Embeddings, Pretrained Semantic Fusion, and Spherical Representations."""

from __future__ import annotations
import os
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.memory_manager import clean_memory_after

logger = get_logger(__name__)


class SphericalProjectionAdapter(nn.Module):
    """Residual projection adapter projecting dense features onto the unit sphere S^{d-1}."""

    def __init__(self, in_dim: int, out_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim * 2)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(out_dim * 2, out_dim)
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.proj(x)
        h = self.act(self.fc1(x))
        out = self.fc2(h) + res
        return F.normalize(out, p=2, dim=-1)


class OrdinalSupConEmbedder:
    """Manages Pretrained Semantic Embedding Fusion (`enriched_semantic_embeddings_f32.npy`) and Ordinal-SupCon training."""

    def __init__(
        self,
        cache_dir: str = "data/features",
        pretrained_path: str = "data/features/enriched_semantic_embeddings_f32.npy",
    ) -> None:
        self.cache_dir = cache_dir
        self.pretrained_path = pretrained_path
        self.adapter: SphericalProjectionAdapter | None = None
        self._pretrained_matrix: Optional[np.ndarray] = None

    def load_pretrained_embeddings(
        self,
        papers_df: pd.DataFrame,
        fallback_dense: np.ndarray,
    ) -> np.ndarray:
        """
        Loads the `(3090, 128)` pretrained semantic embedding matrix from
        `data/features/enriched_semantic_embeddings_f32.npy` and aligns rows
        by `id` (`0..3089`). Falls back gracefully if sub-sampled in unit tests
        where `id` exceeds matrix bounds.
        """
        if self._pretrained_matrix is None and os.path.exists(self.pretrained_path):
            try:
                mat = np.load(self.pretrained_path)
                if mat.ndim == 2 and mat.shape[0] >= 3090:
                    self._pretrained_matrix = mat.astype(np.float32)
            except Exception:
                self._pretrained_matrix = None

        if self._pretrained_matrix is not None and "id" in papers_df.columns:
            ids = papers_df["id"].to_numpy(dtype=np.int64)
            if len(ids) > 0 and ids.min() >= 0 and ids.max() < self._pretrained_matrix.shape[0]:
                Z_pre = self._pretrained_matrix[ids].astype(np.float32)
                return normalize(Z_pre, norm="l2").astype(np.float32)

        return normalize(np.asarray(fallback_dense, dtype=np.float32), norm="l2").astype(np.float32)

    @staticmethod
    def fuse_orthogonal_semantics(
        X_svd: np.ndarray,
        Z_pretrained: np.ndarray,
        alpha_pretrained: float = 0.35,
    ) -> np.ndarray:
        """
        Combines 128-dim `X_svd` with 128-dim `Z_pretrained` (`enriched_semantic_embeddings_f32.npy`)
        using residual orthogonalization so that pretrained semantic directions
        enrich `Z_semantic` (`(N, 128)`) without destroying SVD variance.
        """
        X_norm = normalize(np.asarray(X_svd, dtype=np.float32), norm="l2")
        Z_norm = normalize(np.asarray(Z_pretrained, dtype=np.float32), norm="l2")
        if X_norm.shape != Z_norm.shape:
            min_d = min(X_norm.shape[1], Z_norm.shape[1])
            X_f = X_norm.copy()
            X_f[:, :min_d] = (1.0 - alpha_pretrained) * X_norm[:, :min_d] + alpha_pretrained * Z_norm[:, :min_d]
            return normalize(X_f, norm="l2").astype(np.float32)

        dot = np.sum(X_norm * Z_norm, axis=1, keepdims=True)
        Z_orth = Z_norm - dot * X_norm
        Z_fused = (1.0 - alpha_pretrained) * X_norm + alpha_pretrained * Z_norm + 0.20 * Z_orth
        return normalize(Z_fused, norm="l2").astype(np.float32)

    @clean_memory_after
    def fit_transform(
        self,
        X_dense: np.ndarray,
        labels: np.ndarray | None = None,
        epochs: int = 15,
        lr: float = 1e-3,
    ) -> np.ndarray:
        """Projects dense representations onto unit sphere with Ordinal-SupCon loss.

        Args:
            X_dense: Input dense features (e.g. SVD components), shape (N, D).
            labels: Optional ground-truth ratings in {1, 2, 3, 4, 5}.
            epochs: Training epochs.
            lr: Learning rate.

        Returns:
            Normalized spherical embeddings of shape (N, 64).
        """
        device = HardwareRuntime.get_device()
        in_dim = X_dense.shape[1]
        out_dim = 64
        torch.manual_seed(42)
        self.adapter = SphericalProjectionAdapter(in_dim, out_dim).to(device)

        X_t = torch.tensor(X_dense, dtype=torch.float32, device=device)

        if labels is not None and len(labels) == len(X_dense):
            y_t = torch.tensor(labels, dtype=torch.float32, device=device)
            optimizer = torch.optim.AdamW(self.adapter.parameters(), lr=lr, weight_decay=1e-4)

            self.adapter.train()
            batch_size = min(256, len(X_dense))
            n_samples = len(X_dense)

            for epoch in range(epochs):
                perm = torch.randperm(n_samples, device=device)
                for i in range(0, n_samples, batch_size):
                    idx = perm[i : i + batch_size]
                    if len(idx) < 4:
                        continue
                    x_b = X_t[idx]
                    y_b = y_t[idx]

                    z_b = self.adapter(x_b)  # (B, out_dim)

                    # Compute pairwise dot products
                    sim = torch.matmul(z_b, z_b.T)  # (B, B)
                    # Pairwise label difference
                    diff = torch.abs(y_b.unsqueeze(1) - y_b.unsqueeze(0))  # (B, B)

                    # Mask self-similarity
                    mask = ~torch.eye(len(idx), dtype=torch.bool, device=device)
                    # Soft ordinal contrastive loss pulling small diff closer and pushing large diff apart
                    loss = torch.mean((diff * (1.0 - sim))[mask])

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        self.adapter.eval()
        with torch.inference_mode():
            z_all = self.adapter(X_t).cpu().numpy()

        return z_all.astype(np.float32)

    def transform(self, X_dense: np.ndarray) -> np.ndarray:
        """Projects dense representations to spherical embeddings using fitted adapter."""
        if self.adapter is None:
            norm = np.linalg.norm(X_dense, axis=1, keepdims=True) + 1e-8
            out = (X_dense / norm).astype(np.float32)
            if out.shape[1] >= 64:
                return out[:, :64]
            pad = np.zeros((len(X_dense), 64), dtype=np.float32)
            pad[:, : out.shape[1]] = out
            return pad

        device = HardwareRuntime.get_device()
        X_t = torch.tensor(X_dense, dtype=torch.float32, device=device)
        self.adapter.eval()
        with torch.inference_mode():
            z = self.adapter(X_t).cpu().numpy()
        return z.astype(np.float32)

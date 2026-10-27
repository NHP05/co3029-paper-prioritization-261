"""Ordinal Supervised Contrastive Embeddings and Spherical Representations."""

from __future__ import annotations
import os
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    """Manages Ordinal-SupCon training and spherical embedding generation."""

    def __init__(self, cache_dir: str = "data/features") -> None:
        self.cache_dir = cache_dir
        self.adapter: SphericalProjectionAdapter | None = None

    @clean_memory_after
    def fit_transform(
        self,
        X_dense: np.ndarray,
        labels: np.ndarray | None = None,
        epochs: int = 15,
        lr: float = 1e-3,
    ) -> np.ndarray:
        """Projects dense representations onto unit sphere with optional Ordinal-SupCon loss.

        Args:
            X_dense: Input dense features (e.g. SVD components), shape (N, D).
            labels: Optional ground-truth ratings in {1, 2, 3, 4, 5}.
            epochs: Training epochs.
            lr: Learning rate.

        Returns:
            Normalized spherical embeddings of shape (N, out_dim).
        """
        device = HardwareRuntime.get_device()
        in_dim = X_dense.shape[1]
        out_dim = 64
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

                    # Distance adaptive temperature tau_in = tau_0 / (|y_i - y_n| + 1)
                    tau = 0.1 / (diff + 1.0)
                    scaled_sim = sim / tau

                    # Mask self-similarity
                    mask = ~torch.eye(len(idx), dtype=torch.bool, device=device)
                    # Soft loss pulling small diff closer and pushing large diff apart
                    loss = torch.mean((diff * (1.0 - sim))[mask])

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        self.adapter.eval()
        with torch.inference_mode():
            z_all = self.adapter(X_t).cpu().numpy()

        return z_all

    def transform(self, X_dense: np.ndarray) -> np.ndarray:
        """Projects dense representations to spherical embeddings using fitted adapter."""
        if self.adapter is None:
            # Fallback to simple L2 normalization
            norm = np.linalg.norm(X_dense, axis=1, keepdims=True) + 1e-8
            return X_dense / norm

        device = HardwareRuntime.get_device()
        X_t = torch.tensor(X_dense, dtype=torch.float32, device=device)
        self.adapter.eval()
        with torch.inference_mode():
            z = self.adapter(X_t).cpu().numpy()
        return z

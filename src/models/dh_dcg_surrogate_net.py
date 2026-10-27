"""Differentiable Harmonic-DCG Dual-Head Surrogate Network."""

from __future__ import annotations
import math
from typing import Dict, Any, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.logger import get_logger
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.memory_manager import clean_memory_after

logger = get_logger(__name__)


class SwiGLUBlock(nn.Module):
    """Swish-Gated Linear Unit block with LayerNorm and Residual Connection."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc_gate = nn.Linear(dim, dim)
        self.fc_val = nn.Linear(dim, dim)
        self.fc_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x_norm = self.norm(x)
        gate = F.silu(self.fc_gate(x_norm))
        val = self.fc_val(x_norm)
        out = self.fc_out(gate * val)
        return res + out


class DualHeadSurrogateNet(nn.Module):
    """Dual-head neural network with decoupled survival and ranking utility heads."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = SwiGLUBlock(hidden_dim)
        self.block2 = SwiGLUBlock(hidden_dim)

        # Decoupled independent heads
        self.survival_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.rank_utility_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.proj_in(x)
        h = self.block1(h)
        h = self.block2(h)

        # Independent sigmoid activations
        p_surv = torch.sigmoid(self.survival_head(h)).squeeze(-1)
        g_rank = torch.sigmoid(self.rank_utility_head(h)).squeeze(-1)
        return p_surv, g_rank


class DHDCGSurrogateNet:
    """Wrapper for training and inference of DualHeadSurrogateNet."""

    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        self.device = HardwareRuntime.get_device()
        self.model = DualHeadSurrogateNet(in_dim, hidden_dim).to(self.device)
        self.is_fitted = False

    @clean_memory_after
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 35,
        batch_size: int = 128,
        lr: float = 1e-3,
    ) -> "DHDCGSurrogateNet":
        """Trains the surrogate net using survival BCE and ranking utility loss."""
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

        X_t = torch.tensor(X_train, dtype=torch.float32, device=self.device)
        # Target survival z = 1 if y >= 2
        z_t = torch.tensor((y_train >= 2).astype(float), dtype=torch.float32, device=self.device)
        # Target utility g = (y - 1) / 4
        g_t = torch.tensor((y_train - 1.0) / 4.0, dtype=torch.float32, device=self.device)
        # Exponential sample weights w = 2^(y-1)
        weights_t = torch.tensor(2.0 ** (y_train - 1.0), dtype=torch.float32, device=self.device)

        N = len(X_train)

        for epoch in range(epochs):
            perm = torch.randperm(N, device=self.device)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                if len(idx) < 4:
                    continue

                x_b = X_t[idx]
                z_b = z_t[idx]
                g_b = g_t[idx]
                w_b = weights_t[idx]

                p_pred, g_pred = self.model(x_b)

                # 1. Survival BCE loss
                loss_surv = F.binary_cross_entropy(p_pred, z_b)

                # 2. Weighted MSE on ranking utility with exponential weights 2^(y-1)
                loss_rank = torch.mean(w_b * ((g_pred - g_b) ** 2)) / (torch.mean(w_b) + 1e-8)

                loss = loss_surv + 2.0 * loss_rank

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predicts survival probability and expected gain score.

        Returns:
            Tuple of (p_surv, g_rank).
        """
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            p_pred, g_pred = self.model(X_t)
            return p_pred.cpu().numpy(), g_pred.cpu().numpy()

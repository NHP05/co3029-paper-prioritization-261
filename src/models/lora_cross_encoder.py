"""Profile-Anchored LoRA Cross-Encoder and Multi-Task Loss Module in Pure PyTorch.
Implements:
  1. Low-Rank Adaptation (LoRA) Linear Layer (r=8, alpha=16)
  2. Anchor-Matching with Core (y=5) and Skip (y=1) prototypes
  3. Cost-Sensitive Weighted CORAL Ordinal Head (omega = [3.5, 1.2, 1.5, 2.5])
  4. Unified Multi-Task Loss: W-CORAL + Soft-Q Lambda-Pairwise + Asymmetric Huber
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Parameter-efficient Low-Rank Adaptation (LoRA) layer: h = W x + (alpha / r) * B * A * x."""

    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: float = 16.0, dropout: float = 0.10):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = lora_alpha / float(r)

        self.linear = nn.Linear(in_features, out_features)
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(dropout)

        # Initialize LoRA weights
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.linear(x)
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return base_out + self.scaling * lora_out


class ProfileAnchoredCrossEncoder(nn.Module):
    """
    Profile-Anchored Cross-Encoder that processes candidate paper features alongside
    Top-2 Core (y=5) and Top-2 Skip (y=1) anchor embeddings.
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 128,
        r: int = 8,
        lora_alpha: float = 16.0,
        dropout: float = 0.15,
    ):
        super().__init__()
        # Candidate + 2 Pos Anchors + 2 Neg Anchors = 5 * in_dim
        input_dim = in_dim * 5
        self.proj_in = nn.Sequential(
            LoRALinear(input_dim, hidden_dim, r=r, lora_alpha=lora_alpha, dropout=dropout),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.encoder_block = nn.Sequential(
            LoRALinear(hidden_dim, hidden_dim, r=r, lora_alpha=lora_alpha, dropout=dropout),
            nn.GELU(),
            nn.Dropout(dropout),
            LoRALinear(hidden_dim, hidden_dim, r=r, lora_alpha=lora_alpha, dropout=dropout),
            nn.LayerNorm(hidden_dim),
        )

        # 1. Cost-Sensitive CORAL Ordinal Head (4 thresholds for 5 classes)
        self.coral_head = nn.Linear(hidden_dim, 4)

        # 2. Continuous Ranking Utility Head
        self.rank_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        candidate_feats: torch.Tensor,
        pos_anchors: torch.Tensor,
        neg_anchors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            candidate_feats: (B, in_dim)
            pos_anchors: (B, 2 * in_dim)
            neg_anchors: (B, 2 * in_dim)
        Returns:
            ordinal_logits: (B, 4)
            rank_score: (B, 1)
        """
        combined = torch.cat([candidate_feats, pos_anchors, neg_anchors], dim=-1)
        h = self.proj_in(combined)
        h_enc = h + self.encoder_block(h)

        ordinal_logits = self.coral_head(h_enc)
        rank_score = self.rank_head(h_enc)
        return ordinal_logits, rank_score


class UnifiedMetricAlignedLoss(nn.Module):
    """
    Unified Metric-Aligned Loss:
      L_Total = L_W_CORAL + lambda_rank * L_Soft_Q_Lambda + lambda_huber * L_Asym_Huber
    """

    def __init__(
        self,
        coral_weights: tuple[float, float, float, float] = (3.5, 1.2, 1.5, 2.5),
        lambda_rank: float = 1.0,
        lambda_huber: float = 0.50,
        delta_huber: float = 0.10,
    ):
        super().__init__()
        self.coral_weights = torch.tensor(coral_weights, dtype=torch.float32)
        self.lambda_rank = lambda_rank
        self.lambda_huber = lambda_huber
        self.delta_huber = delta_huber

    def forward(
        self,
        ordinal_logits: torch.Tensor,
        rank_scores: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            ordinal_logits: (B, 4)
            rank_scores: (B, 1)
            labels: (B,) with integer values in {1, 2, 3, 4, 5}
            sample_weights: (B,) KLIEP importance weights
        """
        device = ordinal_logits.device
        B = len(labels)
        if B == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        if sample_weights is None:
            w_sample = torch.ones(B, device=device)
        else:
            w_sample = sample_weights.to(device)

        coral_w = self.coral_weights.to(device)

        # 1. Cost-Sensitive Weighted CORAL Ordinal Loss
        # Binary target y^{(k)} = I(y > k) for k in {1, 2, 3, 4}
        targets_ord = torch.zeros((B, 4), dtype=torch.float32, device=device)
        for k in range(1, 5):
            targets_ord[:, k - 1] = (labels > k).float()

        bce_per_thresh = F.binary_cross_entropy_with_logits(
            ordinal_logits, targets_ord, reduction="none"
        )  # (B, 4)
        weighted_bce = (bce_per_thresh * coral_w.unsqueeze(0)).sum(dim=-1)  # (B,)
        loss_coral = (weighted_bce * w_sample).mean()

        # 2. Metric-Exact Soft-Q Lambda-Pairwise Loss
        # For pairs (i, j) with y_i > y_j: |Delta Score_ij| * log(1 + exp(-gamma * (s_i - s_j)))
        s = rank_scores.squeeze(-1)  # (B,)
        diff_labels = labels.unsqueeze(1) - labels.unsqueeze(0)  # (B, B)
        pair_mask = diff_labels > 0  # y_i > y_j

        if pair_mask.any():
            # Utility difference
            g_i = (labels.float() - 1.0) / 4.0
            diff_g = torch.abs(g_i.unsqueeze(1) - g_i.unsqueeze(0))
            # Dilution penalty if y_j == 1: extra weight
            is_neg_j = (labels == 1).float().unsqueeze(0)  # (1, B)
            lambda_weight = diff_g * (1.0 + 1.5 * is_neg_j)

            score_diff = s.unsqueeze(1) - s.unsqueeze(0)  # s_i - s_j
            pair_loss = F.softplus(-score_diff) * lambda_weight
            loss_rank = (pair_loss[pair_mask]).mean()
        else:
            loss_rank = torch.tensor(0.0, device=device)

        # 3. Asymmetric Quantile-Huber Loss
        # Penalizes under-prediction of label 5 by 2^(y-1)
        g_pred = torch.sigmoid(s)
        g_true = (labels.float() - 1.0) / 4.0
        err = g_pred - g_true
        abs_err = torch.abs(err)

        huber = torch.where(
            abs_err <= self.delta_huber,
            0.5 * (abs_err**2) / self.delta_huber,
            abs_err - 0.5 * self.delta_huber,
        )
        asym_penalty = torch.pow(2.0, labels.float() - 1.0)
        # Extra penalty if y == 1 and g_pred > 0.15
        over_pred_fp = ((labels == 1) & (g_pred > 0.15)).float() * 2.5
        loss_huber = (huber * (asym_penalty + over_pred_fp) * w_sample).mean()

        total_loss = loss_coral + self.lambda_rank * loss_rank + self.lambda_huber * loss_huber
        return total_loss

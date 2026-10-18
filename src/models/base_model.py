"""Abstract base interface for all classification and ranking models in CO3029."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


class BaseModel(ABC):
    """Abstract base class enforcing a unified API contract across Stage 1 and Stage 2 models."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.is_fitted: bool = False
        self.feature_names_: list[str] = []

    @abstractmethod
    def fit(
        self,
        X_tab: pd.DataFrame,
        y: np.ndarray,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> "BaseModel":
        """Fit model parameters on tabular and optional sparse feature matrices."""

    @abstractmethod
    def predict(
        self,
        X_tab: pd.DataFrame,
        X_sparse: sparse.csr_matrix | None = None,
    ) -> np.ndarray:
        """Generate continuous predictions (probabilities for Stage 1, scores for Stage 2)."""

    @abstractmethod
    def get_feature_importance(self) -> pd.DataFrame:
        """Return DataFrame of feature importances sorted descending."""

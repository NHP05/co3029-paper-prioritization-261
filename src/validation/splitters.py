"""Multi-variable Stratified K-Fold splitter and Venue-Proportional Sim-298 Monte Carlo Sampler."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.utils.system_env import load_all_configs


class MultiVariableStratifiedKFold:
    """Stratified K-Fold splitter conditioned jointly on target Label and publication venue."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or load_all_configs()
        val_cfg = self.config.get("validation", {})
        self.n_splits: int = int(val_cfg.get("n_splits", 8))
        self.shuffle: bool = bool(val_cfg.get("shuffle", True))
        self.random_state: int = int(val_cfg.get("random_state", 42))
        self.simulated_split_size: int = int(val_cfg.get("simulated_split_size", 298))
        self.n_simulations: int = int(val_cfg.get("n_simulations", 100))

    def split(self, df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Generate (train_idx, val_idx) tuples stratified by venue + Label."""
        if "Label" not in df.columns:
            raise ValueError("DataFrame must contain 'Label' column for stratified splitting.")
        venue_str = df["venue"].fillna("unknown").astype(str)
        label_str = df["Label"].astype(int).astype(str)
        composite_key = venue_str + "__" + label_str

        counts = composite_key.value_counts()
        rare_strata = set(counts[counts < self.n_splits].index)
        if rare_strata:
            composite_key = pd.Series(
                [
                    lbl if comp in rare_strata else comp
                    for comp, lbl in zip(composite_key, label_str)
                ],
                index=df.index,
            )

        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state,
        )
        X_dummy = np.zeros(len(df))
        return [(tr, val) for tr, val in skf.split(X_dummy, composite_key)]

    def sample_public_private_splits(
        self, df: pd.DataFrame, n_simulations: int | None = None
    ) -> list[np.ndarray]:
        """
        Simulate 298-sample Public/Private Leaderboard splits from non-ICLP venues
        (cav, lics, kr, lpnmr) matching the Test set domain.
        """
        n_sims = int(n_simulations if n_simulations is not None else self.n_simulations)
        rng = np.random.default_rng(self.random_state)
        venues = df["venue"].astype(str).str.lower()
        non_iclp_indices = np.where(venues != "iclp")[0]

        if len(non_iclp_indices) < self.simulated_split_size:
            non_iclp_indices = np.arange(len(df))

        subsets: list[np.ndarray] = []
        for _ in range(n_sims):
            chosen = rng.choice(
                non_iclp_indices, size=self.simulated_split_size, replace=False
            )
            subsets.append(np.sort(chosen))
        return subsets

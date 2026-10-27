"""Multi-Variable Stratified Cross-Validation Splitter across all 2,494 samples."""

from __future__ import annotations
from typing import Generator, Tuple, List
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.utils.logger import get_logger
from src.utils.config_loader import ConfigLoader

logger = get_logger(__name__)


class TargetDomainSplitter:
    """Creates 8-fold multi-variable stratified CV across all 2,494 training samples."""

    def __init__(self, n_splits: int = 8, random_state: int = 42) -> None:
        base_cfg = ConfigLoader.get_base_config()
        val_cfg = base_cfg.get("validation", {})
        self.n_splits = val_cfg.get("n_folds", n_splits)
        self.random_state = base_cfg.get("seed", random_state)

    def split(self, df: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates stratified folds based on venue + Label.

        Returns:
            List of (train_idx, val_idx) tuples.
        """
        venues = df["venue"].astype(str)
        labels = df["Label"].astype(str) if "Label" in df.columns else pd.Series(["0"] * len(df))
        stratify_key = venues + "_" + labels

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        splits = list(skf.split(df, stratify_key))

        logger.info(f"Generated {len(splits)}-fold CV splits for {len(df)} samples.")
        return splits

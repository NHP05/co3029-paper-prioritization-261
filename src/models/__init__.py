"""Model training, domain adaptation, stacking, and calibration modules for Method-4."""

from src.models.common import FoldModelResult, expected_gain_from_cum4, probs5_to_cum4
from src.models.domain_adapter import DomainAdapter
from src.models.gbdt_trainers import (
    CatBoostBundleTrainer,
    LightGBMBundleTrainer,
    XGBoostBundleTrainer,
)
from src.models.kernel_multimodal_trainer import KernelMultiModalTrainer
from src.models.linear_probe_trainer import LinearProbeStackerTrainer
from src.models.meta_stacker import ConvexNonNegativeMetaStacker, MetaStackerResult
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.models.tabular_dl_trainers import TabICLTrainer, TabMOrdinalTrainer, TabPFNTrainer
from src.models.venn_abers_calibrator import (
    CrossVennAbersOrdinalCalibrator,
    InductiveVennAbers,
    VennAbersCalibrator,
    cumulative_to_outputs,
    enforce_cumulative_monotonicity,
    pava_nonincreasing_1d,
)

__all__ = [
    "FoldModelResult",
    "probs5_to_cum4",
    "expected_gain_from_cum4",
    "DomainAdapter",
    "LightGBMBundleTrainer",
    "CatBoostBundleTrainer",
    "XGBoostBundleTrainer",
    "TabMOrdinalTrainer",
    "TabICLTrainer",
    "TabPFNTrainer",
    "KernelMultiModalTrainer",
    "LinearProbeStackerTrainer",
    "ConvexNonNegativeMetaStacker",
    "MetaStackerResult",
    "InductiveVennAbers",
    "VennAbersCalibrator",
    "CrossVennAbersOrdinalCalibrator",
    "pava_nonincreasing_1d",
    "enforce_cumulative_monotonicity",
    "cumulative_to_outputs",
    "Method4UnifiedTrainer",
]

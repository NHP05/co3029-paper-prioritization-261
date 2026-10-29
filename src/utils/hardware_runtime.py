"""Hardware runtime detection and dual execution profile configurator."""

from __future__ import annotations
import os
import random
from typing import Dict, Any, Tuple
import numpy as np
import torch

from src.utils.config_loader import ConfigLoader


class HardwareRuntime:
    """Detects system hardware and selects optimal execution profile."""

    _profile: str = "UNKNOWN"
    _device: torch.device = torch.device("cpu")

    @classmethod
    def setup(cls, force_profile: str | None = None, seed: int = 42) -> Tuple[str, torch.device]:
        """Sets random seeds and detects execution profile.

        Args:
            force_profile: Optional profile override ('primary' or 'portable').
            seed: Random seed for reproducibility.

        Returns:
            Tuple of (profile_name, torch.device).
        """
        # Set seeds everywhere
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        base_cfg = ConfigLoader.get_base_config()
        hw_cfg = base_cfg.get("hardware", {})

        has_cuda = torch.cuda.is_available()
        cuda_device_name = torch.cuda.get_device_name(0) if has_cuda else ""

        if force_profile == "primary" or (force_profile is None and has_cuda and "NVIDIA" in cuda_device_name.upper()):
            cls._profile = "HIGH_PERF_CUDA_PC"
            cls._device = torch.device("cuda:0")
            torch.cuda.manual_seed_all(seed)
            if hw_cfg.get("primary", {}).get("tf32", True):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        else:
            cls._profile = "PORTABLE_LAPTOP_APU"
            cls._device = torch.device("cpu")
            # Set thread count for Ryzen 8845HS Zen 4 (14 threads, leaving 2 for OS)
            num_threads = 14
            os.environ["OMP_NUM_THREADS"] = str(num_threads)
            os.environ["MKL_NUM_THREADS"] = str(num_threads)
            torch.set_num_threads(num_threads)

        return cls._profile, cls._device

    @classmethod
    def get_profile(cls) -> str:
        """Returns the active execution profile."""
        if cls._profile == "UNKNOWN":
            cls.setup()
        return cls._profile

    @classmethod
    def get_device(cls) -> torch.device:
        """Returns the active torch device."""
        if cls._profile == "UNKNOWN":
            cls.setup()
        return cls._device

    @classmethod
    def get_num_workers(cls) -> int:
        """Returns optimal number of parallel workers for current profile."""
        base_cfg = ConfigLoader.get_base_config()
        hw_cfg = base_cfg.get("hardware", {})
        if cls.get_profile() == "HIGH_PERF_CUDA_PC":
            return hw_cfg.get("primary", {}).get("n_jobs", 16)
        return hw_cfg.get("portable", {}).get("n_jobs", 8)

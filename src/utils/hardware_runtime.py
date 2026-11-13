"""Hardware runtime detection and dual execution profile configurator."""

from __future__ import annotations
import os
import random
from typing import Tuple
import numpy as np
import torch

from src.utils.config_loader import ConfigLoader


class HardwareRuntime:
    """Detects system hardware and selects optimal execution profile with CPU replay support."""

    _profile: str = "UNKNOWN"
    _device: torch.device = torch.device("cpu")
    _cpu_only: bool = False

    @classmethod
    def setup(
        cls,
        force_profile: str | None = None,
        seed: int = 42,
        cpu_only: bool = False,
    ) -> Tuple[str, torch.device]:
        """Sets deterministic seeds and configures execution device/profile.

        Args:
            force_profile: Optional profile override ('primary', 'portable', or 'cpu').
            seed: Random seed for reproducibility.
            cpu_only: When True (e.g. --cpu-replay), strictly forces CPU execution without CUDA.

        Returns:
            Tuple of (profile_name, torch.device).
        """
        random.seed(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        # Guard disk space on H:\ by ensuring caches default to C:\.cache when present
        if os.path.isdir("C:\\.cache"):
            os.environ.setdefault("HF_HOME", "C:\\.cache\\huggingface")
            os.environ.setdefault("TORCH_HOME", "C:\\.cache\\torch")
            os.environ.setdefault("UV_CACHE_DIR", "C:\\.cache\\uv")
        np.random.seed(seed)
        torch.manual_seed(seed)

        base_cfg = ConfigLoader.get_default_config()
        hw_cfg = base_cfg.get("hardware", {})

        if cpu_only or force_profile in ("cpu", "portable"):
            cls._cpu_only = True
            cls._profile = "CPU_REPLAY" if cpu_only else "PORTABLE_CPU"
            cls._device = torch.device("cpu")
            num_threads = int(hw_cfg.get("portable", {}).get("n_jobs", min(14, os.cpu_count() or 8)))
            os.environ["OMP_NUM_THREADS"] = str(num_threads)
            os.environ["MKL_NUM_THREADS"] = str(num_threads)
            torch.set_num_threads(num_threads)
            return cls._profile, cls._device

        has_cuda = torch.cuda.is_available()
        cuda_device_name = torch.cuda.get_device_name(0) if has_cuda else ""

        if force_profile == "primary" or (force_profile is None and has_cuda and "NVIDIA" in cuda_device_name.upper()):
            cls._cpu_only = False
            cls._profile = "HIGH_PERF_CUDA_PC"
            cls._device = torch.device("cuda:0")
            torch.cuda.manual_seed_all(seed)
            if hw_cfg.get("primary", {}).get("tf32", True):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
        else:
            cls._cpu_only = not has_cuda
            cls._profile = "PORTABLE_CPU"
            cls._device = torch.device("cpu")
            num_threads = int(hw_cfg.get("portable", {}).get("n_jobs", min(14, os.cpu_count() or 8)))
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
    def is_cuda(cls) -> bool:
        """Returns True iff active execution device is CUDA."""
        return cls.get_device().type == "cuda"

    @classmethod
    def is_bf16_supported(cls) -> bool:
        """Returns True iff running on CUDA with bfloat16 support."""
        return cls.is_cuda() and bool(torch.cuda.is_bf16_supported())

    @classmethod
    def get_amp_dtype(cls) -> torch.dtype:
        """Returns optimal autocast dtype (bfloat16 on Blackwell/Ampere CUDA, float32 otherwise)."""
        return torch.bfloat16 if cls.is_bf16_supported() else torch.float32

    @classmethod
    def get_num_workers(cls) -> int:
        """Returns optimal number of parallel workers for current profile."""
        base_cfg = ConfigLoader.get_default_config()
        hw_cfg = base_cfg.get("hardware", {})
        if cls.get_profile() == "HIGH_PERF_CUDA_PC":
            return int(hw_cfg.get("primary", {}).get("n_jobs", 16))
        return int(hw_cfg.get("portable", {}).get("n_jobs", min(14, os.cpu_count() or 8)))

    @staticmethod
    def reclaim_memory() -> None:
        """Explicitly reclaims CPU RAM and GPU VRAM via memory_manager."""
        from src.utils.memory_manager import reclaim_memory

        reclaim_memory()

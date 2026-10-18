"""Hardware acceleration and parallel execution helpers for GPU (CUDA/MPS) and Multi-Core CPU."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch

from src.utils.system_env import configure_hardware_acceleration, detect_hardware


def get_autocast_context(device: str, use_bfloat16: bool = True) -> Any:
    """Return an AMP autocast context for CUDA bfloat16/float16, or a no-op context on CPU."""
    if device == "cuda" and torch.cuda.is_available():
        dtype = torch.bfloat16 if (use_bfloat16 and torch.cuda.is_bf16_supported()) else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


__all__ = [
    "configure_hardware_acceleration",
    "detect_hardware",
    "get_autocast_context",
]

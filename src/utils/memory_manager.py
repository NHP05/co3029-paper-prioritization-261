"""Memory management utilities and context manager for RAM and VRAM cleanup."""

from __future__ import annotations

import gc
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any

import psutil
import torch


def release_memory(*objects: Any) -> None:
    """Explicitly delete references, trigger Python garbage collection, and clear CUDA/MPS cache."""
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def get_memory_usage_mb() -> float:
    """Return current process RSS memory usage in megabytes."""
    process = psutil.Process()
    return round(process.memory_info().rss / (1024 * 1024), 2)


class MemoryManager(AbstractContextManager["MemoryManager"]):
    """Context manager that automatically reclaims RAM and VRAM upon block exit."""

    def __init__(self, tag: str = "block", logger: Any | None = None) -> None:
        self.tag = tag
        self.logger = logger
        self.start_mb: float = 0.0
        self.end_mb: float = 0.0

    def __enter__(self) -> "MemoryManager":
        gc.collect()
        self.start_mb = get_memory_usage_mb()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        release_memory()
        self.end_mb = get_memory_usage_mb()
        if self.logger is not None:
            delta = round(self.end_mb - self.start_mb, 2)
            self.logger.debug(
                f"[MemoryManager:{self.tag}] RSS={self.end_mb:.1f}MB (delta={delta:+.1f}MB)"
            )
        return None

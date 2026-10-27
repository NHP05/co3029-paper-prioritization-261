"""Memory lifecycle manager for VRAM and RAM reclamation."""

from __future__ import annotations
import gc
import functools
from contextlib import contextmanager
from typing import Generator, Callable, Any
import torch

from src.utils.logger import get_logger

logger = get_logger(__name__)


def reclaim_memory() -> None:
    """Explicitly reclaims CPU RAM and GPU VRAM."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass


@contextmanager
def memory_guard(task_name: str = "operation") -> Generator[None, None, None]:
    """Context manager ensuring memory is safely reclaimed after execution.

    Args:
        task_name: Description of the task being executed.
    """
    try:
        yield
    finally:
        reclaim_memory()


def clean_memory_after(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator to clean memory after a function call."""
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        finally:
            reclaim_memory()
    return wrapper

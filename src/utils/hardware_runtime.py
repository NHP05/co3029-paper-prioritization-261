"""Hardware profiling, global determinism, and memory/time resource monitoring."""

from __future__ import annotations

import gc
import logging
import os
import platform
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Iterator

import numpy as np
import psutil


@dataclass(slots=True)
class RuntimeProfile:
    """Detected hardware capabilities and recommended execution parameters."""

    profile_name: str
    os_name: str
    cpu_model: str
    physical_cores: int
    logical_cores: int
    total_ram_gb: float
    available_ram_gb: float
    use_gpu: bool
    gpu_name: str | None
    gpu_vram_gb: float
    device: str
    n_jobs: int
    memory_budget_gb: float
    float_dtype: str
    catboost_task_type: str
    xgb_device: str
    prefer_disk_cache: bool
    embedding_batch_size: int = 32
    embedding_dtype: str = "float32"
    offline_cache_first: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the profile."""
        return asdict(self)


def _get_cpu_model() -> str:
    """Best-effort CPU model string across Windows/Linux/macOS."""
    proc = platform.processor().strip()
    if proc:
        return proc
    return platform.machine() or "unknown"


def _probe_cuda(force_cpu: bool) -> tuple[bool, str | None, float]:
    """Safely probe PyTorch CUDA availability without failing on CPU-only hosts."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(float(props.total_memory) / (1024**3), 2)
            return (not force_cpu), gpu_name, vram_gb
    except Exception:
        pass
    return False, None, 0.0


def detect_hardware_profile(force_cpu: bool = False) -> RuntimeProfile:
    """Detect local CPU, RAM, and CUDA GPU capabilities and choose safe runtime defaults."""
    os_name = f"{platform.system()} {platform.release()}".strip()
    cpu_model = _get_cpu_model()
    physical_cores = int(psutil.cpu_count(logical=False) or os.cpu_count() or 1)
    logical_cores = int(psutil.cpu_count(logical=True) or os.cpu_count() or physical_cores)

    vm = psutil.virtual_memory()
    total_ram_gb = round(float(vm.total) / (1024**3), 2)
    available_ram_gb = round(float(vm.available) / (1024**3), 2)

    use_gpu, gpu_name, gpu_vram_gb = _probe_cuda(force_cpu=force_cpu)
    if force_cpu:
        use_gpu = False

    if total_ram_gb <= 18.0:
        n_jobs = max(1, min(physical_cores - 2, 6))
        prefer_disk_cache = True
        if use_gpu and gpu_vram_gb >= 6.0:
            profile_name = "desktop_gpu"
        else:
            profile_name = "laptop_cpu"
    elif total_ram_gb >= 24.0:
        n_jobs = max(1, min(physical_cores - 2, 16))
        prefer_disk_cache = False
        profile_name = "desktop_gpu" if use_gpu else "workstation_cpu"
    else:
        n_jobs = max(1, min(physical_cores - 2, 8))
        prefer_disk_cache = True
        if use_gpu and gpu_vram_gb >= 6.0:
            profile_name = "desktop_gpu"
        else:
            profile_name = "workstation_cpu" if not use_gpu else "desktop_gpu"

    device = "cuda" if use_gpu else "cpu"
    memory_budget_gb = round(available_ram_gb * 0.70, 2)

    if use_gpu:
        embedding_batch_size = 64 if gpu_vram_gb >= 12.0 else 32
        embedding_dtype = "bfloat16"
        offline_cache_first = False
    else:
        embedding_batch_size = 16
        embedding_dtype = "float32"
        offline_cache_first = True

    return RuntimeProfile(
        profile_name=profile_name,
        os_name=os_name,
        cpu_model=cpu_model,
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        use_gpu=use_gpu,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        device=device,
        n_jobs=n_jobs,
        memory_budget_gb=memory_budget_gb,
        float_dtype="float32",
        catboost_task_type="GPU" if use_gpu else "CPU",
        xgb_device="cuda" if use_gpu else "cpu",
        prefer_disk_cache=prefer_disk_cache,
        embedding_batch_size=embedding_batch_size,
        embedding_dtype=embedding_dtype,
        offline_cache_first=offline_cache_first,
    )


def set_global_determinism(seed: int = 42, use_gpu: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and enable deterministic CuDNN behavior."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "backends") and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        if use_gpu and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _read_rss_mb(proc: psutil.Process) -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) for the given process."""
    mem = proc.memory_info()
    rss_mb = float(mem.rss) / (1024**2)
    peak_bytes = getattr(mem, "peak_wset", None)
    if peak_bytes is not None:
        peak_mb = float(peak_bytes) / (1024**2)
    else:
        peak_mb = rss_mb
    return round(rss_mb, 3), round(max(rss_mb, peak_mb), 3)


@contextmanager
def resource_monitor(
    stage_name: str,
    logger: logging.Logger | None = None,
    collect_gc: bool = True,
) -> Iterator[dict[str, Any]]:
    """Context manager measuring wall time and process RSS deltas for a pipeline stage."""
    proc = psutil.Process(os.getpid())
    rss_before_mb, peak_before_mb = _read_rss_mb(proc)
    stats: dict[str, Any] = {
        "stage_name": stage_name,
        "wall_seconds": 0.0,
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_before_mb,
        "rss_peak_mb": peak_before_mb,
        "delta_mb": 0.0,
    }
    if logger is not None:
        logger.info("[stage:start] %s (rss=%.1f MB)", stage_name, rss_before_mb)

    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        if collect_gc:
            gc.collect()
        wall_seconds = round(time.perf_counter() - t0, 4)
        rss_after_mb, peak_after_mb = _read_rss_mb(proc)
        rss_peak_mb = round(max(peak_before_mb, peak_after_mb, rss_before_mb, rss_after_mb), 3)
        delta_mb = round(rss_after_mb - rss_before_mb, 3)
        stats.update(
            {
                "wall_seconds": wall_seconds,
                "rss_after_mb": rss_after_mb,
                "rss_peak_mb": rss_peak_mb,
                "delta_mb": delta_mb,
            }
        )
        if logger is not None:
            logger.info(
                "[stage:end] %s wall=%.3fs rss_after=%.1f MB delta=%+.1f MB peak=%.1f MB",
                stage_name,
                wall_seconds,
                rss_after_mb,
                delta_mb,
                rss_peak_mb,
            )

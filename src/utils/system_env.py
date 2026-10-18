"""Dynamic hardware detection, GPU/CPU acceleration setup, seed control, and relative path/config resolution."""

from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import yaml


def get_project_root() -> Path:
    """Resolve the project root directory relative to this file without hardcoding."""
    return Path(__file__).resolve().parents[2]


def resolve_path(relative_or_path: str | Path) -> Path:
    """Resolve a path relative to project root if not already absolute."""
    path_obj = Path(relative_or_path)
    if path_obj.is_absolute():
        return path_obj
    return get_project_root() / path_obj


def load_yaml_config(config_rel_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file from the project."""
    cfg_path = resolve_path(config_rel_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def load_all_configs(config_dir: str | Path = "configs") -> dict[str, Any]:
    """Load and merge all configuration files from the configs directory."""
    base_dir = resolve_path(config_dir)
    merged: dict[str, Any] = {}
    for filename in (
        "base_config.yaml",
        "feature_config.yaml",
        "stage1_gatekeeper.yaml",
        "stage2_ranker.yaml",
    ):
        file_path = base_dir / filename
        if file_path.exists():
            merged.update(load_yaml_config(file_path))
    return merged


def configure_hardware_acceleration(num_workers: int | None = None) -> None:
    """Enable TensorFloat-32 (TF32), cuDNN benchmark, and multi-core CPU SIMD threads."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if num_workers is not None and num_workers > 0:
        try:
            torch.set_num_threads(num_workers)
        except Exception:
            pass


def _query_nvidia_smi() -> tuple[str, float]:
    """Query physical NVIDIA GPU name and total VRAM (GB) via nvidia-smi if available."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 2:
                return parts[0], round(float(parts[1]) / 1024.0, 2)
    except Exception:
        pass
    return "None", 0.0


def detect_hardware(max_workers_override: int | None = None) -> dict[str, Any]:
    """Automatically detect runtime compute device (CUDA/MPS/CPU), physical GPU, memory, and CPU threads."""
    mps_available = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    device = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if mps_available else "cpu")
    )

    cpu_logical = os.cpu_count() or 1
    cpu_physical = psutil.cpu_count(logical=False) or cpu_logical
    if max_workers_override is not None and max_workers_override > 0:
        num_workers = min(max_workers_override, cpu_logical)
    else:
        num_workers = max(1, cpu_logical - 1 if cpu_logical > 1 else 1)

    configure_hardware_acceleration(num_workers)

    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)

    vram_total_gb = 0.0
    gpu_name = "None"
    if device == "cuda":
        try:
            props = torch.cuda.get_device_properties(0)
            vram_total_gb = round(props.total_memory / (1024**3), 2)
            gpu_name = str(props.name)
        except Exception:
            vram_total_gb = 0.0

    if gpu_name == "None":
        gpu_name, vram_total_gb = _query_nvidia_smi()

    return {
        "device": device,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "cpu_logical_cores": cpu_logical,
        "cpu_physical_cores": cpu_physical,
        "num_workers": num_workers,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_available_gb,
    }


def set_global_seed(seed: int = 42) -> None:
    """Fix global random seeds across Python, NumPy, and PyTorch for 100% reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

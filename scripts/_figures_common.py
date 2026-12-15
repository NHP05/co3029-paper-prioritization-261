"""Shared publication-grade Matplotlib styling and JSON/path helpers for report figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.config import ProjectConfig

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Segoe UI"],
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)

_NAVY = "#1B365D"
_BLUE = "#2B6CB0"
_TEAL = "#2C7A7B"
_ORANGE = "#DD6B20"
_RED = "#C53030"
_GREEN = "#2F855A"
_GRAY = "#718096"
_PURPLE = "#6B46C1"
_GOLD = "#B7791F"


def _resolve_path(cfg: ProjectConfig, raw: dict[str, Any], key: str, default_rel: str) -> Path:
    paths_cfg = dict(raw.get("paths", {}) or {})
    val = raw.get(key, paths_cfg.get(key, default_rel))
    p = Path(str(val))
    return p if p.is_absolute() else (cfg.project_root / p)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))

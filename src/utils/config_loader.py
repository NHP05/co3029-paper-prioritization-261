"""Configuration loader with validation and caching."""

from __future__ import annotations
import os
from typing import Any, Dict
import yaml


class ConfigLoader:
    """Manages centralized configuration loading from YAML files."""

    _cached_configs: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def clear_cache(cls) -> None:
        """Clears cached configuration dictionaries."""
        cls._cached_configs.clear()

    @classmethod
    def _resolve_path(cls, config_path: str) -> str:
        if os.path.isabs(config_path):
            return config_path
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(base_dir, config_path)

    @classmethod
    def load(cls, config_path: str) -> Dict[str, Any]:
        """Loads a YAML configuration file.

        Args:
            config_path: Relative or absolute path to the YAML file.

        Returns:
            Dictionary containing the parsed configuration.
        """
        if config_path in cls._cached_configs:
            return cls._cached_configs[config_path]

        abs_path = cls._resolve_path(config_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Configuration file not found at: {abs_path}")

        with open(abs_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        cls._cached_configs[config_path] = cfg or {}
        return cls._cached_configs[config_path]

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Returns configs/default.yaml if available, falling back to configs/base_config.yaml."""
        default_abs = cls._resolve_path("configs/default.yaml")
        if os.path.exists(default_abs):
            return cls.load("configs/default.yaml")
        return cls.get_base_config()

    @classmethod
    def get_base_config(cls) -> Dict[str, Any]:
        """Returns the base configuration."""
        return cls.load("configs/base_config.yaml")

    @classmethod
    def get_feature_config(cls) -> Dict[str, Any]:
        """Returns the feature configuration."""
        return cls.load("configs/feature_config.yaml")

    @classmethod
    def get_stage1_config(cls) -> Dict[str, Any]:
        """Returns the stage 1 configuration."""
        return cls.load("configs/stage1_gatekeeper.yaml")

    @classmethod
    def get_stage2_config(cls) -> Dict[str, Any]:
        """Returns the stage 2 configuration."""
        return cls.load("configs/stage2_ranker.yaml")

    @classmethod
    def get_bdrfo_config(cls) -> Dict[str, Any]:
        """Returns the BDRFO optimizer configuration."""
        return cls.load("configs/bdrfo_optimizer.yaml")

    @classmethod
    def get_enrichment_config(cls) -> Dict[str, Any]:
        """Returns the scholarly enrichment configuration."""
        return cls.load("configs/enrichment_config.yaml")

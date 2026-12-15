"""Session 5 Unified Multi-Task Full-LLRD Encoder Engine."""

from __future__ import annotations

import argparse
import gc
import html
import json
import logging
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    inner_train_val_split,
    load_model_result,
    ordinal_gt_to_probs,
    probs_to_p_worth_and_mu,
    save_model_result,
)
from src.optimization.cv_splitter import (
    FoldSplit,
    build_layer1_splits,
    build_layer2_author_group_splits,
    build_lt713_internal_splits,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import build_duplicate_group_ids, canonicalize_author

_LOGGER = logging.getLogger(__name__)

_VALID_PROMPT_MODES: tuple[str, ...] = (
    "full_rich",
    "title_meta_compact",
    "specter2_sep",
)
_VALID_S7_PROMPT_MODES: tuple[str, ...] = (
    "rich_v3",
    "compact_v3",
    "rag_rich_v3",
    "pairwise_persona_v3",
    "venue_persona_v4",
    "venue_rag_cross_v4",
    "rich_v4",
    "rich_v4_s18",
    "pairwise_persona_rich_v4",
    "pairwise_persona_rich_v4_s18",
    "pairwise_rag_exemplar_rich_v4_s18",
)
_LAYER_RE = re.compile(r"(?:^|\.)(?:encoder\.)?layers?\.(\d+)\.")
_NATURAL_AUTHOR_SPLIT_RE = re.compile(r"\s*,\s*|\s*;\s*|\s+and\s+", flags=re.IGNORECASE)
_MULTI_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_EXTRA_STAGE2_ARRAY_KEYS: tuple[str, ...] = (
    "oof_logits_l1",
    "test_logits_l1",
    "oof_logits_l2",
    "oof_logits_ce_l1",
    "oof_logits_ord_l1",
    "oof_probs_ce_l1",
    "oof_probs_ord_l1",
    "oof_mu_head_l1",
    "test_logits_ce_l1",
    "test_logits_ord_l1",
    "test_probs_ce_l1",
    "test_probs_ord_l1",
    "test_mu_head_l1",
    "oof_logits_ce_l2",
    "oof_logits_ord_l2",
    "oof_probs_ce_l2",
    "oof_probs_ord_l2",
    "oof_mu_head_l2",
)
_ALL2494_ARRAY_KEYS: tuple[str, ...] = (
    "oof_probs_all2494_l1",
    "oof_logits_all2494_l1",
    "oof_logits_ce_all2494_l1",
    "oof_logits_ord_all2494_l1",
    "oof_probs_ce_all2494_l1",
    "oof_probs_ord_all2494_l1",
    "oof_mu_head_all2494_l1",
    "oof_p_worth_all2494_l1",
    "oof_mu_gain_all2494_l1",
)
_EXTRA_S7_ARRAY_KEYS: tuple[str, ...] = _EXTRA_STAGE2_ARRAY_KEYS + _ALL2494_ARRAY_KEYS


class MultiTaskEncoderOutput(NamedTuple):
    """Structured output from MultiTaskPaperRankerModel."""

    ce_logits: torch.Tensor
    ord_logits: torch.Tensor
    aux_gain: torch.Tensor


@dataclass(slots=True)
class FoldPredictions:
    """Per-fold out-of-fold / test predictions across all multi-task heads."""

    probs_blend: np.ndarray
    probs_ce: np.ndarray
    probs_ord: np.ndarray
    logits_ce: np.ndarray
    logits_ord: np.ndarray
    mu_head: np.ndarray


def load_session5_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 5 YAML configuration for finetuned encoders, CV, and paths."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session5.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    ft_s5_cfg = dict(raw.get("finetuned_encoders_s5", {}) or {})
    shared_cfg = dict(ft_s5_cfg.get("shared", {}) or {})
    raw_models = dict(ft_s5_cfg.get("models", {}) or {})

    if not raw_models:
        raise ValueError(f"No models configured under finetuned_encoders_s5.models in {yaml_path}")

    def _resolve_path(key: str, default_rel: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default_rel))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    merged_models: dict[str, dict[str, Any]] = {}
    for model_name, model_spec in raw_models.items():
        spec = dict(shared_cfg)
        spec.update(dict(model_spec or {}))
        merged_models[str(model_name)] = spec

    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", cv_cfg.get("seed", 42))),
        "id_threshold": int(raw.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        "w_lt713": float(raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5))),
        "inner_val_frac": float(raw.get("inner_val_frac", cv_cfg.get("inner_val_frac", 0.15))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", raw.get("n_sim_trials", 1000))),
        "target_eval_n": int(cv_cfg.get("target_eval_n", raw.get("target_eval_n", 298))),
        "models_s5_dir": _resolve_path("models_s5_dir", "artifacts/session5/models"),
        "artifacts_s5_dir": _resolve_path("artifacts_s5_dir", "artifacts/session5"),
        "external_enrichment_path": _resolve_path(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "shared": shared_cfg,
        "models": merged_models,
    }


def _load_v3_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
    *,
    default_yaml_rel: str,
    section_key: str,
    models_dir_key: str,
    default_models_rel: str,
    artifacts_dir_key: str,
    default_artifacts_rel: str,
) -> dict[str, Any]:
    """Load v3/Session 7+ YAML configuration for enrichment, RAG, precision, and encoders."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / default_yaml_rel
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Encoder config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    ft_cfg = dict(raw.get(section_key, {}) or {})
    shared_cfg = dict(ft_cfg.get("shared", {}) or {})
    raw_models = dict(ft_cfg.get("models", {}) or {})

    if not raw_models:
        raise ValueError(f"No models configured under {section_key}.models in {yaml_path}")

    def _resolve_path(key: str, default_rel: str, extra_src: dict[str, Any] | None = None) -> Path:
        if extra_src is not None and key in extra_src and extra_src[key] is not None:
            val = extra_src[key]
        else:
            val = raw.get(key, paths_cfg.get(key, default_rel))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    merged_models: dict[str, dict[str, Any]] = {}
    for model_name, model_spec in raw_models.items():
        spec = dict(shared_cfg)
        spec.update(dict(model_spec or {}))
        merged_models[str(model_name)] = spec

    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", cv_cfg.get("seed", 42))),
        "id_threshold": int(raw.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        "n_splits": int(cv_cfg.get("n_splits", raw.get("n_splits", 5))),
        "w_lt713": float(raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5))),
        "inner_val_frac": float(raw.get("inner_val_frac", cv_cfg.get("inner_val_frac", 0.15))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", raw.get("n_sim_trials", 1000))),
        "target_eval_n": int(cv_cfg.get("target_eval_n", raw.get("target_eval_n", 298))),
        models_dir_key: _resolve_path(models_dir_key, default_models_rel),
        artifacts_dir_key: _resolve_path(artifacts_dir_key, default_artifacts_rel),
        "external_enrichment_path": _resolve_path(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "deep_enrichment_v3_path": _resolve_path(
            "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"
        ),
        "deep_enrichment_v4_path": _resolve_path(
            "deep_enrichment_v4_path", "data/external/deep_scholarly_v4.parquet"
        ),
        "author_profiles_path": _resolve_path(
            "author_profiles_path", "data/external/author_profiles.parquet"
        ),
        "deep_enrichment_v3_audit_path": _resolve_path(
            "deep_enrichment_v3_audit_path", "data/external/deep_enrichment_v3_audit.json"
        ),
        "rag_embedding_npz": _resolve_path(
            "rag_embedding_npz",
            "artifacts/session5/embeddings/bge_large__view_f.npz",
            extra_src=shared_cfg,
        ),
        "shared": shared_cfg,
        "models": merged_models,
    }


def load_session7_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 7 YAML configuration for v3 enrichment, RAG, precision, and encoders."""
    return _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session7.yaml",
        section_key="finetuned_encoders_s7",
        models_dir_key="models_s7_dir",
        default_models_rel="artifacts/session7/models",
        artifacts_dir_key="artifacts_s7_dir",
        default_artifacts_rel="artifacts/session7",
    )


def load_session9_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 9 YAML configuration for SWA-Lite v4 encoders, v3 enrichment, and paths."""
    return _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session9.yaml",
        section_key="finetuned_encoders_s9",
        models_dir_key="models_s9_dir",
        default_models_rel="artifacts/session9/models",
        artifacts_dir_key="artifacts_s9_dir",
        default_artifacts_rel="artifacts/session9",
    )


def _attach_merge_2seed_spec(
    loaded: dict[str, Any],
    section_key: str,
) -> dict[str, Any]:
    """Attach normalized `merge_2seed_spec` from a session encoder YAML section if configured."""
    root = Path(loaded["project_root"])
    ft_sec = dict((loaded["raw"] or {}).get(section_key, {}) or {})
    raw_merge = dict(ft_sec.get("merge_2seed_spec", {}) or {})
    if raw_merge:
        def _res_dir(val: Any, default_rel: str) -> Path:
            p = Path(str(val if val is not None else default_rel))
            return p if p.is_absolute() else (root / p)

        loaded["merge_2seed_spec"] = {
            "out_name": str(raw_merge.get("out_name", "ft_bge_m3_long1024_v5_2seed")),
            "base_dir": _res_dir(raw_merge.get("base_dir"), "artifacts/session9/models"),
            "base_name": str(raw_merge.get("base_name", "ft_bge_m3_long1024_v4")),
            "seed2_dir": _res_dir(raw_merge.get("seed2_dir"), "artifacts/session10/models"),
            "seed2_name": str(raw_merge.get("seed2_name", "ft_bge_m3_long1024_v5_seed1042")),
            "weight_base": float(raw_merge.get("weight_base", 0.50)),
            "weight_seed2": float(raw_merge.get("weight_seed2", 0.50)),
        }
    else:
        loaded["merge_2seed_spec"] = None
    return loaded


def load_session10_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 10 YAML configuration for Direction B encoders, 2-seed merge spec, and paths."""
    loaded = _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session10.yaml",
        section_key="finetuned_encoders_s10",
        models_dir_key="models_s10_dir",
        default_models_rel="artifacts/session10/models",
        artifacts_dir_key="artifacts_s10_dir",
        default_artifacts_rel="artifacts/session10",
    )
    return _attach_merge_2seed_spec(loaded, "finetuned_encoders_s10")


def load_session11_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 11 YAML configuration for venue-persona/RAG cross-encoders, bi-encoders, and merge spec."""
    loaded = _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session11.yaml",
        section_key="finetuned_encoders_s11",
        models_dir_key="models_s11_dir",
        default_models_rel="artifacts/session11/models",
        artifacts_dir_key="artifacts_s11_dir",
        default_artifacts_rel="artifacts/session11",
    )
    return _attach_merge_2seed_spec(loaded, "finetuned_encoders_s11")


def load_session17_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 17 YAML configuration for rich_v4 non-LLM encoders (L1 + L2_legacy + L2_true)."""
    loaded = _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session17_dm.yaml",
        section_key="finetuned_encoders_s17",
        models_dir_key="models_s17_dir",
        default_models_rel="artifacts/session17_dm/models",
        artifacts_dir_key="artifacts_s17_dir",
        default_artifacts_rel="artifacts/session17_dm",
    )
    ft_sec = dict((loaded["raw"] or {}).get("finetuned_encoders_s17", {}) or {})
    if "w_lt713" in ft_sec and ft_sec["w_lt713"] is not None:
        loaded["w_lt713"] = float(ft_sec["w_lt713"])
    return loaded


def load_session18_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 18 YAML configuration for 3-seed rich_v4_s18 non-LLM Cross-Encoder (0 LLMs)."""
    loaded = _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session18_dm.yaml",
        section_key="finetuned_encoders_s18",
        models_dir_key="models_s18_dir",
        default_models_rel="artifacts/session18_dm/models",
        artifacts_dir_key="artifacts_s18_dir",
        default_artifacts_rel="artifacts/session18_dm",
    )
    ft_sec = dict((loaded["raw"] or {}).get("finetuned_encoders_s18", {}) or {})
    if "w_lt713" in ft_sec and ft_sec["w_lt713"] is not None:
        loaded["w_lt713"] = float(ft_sec["w_lt713"])
    raw = loaded["raw"] or {}
    root = Path(loaded["project_root"])
    p_v5 = Path(str(raw.get("deep_enrichment_v5_path", "data/external/deep_scholarly_v5_struct.parquet")))
    loaded["deep_enrichment_v5_path"] = p_v5 if p_v5.is_absolute() else (root / p_v5)
    return loaded


def load_session19_encoder_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load Session 19 YAML configuration for 3 orthogonal non-LLM rich_v4_s18 encoders (0 LLMs)."""
    loaded = _load_v3_encoder_config(
        cfg=cfg,
        config_path=config_path,
        default_yaml_rel="configs/session19_dm.yaml",
        section_key="finetuned_encoders_s19",
        models_dir_key="models_s19_dir",
        default_models_rel="artifacts/session19_dm/models",
        artifacts_dir_key="artifacts_s19_dir",
        default_artifacts_rel="artifacts/session19_dm",
    )
    ft_sec = dict((loaded["raw"] or {}).get("finetuned_encoders_s19", {}) or {})
    if "w_lt713" in ft_sec and ft_sec["w_lt713"] is not None:
        loaded["w_lt713"] = float(ft_sec["w_lt713"])
    raw = loaded["raw"] or {}
    root = Path(loaded["project_root"])
    p_v5 = Path(str(raw.get("deep_enrichment_v5_path", "data/external/deep_scholarly_v5_struct.parquet")))
    loaded["deep_enrichment_v5_path"] = p_v5 if p_v5.is_absolute() else (root / p_v5)
    return loaded


def resolve_encoder_precision(
    backbone_id: str,
    model_cfg: dict[str, Any],
    use_cuda: bool,
) -> dict[str, Any]:
    """Resolve precision mode safely (forcing use_bf16=False on DeBERTa/mxbai-rerank to avoid fp32 collapse)."""
    raw_mode = model_cfg.get("precision_mode")
    if raw_mode is not None and str(raw_mode).strip():
        mode = str(raw_mode).strip().lower()
    else:
        mode = "bf16" if bool(model_cfg.get("use_bf16", False)) else "fp32"

    if mode not in {"bf16", "fp16", "fp32"}:
        raise ValueError(f"Unsupported precision_mode '{mode}'. Expected 'bf16', 'fp16', or 'fp32'.")

    bid_lower = str(backbone_id).lower()
    is_deberta = ("deberta" in bid_lower) or ("mxbai-rerank" in bid_lower)
    if not is_deberta:
        try:
            from transformers import AutoConfig

            cfg_probe = AutoConfig.from_pretrained(str(backbone_id), local_files_only=True)
            model_type_str = str(getattr(cfg_probe, "model_type", "") or "").lower()
            if "deberta" in model_type_str:
                is_deberta = True
        except Exception:
            pass

    if is_deberta:
        if mode == "bf16" or raw_mode is None or bool(model_cfg.get("use_bf16", False)):
            if mode == "bf16":
                mode = "fp32"
        use_bf16 = False
    else:
        use_bf16 = mode == "bf16"

    if not use_cuda:
        effective_mode = "fp32"
        return {
            "precision_mode": effective_mode,
            "use_bf16": False,
            "use_fp16": False,
            "use_grad_scaler": False,
            "autocast_enabled": False,
            "autocast_dtype": None,
        }

    effective_mode = mode
    use_fp16 = effective_mode == "fp16"
    use_bf16_eff = False if is_deberta else (effective_mode == "bf16")
    autocast_dtype: torch.dtype | None = (
        torch.bfloat16 if use_bf16_eff else (torch.float16 if use_fp16 else None)
    )
    return {
        "precision_mode": effective_mode,
        "use_bf16": bool(use_bf16_eff),
        "use_fp16": bool(use_fp16),
        "use_grad_scaler": bool(use_fp16),
        "autocast_enabled": bool(use_bf16_eff or use_fp16),
        "autocast_dtype": autocast_dtype,
    }


def _parse_str_list(raw_val: Any) -> list[str]:
    """Parse list/array/JSON string into a list of non-empty strings."""
    if raw_val is None:
        return []
    if isinstance(raw_val, np.ndarray):
        items = raw_val.tolist()
    elif isinstance(raw_val, (list, tuple)):
        items = list(raw_val)
    elif isinstance(raw_val, float) and np.isnan(raw_val):
        return []
    else:
        s = str(raw_val).strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                items = parsed if isinstance(parsed, list) else [s]
            except Exception:
                items = [part.strip() for part in s.split(",")]
        else:
            items = [part.strip() for part in s.split(",")]
    return [str(x).strip() for x in items if str(x).strip()]


def _merge_authors_with_flag(
    raw_authors: Any,
    recovered_json: Any,
    is_missing_raw: Any,
    max_authors: int = 6,
) -> tuple[str, str]:
    """Merge raw canonical authors + recovered_authors_json (up to max_authors) and raw_missing flag."""
    raw_list = _parse_str_list(raw_authors)
    rec_list = _parse_str_list(recovered_json)

    if is_missing_raw is not None and not (isinstance(is_missing_raw, float) and np.isnan(is_missing_raw)):
        raw_missing_flag = bool(int(is_missing_raw)) if isinstance(is_missing_raw, (int, float, np.integer, np.floating)) else bool(is_missing_raw)
    else:
        raw_missing_flag = len(raw_list) == 0
    raw_missing_str = "yes" if raw_missing_flag else "no"

    seen: set[str] = set()
    merged: list[str] = []
    for item in raw_list + rec_list:
        canon = canonicalize_author(item)
        key = canon if canon else item.lower().strip()
        display = canon if canon else item.strip()
        if key and key not in seen:
            seen.add(key)
            merged.append(display)
        if len(merged) >= max_authors:
            break

    authors_str = ", ".join(merged) if merged else "none"
    return authors_str, raw_missing_str


def _parse_top_topics(raw_json: Any, k: int = 5) -> str:
    """Format up to top-k topics from topics_json."""
    items = _parse_str_list(raw_json)[:k]
    return ", ".join(items) if items else "none"


def compute_within_vy_citation_buckets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Compute unlabeled within-(venue, year) cit_pctl_in_vy across train+test and bucketize.

    Zero labels are used. Returns `(pctl_tr, pctl_te, buckets_tr, buckets_te)`.
    """

    def _extract_cit_and_match(df_split: pd.DataFrame, enr_split: pd.DataFrame) -> pd.DataFrame:
        n = len(df_split)
        venues = df_split["venue"].fillna("unknown").astype(str).str.strip().str.lower()
        years = pd.to_numeric(df_split["year"], errors="coerce").fillna(0).astype(int)

        if "cited_by_count" in enr_split.columns:
            cit = pd.to_numeric(enr_split["cited_by_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        elif "citation_count" in enr_split.columns:
            cit = pd.to_numeric(enr_split["citation_count"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        else:
            cit = np.zeros(n, dtype=np.float64)

        matched = cit > 0.0
        for col in ("openalex_id", "s2_paper_id", "resolved_doi"):
            if col in enr_split.columns:
                vals = enr_split[col].fillna("").astype(str).str.strip().to_numpy()
                matched = matched | (vals != "")

        return pd.DataFrame(
            {
                "venue_norm": venues.to_numpy(),
                "year_int": years.to_numpy(),
                "cit_count": cit,
                "is_matched": matched,
            }
        )

    tr_meta = _extract_cit_and_match(train_df, enr_tr)
    te_meta = _extract_cit_and_match(test_df, enr_te)
    comb = pd.concat([tr_meta, te_meta], ignore_index=True)

    # Transductive unlabeled rank percentile within each (venue, year) across train + test
    pctl_all = (
        comb.groupby(["venue_norm", "year_int"], sort=False)["cit_count"]
        .rank(method="average", pct=True)
        .to_numpy(dtype=np.float64)
    )
    cit_all = comb["cit_count"].to_numpy(dtype=np.float64)
    matched_all = comb["is_matched"].to_numpy(dtype=bool)

    buckets_all: list[str] = []
    for pctl, cit, is_m in zip(pctl_all, cit_all, matched_all):
        if (not is_m) or (cit <= 0.0):
            buckets_all.append("Zero/Unmatched")
        elif pctl >= 0.90:
            buckets_all.append("Top 10%")
        elif pctl >= 0.75:
            buckets_all.append("Top 25%")
        elif pctl >= 0.50:
            buckets_all.append("Top 50%")
        else:
            buckets_all.append("Bottom 50%")

    n_tr = len(train_df)
    pctl_tr = np.where((~matched_all[:n_tr]) | (cit_all[:n_tr] <= 0.0), 0.0, pctl_all[:n_tr])
    pctl_te = np.where((~matched_all[n_tr:]) | (cit_all[n_tr:] <= 0.0), 0.0, pctl_all[n_tr:])
    return pctl_tr, pctl_te, buckets_all[:n_tr], buckets_all[n_tr:]


def _format_prompts_for_split(
    df: pd.DataFrame,
    doi_df: pd.DataFrame,
    enr_df: pd.DataFrame,
    cit_buckets: Sequence[str],
    prompt_mode: str,
    sep_token: str = "[SEP]",
    max_authors: int = 6,
    max_topics: int = 5,
) -> list[str]:
    """Format metadata-first structured prompts for one dataset split."""
    titles = (
        df["clean_title"].fillna("").astype(str).str.strip().tolist()
        if "clean_title" in df.columns
        else df["title"].fillna("").astype(str).str.strip().tolist()
    )
    venues = df["venue"].fillna("unknown").astype(str).str.strip().tolist()
    years = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int).tolist()
    sub_venues = (
        doi_df["sub_venue"].fillna("unknown").astype(str).str.strip().tolist()
        if "sub_venue" in doi_df.columns
        else ["unknown"] * len(df)
    )

    if "canonical_authors" in df.columns:
        raw_auths_col = df["canonical_authors"].tolist()
    elif "authors" in df.columns:
        raw_auths_col = df["authors"].tolist()
    else:
        raw_auths_col = [[] for _ in range(len(df))]

    if "is_author_missing" in df.columns:
        missing_col = df["is_author_missing"].tolist()
    elif "is_author_missing_raw" in enr_df.columns:
        missing_col = enr_df["is_author_missing_raw"].tolist()
    else:
        missing_col = [None] * len(df)

    rec_auths_col = (
        enr_df["recovered_authors_json"].tolist()
        if "recovered_authors_json" in enr_df.columns
        else ["[]"] * len(df)
    )
    topics_col = (
        enr_df["topics_json"].tolist() if "topics_json" in enr_df.columns else ["[]"] * len(df)
    )
    abstracts = (
        enr_df["abstract"].fillna("").astype(str).str.strip().tolist()
        if "abstract" in enr_df.columns
        else [""] * len(df)
    )
    tldrs = (
        enr_df["tldr"].fillna("").astype(str).str.strip().tolist()
        if "tldr" in enr_df.columns
        else [""] * len(df)
    )

    texts: list[str] = []
    for (
        raw_auths,
        rec_auths,
        is_miss,
        cit_b,
        venue,
        year,
        sv,
        top_raw,
        title,
        abs_s,
        tldr_s,
    ) in zip(
        raw_auths_col,
        rec_auths_col,
        missing_col,
        cit_buckets,
        venues,
        years,
        sub_venues,
        topics_col,
        titles,
        abstracts,
        tldrs,
    ):
        authors_str, raw_missing_str = _merge_authors_with_flag(
            raw_auths, rec_auths, is_miss, max_authors=max_authors
        )
        topics_str = _parse_top_topics(top_raw, k=max_topics)
        v_str = venue if venue else "unknown"
        sv_str = sv if sv else "unknown"
        abs_or_tldr = abs_s if abs_s else tldr_s

        header_prefix = (
            f"Authors: {authors_str} (raw_missing={raw_missing_str}) | "
            f"Citation Rank: {cit_b} | "
            f"Topics: {topics_str} | "
            f"Venue: {v_str} ({year}) | "
            f"Subvenue: {sv_str} | "
            f"Title: {title}"
        )

        if prompt_mode == "title_meta_compact":
            texts.append(header_prefix)
        elif prompt_mode == "specter2_sep":
            body = abs_or_tldr if abs_or_tldr else "none"
            texts.append(f"{header_prefix} {sep_token} {body}")
        elif prompt_mode == "full_rich":
            body = abs_or_tldr if abs_or_tldr else "none"
            texts.append(f"{header_prefix} | Abstract: {body}")
        else:
            raise ValueError(
                f"Unsupported prompt_mode '{prompt_mode}'. Expected one of {_VALID_PROMPT_MODES}."
            )
    return texts


def build_session5_encoder_texts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    *,
    prompt_mode: str = "full_rich",
    sep_token: str = "[SEP]",
    max_authors: int = 6,
    max_topics: int = 5,
) -> tuple[list[str], list[str]]:
    """Build deterministic metadata-first Session 5 encoder prompts for train and test.

    Computes unlabeled within-(venue, year) citation rank percentiles across `train + test`,
    merges raw canonical + recovered authors (up to 6) with `raw_missing=yes/no`, and formats
    prompts so Authors, Citation Rank, Topics, Venue (Year), and Title always sit at the start.
    """
    if prompt_mode not in _VALID_PROMPT_MODES:
        raise ValueError(
            f"Unsupported prompt_mode '{prompt_mode}'. Expected one of {_VALID_PROMPT_MODES}."
        )

    _, _, buckets_tr, buckets_te = compute_within_vy_citation_buckets(
        train_df=train_df,
        test_df=test_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
    )
    texts_tr = _format_prompts_for_split(
        df=train_df,
        doi_df=doi_train_df,
        enr_df=enr_tr,
        cit_buckets=buckets_tr,
        prompt_mode=prompt_mode,
        sep_token=sep_token,
        max_authors=max_authors,
        max_topics=max_topics,
    )
    texts_te = _format_prompts_for_split(
        df=test_df,
        doi_df=doi_test_df,
        enr_df=enr_te,
        cit_buckets=buckets_te,
        prompt_mode=prompt_mode,
        sep_token=sep_token,
        max_authors=max_authors,
        max_topics=max_topics,
    )
    return texts_tr, texts_te


def _clean_single_author_display(item: str, *, title_if_lower: bool = False) -> str:
    """Clean one author display string without inverting First/Last token order."""
    s = html.unescape(str(item))
    s = unicodedata.normalize("NFKC", s)
    s = _MULTI_WS_RE.sub(" ", s).strip(" ,;\t\r\n")
    if not s:
        return ""
    has_alpha = any(ch.isalpha() for ch in s)
    if has_alpha and s.isupper():
        s = s.title()
    elif title_if_lower and has_alpha and s.islower():
        s = s.title()
    return s


def _parse_raw_authors_for_display(raw_authors: Any) -> list[str]:
    """Parse raw authors column cleanly, splitting only on comma, semicolon, or ' and '."""
    if raw_authors is None:
        return []
    if isinstance(raw_authors, np.ndarray):
        raw_items = [str(x) for x in raw_authors.tolist()]
    elif isinstance(raw_authors, (list, tuple)):
        raw_items = [str(x) for x in raw_authors]
    elif isinstance(raw_authors, float) and np.isnan(raw_authors):
        return []
    else:
        s = html.unescape(str(raw_authors))
        s = unicodedata.normalize("NFKC", s).strip(" ,;\t\r\n")
        if not s:
            return []
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    raw_items = [str(x) for x in parsed]
                else:
                    raw_items = _NATURAL_AUTHOR_SPLIT_RE.split(s)
            except Exception:
                raw_items = _NATURAL_AUTHOR_SPLIT_RE.split(s)
        else:
            raw_items = _NATURAL_AUTHOR_SPLIT_RE.split(s)

    cleaned: list[str] = []
    for item in raw_items:
        c = _clean_single_author_display(item, title_if_lower=False)
        if c:
            cleaned.append(c)
    return cleaned


def format_natural_authors(
    raw_authors: Any,
    display_names_json: Any,
    recovered_authors_json: Any,
    is_missing_raw: Any,
    max_authors: int = 6,
) -> tuple[str, str]:
    """Format naturally capitalized authors without canonicalize_author() inversion.

    Cleans raw authors (preserving capitalization unless ALL-CAPS), supplements with
    `author_display_names_json` from v3 enrichment, and falls back to `.title()` on
    `recovered_authors_json` only if needed. Deduplicates case-insensitively and returns
    `(authors_str, missing_raw_str)` where `missing_raw_str` is `'yes'` or `'no'`.
    """
    raw_list = _parse_raw_authors_for_display(raw_authors)
    if is_missing_raw is not None and not (isinstance(is_missing_raw, float) and np.isnan(is_missing_raw)):
        raw_missing_flag = (
            bool(int(is_missing_raw))
            if isinstance(is_missing_raw, (int, float, np.integer, np.floating))
            else bool(is_missing_raw)
        )
    else:
        raw_missing_flag = len(raw_list) == 0
    missing_raw_str = "yes" if raw_missing_flag else "no"

    display_list = [
        c
        for item in _parse_str_list(display_names_json)
        if (c := _clean_single_author_display(item, title_if_lower=False))
    ]

    seen: set[str] = set()
    merged: list[str] = []

    def _add_items(items: Sequence[str]) -> None:
        for name in items:
            key = _MULTI_WS_RE.sub(" ", name.casefold()).strip()
            if key and key not in seen:
                seen.add(key)
                merged.append(name)
            if len(merged) >= max_authors:
                break

    _add_items(raw_list)
    if len(merged) < max_authors:
        _add_items(display_list)

    if not merged:
        recovered_list = [
            c
            for item in _parse_str_list(recovered_authors_json)
            if (c := _clean_single_author_display(item.title(), title_if_lower=True))
        ]
        _add_items(recovered_list)

    authors_str = ", ".join(merged) if merged else "none"
    return authors_str, missing_raw_str


def _clean_list_str(raw_val: Any, max_items: int) -> str:
    """Clean list/JSON/CSV string, deduplicate case-insensitively, and cap at max_items."""
    items = _parse_str_list(raw_val)
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = _MULTI_WS_RE.sub(" ", html.unescape(unicodedata.normalize("NFKC", str(item)))).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
        if len(out) >= max_items:
            break
    return ", ".join(out) if out else "none"


def _first_n_sentences(text: str, n: int = 2) -> str:
    """Extract up to the first `n` sentences from a non-empty abstract string."""
    s = _MULTI_WS_RE.sub(" ", str(text or "")).strip()
    if not s or s.lower() == "none":
        return "none"
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(s) if p.strip()]
    if not parts:
        return s
    return " ".join(parts[:n])


def _truncate_words(text: str, max_words: int) -> str:
    """Truncate text cleanly to at most `max_words` whitespace-delimited words."""
    s = _MULTI_WS_RE.sub(" ", str(text or "")).strip()
    if not s or s.lower() == "none":
        return "none"
    words = s.split()
    if len(words) <= max_words:
        return s
    return " ".join(words[:max_words])


def _align_v3_split(
    df: pd.DataFrame,
    deep_v3_df: pd.DataFrame | None,
    split_name: str,
) -> pd.DataFrame:
    """Align deep_scholarly_v3 rows cleanly to `df` by `id` (or position if `id` absent)."""
    n = len(df)
    if deep_v3_df is None or len(deep_v3_df) == 0:
        return pd.DataFrame(index=range(n))

    sub = deep_v3_df
    if "split" in sub.columns and (sub["split"] == split_name).any():
        sub = sub[sub["split"] == split_name].copy()
    else:
        sub = sub.copy()

    if "row_idx" in sub.columns:
        sub = sub.sort_values("row_idx")

    if "id" in df.columns and "id" in sub.columns:
        df_ids = df["id"].to_numpy(dtype=np.int64)
        if len(sub) == n and np.array_equal(sub["id"].to_numpy(dtype=np.int64), df_ids):
            return sub.reset_index(drop=True)
        return (
            pd.DataFrame({"id": df_ids})
            .merge(sub.drop_duplicates("id"), on="id", how="left")
            .reset_index(drop=True)
        )

    if len(sub) == n:
        return sub.reset_index(drop=True)
    return sub.reindex(range(n)).reset_index(drop=True)


def _format_rag_suffix(
    loved_titles: Sequence[str],
    skipped_titles: Sequence[str],
) -> str:
    """Format the RAG neighbor suffix appended to `rag_rich_v3` prompts."""
    loved_clean = [_MULTI_WS_RE.sub(" ", str(t)).strip() for t in loved_titles if str(t).strip()]
    skipped_clean = [_MULTI_WS_RE.sub(" ", str(t)).strip() for t in skipped_titles if str(t).strip()]
    loved_str = "; ".join(loved_clean) if loved_clean else "none"
    skipped_str = "; ".join(skipped_clean) if skipped_clean else "none"
    return f" | Similar Loved Papers (L5): {loved_str} | Similar Skipped Papers (L1): {skipped_str}"


def _format_v3_prompts_for_split(
    df: pd.DataFrame,
    doi_df: pd.DataFrame | None,
    enr_df: pd.DataFrame | None,
    deep_v3_df: pd.DataFrame | None,
    cit_buckets: Sequence[str],
    *,
    prompt_mode: str,
    deep_v4_df: pd.DataFrame | None = None,
    deep_v5_df: pd.DataFrame | None = None,
    rag_neighbors: Sequence[tuple[Sequence[str], Sequence[str]]] | None = None,
    max_authors: int = 6,
    max_topics: int = 5,
    max_venues: int = 4,
    max_labs: int = 3,
    max_keywords: int = 6,
    cited_context_max_chars: int = 350,
    rag_abstract_max_words: int = 180,
    include_rag_suffix: bool = True,
) -> list[str]:
    """Format Title-first Session 7 v3 prompts (`rich_v3`, `compact_v3`, `rag_rich_v3`)."""
    n = len(df)
    if n == 0:
        return []

    titles = (
        df["clean_title"].fillna("").astype(str).str.strip().tolist()
        if "clean_title" in df.columns
        else df["title"].fillna("").astype(str).str.strip().tolist()
    )
    venues = (
        df["venue"].fillna("unknown").astype(str).str.strip().tolist()
        if "venue" in df.columns
        else ["unknown"] * n
    )
    years = (
        pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int).tolist()
        if "year" in df.columns
        else [0] * n
    )
    sub_venues = (
        doi_df["sub_venue"].fillna("unknown").astype(str).str.strip().tolist()
        if doi_df is not None and "sub_venue" in doi_df.columns
        else ["unknown"] * n
    )

    if "authors" in df.columns:
        raw_auths_col = df["authors"].tolist()
    elif "canonical_authors" in df.columns:
        raw_auths_col = df["canonical_authors"].tolist()
    else:
        raw_auths_col = [""] * n

    if "is_author_missing" in df.columns:
        missing_col = df["is_author_missing"].tolist()
    elif enr_df is not None and "is_author_missing_raw" in enr_df.columns:
        missing_col = enr_df["is_author_missing_raw"].tolist()
    else:
        missing_col = [None] * n

    disp_auths_col = (
        deep_v3_df["author_display_names_json"].tolist()
        if deep_v3_df is not None and "author_display_names_json" in deep_v3_df.columns
        else ["[]"] * n
    )
    rec_auths_col = (
        enr_df["recovered_authors_json"].tolist()
        if enr_df is not None and "recovered_authors_json" in enr_df.columns
        else ["[]"] * n
    )
    author_areas_col = (
        deep_v3_df["author_career_topics_summary"].tolist()
        if deep_v3_df is not None and "author_career_topics_summary" in deep_v3_df.columns
        else [""] * n
    )
    citing_venues_col = (
        deep_v3_df["citing_venues_top5"].tolist()
        if deep_v3_df is not None and "citing_venues_top5" in deep_v3_df.columns
        else [""] * n
    )
    cited_venues_col = (
        deep_v3_df["cited_venues_top5"].tolist()
        if deep_v3_df is not None and "cited_venues_top5" in deep_v3_df.columns
        else [""] * n
    )
    topics_col = (
        enr_df["topics_json"].tolist()
        if enr_df is not None and "topics_json" in enr_df.columns
        else ["[]"] * n
    )
    tldrs = (
        enr_df["tldr"].fillna("").astype(str).str.strip().tolist()
        if enr_df is not None and "tldr" in enr_df.columns
        else [""] * n
    )
    abstracts_enr = (
        enr_df["abstract"].fillna("").astype(str).str.strip().tolist()
        if enr_df is not None and "abstract" in enr_df.columns
        else [""] * n
    )
    abstracts_rec_v3 = (
        deep_v3_df["recovered_abstract_v3"].fillna("").astype(str).str.strip().tolist()
        if deep_v3_df is not None and "recovered_abstract_v3" in deep_v3_df.columns
        else [""] * n
    )
    intros_v3 = (
        deep_v3_df["oa_intro_snippet"].fillna("").astype(str).str.strip().tolist()
        if deep_v3_df is not None and "oa_intro_snippet" in deep_v3_df.columns
        else [""] * n
    )
    inst_se_col = (
        enr_df["institutions_json"].tolist()
        if enr_df is not None and "institutions_json" in enr_df.columns
        else ["[]"] * n
    )
    v4_cc_col = (
        deep_v4_df["country_codes_json"].tolist()
        if deep_v4_df is not None and "country_codes_json" in deep_v4_df.columns
        else ["[]"] * n
    )
    v4_inst_id_col = (
        deep_v4_df["institution_oa_ids_json"].tolist()
        if deep_v4_df is not None and "institution_oa_ids_json" in deep_v4_df.columns
        else ["[]"] * n
    )
    v4_kw_col = (
        deep_v4_df["paper_keywords"].fillna("").astype(str).str.strip().tolist()
        if deep_v4_df is not None and "paper_keywords" in deep_v4_df.columns
        else [""] * n
    )
    v4_cited_titles_col = (
        deep_v4_df["cited_titles_concat"].fillna("").astype(str).str.strip().tolist()
        if deep_v4_df is not None and "cited_titles_concat" in deep_v4_df.columns
        else [""] * n
    )
    v5_pages_col = (
        deep_v5_df["page_count"].fillna(-1).astype(int).tolist()
        if deep_v5_df is not None and "page_count" in deep_v5_df.columns
        else [-1] * n
    )
    v5_arxiv_cat_col = (
        deep_v5_df["arxiv_primary_cat"].fillna("none").astype(str).str.strip().tolist()
        if deep_v5_df is not None and "arxiv_primary_cat" in deep_v5_df.columns
        else ["none"] * n
    )
    v5_oa_type_col = (
        deep_v5_df["oa_type_cat"].fillna("missing").astype(str).str.strip().tolist()
        if deep_v5_df is not None and "oa_type_cat" in deep_v5_df.columns
        else ["missing"] * n
    )

    if rag_neighbors is not None and len(rag_neighbors) != n:
        raise ValueError(f"Expected {n} rag_neighbors entries, got {len(rag_neighbors)}.")

    texts: list[str] = []
    for idx in range(n):
        title_s = titles[idx] if titles[idx] else "none"
        v_str = venues[idx] if venues[idx] else "unknown"
        sv_str = sub_venues[idx] if sub_venues[idx] else "unknown"
        year_i = years[idx]
        authors_str, missing_raw_str = format_natural_authors(
            raw_authors=raw_auths_col[idx],
            display_names_json=disp_auths_col[idx],
            recovered_authors_json=rec_auths_col[idx],
            is_missing_raw=missing_col[idx],
            max_authors=max_authors,
        )
        areas_str = _clean_list_str(author_areas_col[idx], max_topics)
        cit_b = cit_buckets[idx]
        citing_str = _clean_list_str(citing_venues_col[idx], max_venues)
        cited_str = _clean_list_str(cited_venues_col[idx], max_venues)
        topics_str = _clean_list_str(topics_col[idx], max_topics)
        tldr_s = tldrs[idx] if tldrs[idx] else "none"
        abs_v3 = (
            abstracts_enr[idx]
            if abstracts_enr[idx]
            else (abstracts_rec_v3[idx] if abstracts_rec_v3[idx] else "none")
        )
        intro_s = intros_v3[idx] if intros_v3[idx] else "none"

        if prompt_mode in (
            "rich_v3",
            "pairwise_persona_v3",
            "venue_persona_v4",
            "venue_rag_cross_v4",
        ):
            texts.append(
                f"Title: {title_s} | "
                f"Venue: {v_str} ({year_i}, {sv_str}) | "
                f"Authors: {authors_str} (missing_raw={missing_raw_str}) | "
                f"Author Research Areas: {areas_str} | "
                f"Impact: {cit_b} | "
                f"Cited By/Refs Venues: {citing_str} / {cited_str} | "
                f"Topics: {topics_str} | "
                f"TLDR: {tldr_s} | "
                f"Abstract: {abs_v3} | "
                f"Intro: {intro_s}"
            )
        elif prompt_mode == "compact_v3":
            tldr_or_2s = tldrs[idx] if tldrs[idx] else _first_n_sentences(abs_v3, n=2)
            texts.append(
                f"Title: {title_s} | "
                f"Venue: {v_str} ({year_i}, {sv_str}) | "
                f"Authors: {authors_str} (missing_raw={missing_raw_str}) | "
                f"Author Areas: {areas_str} | "
                f"Cited/Citing: {cited_str} / {citing_str} | "
                f"TLDR: {tldr_or_2s}"
            )
        elif prompt_mode == "rag_rich_v3":
            abs_trunc = _truncate_words(abs_v3, max_words=rag_abstract_max_words)
            base_prompt = (
                f"Title: {title_s} | "
                f"Venue: {v_str} ({year_i}, {sv_str}) | "
                f"Authors: {authors_str} (missing_raw={missing_raw_str}) | "
                f"Author Research Areas: {areas_str} | "
                f"Impact: {cit_b} | "
                f"Cited By/Refs Venues: {citing_str} / {cited_str} | "
                f"Topics: {topics_str} | "
                f"TLDR: {tldr_s} | "
                f"Abstract: {abs_trunc}"
            )
            if include_rag_suffix:
                loved, skipped = rag_neighbors[idx] if rag_neighbors is not None else ([], [])
                texts.append(base_prompt + _format_rag_suffix(loved, skipped))
            else:
                texts.append(base_prompt)
        elif prompt_mode in (
            "rich_v4",
            "rich_v4_s18",
            "pairwise_persona_rich_v4",
            "pairwise_persona_rich_v4_s18",
            "pairwise_rag_exemplar_rich_v4_s18",
        ):
            # Front-load Title + Venue + Labs + Concepts + Keywords + Cited Context so NEVER truncated
            is_s18_card = prompt_mode in (
                "rich_v4_s18",
                "pairwise_persona_rich_v4_s18",
                "pairwise_rag_exemplar_rich_v4_s18",
            )
            if is_s18_card:
                title_s = _MULTI_WS_RE.sub(" ", html.unescape(html.unescape(title_s))).strip() or "none"
            lab_names = [
                _MULTI_WS_RE.sub(" ", s).strip()
                for s in _parse_str_list(inst_se_col[idx])
                if str(s).strip()
            ][:max_labs]
            if not lab_names:
                ccs = [str(c).strip() for c in _parse_str_list(v4_cc_col[idx]) if str(c).strip()][:2]
                iids = [str(c).strip() for c in _parse_str_list(v4_inst_id_col[idx]) if str(c).strip()][:2]
                lab_names = [f"Country:{c}" for c in ccs] + iids
            labs_str = ", ".join(lab_names) if lab_names else "none"

            generic_t = {"computer science", "mathematics", "engineering", "philosophy"}
            raw_top_items = [
                _MULTI_WS_RE.sub(" ", s).strip()
                for s in _parse_str_list(topics_col[idx])
                if str(s).strip()
            ]
            filt_top = [t for t in raw_top_items if t.lower() not in generic_t][:max_topics]
            if not filt_top and raw_top_items:
                filt_top = raw_top_items[:max_topics]
            concepts_str = ", ".join(filt_top) if filt_top else "none"

            kw_parts = [
                _MULTI_WS_RE.sub(" ", p).strip()
                for p in str(v4_kw_col[idx]).split(";")
                if p.strip()
            ][:max_keywords]
            keywords_str = ", ".join(kw_parts) if kw_parts else "none"

            ct_clean = _MULTI_WS_RE.sub(" ", str(v4_cited_titles_col[idx])).strip()
            cited_ctx_str = ct_clean[: int(cited_context_max_chars)].strip() if ct_clean else "none"

            abs_or_tldr = abs_v3 if abs_v3 != "none" else tldr_s
            s18_meta = ""
            if is_s18_card:
                pg_i = int(v5_pages_col[idx])
                pg_s = f"{pg_i}p" if pg_i > 0 else "unknown"
                arx_s = v5_arxiv_cat_col[idx] if v5_arxiv_cat_col[idx] else "none"
                oa_t = v5_oa_type_col[idx] if v5_oa_type_col[idx] else "missing"
                s18_meta = f"Pages: {pg_s} | ArXivCat: {arx_s} | OAType: {oa_t} | "
            texts.append(
                f"Title: {title_s} | "
                f"Venue: {v_str} ({sv_str}, {year_i}) | "
                f"{s18_meta}"
                f"Labs: {labs_str} | "
                f"Concepts: {concepts_str} | "
                f"Keywords: {keywords_str} | "
                f"Cited Context: {cited_ctx_str} | "
                f"Authors: {authors_str} ({areas_str}) | "
                f"Abstract: {abs_or_tldr} | "
                f"Intro: {intro_s}"
            )
        else:
            raise ValueError(
                f"Unsupported Session 7 prompt_mode '{prompt_mode}'. Expected one of {_VALID_S7_PROMPT_MODES}."
            )
    return texts


def build_session7_encoder_texts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
    enr_tr: pd.DataFrame | None,
    enr_te: pd.DataFrame | None,
    *,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    deep_v4_tr: pd.DataFrame | None = None,
    deep_v4_te: pd.DataFrame | None = None,
    deep_v5_tr: pd.DataFrame | None = None,
    deep_v5_te: pd.DataFrame | None = None,
    rag_neighbors_tr: list[tuple[list[str], list[str]]] | None = None,
    rag_neighbors_te: list[tuple[list[str], list[str]]] | None = None,
    prompt_mode: str = "rich_v3",
    sep_token: str = "[SEP]",
    max_authors: int = 6,
    max_topics: int = 5,
    max_venues: int = 4,
    max_labs: int = 3,
    max_keywords: int = 6,
    cited_context_max_chars: int = 350,
    rag_abstract_max_words: int = 180,
) -> tuple[list[str], list[str]]:
    """Build Title-and-Venue-first Session 7/17 encoder prompts (`rich_v3`, `compact_v3`, `rag_rich_v3`, `rich_v4`)."""
    del sep_token  # Kept for uniform prompt-builder signature compatibility
    if prompt_mode not in _VALID_S7_PROMPT_MODES:
        raise ValueError(
            f"Unsupported Session 7 prompt_mode '{prompt_mode}'. Expected one of {_VALID_S7_PROMPT_MODES}."
        )

    eff_enr_tr = enr_tr if enr_tr is not None else pd.DataFrame(index=range(len(train_df)))
    eff_enr_te = enr_te if enr_te is not None else pd.DataFrame(index=range(len(test_df)))
    v3_tr_aligned = _align_v3_split(train_df, deep_v3_tr, "train")
    v3_te_aligned = _align_v3_split(test_df, deep_v3_te, "test")
    v4_tr_aligned = _align_v3_split(train_df, deep_v4_tr, "train") if deep_v4_tr is not None else None
    v4_te_aligned = _align_v3_split(test_df, deep_v4_te, "test") if deep_v4_te is not None else None
    v5_tr_aligned = _align_v3_split(train_df, deep_v5_tr, "train") if deep_v5_tr is not None else None
    v5_te_aligned = _align_v3_split(test_df, deep_v5_te, "test") if deep_v5_te is not None else None

    _, _, buckets_tr, buckets_te = compute_within_vy_citation_buckets(
        train_df=train_df,
        test_df=test_df,
        enr_tr=eff_enr_tr,
        enr_te=eff_enr_te,
    )
    texts_tr = _format_v3_prompts_for_split(
        df=train_df,
        doi_df=doi_train_df,
        enr_df=eff_enr_tr,
        deep_v3_df=v3_tr_aligned,
        deep_v4_df=v4_tr_aligned,
        deep_v5_df=v5_tr_aligned,
        cit_buckets=buckets_tr,
        prompt_mode=prompt_mode,
        rag_neighbors=rag_neighbors_tr,
        max_authors=max_authors,
        max_topics=max_topics,
        max_venues=max_venues,
        max_labs=max_labs,
        max_keywords=max_keywords,
        cited_context_max_chars=cited_context_max_chars,
        rag_abstract_max_words=rag_abstract_max_words,
        include_rag_suffix=True,
    )
    texts_te = _format_v3_prompts_for_split(
        df=test_df,
        doi_df=doi_test_df,
        enr_df=eff_enr_te,
        deep_v3_df=v3_te_aligned,
        deep_v4_df=v4_te_aligned,
        deep_v5_df=v5_te_aligned,
        cit_buckets=buckets_te,
        prompt_mode=prompt_mode,
        rag_neighbors=rag_neighbors_te,
        max_authors=max_authors,
        max_topics=max_topics,
        max_venues=max_venues,
        max_labs=max_labs,
        max_keywords=max_keywords,
        cited_context_max_chars=cited_context_max_chars,
        rag_abstract_max_words=rag_abstract_max_words,
        include_rag_suffix=True,
    )
    return texts_tr, texts_te


def build_fold_persona_query(
    texts: Sequence[str],
    y_all: np.ndarray,
    pool_idx: np.ndarray,
    *,
    top_l5: int = 18,
    top_l1: int = 12,
    max_features: int = 3000,
    min_df: int = 2,
) -> str:
    """Build a strictly fold-local persona query from pool_idx labels (y==5 vs y==1) via TF-IDF + smoothed log-odds."""
    pool_arr = np.asarray(pool_idx, dtype=np.int64)
    if len(pool_arr) == 0:
        return "Researcher strongly prefers papers on: none. Researcher avoids papers on: none."

    pool_texts = [str(texts[int(i)]) for i in pool_arr.tolist()]
    pool_y = np.asarray(y_all, dtype=np.int64)[pool_arr]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=int(min_df),
        max_features=int(max_features),
        stop_words="english",
    )
    try:
        x_mat = vec.fit_transform(pool_texts)
    except ValueError:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=int(max_features),
            stop_words="english",
        )
        try:
            x_mat = vec.fit_transform(pool_texts)
        except ValueError:
            return "Researcher strongly prefers papers on: none. Researcher avoids papers on: none."

    vocab = vec.get_feature_names_out()
    n_terms = len(vocab)
    if n_terms == 0:
        return "Researcher strongly prefers papers on: none. Researcher avoids papers on: none."

    mask_l5 = pool_y == 5
    mask_l1 = pool_y == 1

    if np.any(mask_l5):
        sub_l5 = x_mat[mask_l5]
        mean_l5 = np.asarray(sub_l5.mean(axis=0), dtype=np.float64).ravel()
        sum_l5 = np.asarray(sub_l5.sum(axis=0), dtype=np.float64).ravel()
    else:
        mean_l5 = np.zeros(n_terms, dtype=np.float64)
        sum_l5 = np.zeros(n_terms, dtype=np.float64)

    if np.any(mask_l1):
        sub_l1 = x_mat[mask_l1]
        mean_l1 = np.asarray(sub_l1.mean(axis=0), dtype=np.float64).ravel()
        sum_l1 = np.asarray(sub_l1.sum(axis=0), dtype=np.float64).ravel()
    else:
        mean_l1 = np.zeros(n_terms, dtype=np.float64)
        sum_l1 = np.zeros(n_terms, dtype=np.float64)

    alpha = 0.05
    p_l5 = (sum_l5 + alpha) / (float(np.sum(sum_l5)) + alpha * float(n_terms))
    p_l1 = (sum_l1 + alpha) / (float(np.sum(sum_l1)) + alpha * float(n_terms))
    log_odds = np.log(p_l5) - np.log(p_l1)
    diff = mean_l5 - mean_l1
    score = diff + 0.01 * log_odds

    pref_order = sorted(
        range(n_terms),
        key=lambda j: (-round(float(score[j]), 12), str(vocab[j])),
    )
    avoid_order = sorted(
        range(n_terms),
        key=lambda j: (round(float(score[j]), 12), str(vocab[j])),
    )

    pref_terms: list[str] = []
    pref_set: set[str] = set()
    for j in pref_order:
        if len(pref_terms) >= max(1, int(top_l5)):
            break
        term = str(vocab[j])
        if score[j] > 0.0 or len(pref_terms) == 0:
            pref_terms.append(term)
            pref_set.add(term)

    avoid_terms: list[str] = []
    for j in avoid_order:
        if len(avoid_terms) >= max(1, int(top_l1)):
            break
        term = str(vocab[j])
        if term in pref_set:
            continue
        if score[j] < 0.0 or len(avoid_terms) == 0:
            avoid_terms.append(term)

    if not pref_terms:
        pref_terms = ["none"]
    if not avoid_terms:
        avoid_terms = ["none"]
    return (
        f"Researcher strongly prefers papers on: {', '.join(pref_terms)}. "
        f"Researcher avoids papers on: {', '.join(avoid_terms)}."
    )


def build_fold_venue_persona_queries(
    df: pd.DataFrame,
    deep_v3_df: pd.DataFrame | None,
    y_all: np.ndarray,
    pool_idx: np.ndarray,
    *,
    top_v_terms: int = 14,
    top_global_terms: int = 6,
    max_features: int = 3000,
    min_df: int = 2,
) -> dict[str, str]:
    """Build strictly fold-local venue-specific persona queries from `pool_idx` (y>=4 vs y==1)."""
    n_rows = len(df)
    venues_col = (
        df["venue"].fillna("").astype(str).str.strip().str.lower().tolist()
        if "venue" in df.columns
        else [""] * n_rows
    )
    unique_venues = sorted({v for v in venues_col if v})

    def _fmt_query(v_label: str, prefs: Sequence[str], avoids: Sequence[str]) -> str:
        p_str = ", ".join(prefs) if prefs else "none"
        a_str = ", ".join(avoids) if avoids else "none"
        return f"Venue {v_label} researcher prefers papers on: {p_str}. Avoids: {a_str}."

    def _fallback_all() -> dict[str, str]:
        out_fb = {"__default__": _fmt_query("ALL", ["none"], ["none"])}
        for v in unique_venues:
            out_fb[v] = _fmt_query(v.upper(), ["none"], ["none"])
        return out_fb

    pool_arr = np.asarray(pool_idx, dtype=np.int64)
    if len(pool_arr) == 0 or n_rows == 0:
        return _fallback_all()

    v3_aligned = _align_v3_split(df, deep_v3_df, "train")
    title_col = (
        df["clean_title"]
        if "clean_title" in df.columns
        else (df["title"] if "title" in df.columns else pd.Series([""] * n_rows))
    )
    topics_col = (
        v3_aligned["author_career_topics_summary"]
        if "author_career_topics_summary" in v3_aligned.columns
        else pd.Series([""] * n_rows)
    )
    citing_col = (
        v3_aligned["citing_venues_top5"]
        if "citing_venues_top5" in v3_aligned.columns
        else pd.Series([""] * n_rows)
    )

    titles_pool = title_col.iloc[pool_arr].fillna("").astype(str).tolist()
    topics_pool = topics_col.iloc[pool_arr].fillna("").astype(str).tolist()
    citing_pool = citing_col.iloc[pool_arr].fillna("").astype(str).tolist()
    pool_texts = [
        _MULTI_WS_RE.sub(" ", f"{t} {a} {c}").strip()
        for t, a, c in zip(titles_pool, topics_pool, citing_pool)
    ]
    pool_y = np.asarray(y_all, dtype=np.int64)[pool_arr]
    pool_venues = [venues_col[int(i)] for i in pool_arr.tolist()]

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=int(min_df),
        max_features=int(max_features),
        stop_words="english",
    )
    try:
        x_mat = vec.fit_transform(pool_texts)
    except ValueError:
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=int(max_features),
            stop_words="english",
        )
        try:
            x_mat = vec.fit_transform(pool_texts)
        except ValueError:
            return _fallback_all()

    vocab = vec.get_feature_names_out()
    n_terms = len(vocab)
    if n_terms == 0:
        return _fallback_all()

    def _rank_terms(
        x_sub: Any,
        y_sub: np.ndarray,
        k_pref: int,
        k_avoid: int,
        *,
        require_active: bool = True,
    ) -> tuple[list[str], list[str]]:
        mask_pos = y_sub >= 4
        mask_neg = y_sub == 1

        if np.any(mask_pos):
            sub_pos = x_sub[mask_pos]
            mean_pos = np.asarray(sub_pos.mean(axis=0), dtype=np.float64).ravel()
            sum_pos = np.asarray(sub_pos.sum(axis=0), dtype=np.float64).ravel()
        else:
            mean_pos = np.zeros(n_terms, dtype=np.float64)
            sum_pos = np.zeros(n_terms, dtype=np.float64)

        if np.any(mask_neg):
            sub_neg = x_sub[mask_neg]
            mean_neg = np.asarray(sub_neg.mean(axis=0), dtype=np.float64).ravel()
            sum_neg = np.asarray(sub_neg.sum(axis=0), dtype=np.float64).ravel()
        else:
            mean_neg = np.zeros(n_terms, dtype=np.float64)
            sum_neg = np.zeros(n_terms, dtype=np.float64)

        alpha = 0.05
        active_mask = (sum_pos + sum_neg) > 0.0 if require_active else np.ones(n_terms, dtype=bool)
        n_eff = max(1, int(np.sum(active_mask)))
        p_pos = (sum_pos + alpha) / (float(np.sum(sum_pos)) + alpha * float(n_eff))
        p_neg = (sum_neg + alpha) / (float(np.sum(sum_neg)) + alpha * float(n_eff))
        log_odds = np.log(p_pos) - np.log(p_neg)
        diff = mean_pos - mean_neg
        score = diff + 0.01 * log_odds

        cand_idx = [j for j in range(n_terms) if active_mask[j]]
        pref_order = sorted(
            cand_idx,
            key=lambda j: (-round(float(score[j]), 12), str(vocab[j])),
        )
        avoid_order = sorted(
            cand_idx,
            key=lambda j: (round(float(score[j]), 12), str(vocab[j])),
        )

        prefs: list[str] = []
        pref_set: set[str] = set()
        for j in pref_order:
            if len(prefs) >= max(0, int(k_pref)):
                break
            if score[j] > 0.0:
                term = str(vocab[j])
                prefs.append(term)
                pref_set.add(term)

        avoids: list[str] = []
        for j in avoid_order:
            if len(avoids) >= max(0, int(k_avoid)):
                break
            term = str(vocab[j])
            if term in pref_set:
                continue
            if score[j] < 0.0:
                avoids.append(term)
        return prefs, avoids

    def _merge_dedup(
        primary: Sequence[str],
        anchors: Sequence[str],
        *,
        exclude: set[str] | None = None,
    ) -> list[str]:
        out_list: list[str] = []
        seen: set[str] = set(exclude) if exclude else set()
        for t in list(primary) + list(anchors):
            if t and t != "none" and t not in seen:
                seen.add(t)
                out_list.append(t)
        return out_list

    k_global_cap = max(int(top_v_terms), int(top_global_terms))
    g_pref_full, g_avoid_full = _rank_terms(
        x_mat,
        pool_y,
        k_global_cap,
        k_global_cap,
        require_active=False,
    )
    g_pref_anchors = g_pref_full[: max(0, int(top_global_terms))]
    g_avoid_anchors = g_avoid_full[: max(0, int(top_global_terms))]
    default_prefs = g_pref_full[: max(1, int(top_v_terms))] or ["none"]
    default_avoids = [t for t in g_avoid_full[: max(1, int(top_v_terms))] if t not in set(default_prefs)] or ["none"]

    queries: dict[str, str] = {
        "__default__": _fmt_query("ALL", default_prefs, default_avoids),
    }
    for v in unique_venues:
        v_pos = np.array([idx for idx, pv in enumerate(pool_venues) if pv == v], dtype=np.int64)
        if (
            len(v_pos) >= 5
            and np.any(pool_y[v_pos] >= 4)
            and np.any(pool_y[v_pos] == 1)
        ):
            v_pref, v_avoid = _rank_terms(
                x_mat[v_pos],
                pool_y[v_pos],
                int(top_v_terms),
                int(top_v_terms),
                require_active=True,
            )
            merged_pref = _merge_dedup(v_pref, g_pref_anchors) or ["none"]
            merged_avoid = _merge_dedup(v_avoid, g_avoid_anchors, exclude=set(merged_pref)) or ["none"]
        else:
            merged_pref = list(default_prefs)
            merged_avoid = list(default_avoids)
        queries[v] = _fmt_query(v.upper(), merged_pref, merged_avoid)
    return queries


def build_fold_venue_rag_queries(
    *,
    venue_persona_queries: dict[str, str],
    venues_query: Sequence[str],
    emb_tr: np.ndarray,
    emb_te: np.ndarray | None,
    pool_idx: np.ndarray,
    query_idx: np.ndarray,
    is_test_query: bool,
    y_all: np.ndarray,
    venues_all: Sequence[str] | np.ndarray,
    titles_all: Sequence[str] | np.ndarray,
    dup_groups: np.ndarray,
    top_k_l5: int = 2,
    top_k_l1: int = 2,
) -> list[str]:
    """Combine fold-local venue persona queries with fold-local L5/L1 RAG anchor titles."""
    rag_neighbors = retrieve_fold_rag_neighbors(
        emb_tr=emb_tr,
        emb_te=emb_te,
        pool_idx=pool_idx,
        query_idx=query_idx,
        is_test_query=is_test_query,
        y_all=y_all,
        venues_all=venues_all,
        titles_all=titles_all,
        dup_groups=dup_groups,
        top_k_l5=top_k_l5,
        top_k_l1=top_k_l1,
    )
    if len(venues_query) != len(rag_neighbors):
        raise ValueError(
            f"Expected venues_query length {len(rag_neighbors)}, got {len(venues_query)}."
        )
    default_q = venue_persona_queries.get("__default__", "")
    out: list[str] = []
    for v_raw, (loved, skipped) in zip(venues_query, rag_neighbors):
        v_key = str(v_raw or "").strip().lower()
        vq = venue_persona_queries.get(v_key, default_q)
        loved_clean = [_MULTI_WS_RE.sub(" ", str(t)).strip() for t in loved if str(t).strip()]
        skipped_clean = [_MULTI_WS_RE.sub(" ", str(t)).strip() for t in skipped if str(t).strip()]
        loved_str = "; ".join(loved_clean) if loved_clean else "none"
        skipped_str = "; ".join(skipped_clean) if skipped_clean else "none"
        out.append(f"{vq} | Loved Anchors (L5): {loved_str} | Skipped Anchors (L1): {skipped_str}")
    return out


class MultiTaskPaperRankerModel(nn.Module):
    """Full-unfrozen transformer with Attn+Mean pooling concat and 5-way MSD 3-head outputs."""

    def __init__(
        self,
        backbone_id: str | None = None,
        *,
        encoder: nn.Module | None = None,
        dropout_ps: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
        grad_checkpointing: bool = False,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        if encoder is not None:
            self.encoder = encoder
        elif backbone_id is not None:
            from transformers import AutoModel

            trc = bool(trust_remote_code)
            if local_files_only:
                self.encoder = AutoModel.from_pretrained(
                    backbone_id, local_files_only=True, trust_remote_code=trc
                )
            else:
                try:
                    self.encoder = AutoModel.from_pretrained(
                        backbone_id, local_files_only=True, trust_remote_code=trc
                    )
                except Exception:
                    self.encoder = AutoModel.from_pretrained(
                        backbone_id, trust_remote_code=trc
                    )
        else:
            raise ValueError("Provide either backbone_id or encoder.")

        # Ensure float32 master weights (some HF checkpoints like deberta-v3 store float16 weights,
        # which underflow AdamW eps=1e-8 to NaN); bfloat16 runs via autocast.
        self.encoder = self.encoder.float()

        # Full-LLRD requires ALL transformer layers to be trainable (zero frozen layers).
        for param in self.encoder.parameters():
            param.requires_grad = True

        if grad_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            if hasattr(self.encoder, "config") and hasattr(self.encoder.config, "use_cache"):
                self.encoder.config.use_cache = False
            try:
                self.encoder.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                self.encoder.gradient_checkpointing_enable()

        hidden_size = int(self.encoder.config.hidden_size)
        pooled_dim = 2 * hidden_size

        self.attn_pool = nn.Linear(hidden_size, 1)
        self.dropouts = nn.ModuleList([nn.Dropout(float(p)) for p in dropout_ps])
        if len(self.dropouts) == 0:
            self.dropouts = nn.ModuleList([nn.Dropout(0.0)])

        self.ce_head = nn.Linear(pooled_dim, 5)
        self.ord_head = nn.Linear(pooled_dim, 4)
        self.gain_head = nn.Linear(pooled_dim, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> MultiTaskEncoderOutput:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

        hidden_f32 = hidden.float()
        mask_f32 = attention_mask.float()
        mask_exp = mask_f32.unsqueeze(-1)

        mean_pooled = (hidden_f32 * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-6)

        # Compute attention pooling strictly in float32 with -1e4 mask (bfloat16-safe).
        attn_scores = self.attn_pool(hidden_f32).squeeze(-1)
        attn_scores = attn_scores.masked_fill(mask_f32 <= 0.0, -1e4)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_pooled = (hidden_f32 * attn_weights).sum(dim=1)

        pooled = torch.cat([attn_pooled, mean_pooled], dim=-1)

        ce_acc: torch.Tensor | None = None
        ord_acc: torch.Tensor | None = None
        gain_acc: torch.Tensor | None = None
        n_drops = float(len(self.dropouts))

        for drop in self.dropouts:
            h_d = drop(pooled)
            ce_i = self.ce_head(h_d).float()
            ord_i = self.ord_head(h_d).float()
            gain_i = self.gain_head(h_d).float()
            ce_acc = ce_i if ce_acc is None else (ce_acc + ce_i)
            ord_acc = ord_i if ord_acc is None else (ord_acc + ord_i)
            gain_acc = gain_i if gain_acc is None else (gain_acc + gain_i)

        ce_logits = ce_acc / n_drops
        ord_logits = ord_acc / n_drops
        aux_gain = torch.sigmoid((gain_acc / n_drops).squeeze(-1))
        return MultiTaskEncoderOutput(
            ce_logits=ce_logits,
            ord_logits=ord_logits,
            aux_gain=aux_gain,
        )


def compute_multitask_loss(
    outputs: MultiTaskEncoderOutput,
    y_true: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    label_smoothing: float,
    loss_weights: dict[str, float],
    pairwise_margin: float,
    pairwise_high_low_weight: float,
    bank_gains: torch.Tensor | None = None,
    bank_y: torch.Tensor | None = None,
    bank_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute joint float32 multi-task loss (CE + ordinal BCE + SmoothL1 + pairwise rank)."""
    y = y_true.long()
    w = sample_weights.float()
    w_sum = torch.clamp(w.sum(), min=1e-8)

    ce_logits = outputs.ce_logits.float()
    ord_logits = outputs.ord_logits.float()
    aux_gain = outputs.aux_gain.float()

    # 1. Weighted 5-Class Cross-Entropy with label smoothing
    y_idx = torch.clamp(y - 1, min=0, max=4)
    ce_per_row = F.cross_entropy(
        ce_logits,
        y_idx,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    loss_ce = (ce_per_row * w).sum() / w_sum

    # 2. Unconstrained 4-Threshold Ordinal BCE
    thresholds = torch.arange(1, 5, device=y.device, dtype=y.dtype).unsqueeze(0)
    y_bin = (y.unsqueeze(1) > thresholds).float()
    ord_per_row = F.binary_cross_entropy_with_logits(ord_logits, y_bin, reduction="none").mean(dim=1)
    loss_ord = (ord_per_row * w).sum() / w_sum

    # 3. Gain SmoothL1Loss
    g_true = (y.float() - 1.0) / 4.0
    gain_per_row = F.smooth_l1_loss(aux_gain, g_true, reduction="none", beta=0.25)
    loss_gain = (gain_per_row * w).sum() / w_sum

    # 4. In-Batch + Optional FIFO Memory Bank Pairwise Margin Ranking Loss on (y_i > y_j)
    if (
        bank_gains is not None
        and bank_y is not None
        and bank_w is not None
        and bank_gains.numel() > 0
    ):
        ref_g = torch.cat([aux_gain, bank_gains.detach().float().to(aux_gain.device)], dim=0)
        ref_y = torch.cat([y, bank_y.long().to(y.device)], dim=0)
        ref_w = torch.cat([w, bank_w.float().to(w.device)], dim=0)
    else:
        ref_g = aux_gain
        ref_y = y
        ref_w = w

    diff_g = aux_gain.unsqueeze(1) - ref_g.unsqueeze(0)
    pair_mask = y.unsqueeze(1) > ref_y.unsqueeze(0)
    if torch.any(pair_mask):
        pair_losses = F.relu(float(pairwise_margin) - diff_g)
        pair_w = torch.sqrt(torch.clamp(w.unsqueeze(1) * ref_w.unsqueeze(0), min=0.0))
        high_low = (y.unsqueeze(1) >= 4) & (ref_y.unsqueeze(0) == 1)
        pair_w = torch.where(high_low, pair_w * float(pairwise_high_low_weight), pair_w)
        pair_w = pair_w * pair_mask.float()
        loss_pair = (pair_losses * pair_w).sum() / torch.clamp(pair_w.sum(), min=1e-8)
    else:
        loss_pair = aux_gain.sum() * 0.0

    w_ce = float(loss_weights["ce"])
    w_ord = float(loss_weights["ord_bce"])
    w_gain = float(loss_weights["gain_smooth_l1"])
    w_pair = float(loss_weights["pairwise_rank"])

    return w_ce * loss_ce + w_ord * loss_ord + w_gain * loss_gain + w_pair * loss_pair


def _infer_num_encoder_layers(model: nn.Module) -> int:
    """Infer total transformer layer count L from encoder config, attributes, or parameter names."""
    encoder = getattr(model, "encoder", model)
    cfg = getattr(encoder, "config", None)
    if cfg is not None and getattr(cfg, "num_hidden_layers", None) is not None:
        return max(1, int(cfg.num_hidden_layers))
    enc_layers = getattr(encoder, "layers", None)
    if enc_layers is not None:
        return max(1, len(enc_layers))
    enc_inner = getattr(encoder, "encoder", None)
    if enc_inner is not None:
        if getattr(enc_inner, "layer", None) is not None:
            return max(1, len(enc_inner.layer))
        if getattr(enc_inner, "layers", None) is not None:
            return max(1, len(enc_inner.layers))
    max_idx = -1
    for name, _ in model.named_parameters():
        m = _LAYER_RE.search(name)
        if m is not None:
            max_idx = max(max_idx, int(m.group(1)))
    return max(1, max_idx + 1)


def build_llrd_param_groups(
    model: nn.Module,
    *,
    lr_encoder: float,
    lr_head: float,
    llrd_decay: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with Full Layer-wise Learning Rate Decay (LLRD).

    Supports DeBERTa, BERT/BGE/RoBERTa/XLM-R, and ModernBERT (`layers.i`, `tok_embeddings`,
    `rmsnorm`). Embeddings and `rel_embeddings` get `lr_encoder * decay^L`, transformer layers
    `0..L-1` get `lr_encoder * decay^(L - 1 - layer_idx)`, top encoder norms/pooler
    get `lr_encoder`, and task heads get `lr_head`. Weight decay is 0.0 on bias,
    LayerNorm/RMSNorm/norm, `rel_embeddings`, and 1D parameters.
    """
    num_layers = _infer_num_encoder_layers(model)
    lr_enc = float(lr_encoder)
    lr_hd = float(lr_head)
    decay = float(llrd_decay)
    wd_base = float(weight_decay)

    buckets: dict[tuple[int, float, float, str], list[torch.nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        name_lower = name.lower()
        is_no_decay = (
            ("bias" in name_lower)
            or ("layernorm" in name_lower)
            or ("layer_norm" in name_lower)
            or ("rmsnorm" in name_lower)
            or ("norm" in name_lower)
            or ("rel_embeddings" in name_lower)
            or (param.ndim < 2)
        )
        wd = 0.0 if is_no_decay else wd_base

        if not name.startswith("encoder."):
            tier = num_layers + 1
            lr = lr_hd
            role = "head"
        elif (
            ".embeddings." in name
            or name.startswith("encoder.embeddings")
            or ("tok_embeddings" in name)
            or ("rel_embeddings" in name)
        ):
            tier = -1
            lr = lr_enc * (decay ** num_layers)
            role = "embeddings"
        else:
            match = _LAYER_RE.search(name)
            if match is not None:
                layer_idx = int(match.group(1))
                tier = layer_idx
                exp = max(0, num_layers - 1 - layer_idx)
                lr = lr_enc * (decay ** exp)
                role = f"layer_{layer_idx}"
            else:
                tier = num_layers
                lr = lr_enc
                role = "encoder_top"

        key = (tier, lr, wd, role)
        if key not in buckets:
            buckets[key] = []
        buckets[key].append(param)

    param_groups: list[dict[str, Any]] = []
    for (tier, lr, wd, role) in sorted(buckets.keys(), key=lambda x: (x[0], x[2], x[3])):
        params = buckets[(tier, lr, wd, role)]
        if params:
            param_groups.append(
                {
                    "params": params,
                    "lr": lr,
                    "weight_decay": wd,
                    "tier": tier,
                    "role": role,
                }
            )
    return param_groups


def _logits_to_ce_and_ord_probs(
    logits_ce: np.ndarray,
    logits_ord: np.ndarray,
    blend_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert raw CE (N,5) and ordinal (N,4) logits to (probs_blend, probs_ce, probs_ord)."""
    z_ce = np.asarray(logits_ce, dtype=np.float64)
    z_ce = z_ce - np.max(z_ce, axis=1, keepdims=True)
    exp_ce = np.exp(np.clip(z_ce, -40.0, 40.0))
    probs_ce = exp_ce / np.sum(exp_ce, axis=1, keepdims=True)
    probs_ce = np.clip(probs_ce, 1e-6, None)
    probs_ce /= np.sum(probs_ce, axis=1, keepdims=True)

    z_ord = np.asarray(logits_ord, dtype=np.float64)
    p_gt = 1.0 / (1.0 + np.exp(-np.clip(z_ord, -30.0, 30.0)))
    probs_ord = ordinal_gt_to_probs(p_gt)

    alpha = float(blend_alpha)
    probs_blend = alpha * probs_ce + (1.0 - alpha) * probs_ord
    probs_blend = np.clip(probs_blend, 1e-6, None)
    probs_blend /= np.sum(probs_blend, axis=1, keepdims=True)
    return probs_blend, probs_ce, probs_ord


def _probs_to_centered_logits(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities (N, 5) to centered log-probabilities for Stage-2 logit stacking."""
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0))
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def _eval_model_batches(
    model: MultiTaskPaperRankerModel,
    ids_t: torch.Tensor,
    mask_t: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    use_cuda: bool,
    use_bf16: bool = False,
    precision_mode: str | None = None,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and return `(logits_ce, logits_ord, mu_head)` as float64 numpy arrays."""
    if precision_mode is not None:
        pm = str(precision_mode).strip().lower()
        autocast_enabled = bool(use_cuda and pm in ("bf16", "fp16"))
        autocast_dtype = torch.float16 if pm == "fp16" else torch.bfloat16
    else:
        autocast_enabled = bool(use_cuda and use_bf16)
        autocast_dtype = torch.bfloat16

    eval_ds = TensorDataset(ids_t, mask_t)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(16, int(batch_size) * 2),
        shuffle=False,
        num_workers=int(num_workers),
    )
    ce_chunks: list[np.ndarray] = []
    ord_chunks: list[np.ndarray] = []
    mu_chunks: list[np.ndarray] = []
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for b_ids, b_mask in eval_loader:
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            max_len = max(1, int(b_mask.sum(dim=1).max().item()))
            b_ids = b_ids[:, :max_len]
            b_mask = b_mask[:, :max_len]
            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=autocast_enabled):
                out = model(b_ids, b_mask)
            ce_chunks.append(out.ce_logits.float().cpu().numpy())
            ord_chunks.append(out.ord_logits.float().cpu().numpy())
            mu_chunks.append(out.aux_gain.float().cpu().numpy())
    if was_training:
        model.train()
    return np.vstack(ce_chunks), np.vstack(ord_chunks), np.concatenate(mu_chunks)


def _train_predict_encoder_core(
    *,
    sub_tr_ids: torch.Tensor,
    sub_tr_mask: torch.Tensor,
    y_sub_tr: np.ndarray,
    sub_tr_w: np.ndarray,
    sub_va_ids: torch.Tensor,
    sub_va_mask: torch.Tensor,
    y_sub_va: np.ndarray,
    va_ids: torch.Tensor,
    va_mask: torch.Tensor,
    te_ids: torch.Tensor | None,
    te_mask: torch.Tensor | None,
    profile: RuntimeProfile,
    model_cfg: dict[str, Any],
    seed: int,
    eval_test: bool = True,
    encoder_factory: Callable[[], nn.Module] | None = None,
) -> tuple[FoldPredictions, FoldPredictions | None]:
    """Core multi-task Full-LLRD fold training loop shared by Session 5 and Session 7."""
    from transformers import get_cosine_schedule_with_warmup

    set_global_determinism(seed, use_gpu=profile.use_gpu)
    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")

    backbone_id = str(model_cfg["backbone"])
    fallback_backbone = model_cfg.get("fallback_backbone")
    prec = resolve_encoder_precision(backbone_id, model_cfg, use_cuda=use_cuda)
    precision_mode = str(prec["precision_mode"])
    autocast_enabled = bool(prec["autocast_enabled"])
    autocast_dtype = prec["autocast_dtype"] or torch.bfloat16
    use_grad_scaler = bool(prec["use_grad_scaler"])

    use_tf32 = bool(model_cfg.get("use_tf32", True))
    if use_cuda and use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    lr_encoder = float(model_cfg["lr_encoder"])
    lr_head = float(model_cfg["lr_head"])
    llrd_decay = float(model_cfg["llrd_decay"])
    weight_decay = float(model_cfg["weight_decay"])
    warmup_ratio = float(model_cfg["warmup_ratio"])
    grad_clip = float(model_cfg["grad_clip"])
    label_smoothing = float(model_cfg["label_smoothing"])
    dropout_ps = [float(p) for p in model_cfg["multi_sample_dropouts"]]
    loss_weights = {k: float(v) for k, v in dict(model_cfg["loss_weights"]).items()}
    pairwise_margin = float(model_cfg["pairwise_margin"])
    pairwise_high_low_weight = float(model_cfg["pairwise_high_low_weight"])
    pairwise_queue_size = max(0, int(model_cfg.get("pairwise_queue_size", 0)))
    batch_size = int(model_cfg["batch_size"])
    grad_accum_steps = max(1, int(model_cfg["grad_accum_steps"]))
    epochs = int(model_cfg["epochs"])
    grad_checkpointing = bool(model_cfg["grad_checkpointing"])
    eval_per_epoch = max(1, int(model_cfg["eval_per_epoch"]))
    patience_evals = max(1, int(model_cfg["patience_evals"]))
    blend_alpha = float(model_cfg["ce_ord_blend_alpha"])
    sel_nll_weight = float(model_cfg["sel_nll_weight"])
    sel_auc_weight = float(model_cfg["sel_auc_weight"])
    num_workers = int(model_cfg.get("num_workers", 0))
    swa_top_k_checkpoints = max(1, int(model_cfg.get("swa_top_k_checkpoints", 1)))

    ds_tr = TensorDataset(
        sub_tr_ids,
        sub_tr_mask,
        torch.from_numpy(np.asarray(y_sub_tr, dtype=np.int64)),
        torch.from_numpy(np.asarray(sub_tr_w, dtype=np.float32)),
    )
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader_tr = DataLoader(
        ds_tr,
        batch_size=min(batch_size, max(1, len(ds_tr))),
        shuffle=True,
        generator=gen,
        drop_last=False,
        num_workers=num_workers,
    )

    if encoder_factory is not None:
        model = MultiTaskPaperRankerModel(
            encoder=encoder_factory(),
            dropout_ps=dropout_ps,
            grad_checkpointing=grad_checkpointing,
        ).to(device)
    else:
        trc_primary = bool(model_cfg.get("trust_remote_code", False))
        trc_fallback = bool(model_cfg.get("fallback_trust_remote_code", False))
        try:
            model = MultiTaskPaperRankerModel(
                backbone_id=backbone_id,
                dropout_ps=dropout_ps,
                grad_checkpointing=grad_checkpointing,
                local_files_only=bool(profile.offline_cache_first),
                trust_remote_code=trc_primary,
            ).to(device)
        except Exception as exc:
            if fallback_backbone:
                _LOGGER.warning(
                    "Failed loading backbone '%s' (%s); falling back to '%s'.",
                    backbone_id,
                    exc,
                    fallback_backbone,
                )
                model = MultiTaskPaperRankerModel(
                    backbone_id=str(fallback_backbone),
                    dropout_ps=dropout_ps,
                    grad_checkpointing=grad_checkpointing,
                    local_files_only=bool(profile.offline_cache_first),
                    trust_remote_code=trc_fallback,
                ).to(device)
            else:
                raise

    param_groups = build_llrd_param_groups(
        model,
        lr_encoder=lr_encoder,
        lr_head=lr_head,
        llrd_decay=llrd_decay,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    n_batches = max(1, len(loader_tr))
    n_opt_steps_epoch = max(1, math.ceil(n_batches / grad_accum_steps))
    total_opt_steps = max(1, n_opt_steps_epoch * epochs)
    warmup_steps = max(1, int(round(warmup_ratio * total_opt_steps)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    eval_opt_steps_in_epoch = sorted(
        {
            max(1, min(n_opt_steps_epoch, round(k * n_opt_steps_epoch / eval_per_epoch)))
            for k in range(1, eval_per_epoch + 1)
        }
    )

    best_sel_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    top_checkpoints: list[tuple[float, dict[str, torch.Tensor]]] = []
    no_improve = 0
    stop_training = False

    def _run_inner_val_check() -> bool:
        nonlocal best_sel_score, best_state, no_improve
        if len(y_sub_va) == 0:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            return False

        va_ce, va_ord, _ = _eval_model_batches(
            model,
            sub_va_ids,
            sub_va_mask,
            batch_size=batch_size,
            device=device,
            use_cuda=use_cuda,
            precision_mode=precision_mode,
            num_workers=num_workers,
        )
        probs_blend, _, _ = _logits_to_ce_and_ord_probs(va_ce, va_ord, blend_alpha)
        val_nll = float(log_loss(y_sub_va, probs_blend, labels=[1, 2, 3, 4, 5]))
        y_worth = (y_sub_va > 1).astype(np.int64)
        p_worth = np.clip(1.0 - probs_blend[:, 0], 0.0, 1.0)
        val_auc = (
            float(roc_auc_score(y_worth, p_worth)) if len(np.unique(y_worth)) > 1 else 0.5
        )
        sel_score = sel_nll_weight * val_nll - sel_auc_weight * val_auc

        ckpt_state: dict[str, torch.Tensor] | None = None
        if swa_top_k_checkpoints > 1:
            if len(top_checkpoints) < swa_top_k_checkpoints or sel_score < top_checkpoints[-1][0]:
                ckpt_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                top_checkpoints.append((float(sel_score), ckpt_state))
                top_checkpoints.sort(key=lambda item: item[0])
                if len(top_checkpoints) > swa_top_k_checkpoints:
                    del top_checkpoints[swa_top_k_checkpoints:]

        if sel_score < best_sel_score - 1e-6:
            best_sel_score = sel_score
            best_state = (
                ckpt_state
                if ckpt_state is not None
                else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )
            no_improve = 0
        else:
            no_improve += 1
        return no_improve >= patience_evals

    for _epoch in range(epochs):
        if stop_training:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        opt_step_in_epoch = 0
        bank_g_q: torch.Tensor | None = None
        bank_y_q: torch.Tensor | None = None
        bank_w_q: torch.Tensor | None = None

        for batch_idx, (b_ids, b_mask, b_y, b_w) in enumerate(loader_tr):
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            b_y = b_y.to(device)
            b_w = b_w.to(device)

            max_len = max(1, int(b_mask.sum(dim=1).max().item()))
            b_ids = b_ids[:, :max_len]
            b_mask = b_mask[:, :max_len]

            chunk_start = (batch_idx // grad_accum_steps) * grad_accum_steps
            chunk_len = min(grad_accum_steps, n_batches - chunk_start)

            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=autocast_enabled):
                outputs = model(b_ids, b_mask)

            loss = compute_multitask_loss(
                outputs,
                b_y,
                b_w,
                label_smoothing=label_smoothing,
                loss_weights=loss_weights,
                pairwise_margin=pairwise_margin,
                pairwise_high_low_weight=pairwise_high_low_weight,
                bank_gains=bank_g_q,
                bank_y=bank_y_q,
                bank_w=bank_w_q,
            )
            scaled_loss = loss / float(max(1, chunk_len))
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if pairwise_queue_size > 0:
                cur_g = outputs.aux_gain.detach().float()
                cur_y = b_y.detach().long()
                cur_w = b_w.detach().float()
                if bank_g_q is None:
                    bank_g_q = cur_g[-pairwise_queue_size:]
                    bank_y_q = cur_y[-pairwise_queue_size:]
                    bank_w_q = cur_w[-pairwise_queue_size:]
                else:
                    bank_g_q = torch.cat([bank_g_q, cur_g], dim=0)[-pairwise_queue_size:]
                    bank_y_q = torch.cat([bank_y_q, cur_y], dim=0)[-pairwise_queue_size:]
                    bank_w_q = torch.cat([bank_w_q, cur_w], dim=0)[-pairwise_queue_size:]

            is_step_boundary = ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == n_batches)
            if is_step_boundary:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step_in_epoch += 1

                if opt_step_in_epoch in eval_opt_steps_in_epoch:
                    if _run_inner_val_check():
                        stop_training = True
                        break

    if swa_top_k_checkpoints > 1 and len(top_checkpoints) >= 2:
        used_ckpts = top_checkpoints[:swa_top_k_checkpoints]
        n_ckpts = float(len(used_ckpts))
        base_state = used_ckpts[0][1]
        swa_state: dict[str, torch.Tensor] = {}
        for k, t0 in base_state.items():
            if t0.is_floating_point():
                acc = torch.zeros_like(t0, dtype=torch.float32)
                for _, ckpt_sd in used_ckpts:
                    acc.add_(ckpt_sd[k].float())
                swa_state[k] = (acc / n_ckpts).to(dtype=t0.dtype)
            else:
                swa_state[k] = t0
        best_state = swa_state
        _LOGGER.info(
            "SWA-Lite averaged top-%d checkpoints (scores=%s)",
            len(used_ckpts),
            [round(sc, 5) for sc, _ in used_ckpts],
        )
    top_checkpoints.clear()

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    del best_state

    va_ce, va_ord, va_mu_head = _eval_model_batches(
        model,
        va_ids,
        va_mask,
        batch_size=batch_size,
        device=device,
        use_cuda=use_cuda,
        precision_mode=precision_mode,
        num_workers=num_workers,
    )
    va_blend, va_p_ce, va_p_ord = _logits_to_ce_and_ord_probs(va_ce, va_ord, blend_alpha)
    val_preds = FoldPredictions(
        probs_blend=va_blend,
        probs_ce=va_p_ce,
        probs_ord=va_p_ord,
        logits_ce=va_ce,
        logits_ord=va_ord,
        mu_head=np.clip(va_mu_head, 0.0, 1.0),
    )

    test_preds: FoldPredictions | None = None
    if eval_test and te_ids is not None and te_mask is not None:
        te_ce, te_ord, te_mu_head = _eval_model_batches(
            model,
            te_ids,
            te_mask,
            batch_size=batch_size,
            device=device,
            use_cuda=use_cuda,
            precision_mode=precision_mode,
            num_workers=num_workers,
        )
        te_blend, te_p_ce, te_p_ord = _logits_to_ce_and_ord_probs(te_ce, te_ord, blend_alpha)
        test_preds = FoldPredictions(
            probs_blend=te_blend,
            probs_ce=te_p_ce,
            probs_ord=te_p_ord,
            logits_ce=te_ce,
            logits_ord=te_ord,
            mu_head=np.clip(te_mu_head, 0.0, 1.0),
        )

    del model, optimizer, scheduler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return val_preds, test_preds


def _train_predict_session5_fold(
    input_ids_tr: torch.Tensor,
    attn_tr: torch.Tensor,
    input_ids_te: torch.Tensor,
    attn_te: torch.Tensor,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    w_tr: np.ndarray,
    y_all: np.ndarray,
    ids_all: np.ndarray,
    profile: RuntimeProfile,
    *,
    model_cfg: dict[str, Any],
    id_threshold: int,
    inner_val_frac: float,
    seed: int,
    eval_test: bool = True,
) -> tuple[FoldPredictions, FoldPredictions | None]:
    """Fine-tune one Session 5 Full-LLRD fold and return `(val_preds, test_preds)`."""
    sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
        tr_idx,
        w_tr,
        y_all,
        ids_all,
        id_threshold=id_threshold,
        val_frac=inner_val_frac,
        seed=seed,
    )
    sub_tr_global = tr_idx[sub_tr_pos]
    sub_va_global = tr_idx[sub_va_pos]

    return _train_predict_encoder_core(
        sub_tr_ids=input_ids_tr[sub_tr_global],
        sub_tr_mask=attn_tr[sub_tr_global],
        y_sub_tr=y_all[sub_tr_global],
        sub_tr_w=sub_tr_w,
        sub_va_ids=input_ids_tr[sub_va_global],
        sub_va_mask=attn_tr[sub_va_global],
        y_sub_va=y_all[sub_va_global],
        va_ids=input_ids_tr[va_idx],
        va_mask=attn_tr[va_idx],
        te_ids=input_ids_te if eval_test else None,
        te_mask=attn_te if eval_test else None,
        profile=profile,
        model_cfg=model_cfg,
        seed=seed,
        eval_test=eval_test,
    )


def _average_seed_predictions(seed_preds: Sequence[FoldPredictions]) -> FoldPredictions:
    """Average multi-seed FoldPredictions cleanly across probabilities, logits, and gain head."""
    probs_blend = np.mean(np.stack([p.probs_blend for p in seed_preds], axis=0), axis=0)
    probs_blend = np.clip(probs_blend, 1e-6, None)
    probs_blend /= np.sum(probs_blend, axis=1, keepdims=True)

    probs_ce = np.mean(np.stack([p.probs_ce for p in seed_preds], axis=0), axis=0)
    probs_ce = np.clip(probs_ce, 1e-6, None)
    probs_ce /= np.sum(probs_ce, axis=1, keepdims=True)

    probs_ord = np.mean(np.stack([p.probs_ord for p in seed_preds], axis=0), axis=0)
    probs_ord = np.clip(probs_ord, 1e-6, None)
    probs_ord /= np.sum(probs_ord, axis=1, keepdims=True)

    logits_ce = np.mean(np.stack([p.logits_ce for p in seed_preds], axis=0), axis=0)
    logits_ord = np.mean(np.stack([p.logits_ord for p in seed_preds], axis=0), axis=0)
    mu_head = np.clip(np.mean(np.stack([p.mu_head for p in seed_preds], axis=0), axis=0), 0.0, 1.0)

    return FoldPredictions(
        probs_blend=probs_blend,
        probs_ce=probs_ce,
        probs_ord=probs_ord,
        logits_ce=logits_ce,
        logits_ord=logits_ord,
        mu_head=mu_head,
    )


def _aggregate_fold_predictions_by_mask(
    n_train: int,
    row_mask: np.ndarray,
    val_indices: Sequence[np.ndarray],
    fold_preds: Sequence[FoldPredictions],
) -> dict[str, np.ndarray]:
    """Aggregate per-fold multi-head OOF arrays over all rows where `row_mask` is True."""
    mask = np.asarray(row_mask, dtype=bool)
    n_target = int(np.sum(mask))
    if n_target == 0:
        raise ValueError("No rows satisfy aggregation mask.")

    probs_blend_sum = np.zeros((n_train, 5), dtype=np.float64)
    probs_ce_sum = np.zeros((n_train, 5), dtype=np.float64)
    probs_ord_sum = np.zeros((n_train, 5), dtype=np.float64)
    logits_ce_sum = np.zeros((n_train, 5), dtype=np.float64)
    logits_ord_sum = np.zeros((n_train, 4), dtype=np.float64)
    mu_head_sum = np.zeros(n_train, dtype=np.float64)
    counts = np.zeros(n_train, dtype=np.int64)

    for va_idx, fp in zip(val_indices, fold_preds):
        idx = np.asarray(va_idx, dtype=np.int64)
        probs_blend_sum[idx] += fp.probs_blend
        probs_ce_sum[idx] += fp.probs_ce
        probs_ord_sum[idx] += fp.probs_ord
        logits_ce_sum[idx] += fp.logits_ce
        logits_ord_sum[idx] += fp.logits_ord
        mu_head_sum[idx] += fp.mu_head
        counts[idx] += 1

    if not np.all(counts[mask] > 0):
        missing = int(np.sum(counts[mask] == 0))
        raise ValueError(f"{missing} target rows did not receive OOF predictions.")

    cnt = counts[mask].astype(np.float64)

    def _norm_p(arr_sum: np.ndarray) -> np.ndarray:
        p = arr_sum[mask] / cnt[:, None]
        p = np.clip(p, 1e-6, None)
        p /= np.sum(p, axis=1, keepdims=True)
        return p

    probs_blend = _norm_p(probs_blend_sum)
    probs_ce = _norm_p(probs_ce_sum)
    probs_ord = _norm_p(probs_ord_sum)
    logits_ce = logits_ce_sum[mask] / cnt[:, None]
    logits_ord = logits_ord_sum[mask] / cnt[:, None]
    mu_head = np.clip(mu_head_sum[mask] / cnt, 0.0, 1.0)
    logits_blend = _probs_to_centered_logits(probs_blend)

    return {
        "probs_blend": probs_blend,
        "probs_ce": probs_ce,
        "probs_ord": probs_ord,
        "logits_ce": logits_ce,
        "logits_ord": logits_ord,
        "logits_blend": logits_blend,
        "mu_head": mu_head,
    }


def _aggregate_fold_predictions_ge713(
    n_train: int,
    ge713_mask: np.ndarray,
    val_indices: Sequence[np.ndarray],
    fold_preds: Sequence[FoldPredictions],
) -> dict[str, np.ndarray]:
    """Aggregate per-fold multi-head OOF arrays strictly over id >= id_threshold rows."""
    return _aggregate_fold_predictions_by_mask(n_train, ge713_mask, val_indices, fold_preds)


def save_session5_encoder_result(
    res: ModelResult,
    out_dir: Path,
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path]:
    """Persist standard ModelResult fields plus Stage-2 stacking arrays in `<name>.npz` + `<name>.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path, json_path = save_model_result(res, out_dir)

    arrays: dict[str, np.ndarray] = {
        "oof_probs_l1": np.asarray(res.oof_probs_l1, dtype=np.float64),
        "oof_p_worth_l1": np.asarray(res.oof_p_worth_l1, dtype=np.float64),
        "oof_mu_gain_l1": np.asarray(res.oof_mu_gain_l1, dtype=np.float64),
        "test_probs_l1": np.asarray(res.test_probs_l1, dtype=np.float64),
        "test_p_worth_l1": np.asarray(res.test_p_worth_l1, dtype=np.float64),
        "test_mu_gain_l1": np.asarray(res.test_mu_gain_l1, dtype=np.float64),
        "oof_probs_l2": np.asarray(res.oof_probs_l2, dtype=np.float64),
        "oof_p_worth_l2": np.asarray(res.oof_p_worth_l2, dtype=np.float64),
        "oof_mu_gain_l2": np.asarray(res.oof_mu_gain_l2, dtype=np.float64),
    }
    if extra_arrays:
        for k, v in extra_arrays.items():
            arrays[str(k)] = np.asarray(v, dtype=np.float64)

    np.savez_compressed(npz_path, **arrays)
    return npz_path, json_path


def aggregate_and_save_session5_encoder_result(
    *,
    name: str,
    family: str,
    formulation: str,
    train_df: pd.DataFrame,
    id_threshold: int,
    l1_val_idx: Sequence[np.ndarray],
    l1_val_preds: Sequence[FoldPredictions],
    l1_test_preds: Sequence[FoldPredictions],
    l2_val_idx: Sequence[np.ndarray],
    l2_val_preds: Sequence[FoldPredictions],
    n_trials: int,
    seed: int,
    target_eval_n: int,
    wall_seconds: float,
    peak_rss_mb: float,
    params: dict[str, Any] | None,
    out_dir: Path,
) -> ModelResult:
    """Aggregate, evaluate, and persist standard ModelResult + Stage-2 stacking arrays."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_train = len(train_df)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge713_mask = ids_all >= int(id_threshold)

    ids_ge = ids_all[ge713_mask]
    y_ge = y_all[ge713_mask]
    force_zero_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    l1_agg = _aggregate_fold_predictions_ge713(n_train, ge713_mask, l1_val_idx, l1_val_preds)
    l2_agg = _aggregate_fold_predictions_ge713(n_train, ge713_mask, l2_val_idx, l2_val_preds)
    te_agg = _average_seed_predictions(l1_test_preds)

    oof_p_l1, oof_mu_l1 = probs_to_p_worth_and_mu(l1_agg["probs_blend"])
    test_p_l1, test_mu_l1 = probs_to_p_worth_and_mu(te_agg.probs_blend)
    oof_p_l2, oof_mu_l2 = probs_to_p_worth_and_mu(l2_agg["probs_blend"])

    metrics_l1 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=l1_agg["probs_blend"],
        p_worth=oof_p_l1,
        mu_gain=oof_mu_l1,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    metrics_l2 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=l2_agg["probs_blend"],
        p_worth=oof_p_l2,
        mu_gain=oof_mu_l2,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )

    l2_true_agg: dict[str, np.ndarray] | None = None
    if l2_true_val_idx is not None and l2_true_val_preds is not None and len(l2_true_val_idx) > 0:
        l2_true_agg = _aggregate_fold_predictions_ge713(n_train, ge713_mask, l2_true_val_idx, l2_true_val_preds)
        oof_p_l2t, oof_mu_l2t = probs_to_p_worth_and_mu(l2_true_agg["probs_blend"])
        metrics_l2_true = evaluate_model_predictions(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=force_zero_ge,
            probs=l2_true_agg["probs_blend"],
            p_worth=oof_p_l2t,
            mu_gain=oof_mu_l2t,
            n_trials=n_trials,
            seed=seed,
            use_overrides=False,
            target_eval_n=target_eval_n,
        )
        metrics_l2["l2_true_mean_298"] = float(metrics_l2_true["mean_298"])
        metrics_l2["l2_true_p10_298"] = float(metrics_l2_true["p10_298"])
        metrics_l2["l2_true_binary_auc"] = float(metrics_l2_true["binary_auc"])
        metrics_l2["l2_true_logloss_cal"] = float(metrics_l2_true["logloss_cal"])
        np.savez_compressed(
            out_dir / f"{name}_l2_true.npz",
            oof_probs_l2_true=l2_true_agg["probs_blend"].astype(np.float64),
            oof_logits_l2_true=l2_true_agg["logits_blend"].astype(np.float64),
            oof_p_worth_l2_true=oof_p_l2t.astype(np.float64),
            oof_mu_gain_l2_true=oof_mu_l2t.astype(np.float64),
        )

    merged_params = dict(params or {})
    merged_params["extra_stage2_keys"] = list(_EXTRA_STAGE2_ARRAY_KEYS)

    res = ModelResult(
        name=name,
        family=family,
        formulation=formulation,
        oof_probs_l1=l1_agg["probs_blend"],
        oof_p_worth_l1=oof_p_l1,
        oof_mu_gain_l1=oof_mu_l1,
        test_probs_l1=te_agg.probs_blend,
        test_p_worth_l1=test_p_l1,
        test_mu_gain_l1=test_mu_l1,
        oof_probs_l2=l2_agg["probs_blend"],
        oof_p_worth_l2=oof_p_l2,
        oof_mu_gain_l2=oof_mu_l2,
        metrics_l1=metrics_l1,
        metrics_l2=metrics_l2,
        wall_seconds=float(wall_seconds),
        peak_rss_mb=float(peak_rss_mb),
        params=merged_params,
    )

    extra_arrays = {
        "oof_logits_l1": l1_agg["logits_blend"],
        "test_logits_l1": _probs_to_centered_logits(te_agg.probs_blend),
        "oof_logits_l2": l2_agg["logits_blend"],
        "oof_logits_ce_l1": l1_agg["logits_ce"],
        "oof_logits_ord_l1": l1_agg["logits_ord"],
        "oof_probs_ce_l1": l1_agg["probs_ce"],
        "oof_probs_ord_l1": l1_agg["probs_ord"],
        "oof_mu_head_l1": l1_agg["mu_head"],
        "test_logits_ce_l1": te_agg.logits_ce,
        "test_logits_ord_l1": te_agg.logits_ord,
        "test_probs_ce_l1": te_agg.probs_ce,
        "test_probs_ord_l1": te_agg.probs_ord,
        "test_mu_head_l1": te_agg.mu_head,
        "oof_logits_ce_l2": l2_agg["logits_ce"],
        "oof_logits_ord_l2": l2_agg["logits_ord"],
        "oof_probs_ce_l2": l2_agg["probs_ce"],
        "oof_probs_ord_l2": l2_agg["probs_ord"],
        "oof_mu_head_l2": l2_agg["mu_head"],
    }
    save_session5_encoder_result(res, out_dir, extra_arrays=extra_arrays)
    return res


def load_session5_encoder_extras(name: str, out_dir: Path) -> dict[str, np.ndarray]:
    """Load extra Stage-2 stacking arrays from `<name>.npz`."""
    npz_path = Path(out_dir) / f"{name}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing Session 5 encoder .npz at {npz_path}")
    extras: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as zf:
        for key in _EXTRA_STAGE2_ARRAY_KEYS:
            if key in zf.files:
                extras[key] = zf[key].astype(np.float64)
    return extras


def load_session7_encoder_extras(name: str, out_dir: Path) -> dict[str, np.ndarray]:
    """Load all Session 7 stacking + full-2494 OOF arrays from `<name>.npz`."""
    npz_path = Path(out_dir) / f"{name}.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing Session 7 encoder .npz at {npz_path}")
    extras: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as zf:
        for key in _EXTRA_S7_ARRAY_KEYS:
            if key in zf.files:
                extras[key] = zf[key].astype(np.float64)
    return extras


def train_or_load_session5_single_encoder(
    model_name: str,
    model_cfg: dict[str, Any],
    *,
    s5_cfg: dict[str, Any],
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    out_dir: Path,
    force_rebuild: bool = False,
) -> ModelResult:
    """Train or offline-load one Session 5 Full-LLRD multi-task encoder."""
    save_dir = Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if (
        (not profile.use_gpu)
        and (not force_rebuild)
        and (save_dir / f"{model_name}.json").exists()
        and (save_dir / f"{model_name}.npz").exists()
    ):
        _LOGGER.info("Offline CPU profile: loading cached %s from %s", model_name, save_dir)
        return load_model_result(model_name, save_dir)

    from transformers import AutoTokenizer

    backbone_id = str(model_cfg["backbone"])
    prompt_mode = str(model_cfg["prompt_mode"])
    max_length = int(model_cfg["max_length"])
    l1_seeds = [int(s) for s in model_cfg["l1_seeds"]]
    l2_seeds = [int(s) for s in model_cfg["l2_seeds"]]

    id_thresh = int(s5_cfg["id_threshold"])
    inner_val_frac = float(s5_cfg["inner_val_frac"])
    n_trials = int(s5_cfg["n_sim_trials"])
    target_eval_n = int(s5_cfg["target_eval_n"])
    base_seed = int(s5_cfg["seed"])

    if profile.offline_cache_first:
        tokenizer = AutoTokenizer.from_pretrained(backbone_id, local_files_only=True)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(backbone_id, local_files_only=True)
        except Exception:
            try:
                tokenizer = AutoTokenizer.from_pretrained(backbone_id)
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(backbone_id, use_fast=False)

    sep_token = str(getattr(tokenizer, "sep_token", None) or "[SEP]")
    texts_tr, texts_te = build_session5_encoder_texts(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        prompt_mode=prompt_mode,
        sep_token=sep_token,
    )

    enc_tr = tokenizer(
        texts_tr,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    enc_te = tokenizer(
        texts_te,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_token_type_ids=False,
    )

    input_ids_tr = enc_tr["input_ids"]
    attn_tr = enc_tr["attention_mask"]
    input_ids_te = enc_te["input_ids"]
    attn_te = enc_te["attention_mask"]

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)

    splits_l1_rep0 = [sp for sp in cache_l1["splits"] if int(getattr(sp, "repeat_idx", 0)) == 0]
    splits_l2 = list(cache_l2["splits"])

    l1_va_idx: list[np.ndarray] = []
    l1_va_preds: list[FoldPredictions] = []
    l1_te_preds: list[FoldPredictions] = []
    l2_va_idx: list[np.ndarray] = []
    l2_va_preds: list[FoldPredictions] = []

    use_cuda_model = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    if use_cuda_model:
        torch.cuda.reset_peak_memory_stats()

    with resource_monitor(f"session5_encoder:{model_name}", logger=_LOGGER) as st:
        for fold_k, sp in enumerate(splits_l1_rep0):
            va_seed_list: list[FoldPredictions] = []
            te_seed_list: list[FoldPredictions] = []
            for s_idx, run_seed in enumerate(l1_seeds):
                t_f = time.perf_counter()
                va_p, te_p = _train_predict_session5_fold(
                    input_ids_tr,
                    attn_tr,
                    input_ids_te,
                    attn_te,
                    tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                    va_idx=np.asarray(sp.val_idx, dtype=np.int64),
                    w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                    y_all=y_all,
                    ids_all=ids_all,
                    profile=profile,
                    model_cfg=model_cfg,
                    id_threshold=id_thresh,
                    inner_val_frac=inner_val_frac,
                    seed=int(run_seed) + fold_k * 10 + s_idx,
                    eval_test=True,
                )
                assert te_p is not None
                _LOGGER.info(
                    "[%s] L1 rep0 fold=%d seed=%d finished in %.2fs",
                    model_name,
                    fold_k,
                    run_seed,
                    time.perf_counter() - t_f,
                )
                va_seed_list.append(va_p)
                te_seed_list.append(te_p)

            va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
            va_avg = _average_seed_predictions(va_seed_list)
            te_avg = _average_seed_predictions(te_seed_list)
            for arr in (va_avg.probs_blend, va_avg.logits_ce, va_avg.logits_ord, te_avg.probs_blend):
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"[{model_name}] Non-finite values in L1 fold {fold_k} predictions.")
            ge_f = ids_all[va_idx_arr] >= id_thresh
            if np.any(ge_f):
                y_f = y_all[va_idx_arr[ge_f]]
                p_f = va_avg.probs_blend[ge_f]
                f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                yw_f = (y_f > 1).astype(np.int64)
                f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                _LOGGER.info(
                    "[%s] L1 rep0 fold=%d summary: AUC=%.4f NLL=%.4f (0 NaN/Inf)",
                    model_name,
                    fold_k,
                    f_auc,
                    f_nll,
                )

            l1_va_idx.append(va_idx_arr)
            l1_va_preds.append(va_avg)
            l1_te_preds.append(te_avg)

        for fold_k, sp in enumerate(splits_l2):
            va_seed_list = []
            for s_idx, run_seed in enumerate(l2_seeds):
                t_f = time.perf_counter()
                va_p, _ = _train_predict_session5_fold(
                    input_ids_tr,
                    attn_tr,
                    input_ids_te,
                    attn_te,
                    tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                    va_idx=np.asarray(sp.val_idx, dtype=np.int64),
                    w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                    y_all=y_all,
                    ids_all=ids_all,
                    profile=profile,
                    model_cfg=model_cfg,
                    id_threshold=id_thresh,
                    inner_val_frac=inner_val_frac,
                    seed=int(run_seed) + 500 + fold_k * 10 + s_idx,
                    eval_test=False,
                )
                _LOGGER.info(
                    "[%s] L2 fold=%d seed=%d finished in %.2fs",
                    model_name,
                    fold_k,
                    run_seed,
                    time.perf_counter() - t_f,
                )
                va_seed_list.append(va_p)

            va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
            va_avg = _average_seed_predictions(va_seed_list)
            for arr in (va_avg.probs_blend, va_avg.logits_ce, va_avg.logits_ord):
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"[{model_name}] Non-finite values in L2 fold {fold_k} predictions.")
            ge_f = ids_all[va_idx_arr] >= id_thresh
            if np.any(ge_f):
                y_f = y_all[va_idx_arr[ge_f]]
                p_f = va_avg.probs_blend[ge_f]
                f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                yw_f = (y_f > 1).astype(np.int64)
                f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                _LOGGER.info(
                    "[%s] L2 fold=%d summary: AUC=%.4f NLL=%.4f (0 NaN/Inf)",
                    model_name,
                    fold_k,
                    f_auc,
                    f_nll,
                )

            l2_va_idx.append(va_idx_arr)
            l2_va_preds.append(va_avg)

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
        if use_cuda_model
        else 0.0
    )
    _LOGGER.info("[%s] Completed: peak_vram=%.2f MB, wall=%.2fs", model_name, peak_vram_mb, float(st["wall_seconds"]))

    return aggregate_and_save_session5_encoder_result(
        name=model_name,
        family="finetuned_encoder_s5",
        formulation=f"{prompt_mode}_full_llrd_attn_mean_msd_multitask",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_preds=l1_va_preds,
        l1_test_preds=l1_te_preds,
        l2_val_idx=l2_va_idx,
        l2_val_preds=l2_va_preds,
        l2_true_val_idx=l2_true_va_idx if l2_true_va_idx else None,
        l2_true_val_preds=l2_true_va_preds if l2_true_va_preds else None,
        n_trials=n_trials,
        seed=base_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "backbone": backbone_id,
            "prompt_mode": prompt_mode,
            "max_length": max_length,
            "unfrozen_layers": "all",
            "pooling": "attn_mean_concat",
            "multi_sample_dropouts": [float(p) for p in model_cfg["multi_sample_dropouts"]],
            "lr_encoder": float(model_cfg["lr_encoder"]),
            "lr_head": float(model_cfg["lr_head"]),
            "llrd_decay": float(model_cfg["llrd_decay"]),
            "weight_decay": float(model_cfg["weight_decay"]),
            "batch_size": int(model_cfg["batch_size"]),
            "grad_accum_steps": int(model_cfg["grad_accum_steps"]),
            "epochs": int(model_cfg["epochs"]),
            "grad_checkpointing": bool(model_cfg["grad_checkpointing"]),
            "loss_weights": dict(model_cfg["loss_weights"]),
            "ce_ord_blend_alpha": float(model_cfg["ce_ord_blend_alpha"]),
            "l1_folds": len(splits_l1_rep0),
            "l1_seeds": l1_seeds,
            "l2_folds": len(splits_l2),
            "l2_seeds": l2_seeds,
            "device": profile.device,
            "dtype": "bfloat16" if (profile.use_gpu and bool(model_cfg["use_bf16"])) else "float32",
            "peak_vram_mb": peak_vram_mb,
        },
        out_dir=save_dir,
    )


def build_joint_2494_l1_splits(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    w_lt713: float = 0.75,
    dup_weight: float = 0.5,
    id_threshold: int = 713,
) -> list[FoldSplit]:
    """Build zero-leakage 5-fold joint splits covering all 2,494 rows exactly once.

    Matches `build_layer1_splits(..., n_repeats=1)` identically on `id >= id_threshold`,
    partitions `id < id_threshold` via `build_lt713_internal_splits`, moves any `lt713` row
    whose `dup_group_id` appears in `ge_splits[k].val_idx` deterministically to the first
    matching fold `k`, and assigns sample weights with duplicate down-weighting.
    """
    n_rows = len(train_df)
    ids = train_df["id"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)
    lt713_idx = np.flatnonzero(ids < id_threshold).astype(np.int64)

    ge_splits = build_layer1_splits(
        train_df,
        n_splits=n_splits,
        n_repeats=1,
        seed=seed,
        w_lt713=w_lt713,
        id_threshold=id_threshold,
    )
    lt_splits = build_lt713_internal_splits(
        train_df,
        n_splits=n_splits,
        seed=seed,
        id_threshold=id_threshold,
    )

    assigned_lt_fold: dict[int, int] = {}
    for k, (_, va_lt_k) in enumerate(lt_splits):
        for idx in np.asarray(va_lt_k, dtype=np.int64).tolist():
            assigned_lt_fold[int(idx)] = k

    ge_val_dup_sets = [
        set(dup_groups[np.asarray(sp.val_idx, dtype=np.int64)].tolist()) for sp in ge_splits
    ]
    for idx in lt713_idx.tolist():
        gid = int(dup_groups[int(idx)])
        for k in range(n_splits):
            if gid in ge_val_dup_sets[k]:
                assigned_lt_fold[int(idx)] = k
                break

    joint_splits: list[FoldSplit] = []
    for k in range(n_splits):
        va_lt_k = np.array(
            [idx for idx in lt713_idx.tolist() if assigned_lt_fold[int(idx)] == k],
            dtype=np.int64,
        )
        va_ge_k = np.asarray(ge_splits[k].val_idx, dtype=np.int64)
        val_idx_k = np.concatenate([va_lt_k, va_ge_k]).astype(np.int64)

        tr_lt_k = np.array(
            [idx for idx in lt713_idx.tolist() if assigned_lt_fold[int(idx)] != k],
            dtype=np.int64,
        )
        ge_tr_raw = np.asarray(ge_splits[k].train_idx, dtype=np.int64)
        tr_ge_k = ge_tr_raw[ids[ge_tr_raw] >= id_threshold].astype(np.int64)
        train_idx_k = np.concatenate([tr_lt_k, tr_ge_k]).astype(np.int64)

        train_weights_k = np.where(
            ids[train_idx_k] < id_threshold,
            float(w_lt713),
            1.0,
        ).astype(np.float32)
        if float(dup_weight) < 1.0:
            seen_gids: dict[int, int] = {}
            for pos, r_idx in enumerate(train_idx_k.tolist()):
                gid = int(dup_groups[r_idx])
                cnt = seen_gids.get(gid, 0)
                if cnt > 0:
                    train_weights_k[pos] *= np.float32(dup_weight)
                seen_gids[gid] = cnt + 1

        joint_splits.append(
            FoldSplit(
                repeat_idx=0,
                fold_idx=k,
                train_idx=train_idx_k,
                val_idx=val_idx_k,
                train_weights=train_weights_k,
            )
        )

    # Strict zero-leakage & exact coverage assertions
    val_counts = np.zeros(n_rows, dtype=np.int64)
    for k, sp in enumerate(joint_splits):
        val_counts[sp.val_idx] += 1
        assert np.array_equal(
            sp.val_idx[ids[sp.val_idx] >= id_threshold],
            np.asarray(ge_splits[k].val_idx, dtype=np.int64),
        ), f"Fold {k} ge713 val_idx diverged from build_layer1_splits."
        overlap = set(dup_groups[sp.train_idx].tolist()) & set(dup_groups[sp.val_idx].tolist())
        assert overlap == set(), f"Fold {k} duplicate group leakage detected: {overlap}"
    assert np.all(val_counts == 1), (
        f"Every row 0..{n_rows - 1} must appear in val_idx strictly once; "
        f"min={int(val_counts.min())}, max={int(val_counts.max())}."
    )
    return joint_splits


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization in float32."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, np.float32(1e-12))


def retrieve_fold_rag_neighbors(
    emb_tr: np.ndarray,
    emb_te: np.ndarray | None,
    pool_idx: np.ndarray,
    query_idx: np.ndarray,
    is_test_query: bool,
    y_all: np.ndarray,
    venues_all: Sequence[str] | np.ndarray,
    titles_all: Sequence[str] | np.ndarray,
    dup_groups: np.ndarray,
    top_k_l5: int = 2,
    top_k_l1: int = 2,
) -> list[tuple[list[str], list[str]]]:
    """Retrieve fold-local L5/L1 RAG neighbor titles strictly from `pool_idx`.

    Inspects ONLY `y_all[pool_idx]`, excludes self and duplicate-group matches for train
    queries, and prefers same-venue pool rows with global pool fallback.
    """
    pool_arr = np.asarray(pool_idx, dtype=np.int64)
    query_arr = np.asarray(query_idx, dtype=np.int64)
    y_arr = np.asarray(y_all, dtype=np.int64)
    dup_arr = np.asarray(dup_groups, dtype=np.int64)

    emb_tr_norm = _l2_normalize_rows(emb_tr)
    n_tr = emb_tr_norm.shape[0]
    if is_test_query:
        if emb_te is None:
            raise ValueError("emb_te must be provided when is_test_query=True.")
        emb_te_norm = _l2_normalize_rows(emb_te)
        q_emb = emb_te_norm[query_arr]
        n_te = emb_te_norm.shape[0]
    else:
        q_emb = emb_tr_norm[query_arr]
        n_te = 0

    venues_seq = [str(v).strip().lower() for v in venues_all]
    titles_seq = [str(t).strip() for t in titles_all]

    pool_y = y_arr[pool_arr]
    pool_l5 = pool_arr[pool_y == 5]
    pool_l1 = pool_arr[pool_y == 1]

    sims_l5 = (q_emb @ emb_tr_norm[pool_l5].T) if (len(pool_l5) > 0 and len(query_arr) > 0) else np.empty((len(query_arr), 0), dtype=np.float32)
    sims_l1 = (q_emb @ emb_tr_norm[pool_l1].T) if (len(pool_l1) > 0 and len(query_arr) > 0) else np.empty((len(query_arr), 0), dtype=np.float32)

    pool_l5_venues = [venues_seq[int(r)] for r in pool_l5.tolist()]
    pool_l1_venues = [venues_seq[int(r)] for r in pool_l1.tolist()]
    pool_l5_dups = dup_arr[pool_l5] if len(pool_l5) > 0 else np.empty(0, dtype=np.int64)
    pool_l1_dups = dup_arr[pool_l1] if len(pool_l1) > 0 else np.empty(0, dtype=np.int64)

    def _select_top_k(
        q_row: int,
        q_venue: str | None,
        pool_cands: np.ndarray,
        pool_venues: list[str],
        pool_dups: np.ndarray,
        sim_row: np.ndarray,
        k: int,
    ) -> list[str]:
        if k <= 0 or len(pool_cands) == 0:
            return []
        scores = sim_row.astype(np.float64, copy=True)
        if not is_test_query:
            q_dup = int(dup_arr[q_row])
            invalid = (pool_cands == q_row) | (pool_dups == q_dup)
            scores[invalid] = -np.inf

        valid_pos = np.flatnonzero(np.isfinite(scores))
        if len(valid_pos) == 0:
            return []

        if q_venue:
            same_pos = [pos for pos in valid_pos.tolist() if pool_venues[pos] == q_venue]
            other_pos = [pos for pos in valid_pos.tolist() if pool_venues[pos] != q_venue]
        else:
            same_pos = []
            other_pos = valid_pos.tolist()

        same_pos.sort(key=lambda pos: (-scores[pos], int(pool_cands[pos])))
        other_pos.sort(key=lambda pos: (-scores[pos], int(pool_cands[pos])))
        chosen = (same_pos + other_pos)[:k]
        return [titles_seq[int(pool_cands[pos])] for pos in chosen]

    results: list[tuple[list[str], list[str]]] = []
    for i, q_row in enumerate(query_arr.tolist()):
        if is_test_query:
            q_venue = venues_seq[n_tr + q_row] if len(venues_seq) >= (n_tr + n_te) else None
        else:
            q_venue = venues_seq[q_row]
        loved = _select_top_k(q_row, q_venue, pool_l5, pool_l5_venues, pool_l5_dups, sims_l5[i], top_k_l5)
        skipped = _select_top_k(q_row, q_venue, pool_l1, pool_l1_venues, pool_l1_dups, sims_l1[i], top_k_l1)
        results.append((loved, skipped))
    return results


def retrieve_fold_rag_exemplar_indices(
    emb_tr: np.ndarray,
    emb_te: np.ndarray | None,
    pool_idx: np.ndarray,
    query_idx: np.ndarray,
    is_test_query: bool,
    y_all: np.ndarray,
    venues_all: Sequence[str] | np.ndarray,
    dup_groups: np.ndarray,
    top_k_l5: int = 2,
    top_k_l1: int = 2,
) -> list[tuple[list[int], list[int]]]:
    """Retrieve fold-local L5/L1 RAG exemplar row indices strictly from `pool_idx`.

    Inspects ONLY `y_all[pool_idx]`, excludes self and same `duplicate_group` for train queries,
    and prioritizes same-venue pool matches with global pool fallback.
    """
    pool_arr = np.asarray(pool_idx, dtype=np.int64)
    query_arr = np.asarray(query_idx, dtype=np.int64)
    y_arr = np.asarray(y_all, dtype=np.int64)
    dup_arr = np.asarray(dup_groups, dtype=np.int64)

    emb_tr_norm = _l2_normalize_rows(emb_tr)
    n_tr = emb_tr_norm.shape[0]
    if is_test_query:
        if emb_te is None:
            raise ValueError("emb_te must be provided when is_test_query=True.")
        emb_te_norm = _l2_normalize_rows(emb_te)
        q_emb = emb_te_norm[query_arr]
        n_te = emb_te_norm.shape[0]
    else:
        q_emb = emb_tr_norm[query_arr]
        n_te = 0

    venues_seq = [str(v).strip().lower() for v in venues_all]
    pool_y = y_arr[pool_arr]
    pool_l5 = pool_arr[pool_y == 5]
    pool_l1 = pool_arr[pool_y == 1]

    sims_l5 = (
        (q_emb @ emb_tr_norm[pool_l5].T)
        if (len(pool_l5) > 0 and len(query_arr) > 0)
        else np.empty((len(query_arr), 0), dtype=np.float32)
    )
    sims_l1 = (
        (q_emb @ emb_tr_norm[pool_l1].T)
        if (len(pool_l1) > 0 and len(query_arr) > 0)
        else np.empty((len(query_arr), 0), dtype=np.float32)
    )

    pool_l5_venues = [venues_seq[int(r)] for r in pool_l5.tolist()]
    pool_l1_venues = [venues_seq[int(r)] for r in pool_l1.tolist()]
    pool_l5_dups = dup_arr[pool_l5] if len(pool_l5) > 0 else np.empty(0, dtype=np.int64)
    pool_l1_dups = dup_arr[pool_l1] if len(pool_l1) > 0 else np.empty(0, dtype=np.int64)

    def _select_top_k_idx(
        q_row: int,
        q_venue: str | None,
        pool_cands: np.ndarray,
        pool_venues: list[str],
        pool_dups: np.ndarray,
        sim_row: np.ndarray,
        k: int,
    ) -> list[int]:
        if k <= 0 or len(pool_cands) == 0:
            return []
        scores = sim_row.astype(np.float64, copy=True)
        if not is_test_query:
            q_dup = int(dup_arr[q_row])
            invalid = (pool_cands == q_row) | (pool_dups == q_dup)
            scores[invalid] = -np.inf
        valid_pos = np.flatnonzero(np.isfinite(scores))
        if len(valid_pos) == 0:
            return []
        if q_venue:
            same_pos = [pos for pos in valid_pos.tolist() if pool_venues[pos] == q_venue]
            other_pos = [pos for pos in valid_pos.tolist() if pool_venues[pos] != q_venue]
        else:
            same_pos = []
            other_pos = valid_pos.tolist()
        same_pos.sort(key=lambda pos: (-scores[pos], int(pool_cands[pos])))
        other_pos.sort(key=lambda pos: (-scores[pos], int(pool_cands[pos])))
        chosen = (same_pos + other_pos)[:k]
        return [int(pool_cands[pos]) for pos in chosen]

    results: list[tuple[list[int], list[int]]] = []
    for i, q_row in enumerate(query_arr.tolist()):
        if is_test_query:
            q_venue = venues_seq[n_tr + q_row] if len(venues_seq) >= (n_tr + n_te) else None
        else:
            q_venue = venues_seq[q_row]
        loved_idx = _select_top_k_idx(q_row, q_venue, pool_l5, pool_l5_venues, pool_l5_dups, sims_l5[i], top_k_l5)
        skipped_idx = _select_top_k_idx(q_row, q_venue, pool_l1, pool_l1_venues, pool_l1_dups, sims_l1[i], top_k_l1)
        results.append((loved_idx, skipped_idx))
    return results


def build_fold_rag_exemplar_queries(
    *,
    paper_texts_tr: Sequence[str],
    emb_tr: np.ndarray,
    emb_te: np.ndarray | None,
    pool_idx: np.ndarray,
    query_idx: np.ndarray,
    is_test_query: bool,
    y_all: np.ndarray,
    venues_all: Sequence[str] | np.ndarray,
    titles_all: Sequence[str] | np.ndarray,
    concepts_all: Sequence[str] | np.ndarray | None,
    dup_groups: np.ndarray,
    top_k_l5: int = 2,
    top_k_l1: int = 2,
    title_max_chars: int = 90,
    persona_top_l5: int = 10,
    persona_top_l1: int = 8,
    persona_max_features: int = 3000,
    persona_min_df: int = 2,
) -> list[str]:
    """Build strictly fold-local retrieval-augmented exemplar queries for Cross-Encoder pairs.

    Format:
      ``Loved examples: [T1 | C1]; [T2 | C2] || Skipped examples: [S1 | C1]; [S2 | C2] || Persona: <keywords>``
    Inspects ONLY ``y_all[pool_idx]`` (100% Zero-Leakage, delta == 0.0 under val label perturbation).
    """
    exemplars = retrieve_fold_rag_exemplar_indices(
        emb_tr=emb_tr,
        emb_te=emb_te,
        pool_idx=pool_idx,
        query_idx=query_idx,
        is_test_query=is_test_query,
        y_all=y_all,
        venues_all=venues_all,
        dup_groups=dup_groups,
        top_k_l5=top_k_l5,
        top_k_l1=top_k_l1,
    )
    persona_str = build_fold_persona_query(
        paper_texts_tr,
        y_all,
        pool_idx,
        top_l5=persona_top_l5,
        top_l1=persona_top_l1,
        max_features=persona_max_features,
        min_df=persona_min_df,
    )
    titles_clean = [
        _MULTI_WS_RE.sub(" ", html.unescape(html.unescape(str(t or "")))).strip()
        for t in titles_all
    ]
    concepts_clean = (
        [_MULTI_WS_RE.sub(" ", str(c or "")).strip() or "none" for c in concepts_all]
        if concepts_all is not None
        else ["none"] * len(titles_clean)
    )

    def _fmt_list(idxs: list[int]) -> str:
        if not idxs:
            return "[none]"
        parts: list[str] = []
        for r in idxs:
            t = titles_clean[r][: int(title_max_chars)].strip() if 0 <= r < len(titles_clean) else "none"
            c = concepts_clean[r][:48].strip() if 0 <= r < len(concepts_clean) else "none"
            parts.append(f"[{t} | {c}]")
        return "; ".join(parts)

    out: list[str] = []
    for loved_idxs, skipped_idxs in exemplars:
        loved_s = _fmt_list(loved_idxs)
        skipped_s = _fmt_list(skipped_idxs)
        out.append(f"Loved examples: {loved_s} || Skipped examples: {skipped_s} || Persona: {persona_str}")
    return out


def aggregate_and_save_session7_encoder_result(
    *,
    name: str,
    family: str,
    formulation: str,
    train_df: pd.DataFrame,
    id_threshold: int,
    l1_val_idx: Sequence[np.ndarray],
    l1_val_preds: Sequence[FoldPredictions],
    l1_test_preds: Sequence[FoldPredictions],
    l2_val_idx: Sequence[np.ndarray],
    l2_val_preds: Sequence[FoldPredictions],
    l2_true_val_idx: Sequence[np.ndarray] | None = None,
    l2_true_val_preds: Sequence[FoldPredictions] | None = None,
    n_trials: int,
    seed: int,
    target_eval_n: int,
    wall_seconds: float,
    peak_rss_mb: float,
    params: dict[str, Any] | None,
    out_dir: Path,
) -> ModelResult:
    """Aggregate, evaluate (on ge713), validate full-2494 OOF parity, and persist Session 7 artifacts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_train = len(train_df)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge713_mask = ids_all >= int(id_threshold)
    all_mask = np.ones(n_train, dtype=bool)

    ids_ge = ids_all[ge713_mask]
    y_ge = y_all[ge713_mask]
    force_zero_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    l1_agg = _aggregate_fold_predictions_ge713(n_train, ge713_mask, l1_val_idx, l1_val_preds)
    l1_all_agg = _aggregate_fold_predictions_by_mask(n_train, all_mask, l1_val_idx, l1_val_preds)
    l2_agg = _aggregate_fold_predictions_ge713(n_train, ge713_mask, l2_val_idx, l2_val_preds)
    te_agg = _average_seed_predictions(l1_test_preds)

    oof_p_l1, oof_mu_l1 = probs_to_p_worth_and_mu(l1_agg["probs_blend"])
    oof_p_all, oof_mu_all = probs_to_p_worth_and_mu(l1_all_agg["probs_blend"])
    test_p_l1, test_mu_l1 = probs_to_p_worth_and_mu(te_agg.probs_blend)
    oof_p_l2, oof_mu_l2 = probs_to_p_worth_and_mu(l2_agg["probs_blend"])

    if not np.allclose(l1_all_agg["probs_blend"][ge713_mask], l1_agg["probs_blend"], atol=1e-12):
        raise AssertionError(f"[{name}] Full-2494 OOF mismatch against ge713 OOF probabilities.")

    metrics_l1 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=l1_agg["probs_blend"],
        p_worth=oof_p_l1,
        mu_gain=oof_mu_l1,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    metrics_l2 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=l2_agg["probs_blend"],
        p_worth=oof_p_l2,
        mu_gain=oof_mu_l2,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )

    l2_true_agg: dict[str, np.ndarray] | None = None
    if l2_true_val_idx is not None and l2_true_val_preds is not None and len(l2_true_val_idx) > 0:
        l2_true_agg = _aggregate_fold_predictions_ge713(n_train, ge713_mask, l2_true_val_idx, l2_true_val_preds)
        oof_p_l2t, oof_mu_l2t = probs_to_p_worth_and_mu(l2_true_agg["probs_blend"])
        metrics_l2_true = evaluate_model_predictions(
            ids_ge=ids_ge,
            y_ge=y_ge,
            force_zero_ge=force_zero_ge,
            probs=l2_true_agg["probs_blend"],
            p_worth=oof_p_l2t,
            mu_gain=oof_mu_l2t,
            n_trials=n_trials,
            seed=seed,
            use_overrides=False,
            target_eval_n=target_eval_n,
        )
        metrics_l2["l2_true_mean_298"] = float(metrics_l2_true["mean_298"])
        metrics_l2["l2_true_p10_298"] = float(metrics_l2_true["p10_298"])
        metrics_l2["l2_true_binary_auc"] = float(metrics_l2_true["binary_auc"])
        metrics_l2["l2_true_logloss_cal"] = float(metrics_l2_true["logloss_cal"])
        np.savez_compressed(
            out_dir / f"{name}_l2_true.npz",
            oof_probs_l2_true=l2_true_agg["probs_blend"].astype(np.float64),
            oof_logits_l2_true=l2_true_agg["logits_blend"].astype(np.float64),
            oof_p_worth_l2_true=oof_p_l2t.astype(np.float64),
            oof_mu_gain_l2_true=oof_mu_l2t.astype(np.float64),
        )

    merged_params = dict(params or {})
    merged_params["extra_stage2_keys"] = list(_EXTRA_STAGE2_ARRAY_KEYS)
    merged_params["extra_s7_keys"] = list(_EXTRA_S7_ARRAY_KEYS)

    res = ModelResult(
        name=name,
        family=family,
        formulation=formulation,
        oof_probs_l1=l1_agg["probs_blend"],
        oof_p_worth_l1=oof_p_l1,
        oof_mu_gain_l1=oof_mu_l1,
        test_probs_l1=te_agg.probs_blend,
        test_p_worth_l1=test_p_l1,
        test_mu_gain_l1=test_mu_l1,
        oof_probs_l2=l2_agg["probs_blend"],
        oof_p_worth_l2=oof_p_l2,
        oof_mu_gain_l2=oof_mu_l2,
        metrics_l1=metrics_l1,
        metrics_l2=metrics_l2,
        wall_seconds=float(wall_seconds),
        peak_rss_mb=float(peak_rss_mb),
        params=merged_params,
    )

    extra_arrays: dict[str, np.ndarray] = {
        "oof_logits_l1": l1_agg["logits_blend"],
        "test_logits_l1": _probs_to_centered_logits(te_agg.probs_blend),
        "oof_logits_l2": l2_agg["logits_blend"],
        "oof_logits_ce_l1": l1_agg["logits_ce"],
        "oof_logits_ord_l1": l1_agg["logits_ord"],
        "oof_probs_ce_l1": l1_agg["probs_ce"],
        "oof_probs_ord_l1": l1_agg["probs_ord"],
        "oof_mu_head_l1": l1_agg["mu_head"],
        "test_logits_ce_l1": te_agg.logits_ce,
        "test_logits_ord_l1": te_agg.logits_ord,
        "test_probs_ce_l1": te_agg.probs_ce,
        "test_probs_ord_l1": te_agg.probs_ord,
        "test_mu_head_l1": te_agg.mu_head,
        "oof_logits_ce_l2": l2_agg["logits_ce"],
        "oof_logits_ord_l2": l2_agg["logits_ord"],
        "oof_probs_ce_l2": l2_agg["probs_ce"],
        "oof_probs_ord_l2": l2_agg["probs_ord"],
        "oof_mu_head_l2": l2_agg["mu_head"],
        "oof_probs_all2494_l1": l1_all_agg["probs_blend"],
        "oof_logits_all2494_l1": l1_all_agg["logits_blend"],
        "oof_logits_ce_all2494_l1": l1_all_agg["logits_ce"],
        "oof_logits_ord_all2494_l1": l1_all_agg["logits_ord"],
        "oof_probs_ce_all2494_l1": l1_all_agg["probs_ce"],
        "oof_probs_ord_all2494_l1": l1_all_agg["probs_ord"],
        "oof_mu_head_all2494_l1": l1_all_agg["mu_head"],
        "oof_p_worth_all2494_l1": oof_p_all,
        "oof_mu_gain_all2494_l1": oof_mu_all,
    }
    for key, arr in extra_arrays.items():
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"[{name}] Non-finite values in saved array '{key}'.")

    save_session5_encoder_result(res, out_dir, extra_arrays=extra_arrays)
    return res


def _tokenize_texts(tokenizer: Any, texts: Sequence[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize text list into `(input_ids, attention_mask)` tensors."""
    enc = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=int(max_length),
        return_tensors="pt",
        return_token_type_ids=False,
    )
    return enc["input_ids"], enc["attention_mask"]


def _tokenize_text_pairs(
    tokenizer: Any,
    queries: Sequence[str],
    papers: Sequence[str],
    max_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize `(query, paper)` pairs with `truncation='only_second'` so persona query is never cut."""
    enc = tokenizer(
        list(queries),
        list(papers),
        padding="max_length",
        truncation="only_second",
        max_length=int(max_length),
        return_tensors="pt",
        return_token_type_ids=False,
    )
    return enc["input_ids"], enc["attention_mask"]


def _train_predict_session7_fold(
    *,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    w_tr: np.ndarray,
    y_all: np.ndarray,
    ids_all: np.ndarray,
    profile: RuntimeProfile,
    model_cfg: dict[str, Any],
    id_threshold: int,
    inner_val_frac: float,
    seed: int,
    eval_test: bool = True,
    input_ids_tr: torch.Tensor | None = None,
    attn_tr: torch.Tensor | None = None,
    input_ids_te: torch.Tensor | None = None,
    attn_te: torch.Tensor | None = None,
    tokenizer: Any | None = None,
    rag_prefixes_tr: Sequence[str] | None = None,
    rag_prefixes_te: Sequence[str] | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    venues_all: Sequence[str] | None = None,
    titles_all: Sequence[str] | None = None,
    concepts_all: Sequence[str] | None = None,
    dup_groups: np.ndarray | None = None,
    paper_texts_tr: Sequence[str] | None = None,
    paper_texts_te: Sequence[str] | None = None,
    train_df: pd.DataFrame | None = None,
    deep_v3_tr: pd.DataFrame | None = None,
    venues_tr: Sequence[str] | None = None,
    venues_te: Sequence[str] | None = None,
    encoder_factory: Callable[[], nn.Module] | None = None,
) -> tuple[FoldPredictions, FoldPredictions | None]:
    """Fine-tune one Session 7+ fold (supporting RAG and pairwise persona cross-encoder modes)."""
    sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
        tr_idx,
        w_tr,
        y_all,
        ids_all,
        id_threshold=id_threshold,
        val_frac=inner_val_frac,
        seed=seed,
    )
    sub_tr_global = tr_idx[sub_tr_pos]
    sub_va_global = tr_idx[sub_va_pos]

    prompt_mode = str(model_cfg["prompt_mode"])
    max_length = int(model_cfg["max_length"])

    if prompt_mode == "rag_rich_v3":
        if (
            tokenizer is None
            or rag_prefixes_tr is None
            or rag_prefixes_te is None
            or rag_emb_tr is None
            or venues_all is None
            or titles_all is None
            or dup_groups is None
        ):
            raise ValueError("Missing RAG inputs for prompt_mode='rag_rich_v3'.")

        top_k_l5 = int(model_cfg.get("rag_top_k_l5", 2))
        top_k_l1 = int(model_cfg.get("rag_top_k_l1", 2))

        sub_tr_rag = retrieve_fold_rag_neighbors(
            rag_emb_tr,
            rag_emb_te,
            pool_idx=sub_tr_global,
            query_idx=sub_tr_global,
            is_test_query=False,
            y_all=y_all,
            venues_all=venues_all,
            titles_all=titles_all,
            dup_groups=dup_groups,
            top_k_l5=top_k_l5,
            top_k_l1=top_k_l1,
        )
        sub_va_rag = retrieve_fold_rag_neighbors(
            rag_emb_tr,
            rag_emb_te,
            pool_idx=sub_tr_global,
            query_idx=sub_va_global,
            is_test_query=False,
            y_all=y_all,
            venues_all=venues_all,
            titles_all=titles_all,
            dup_groups=dup_groups,
            top_k_l5=top_k_l5,
            top_k_l1=top_k_l1,
        )
        va_rag = retrieve_fold_rag_neighbors(
            rag_emb_tr,
            rag_emb_te,
            pool_idx=tr_idx,
            query_idx=va_idx,
            is_test_query=False,
            y_all=y_all,
            venues_all=venues_all,
            titles_all=titles_all,
            dup_groups=dup_groups,
            top_k_l5=top_k_l5,
            top_k_l1=top_k_l1,
        )

        sub_tr_texts = [
            rag_prefixes_tr[int(idx)] + _format_rag_suffix(lv, sk)
            for idx, (lv, sk) in zip(sub_tr_global.tolist(), sub_tr_rag)
        ]
        sub_va_texts = [
            rag_prefixes_tr[int(idx)] + _format_rag_suffix(lv, sk)
            for idx, (lv, sk) in zip(sub_va_global.tolist(), sub_va_rag)
        ]
        va_texts = [
            rag_prefixes_tr[int(idx)] + _format_rag_suffix(lv, sk)
            for idx, (lv, sk) in zip(va_idx.tolist(), va_rag)
        ]

        sub_tr_ids, sub_tr_mask = _tokenize_texts(tokenizer, sub_tr_texts, max_length)
        if len(sub_va_texts) > 0:
            sub_va_ids, sub_va_mask = _tokenize_texts(tokenizer, sub_va_texts, max_length)
        else:
            sub_va_ids = torch.empty((0, max_length), dtype=torch.long)
            sub_va_mask = torch.empty((0, max_length), dtype=torch.long)
        va_ids, va_mask = _tokenize_texts(tokenizer, va_texts, max_length)

        if eval_test:
            te_q = np.arange(len(rag_prefixes_te), dtype=np.int64)
            te_rag = retrieve_fold_rag_neighbors(
                rag_emb_tr,
                rag_emb_te,
                pool_idx=tr_idx,
                query_idx=te_q,
                is_test_query=True,
                y_all=y_all,
                venues_all=venues_all,
                titles_all=titles_all,
                dup_groups=dup_groups,
                top_k_l5=top_k_l5,
                top_k_l1=top_k_l1,
            )
            te_texts = [
                rag_prefixes_te[int(idx)] + _format_rag_suffix(lv, sk)
                for idx, (lv, sk) in zip(te_q.tolist(), te_rag)
            ]
            te_ids, te_mask = _tokenize_texts(tokenizer, te_texts, max_length)
        else:
            te_ids, te_mask = None, None
    elif prompt_mode in ("pairwise_persona_v3", "pairwise_persona_rich_v4", "pairwise_persona_rich_v4_s18"):
        if tokenizer is None or paper_texts_tr is None:
            raise ValueError(f"Missing tokenizer or paper_texts_tr for prompt_mode='{prompt_mode}'.")
        if eval_test and paper_texts_te is None:
            raise ValueError(f"Missing paper_texts_te for eval_test=True in prompt_mode='{prompt_mode}'.")

        top_l5 = int(model_cfg.get("persona_top_k_pos", model_cfg.get("persona_top_l5_terms", 18)))
        top_l1 = int(model_cfg.get("persona_top_k_neg", model_cfg.get("persona_top_l1_terms", 12)))
        max_features = int(model_cfg.get("persona_max_features", 3000))
        min_df = int(model_cfg.get("persona_min_df", 2))

        sub_query = build_fold_persona_query(
            paper_texts_tr,
            y_all,
            sub_tr_global,
            top_l5=top_l5,
            top_l1=top_l1,
            max_features=max_features,
            min_df=min_df,
        )
        sub_tr_papers = [paper_texts_tr[int(idx)] for idx in sub_tr_global.tolist()]
        sub_tr_ids, sub_tr_mask = _tokenize_text_pairs(
            tokenizer, [sub_query] * len(sub_tr_papers), sub_tr_papers, max_length
        )

        sub_va_papers = [paper_texts_tr[int(idx)] for idx in sub_va_global.tolist()]
        if len(sub_va_papers) > 0:
            sub_va_ids, sub_va_mask = _tokenize_text_pairs(
                tokenizer, [sub_query] * len(sub_va_papers), sub_va_papers, max_length
            )
        else:
            sub_va_ids = torch.empty((0, max_length), dtype=torch.long)
            sub_va_mask = torch.empty((0, max_length), dtype=torch.long)

        outer_query = build_fold_persona_query(
            paper_texts_tr,
            y_all,
            tr_idx,
            top_l5=top_l5,
            top_l1=top_l1,
            max_features=max_features,
            min_df=min_df,
        )
        va_papers = [paper_texts_tr[int(idx)] for idx in va_idx.tolist()]
        va_ids, va_mask = _tokenize_text_pairs(
            tokenizer, [outer_query] * len(va_papers), va_papers, max_length
        )

        if eval_test and paper_texts_te is not None:
            te_papers = list(paper_texts_te)
            te_ids, te_mask = _tokenize_text_pairs(
                tokenizer, [outer_query] * len(te_papers), te_papers, max_length
            )
        else:
            te_ids, te_mask = None, None
    elif prompt_mode == "pairwise_rag_exemplar_rich_v4_s18":
        if (
            tokenizer is None
            or paper_texts_tr is None
            or rag_emb_tr is None
            or venues_all is None
            or titles_all is None
            or dup_groups is None
        ):
            raise ValueError(
                "Missing tokenizer, paper_texts_tr, rag_emb_tr, venues_all, titles_all, or dup_groups "
                "for prompt_mode='pairwise_rag_exemplar_rich_v4_s18'."
            )
        if eval_test and (paper_texts_te is None or rag_emb_te is None):
            raise ValueError(
                "Missing paper_texts_te or rag_emb_te for eval_test=True in prompt_mode='pairwise_rag_exemplar_rich_v4_s18'."
            )

        top_k_l5 = int(model_cfg.get("rag_top_k_l5", 2))
        top_k_l1 = int(model_cfg.get("rag_top_k_l1", 2))
        title_max_c = int(model_cfg.get("rag_exemplar_title_max_chars", 90))
        p_pos = int(model_cfg.get("rag_persona_top_k_pos", 10))
        p_neg = int(model_cfg.get("rag_persona_top_k_neg", 8))
        max_features = int(model_cfg.get("persona_max_features", 3000))
        min_df = int(model_cfg.get("persona_min_df", 2))

        sub_tr_q = build_fold_rag_exemplar_queries(
            paper_texts_tr=paper_texts_tr,
            emb_tr=rag_emb_tr,
            emb_te=rag_emb_te,
            pool_idx=sub_tr_global,
            query_idx=sub_tr_global,
            is_test_query=False,
            y_all=y_all,
            venues_all=venues_all,
            titles_all=titles_all,
            concepts_all=concepts_all,
            dup_groups=dup_groups,
            top_k_l5=top_k_l5,
            top_k_l1=top_k_l1,
            title_max_chars=title_max_c,
            persona_top_l5=p_pos,
            persona_top_l1=p_neg,
            persona_max_features=max_features,
            persona_min_df=min_df,
        )
        sub_tr_papers = [paper_texts_tr[int(idx)] for idx in sub_tr_global.tolist()]
        sub_tr_ids, sub_tr_mask = _tokenize_text_pairs(tokenizer, sub_tr_q, sub_tr_papers, max_length)

        sub_va_papers = [paper_texts_tr[int(idx)] for idx in sub_va_global.tolist()]
        if len(sub_va_papers) > 0:
            sub_va_q = build_fold_rag_exemplar_queries(
                paper_texts_tr=paper_texts_tr,
                emb_tr=rag_emb_tr,
                emb_te=rag_emb_te,
                pool_idx=sub_tr_global,
                query_idx=sub_va_global,
                is_test_query=False,
                y_all=y_all,
                venues_all=venues_all,
                titles_all=titles_all,
                concepts_all=concepts_all,
                dup_groups=dup_groups,
                top_k_l5=top_k_l5,
                top_k_l1=top_k_l1,
                title_max_chars=title_max_c,
                persona_top_l5=p_pos,
                persona_top_l1=p_neg,
                persona_max_features=max_features,
                persona_min_df=min_df,
            )
            sub_va_ids, sub_va_mask = _tokenize_text_pairs(tokenizer, sub_va_q, sub_va_papers, max_length)
        else:
            sub_va_ids = torch.empty((0, max_length), dtype=torch.long)
            sub_va_mask = torch.empty((0, max_length), dtype=torch.long)

        va_q = build_fold_rag_exemplar_queries(
            paper_texts_tr=paper_texts_tr,
            emb_tr=rag_emb_tr,
            emb_te=rag_emb_te,
            pool_idx=tr_idx,
            query_idx=va_idx,
            is_test_query=False,
            y_all=y_all,
            venues_all=venues_all,
            titles_all=titles_all,
            concepts_all=concepts_all,
            dup_groups=dup_groups,
            top_k_l5=top_k_l5,
            top_k_l1=top_k_l1,
            title_max_chars=title_max_c,
            persona_top_l5=p_pos,
            persona_top_l1=p_neg,
            persona_max_features=max_features,
            persona_min_df=min_df,
        )
        va_papers = [paper_texts_tr[int(idx)] for idx in va_idx.tolist()]
        va_ids, va_mask = _tokenize_text_pairs(tokenizer, va_q, va_papers, max_length)

        if eval_test and paper_texts_te is not None:
            te_idx_arr = np.arange(len(paper_texts_te), dtype=np.int64)
            te_q = build_fold_rag_exemplar_queries(
                paper_texts_tr=paper_texts_tr,
                emb_tr=rag_emb_tr,
                emb_te=rag_emb_te,
                pool_idx=tr_idx,
                query_idx=te_idx_arr,
                is_test_query=True,
                y_all=y_all,
                venues_all=venues_all,
                titles_all=titles_all,
                concepts_all=concepts_all,
                dup_groups=dup_groups,
                top_k_l5=top_k_l5,
                top_k_l1=top_k_l1,
                title_max_chars=title_max_c,
                persona_top_l5=p_pos,
                persona_top_l1=p_neg,
                persona_max_features=max_features,
                persona_min_df=min_df,
            )
            te_ids, te_mask = _tokenize_text_pairs(tokenizer, te_q, list(paper_texts_te), max_length)
        else:
            te_ids, te_mask = None, None
    elif prompt_mode in ("venue_persona_v4", "venue_rag_cross_v4"):
        if tokenizer is None or paper_texts_tr is None or train_df is None:
            raise ValueError(
                f"Missing tokenizer, paper_texts_tr, or train_df for prompt_mode='{prompt_mode}'."
            )
        if eval_test and paper_texts_te is None:
            raise ValueError(
                f"Missing paper_texts_te for eval_test=True in prompt_mode='{prompt_mode}'."
            )

        tr_venues_seq = (
            [str(v or "").strip().lower() for v in venues_tr]
            if venues_tr is not None
            else train_df["venue"].fillna("").astype(str).str.strip().str.lower().tolist()
        )
        te_venues_seq = (
            [str(v or "").strip().lower() for v in venues_te]
            if venues_te is not None
            else [""] * (len(paper_texts_te) if paper_texts_te is not None else 0)
        )

        top_v_terms = int(model_cfg.get("venue_persona_top_v_terms", 14))
        top_global_terms = int(model_cfg.get("venue_persona_top_global_terms", 6))
        max_features = int(model_cfg.get("persona_max_features", 3000))
        min_df = int(model_cfg.get("persona_min_df", 2))

        sub_v_queries = build_fold_venue_persona_queries(
            train_df,
            deep_v3_tr,
            y_all,
            sub_tr_global,
            top_v_terms=top_v_terms,
            top_global_terms=top_global_terms,
            max_features=max_features,
            min_df=min_df,
        )
        outer_v_queries = build_fold_venue_persona_queries(
            train_df,
            deep_v3_tr,
            y_all,
            tr_idx,
            top_v_terms=top_v_terms,
            top_global_terms=top_global_terms,
            max_features=max_features,
            min_df=min_df,
        )

        sub_tr_papers = [paper_texts_tr[int(idx)] for idx in sub_tr_global.tolist()]
        sub_va_papers = [paper_texts_tr[int(idx)] for idx in sub_va_global.tolist()]
        va_papers = [paper_texts_tr[int(idx)] for idx in va_idx.tolist()]

        if prompt_mode == "venue_persona_v4":
            sub_tr_q = [
                sub_v_queries.get(tr_venues_seq[int(idx)], sub_v_queries["__default__"])
                for idx in sub_tr_global.tolist()
            ]
            sub_va_q = [
                sub_v_queries.get(tr_venues_seq[int(idx)], sub_v_queries["__default__"])
                for idx in sub_va_global.tolist()
            ]
            va_q = [
                outer_v_queries.get(tr_venues_seq[int(idx)], outer_v_queries["__default__"])
                for idx in va_idx.tolist()
            ]
            te_q = (
                [
                    outer_v_queries.get(v_str, outer_v_queries["__default__"])
                    for v_str in te_venues_seq
                ]
                if eval_test and paper_texts_te is not None
                else []
            )
        else:
            if (
                rag_emb_tr is None
                or venues_all is None
                or titles_all is None
                or dup_groups is None
            ):
                raise ValueError(
                    "Missing RAG embeddings, venues_all, titles_all, or dup_groups for prompt_mode='venue_rag_cross_v4'."
                )
            top_k_l5 = int(model_cfg.get("rag_top_k_l5", 2))
            top_k_l1 = int(model_cfg.get("rag_top_k_l1", 2))

            sub_tr_q = build_fold_venue_rag_queries(
                venue_persona_queries=sub_v_queries,
                venues_query=[tr_venues_seq[int(idx)] for idx in sub_tr_global.tolist()],
                emb_tr=rag_emb_tr,
                emb_te=rag_emb_te,
                pool_idx=sub_tr_global,
                query_idx=sub_tr_global,
                is_test_query=False,
                y_all=y_all,
                venues_all=venues_all,
                titles_all=titles_all,
                dup_groups=dup_groups,
                top_k_l5=top_k_l5,
                top_k_l1=top_k_l1,
            )
            sub_va_q = (
                build_fold_venue_rag_queries(
                    venue_persona_queries=sub_v_queries,
                    venues_query=[tr_venues_seq[int(idx)] for idx in sub_va_global.tolist()],
                    emb_tr=rag_emb_tr,
                    emb_te=rag_emb_te,
                    pool_idx=sub_tr_global,
                    query_idx=sub_va_global,
                    is_test_query=False,
                    y_all=y_all,
                    venues_all=venues_all,
                    titles_all=titles_all,
                    dup_groups=dup_groups,
                    top_k_l5=top_k_l5,
                    top_k_l1=top_k_l1,
                )
                if len(sub_va_papers) > 0
                else []
            )
            va_q = build_fold_venue_rag_queries(
                venue_persona_queries=outer_v_queries,
                venues_query=[tr_venues_seq[int(idx)] for idx in va_idx.tolist()],
                emb_tr=rag_emb_tr,
                emb_te=rag_emb_te,
                pool_idx=tr_idx,
                query_idx=va_idx,
                is_test_query=False,
                y_all=y_all,
                venues_all=venues_all,
                titles_all=titles_all,
                dup_groups=dup_groups,
                top_k_l5=top_k_l5,
                top_k_l1=top_k_l1,
            )
            if eval_test and paper_texts_te is not None:
                te_idx_arr = np.arange(len(paper_texts_te), dtype=np.int64)
                te_q = build_fold_venue_rag_queries(
                    venue_persona_queries=outer_v_queries,
                    venues_query=te_venues_seq,
                    emb_tr=rag_emb_tr,
                    emb_te=rag_emb_te,
                    pool_idx=tr_idx,
                    query_idx=te_idx_arr,
                    is_test_query=True,
                    y_all=y_all,
                    venues_all=venues_all,
                    titles_all=titles_all,
                    dup_groups=dup_groups,
                    top_k_l5=top_k_l5,
                    top_k_l1=top_k_l1,
                )
            else:
                te_q = []

        sub_tr_ids, sub_tr_mask = _tokenize_text_pairs(
            tokenizer, sub_tr_q, sub_tr_papers, max_length
        )
        if len(sub_va_papers) > 0:
            sub_va_ids, sub_va_mask = _tokenize_text_pairs(
                tokenizer, sub_va_q, sub_va_papers, max_length
            )
        else:
            sub_va_ids = torch.empty((0, max_length), dtype=torch.long)
            sub_va_mask = torch.empty((0, max_length), dtype=torch.long)
        va_ids, va_mask = _tokenize_text_pairs(
            tokenizer, va_q, va_papers, max_length
        )

        if eval_test and paper_texts_te is not None:
            te_ids, te_mask = _tokenize_text_pairs(
                tokenizer, te_q, list(paper_texts_te), max_length
            )
        else:
            te_ids, te_mask = None, None
    else:
        if input_ids_tr is None or attn_tr is None:
            raise ValueError("Pre-tokenized input_ids_tr and attn_tr are required for non-RAG modes.")
        sub_tr_ids = input_ids_tr[sub_tr_global]
        sub_tr_mask = attn_tr[sub_tr_global]
        sub_va_ids = input_ids_tr[sub_va_global]
        sub_va_mask = attn_tr[sub_va_global]
        va_ids = input_ids_tr[va_idx]
        va_mask = attn_tr[va_idx]
        te_ids = input_ids_te if eval_test else None
        te_mask = attn_te if eval_test else None

    return _train_predict_encoder_core(
        sub_tr_ids=sub_tr_ids,
        sub_tr_mask=sub_tr_mask,
        y_sub_tr=y_all[sub_tr_global],
        sub_tr_w=sub_tr_w,
        sub_va_ids=sub_va_ids,
        sub_va_mask=sub_va_mask,
        y_sub_va=y_all[sub_va_global],
        va_ids=va_ids,
        va_mask=va_mask,
        te_ids=te_ids,
        te_mask=te_mask,
        profile=profile,
        model_cfg=model_cfg,
        seed=seed,
        eval_test=eval_test,
        encoder_factory=encoder_factory,
    )


def _load_tokenizer_with_fallback(
    backbone_id: str,
    fallback_backbone: str | None,
    *,
    offline_cache_first: bool,
    trust_remote_code: bool = False,
    fallback_trust_remote_code: bool = False,
) -> tuple[Any, str]:
    """Load HuggingFace tokenizer with local-first cache and optional fallback backbone."""
    from transformers import AutoTokenizer

    def _try_load(bid: str, trc: bool) -> Any:
        trc_b = bool(trc)
        if offline_cache_first:
            return AutoTokenizer.from_pretrained(bid, local_files_only=True, trust_remote_code=trc_b)
        try:
            return AutoTokenizer.from_pretrained(bid, local_files_only=True, trust_remote_code=trc_b)
        except Exception:
            try:
                return AutoTokenizer.from_pretrained(bid, trust_remote_code=trc_b)
            except Exception:
                return AutoTokenizer.from_pretrained(bid, use_fast=False, trust_remote_code=trc_b)

    try:
        return _try_load(backbone_id, trust_remote_code), backbone_id
    except Exception as exc:
        if fallback_backbone:
            _LOGGER.warning(
                "Tokenizer load failed for '%s' (%s); falling back to '%s'.",
                backbone_id,
                exc,
                fallback_backbone,
            )
            return _try_load(str(fallback_backbone), fallback_trust_remote_code), str(fallback_backbone)
        raise


def _probe_automodel_with_cofallback(
    *,
    effective_backbone: str,
    tokenizer: Any,
    fallback_backbone: str | None,
    trust_remote_code: bool,
    fallback_trust_remote_code: bool,
    offline_cache_first: bool,
    allow_tokenizer_reload: bool = True,
) -> tuple[str, Any, bool]:
    """Probe AutoModel instantiation before fold 0; co-switch backbone + tokenizer on failure."""
    from transformers import AutoModel

    def _try_probe(bid: str, trc: bool) -> None:
        trc_b = bool(trc)
        probe_model: Any = None
        try:
            if offline_cache_first:
                probe_model = AutoModel.from_pretrained(bid, local_files_only=True, trust_remote_code=trc_b)
            else:
                try:
                    probe_model = AutoModel.from_pretrained(bid, local_files_only=True, trust_remote_code=trc_b)
                except Exception:
                    probe_model = AutoModel.from_pretrained(bid, trust_remote_code=trc_b)
        finally:
            if probe_model is not None:
                del probe_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    try:
        _try_probe(effective_backbone, trust_remote_code)
        return effective_backbone, tokenizer, bool(trust_remote_code)
    except Exception as exc:
        if fallback_backbone and str(fallback_backbone) != effective_backbone:
            fb_id = str(fallback_backbone)
            fb_trc = bool(fallback_trust_remote_code)
            _LOGGER.warning(
                "Pre-fold-0 AutoModel probe failed for '%s' (%s: %s); co-switching backbone + tokenizer to '%s' (trust_remote_code=%s).",
                effective_backbone,
                type(exc).__name__,
                exc,
                fb_id,
                fb_trc,
            )
            new_tok = tokenizer
            if allow_tokenizer_reload:
                new_tok, fb_id = _load_tokenizer_with_fallback(
                    fb_id,
                    None,
                    offline_cache_first=offline_cache_first,
                    trust_remote_code=fb_trc,
                    fallback_trust_remote_code=fb_trc,
                )
            _try_probe(fb_id, fb_trc)
            return fb_id, new_tok, fb_trc
        raise


def _load_rag_embeddings_aligned(
    npz_path: Path,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Load precomputed RAG embedding `.npz` and align rows cleanly to train_df / test_df."""
    if not npz_path.exists():
        raise FileNotFoundError(f"RAG embedding .npz not found at {npz_path}")
    with np.load(npz_path, allow_pickle=False) as zf:
        x_tr = np.asarray(zf["X_train"], dtype=np.float32)
        x_te = np.asarray(zf["X_test"], dtype=np.float32)
        tr_ids_npz = zf["train_ids"].astype(np.int64) if "train_ids" in zf.files else None
        te_ids_npz = zf["test_ids"].astype(np.int64) if "test_ids" in zf.files else None

    if tr_ids_npz is not None and "id" in train_df.columns:
        df_tr_ids = train_df["id"].to_numpy(dtype=np.int64)
        if not np.array_equal(tr_ids_npz, df_tr_ids):
            pos_map = {int(pid): idx for idx, pid in enumerate(tr_ids_npz.tolist())}
            x_tr = np.stack([x_tr[pos_map[int(pid)]] for pid in df_tr_ids.tolist()], axis=0)

    if te_ids_npz is not None and "id" in test_df.columns:
        df_te_ids = test_df["id"].to_numpy(dtype=np.int64)
        if not np.array_equal(te_ids_npz, df_te_ids):
            pos_map = {int(pid): idx for idx, pid in enumerate(te_ids_npz.tolist())}
            x_te = np.stack([x_te[pos_map[int(pid)]] for pid in df_te_ids.tolist()], axis=0)

    return x_tr, x_te


def _train_or_load_v3_single_encoder(
    model_name: str,
    model_cfg: dict[str, Any],
    *,
    session_cfg: dict[str, Any],
    models_dir_key: str,
    family_name: str,
    monitor_prefix: str,
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    deep_v4_tr: pd.DataFrame | None = None,
    deep_v4_te: pd.DataFrame | None = None,
    deep_v5_tr: pd.DataFrame | None = None,
    deep_v5_te: pd.DataFrame | None = None,
    splits_l1: Sequence[FoldSplit] | None = None,
    splits_l2: Sequence[FoldSplit] | None = None,
    splits_l2_true: Sequence[FoldSplit] | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
    tokenizer: Any | None = None,
    encoder_factory: Callable[[], nn.Module] | None = None,
    write_status_json: bool = False,
    enable_fold_resume: bool = False,
) -> ModelResult | None:
    """Train or offline-load one full-2494 multi-task encoder (Session 7 / Session 9 / Session 10)."""
    del cfg
    save_dir = Path(out_dir) if out_dir is not None else Path(session_cfg[models_dir_key])
    save_dir.mkdir(parents=True, exist_ok=True)
    if (
        (not profile.use_gpu)
        and (not force_rebuild)
        and (save_dir / f"{model_name}.json").exists()
        and (save_dir / f"{model_name}.npz").exists()
    ):
        _LOGGER.info("Offline CPU profile: loading cached %s from %s", model_name, save_dir)
        return load_model_result(model_name, save_dir)

    active_model_cfg = dict(model_cfg)
    backbone_id = str(active_model_cfg["backbone"])
    fallback_backbone = active_model_cfg.get("fallback_backbone")
    trc_primary = bool(active_model_cfg.get("trust_remote_code", False))
    trc_fallback = bool(active_model_cfg.get("fallback_trust_remote_code", False))
    prompt_mode = str(active_model_cfg["prompt_mode"])
    max_length = int(active_model_cfg["max_length"])
    l1_seeds = [int(s) for s in active_model_cfg["l1_seeds"]]
    l2_seeds = [int(s) for s in active_model_cfg["l2_seeds"]]
    l2_true_seeds = [int(s) for s in active_model_cfg.get("l2_true_seeds", l2_seeds)]
    use_fold_resume = bool(enable_fold_resume or active_model_cfg.get("enable_fold_resume", False))
    fold_ckpt_dir = save_dir / "fold_ckpts"
    if use_fold_resume:
        fold_ckpt_dir.mkdir(parents=True, exist_ok=True)

    id_thresh = int(session_cfg["id_threshold"])
    n_splits = int(session_cfg.get("n_splits", 5))
    w_lt713 = float(session_cfg["w_lt713"])
    dup_weight = float(session_cfg["dup_weight"])
    inner_val_frac = float(session_cfg["inner_val_frac"])
    n_trials = int(session_cfg["n_sim_trials"])
    target_eval_n = int(session_cfg["target_eval_n"])
    base_seed = int(session_cfg["seed"])

    tokenizer_was_none = tokenizer is None
    if tokenizer is None:
        tokenizer, effective_backbone = _load_tokenizer_with_fallback(
            backbone_id,
            str(fallback_backbone) if fallback_backbone else None,
            offline_cache_first=bool(profile.offline_cache_first),
            trust_remote_code=trc_primary,
            fallback_trust_remote_code=trc_fallback,
        )
        eff_trc = trc_primary if effective_backbone == backbone_id else trc_fallback
        active_model_cfg["backbone"] = effective_backbone
        active_model_cfg["trust_remote_code"] = eff_trc
    else:
        effective_backbone = backbone_id
        eff_trc = trc_primary

    if encoder_factory is None:
        effective_backbone, tokenizer, eff_trc = _probe_automodel_with_cofallback(
            effective_backbone=effective_backbone,
            tokenizer=tokenizer,
            fallback_backbone=str(fallback_backbone) if fallback_backbone else None,
            trust_remote_code=eff_trc,
            fallback_trust_remote_code=trc_fallback,
            offline_cache_first=bool(profile.offline_cache_first),
            allow_tokenizer_reload=tokenizer_was_none,
        )
        active_model_cfg["backbone"] = effective_backbone
        active_model_cfg["trust_remote_code"] = eff_trc

    sep_token = str(getattr(tokenizer, "sep_token", None) or "[SEP]")
    max_authors = int(active_model_cfg.get("max_authors_prompt", 6))
    max_topics = int(active_model_cfg.get("max_topics_prompt", 5))
    max_venues = int(active_model_cfg.get("max_venues_prompt", 4))
    max_labs = int(active_model_cfg.get("max_labs_prompt", 3))
    max_keywords = int(active_model_cfg.get("max_keywords_prompt", 6))
    cited_ctx_chars = int(active_model_cfg.get("cited_context_max_chars", 350))
    rag_abs_words = int(active_model_cfg.get("rag_abstract_max_words", 180))

    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)

    if splits_l1 is None:
        splits_l1_use = build_joint_2494_l1_splits(
            train_df,
            n_splits=n_splits,
            seed=base_seed,
            w_lt713=w_lt713,
            dup_weight=dup_weight,
            id_threshold=id_thresh,
        )
    else:
        splits_l1_use = list(splits_l1)

    if splits_l2 is None:
        raw_l2 = build_layer2_author_group_splits(
            train_df,
            n_splits=n_splits,
            seed=base_seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )
        dup_groups_l2 = build_duplicate_group_ids(train_df)
        splits_l2_use: list[FoldSplit] = []
        for sp in raw_l2:
            w = np.asarray(sp.train_weights, dtype=np.float32).copy()
            if dup_weight < 1.0:
                seen_g: dict[int, int] = {}
                for pos, r_idx in enumerate(np.asarray(sp.train_idx, dtype=np.int64).tolist()):
                    gid = int(dup_groups_l2[r_idx])
                    cnt = seen_g.get(gid, 0)
                    if cnt > 0:
                        w[pos] *= np.float32(dup_weight)
                    seen_g[gid] = cnt + 1
            splits_l2_use.append(
                FoldSplit(
                    repeat_idx=sp.repeat_idx,
                    fold_idx=sp.fold_idx,
                    train_idx=np.asarray(sp.train_idx, dtype=np.int64),
                    val_idx=np.asarray(sp.val_idx, dtype=np.int64),
                    train_weights=w,
                )
            )
    else:
        splits_l2_use = list(splits_l2)

    input_ids_tr: torch.Tensor | None = None
    attn_tr: torch.Tensor | None = None
    input_ids_te: torch.Tensor | None = None
    attn_te: torch.Tensor | None = None
    rag_prefixes_tr: list[str] | None = None
    rag_prefixes_te: list[str] | None = None
    venues_all: list[str] | None = None
    titles_all: list[str] | None = None
    concepts_all: list[str] | None = None
    dup_groups_tr: np.ndarray | None = None
    paper_texts_tr: list[str] | None = None
    paper_texts_te: list[str] | None = None
    venues_tr_list: list[str] | None = None
    venues_te_list: list[str] | None = None
    v3_tr_aligned_cache: pd.DataFrame | None = None

    if prompt_mode == "rag_rich_v3":
        eff_enr_tr = enr_tr if enr_tr is not None else pd.DataFrame(index=range(len(train_df)))
        eff_enr_te = enr_te if enr_te is not None else pd.DataFrame(index=range(len(test_df)))
        v3_tr_al = _align_v3_split(train_df, deep_v3_tr, "train")
        v3_te_al = _align_v3_split(test_df, deep_v3_te, "test")
        _, _, buckets_tr, buckets_te = compute_within_vy_citation_buckets(
            train_df=train_df,
            test_df=test_df,
            enr_tr=eff_enr_tr,
            enr_te=eff_enr_te,
        )
        rag_prefixes_tr = _format_v3_prompts_for_split(
            df=train_df,
            doi_df=doi_train_df,
            enr_df=eff_enr_tr,
            deep_v3_df=v3_tr_al,
            cit_buckets=buckets_tr,
            prompt_mode="rag_rich_v3",
            max_authors=max_authors,
            max_topics=max_topics,
            max_venues=max_venues,
            rag_abstract_max_words=rag_abs_words,
            include_rag_suffix=False,
        )
        rag_prefixes_te = _format_v3_prompts_for_split(
            df=test_df,
            doi_df=doi_test_df,
            enr_df=eff_enr_te,
            deep_v3_df=v3_te_al,
            cit_buckets=buckets_te,
            prompt_mode="rag_rich_v3",
            max_authors=max_authors,
            max_topics=max_topics,
            max_venues=max_venues,
            rag_abstract_max_words=rag_abs_words,
            include_rag_suffix=False,
        )

        if rag_emb_tr is None or rag_emb_te is None:
            raw_rag_npz = active_model_cfg.get("rag_embedding_npz")
            if raw_rag_npz is not None:
                p_rag = Path(str(raw_rag_npz))
                rag_npz_path = p_rag if p_rag.is_absolute() else (Path(session_cfg["project_root"]) / p_rag)
            else:
                rag_npz_path = Path(session_cfg["rag_embedding_npz"])
            rag_emb_tr, rag_emb_te = _load_rag_embeddings_aligned(rag_npz_path, train_df, test_df)

        venues_tr = train_df["venue"].fillna("").astype(str).str.strip().tolist()
        venues_te = test_df["venue"].fillna("").astype(str).str.strip().tolist()
        venues_all = venues_tr + venues_te
        titles_all = (
            train_df["clean_title"].fillna("").astype(str).str.strip().tolist()
            if "clean_title" in train_df.columns
            else train_df["title"].fillna("").astype(str).str.strip().tolist()
        )
        dup_groups_tr = build_duplicate_group_ids(train_df)
    elif prompt_mode in (
        "pairwise_persona_v3",
        "pairwise_persona_rich_v4",
        "pairwise_persona_rich_v4_s18",
        "pairwise_rag_exemplar_rich_v4_s18",
        "venue_persona_v4",
        "venue_rag_cross_v4",
    ):
        paper_texts_tr, paper_texts_te = build_session7_encoder_texts(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
            enr_tr=enr_tr,
            enr_te=enr_te,
            deep_v3_tr=deep_v3_tr,
            deep_v3_te=deep_v3_te,
            deep_v4_tr=deep_v4_tr,
            deep_v4_te=deep_v4_te,
            deep_v5_tr=deep_v5_tr,
            deep_v5_te=deep_v5_te,
            prompt_mode=prompt_mode,
            sep_token=sep_token,
            max_authors=max_authors,
            max_topics=max_topics,
            max_venues=max_venues,
            max_labs=max_labs,
            max_keywords=max_keywords,
            cited_context_max_chars=cited_ctx_chars,
            rag_abstract_max_words=rag_abs_words,
        )
        if prompt_mode in ("venue_persona_v4", "venue_rag_cross_v4", "pairwise_rag_exemplar_rich_v4_s18"):
            v3_tr_aligned_cache = _align_v3_split(train_df, deep_v3_tr, "train")
            venues_tr_list = train_df["venue"].fillna("").astype(str).str.strip().tolist()
            venues_te_list = test_df["venue"].fillna("").astype(str).str.strip().tolist()
        if prompt_mode in ("venue_rag_cross_v4", "pairwise_rag_exemplar_rich_v4_s18"):
            if rag_emb_tr is None or rag_emb_te is None:
                raw_rag_npz = active_model_cfg.get("rag_embedding_npz")
                if raw_rag_npz is not None:
                    p_rag = Path(str(raw_rag_npz))
                    rag_npz_path = p_rag if p_rag.is_absolute() else (Path(session_cfg["project_root"]) / p_rag)
                else:
                    rag_npz_path = Path(session_cfg["rag_embedding_npz"])
                rag_emb_tr, rag_emb_te = _load_rag_embeddings_aligned(rag_npz_path, train_df, test_df)
            venues_all = (venues_tr_list or []) + (venues_te_list or [])
            titles_all = (
                train_df["clean_title"].fillna("").astype(str).str.strip().tolist()
                if "clean_title" in train_df.columns
                else train_df["title"].fillna("").astype(str).str.strip().tolist()
            )
            generic_c = {"computer science", "mathematics", "engineering", "philosophy"}
            raw_t_col = (
                enr_tr["topics_json"].tolist()
                if enr_tr is not None and "topics_json" in enr_tr.columns
                else ["[]"] * len(train_df)
            )
            concepts_all = []
            for raw_t in raw_t_col:
                items = [_MULTI_WS_RE.sub(" ", str(s)).strip() for s in _parse_str_list(raw_t) if str(s).strip()]
                filt = [x for x in items if x.lower() not in generic_c]
                concepts_all.append(filt[0] if filt else (items[0] if items else "none"))
            dup_groups_tr = build_duplicate_group_ids(train_df)
    else:
        texts_tr, texts_te = build_session7_encoder_texts(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
            enr_tr=enr_tr,
            enr_te=enr_te,
            deep_v3_tr=deep_v3_tr,
            deep_v3_te=deep_v3_te,
            deep_v4_tr=deep_v4_tr,
            deep_v4_te=deep_v4_te,
            deep_v5_tr=deep_v5_tr,
            deep_v5_te=deep_v5_te,
            prompt_mode=prompt_mode,
            sep_token=sep_token,
            max_authors=max_authors,
            max_topics=max_topics,
            max_venues=max_venues,
            max_labs=max_labs,
            max_keywords=max_keywords,
            cited_context_max_chars=cited_ctx_chars,
            rag_abstract_max_words=rag_abs_words,
        )
        input_ids_tr, attn_tr = _tokenize_texts(tokenizer, texts_tr, max_length)
        input_ids_te, attn_te = _tokenize_texts(tokenizer, texts_te, max_length)

    use_cuda_model = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    if use_cuda_model:
        torch.cuda.reset_peak_memory_stats()

    prec_info = resolve_encoder_precision(effective_backbone, active_model_cfg, use_cuda=use_cuda_model)
    effective_lr_encoder = float(active_model_cfg["lr_encoder"])
    fold0_min_auc = active_model_cfg.get("fold0_min_auc")
    fallback_lr_encoder = active_model_cfg.get("fallback_lr_encoder")
    fold0_hard_abort_auc = active_model_cfg.get("fold0_hard_abort_auc")
    graceful_abort_on_guard = bool(active_model_cfg.get("graceful_abort_on_guard", False))

    l1_va_idx: list[np.ndarray] = []
    l1_va_preds: list[FoldPredictions] = []
    l1_te_preds: list[FoldPredictions] = []
    l2_va_idx: list[np.ndarray] = []
    l2_va_preds: list[FoldPredictions] = []
    l2_true_va_idx: list[np.ndarray] = []
    l2_true_va_preds: list[FoldPredictions] = []
    fold0_auc_rec = float("nan")
    fold0_nll_rec = float("nan")

    def _save_fold_ckpt(layer_tag: str, fk: int, va_p: FoldPredictions, te_p: FoldPredictions | None = None) -> None:
        if not use_fold_resume:
            return
        payload: dict[str, np.ndarray] = {
            "va_probs_blend": va_p.probs_blend,
            "va_probs_ce": va_p.probs_ce,
            "va_probs_ord": va_p.probs_ord,
            "va_logits_ce": va_p.logits_ce,
            "va_logits_ord": va_p.logits_ord,
            "va_mu_head": va_p.mu_head,
        }
        if te_p is not None:
            payload.update(
                {
                    "te_probs_blend": te_p.probs_blend,
                    "te_probs_ce": te_p.probs_ce,
                    "te_probs_ord": te_p.probs_ord,
                    "te_logits_ce": te_p.logits_ce,
                    "te_logits_ord": te_p.logits_ord,
                    "te_mu_head": te_p.mu_head,
                }
            )
        np.savez_compressed(fold_ckpt_dir / f"{model_name}_{layer_tag}_f{fk}.npz", **payload)

    def _load_fold_ckpt(layer_tag: str, fk: int, need_test: bool) -> tuple[FoldPredictions, FoldPredictions | None] | None:
        if (not use_fold_resume) or force_rebuild:
            return None
        ck = fold_ckpt_dir / f"{model_name}_{layer_tag}_f{fk}.npz"
        if not ck.exists():
            return None
        with np.load(ck) as z:
            va_p = FoldPredictions(
                probs_blend=z["va_probs_blend"].astype(np.float64),
                probs_ce=z["va_probs_ce"].astype(np.float64),
                probs_ord=z["va_probs_ord"].astype(np.float64),
                logits_ce=z["va_logits_ce"].astype(np.float64),
                logits_ord=z["va_logits_ord"].astype(np.float64),
                mu_head=z["va_mu_head"].astype(np.float64),
            )
            te_p = None
            if need_test and "te_probs_blend" in z.files:
                te_p = FoldPredictions(
                    probs_blend=z["te_probs_blend"].astype(np.float64),
                    probs_ce=z["te_probs_ce"].astype(np.float64),
                    probs_ord=z["te_probs_ord"].astype(np.float64),
                    logits_ce=z["te_logits_ce"].astype(np.float64),
                    logits_ord=z["te_logits_ord"].astype(np.float64),
                    mu_head=z["te_mu_head"].astype(np.float64),
                )
        return va_p, te_p

    def _run_l1_fold_seeds(
        fold_k: int, sp: FoldSplit, m_cfg: dict[str, Any]
    ) -> tuple[FoldPredictions, FoldPredictions, float, float]:
        va_seed_list: list[FoldPredictions] = []
        te_seed_list: list[FoldPredictions] = []
        for s_idx, run_seed in enumerate(l1_seeds):
            t_f = time.perf_counter()
            va_p, te_p = _train_predict_session7_fold(
                tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                va_idx=np.asarray(sp.val_idx, dtype=np.int64),
                w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                y_all=y_all,
                ids_all=ids_all,
                profile=profile,
                model_cfg=m_cfg,
                id_threshold=id_thresh,
                inner_val_frac=inner_val_frac,
                seed=int(run_seed) + fold_k * 10 + s_idx,
                eval_test=True,
                input_ids_tr=input_ids_tr,
                attn_tr=attn_tr,
                input_ids_te=input_ids_te,
                attn_te=attn_te,
                tokenizer=tokenizer,
                rag_prefixes_tr=rag_prefixes_tr,
                rag_prefixes_te=rag_prefixes_te,
                rag_emb_tr=rag_emb_tr,
                rag_emb_te=rag_emb_te,
                venues_all=venues_all,
                titles_all=titles_all,
                concepts_all=concepts_all,
                dup_groups=dup_groups_tr,
                paper_texts_tr=paper_texts_tr,
                paper_texts_te=paper_texts_te,
                train_df=train_df,
                deep_v3_tr=v3_tr_aligned_cache,
                venues_tr=venues_tr_list,
                venues_te=venues_te_list,
                encoder_factory=encoder_factory,
            )
            assert te_p is not None
            _LOGGER.info(
                "[%s] L1 fold=%d seed=%d lr_enc=%.2e finished in %.2fs",
                model_name,
                fold_k,
                run_seed,
                float(m_cfg["lr_encoder"]),
                time.perf_counter() - t_f,
            )
            va_seed_list.append(va_p)
            te_seed_list.append(te_p)

        va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
        va_avg = _average_seed_predictions(va_seed_list)
        te_avg = _average_seed_predictions(te_seed_list)
        for arr in (va_avg.probs_blend, va_avg.logits_ce, va_avg.logits_ord, te_avg.probs_blend):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"[{model_name}] Non-finite values in L1 fold {fold_k} predictions.")

        ge_f = ids_all[va_idx_arr] >= id_thresh
        f_auc = 0.5
        f_nll = float("nan")
        if np.any(ge_f):
            y_f = y_all[va_idx_arr[ge_f]]
            p_f = va_avg.probs_blend[ge_f]
            f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
            yw_f = (y_f > 1).astype(np.int64)
            f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
            _LOGGER.info(
                "[%s] L1 fold=%d ge713 summary: AUC=%.4f NLL=%.4f (0 NaN/Inf)",
                model_name,
                fold_k,
                f_auc,
                f_nll,
            )
        return va_avg, te_avg, f_auc, f_nll

    with resource_monitor(f"{monitor_prefix}:{model_name}", logger=_LOGGER) as st:
        for fold_k, sp in enumerate(splits_l1_use):
            va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
            ge_f = ids_all[va_idx_arr] >= id_thresh
            cached_l1 = _load_fold_ckpt("l1", fold_k, need_test=True)
            if cached_l1 is not None and cached_l1[1] is not None:
                va_avg, te_avg = cached_l1[0], cached_l1[1]
                f_auc = 0.5
                f_nll = float("nan")
                if np.any(ge_f):
                    y_f = y_all[va_idx_arr[ge_f]]
                    p_f = va_avg.probs_blend[ge_f]
                    f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                    yw_f = (y_f > 1).astype(np.int64)
                    f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                _LOGGER.info("[%s] Resumed L1 fold=%d from ckpt: AUC=%.4f NLL=%.4f", model_name, fold_k, f_auc, f_nll)
            else:
                va_avg, te_avg, f_auc, f_nll = _run_l1_fold_seeds(fold_k, sp, active_model_cfg)

            if (
                fold_k == 0
                and cached_l1 is None
                and fold0_min_auc is not None
                and fallback_lr_encoder is not None
                and np.any(ge_f)
                and f_auc < float(fold0_min_auc)
                and abs(float(fallback_lr_encoder) - effective_lr_encoder) > 1e-12
            ):
                _LOGGER.warning(
                    "[%s] Fold-0 collapse guard triggered: ge713 AUC=%.4f < fold0_min_auc=%.4f. "
                    "Retrying fold 0 (and remaining folds) with fallback lr_encoder=%.2e.",
                    model_name,
                    f_auc,
                    float(fold0_min_auc),
                    float(fallback_lr_encoder),
                )
                effective_lr_encoder = float(fallback_lr_encoder)
                active_model_cfg["lr_encoder"] = effective_lr_encoder
                va_avg, te_avg, f_auc, f_nll = _run_l1_fold_seeds(fold_k, sp, active_model_cfg)

            if fold_k == 0:
                fold0_auc_rec = float(f_auc)
                fold0_nll_rec = float(f_nll)

            if (
                fold_k == 0
                and fold0_hard_abort_auc is not None
                and np.any(ge_f)
                and f_auc < float(fold0_hard_abort_auc)
            ):
                if graceful_abort_on_guard:
                    status_payload = {
                        "model": model_name,
                        "status": "ABORTED_FOLD0_GUARD",
                        "fold0_auc": float(f_auc),
                        "fold0_nll": float(f_nll),
                        "lr_tried": float(effective_lr_encoder),
                        "backbone": effective_backbone,
                    }
                    (save_dir / f"{model_name}_status.json").write_text(
                        json.dumps(status_payload, indent=2),
                        encoding="utf-8",
                    )
                    _LOGGER.warning(
                        "[%s] Fold-0 Early Guard graceful abort: ge713 AUC=%.4f (NLL=%.4f) < %.4f at lr=%.2e, backbone=%s",
                        model_name,
                        f_auc,
                        f_nll,
                        float(fold0_hard_abort_auc),
                        effective_lr_encoder,
                        effective_backbone,
                    )
                    return None
                raise RuntimeError(
                    f"[{model_name}] Fold-0 Early Guard hard abort: ge713 AUC={f_auc:.4f} "
                    f"(NLL={f_nll:.4f}) < fold0_hard_abort_auc={float(fold0_hard_abort_auc):.4f} "
                    f"at lr_encoder={effective_lr_encoder:.2e}, backbone={effective_backbone}."
                )

            if cached_l1 is None:
                _save_fold_ckpt("l1", fold_k, va_avg, te_avg)
            l1_va_idx.append(va_idx_arr)
            l1_va_preds.append(va_avg)
            l1_te_preds.append(te_avg)

        for fold_k, sp in enumerate(splits_l2_use):
            va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
            cached_l2 = _load_fold_ckpt("l2_legacy", fold_k, need_test=False)
            if cached_l2 is not None:
                va_avg = cached_l2[0]
                _LOGGER.info("[%s] Resumed L2_legacy fold=%d from ckpt", model_name, fold_k)
            else:
                va_seed_list: list[FoldPredictions] = []
                for s_idx, run_seed in enumerate(l2_seeds):
                    t_f = time.perf_counter()
                    va_p, _ = _train_predict_session7_fold(
                        tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                        va_idx=va_idx_arr,
                        w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                        y_all=y_all,
                        ids_all=ids_all,
                        profile=profile,
                        model_cfg=active_model_cfg,
                        id_threshold=id_thresh,
                        inner_val_frac=inner_val_frac,
                        seed=int(run_seed) + 500 + fold_k * 10 + s_idx,
                        eval_test=False,
                        input_ids_tr=input_ids_tr,
                        attn_tr=attn_tr,
                        input_ids_te=input_ids_te,
                        attn_te=attn_te,
                        tokenizer=tokenizer,
                        rag_prefixes_tr=rag_prefixes_tr,
                        rag_prefixes_te=rag_prefixes_te,
                        rag_emb_tr=rag_emb_tr,
                        rag_emb_te=rag_emb_te,
                        venues_all=venues_all,
                        titles_all=titles_all,
                        concepts_all=concepts_all,
                        dup_groups=dup_groups_tr,
                        paper_texts_tr=paper_texts_tr,
                        paper_texts_te=paper_texts_te,
                        train_df=train_df,
                        deep_v3_tr=v3_tr_aligned_cache,
                        venues_tr=venues_tr_list,
                        venues_te=venues_te_list,
                        encoder_factory=encoder_factory,
                    )
                    _LOGGER.info(
                        "[%s] L2 fold=%d seed=%d finished in %.2fs",
                        model_name,
                        fold_k,
                        run_seed,
                        time.perf_counter() - t_f,
                    )
                    va_seed_list.append(va_p)
                va_avg = _average_seed_predictions(va_seed_list)
                for arr in (va_avg.probs_blend, va_avg.logits_ce, va_avg.logits_ord):
                    if not np.all(np.isfinite(arr)):
                        raise ValueError(f"[{model_name}] Non-finite values in L2 fold {fold_k} predictions.")
                _save_fold_ckpt("l2_legacy", fold_k, va_avg, None)

            ge_f = ids_all[va_idx_arr] >= id_thresh
            if np.any(ge_f):
                y_f = y_all[va_idx_arr[ge_f]]
                p_f = va_avg.probs_blend[ge_f]
                f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                yw_f = (y_f > 1).astype(np.int64)
                f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                _LOGGER.info(
                    "[%s] L2 fold=%d summary: AUC=%.4f NLL=%.4f (0 NaN/Inf)",
                    model_name,
                    fold_k,
                    f_auc,
                    f_nll,
                )

            l2_va_idx.append(va_idx_arr)
            l2_va_preds.append(va_avg)

        if splits_l2_true is not None and len(splits_l2_true) > 0:
            for fold_k, sp in enumerate(splits_l2_true):
                va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
                cached_l2t = _load_fold_ckpt("l2_true", fold_k, need_test=False)
                if cached_l2t is not None:
                    va_avg = cached_l2t[0]
                    _LOGGER.info("[%s] Resumed L2_true fold=%d from ckpt", model_name, fold_k)
                else:
                    va_seed_list_t: list[FoldPredictions] = []
                    for s_idx, run_seed in enumerate(l2_true_seeds):
                        t_f = time.perf_counter()
                        va_p, _ = _train_predict_session7_fold(
                            tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                            va_idx=va_idx_arr,
                            w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                            y_all=y_all,
                            ids_all=ids_all,
                            profile=profile,
                            model_cfg=active_model_cfg,
                            id_threshold=id_thresh,
                            inner_val_frac=inner_val_frac,
                            seed=int(run_seed) + 900 + fold_k * 10 + s_idx,
                            eval_test=False,
                            input_ids_tr=input_ids_tr,
                            attn_tr=attn_tr,
                            input_ids_te=input_ids_te,
                            attn_te=attn_te,
                            tokenizer=tokenizer,
                            rag_prefixes_tr=rag_prefixes_tr,
                            rag_prefixes_te=rag_prefixes_te,
                            rag_emb_tr=rag_emb_tr,
                            rag_emb_te=rag_emb_te,
                            venues_all=venues_all,
                            titles_all=titles_all,
                            concepts_all=concepts_all,
                            dup_groups=dup_groups_tr,
                            paper_texts_tr=paper_texts_tr,
                            paper_texts_te=paper_texts_te,
                            train_df=train_df,
                            deep_v3_tr=v3_tr_aligned_cache,
                            venues_tr=venues_tr_list,
                            venues_te=venues_te_list,
                            encoder_factory=encoder_factory,
                        )
                        _LOGGER.info(
                            "[%s] L2_true fold=%d seed=%d finished in %.2fs",
                            model_name,
                            fold_k,
                            run_seed,
                            time.perf_counter() - t_f,
                        )
                        va_seed_list_t.append(va_p)
                    va_avg = _average_seed_predictions(va_seed_list_t)
                    for arr in (va_avg.probs_blend, va_avg.logits_ce, va_avg.logits_ord):
                        if not np.all(np.isfinite(arr)):
                            raise ValueError(f"[{model_name}] Non-finite values in L2_true fold {fold_k} predictions.")
                    _save_fold_ckpt("l2_true", fold_k, va_avg, None)

                ge_f = ids_all[va_idx_arr] >= id_thresh
                if np.any(ge_f):
                    y_f = y_all[va_idx_arr[ge_f]]
                    p_f = va_avg.probs_blend[ge_f]
                    f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                    yw_f = (y_f > 1).astype(np.int64)
                    f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                    _LOGGER.info(
                        "[%s] L2_true fold=%d summary: AUC=%.4f NLL=%.4f (0 NaN/Inf)",
                        model_name,
                        fold_k,
                        f_auc,
                        f_nll,
                    )
                l2_true_va_idx.append(va_idx_arr)
                l2_true_va_preds.append(va_avg)

    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
        if use_cuda_model
        else 0.0
    )
    _LOGGER.info("[%s] Completed: peak_vram=%.2f MB, wall=%.2fs", model_name, peak_vram_mb, float(st["wall_seconds"]))

    res = aggregate_and_save_session7_encoder_result(
        name=model_name,
        family=family_name,
        formulation=f"{prompt_mode}_full2494_llrd_attn_mean_msd_multitask",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_preds=l1_va_preds,
        l1_test_preds=l1_te_preds,
        l2_val_idx=l2_va_idx,
        l2_val_preds=l2_va_preds,
        l2_true_val_idx=l2_true_va_idx if l2_true_va_idx else None,
        l2_true_val_preds=l2_true_va_preds if l2_true_va_preds else None,
        n_trials=n_trials,
        seed=base_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "backbone": effective_backbone,
            "configured_backbone": backbone_id,
            "trust_remote_code": bool(eff_trc),
            "prompt_mode": prompt_mode,
            "max_length": max_length,
            "unfrozen_layers": "all",
            "pooling": "attn_mean_concat",
            "multi_sample_dropouts": [float(p) for p in active_model_cfg["multi_sample_dropouts"]],
            "lr_encoder": float(model_cfg["lr_encoder"]),
            "effective_lr_encoder": float(effective_lr_encoder),
            "lr_head": float(active_model_cfg["lr_head"]),
            "llrd_decay": float(active_model_cfg["llrd_decay"]),
            "weight_decay": float(active_model_cfg["weight_decay"]),
            "pairwise_queue_size": int(active_model_cfg.get("pairwise_queue_size", 0)),
            "swa_top_k_checkpoints": int(active_model_cfg.get("swa_top_k_checkpoints", 1)),
            "batch_size": int(active_model_cfg["batch_size"]),
            "grad_accum_steps": int(active_model_cfg["grad_accum_steps"]),
            "epochs": int(active_model_cfg["epochs"]),
            "grad_checkpointing": bool(active_model_cfg["grad_checkpointing"]),
            "loss_weights": dict(active_model_cfg["loss_weights"]),
            "ce_ord_blend_alpha": float(active_model_cfg["ce_ord_blend_alpha"]),
            "l1_folds": len(splits_l1_use),
            "l1_seeds": l1_seeds,
            "l2_folds": len(splits_l2_use),
            "l2_seeds": l2_seeds,
            "device": profile.device,
            "precision_mode": prec_info["precision_mode"],
            "dtype": prec_info["precision_mode"],
            "peak_vram_mb": peak_vram_mb,
        },
        out_dir=save_dir,
    )
    if write_status_json:
        completed_payload = {
            "model": model_name,
            "status": "COMPLETED",
            "fold0_auc": fold0_auc_rec,
            "fold0_nll": fold0_nll_rec,
            "effective_lr_encoder": float(effective_lr_encoder),
            "backbone": effective_backbone,
            "configured_backbone": backbone_id,
            "peak_vram_mb": float(peak_vram_mb),
            "wall_seconds": float(st["wall_seconds"]),
            "l1_mean_298": float(res.metrics_l1.get("mean_298", 0.0)),
            "l1_auc": float(res.metrics_l1.get("binary_auc", 0.0)),
            "l2_mean_298": float(res.metrics_l2.get("mean_298", 0.0)),
            "l2_auc": float(res.metrics_l2.get("binary_auc", 0.0)),
            "l2_true_mean_298": float(res.metrics_l2.get("l2_true_mean_298", 0.0)),
            "l2_true_auc": float(res.metrics_l2.get("l2_true_binary_auc", 0.0)),
        }
        (save_dir / f"{model_name}_status.json").write_text(
            json.dumps(completed_payload, indent=2),
            encoding="utf-8",
        )
    return res


def train_or_load_session7_single_encoder(
    model_name: str,
    model_cfg: dict[str, Any],
    *,
    s7_cfg: dict[str, Any],
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    splits_l1: Sequence[FoldSplit] | None = None,
    splits_l2: Sequence[FoldSplit] | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
    tokenizer: Any | None = None,
    encoder_factory: Callable[[], nn.Module] | None = None,
) -> ModelResult:
    """Train or offline-load one Session 7 full-2494 multi-task encoder."""
    return _train_or_load_v3_single_encoder(
        model_name=model_name,
        model_cfg=model_cfg,
        session_cfg=s7_cfg,
        models_dir_key="models_s7_dir",
        family_name="finetuned_encoder_s7",
        monitor_prefix="session7_encoder",
        cfg=cfg,
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=deep_v3_tr,
        deep_v3_te=deep_v3_te,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        rag_emb_tr=rag_emb_tr,
        rag_emb_te=rag_emb_te,
        out_dir=out_dir,
        force_rebuild=force_rebuild,
        tokenizer=tokenizer,
        encoder_factory=encoder_factory,
    )


def train_or_load_session9_single_encoder(
    model_name: str,
    model_cfg: dict[str, Any],
    *,
    s9_cfg: dict[str, Any],
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    splits_l1: Sequence[FoldSplit] | None = None,
    splits_l2: Sequence[FoldSplit] | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
    tokenizer: Any | None = None,
    encoder_factory: Callable[[], nn.Module] | None = None,
) -> ModelResult:
    """Train or offline-load one Session 9 full-2494 SWA-Lite multi-task encoder."""
    return _train_or_load_v3_single_encoder(
        model_name=model_name,
        model_cfg=model_cfg,
        session_cfg=s9_cfg,
        models_dir_key="models_s9_dir",
        family_name="finetuned_encoder_s9",
        monitor_prefix="session9_encoder",
        cfg=cfg,
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=deep_v3_tr,
        deep_v3_te=deep_v3_te,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        rag_emb_tr=rag_emb_tr,
        rag_emb_te=rag_emb_te,
        out_dir=out_dir,
        force_rebuild=force_rebuild,
        tokenizer=tokenizer,
        encoder_factory=encoder_factory,
    )


def train_or_load_session10_single_encoder(
    model_name: str,
    model_cfg: dict[str, Any],
    *,
    s10_cfg: dict[str, Any],
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    splits_l1: Sequence[FoldSplit] | None = None,
    splits_l2: Sequence[FoldSplit] | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
    tokenizer: Any | None = None,
    encoder_factory: Callable[[], nn.Module] | None = None,
) -> ModelResult | None:
    """Train, offline-load, or gracefully Fold-0-abort one Session 10 multi-task encoder."""
    return _train_or_load_v3_single_encoder(
        model_name=model_name,
        model_cfg=model_cfg,
        session_cfg=s10_cfg,
        models_dir_key="models_s10_dir",
        family_name="finetuned_encoder_s10",
        monitor_prefix="session10_encoder",
        cfg=cfg,
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=deep_v3_tr,
        deep_v3_te=deep_v3_te,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        rag_emb_tr=rag_emb_tr,
        rag_emb_te=rag_emb_te,
        out_dir=out_dir,
        force_rebuild=force_rebuild,
        tokenizer=tokenizer,
        encoder_factory=encoder_factory,
        write_status_json=True,
    )


def train_or_load_session11_single_encoder(
    model_name: str,
    model_cfg: dict[str, Any],
    *,
    s11_cfg: dict[str, Any],
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    enr_tr: pd.DataFrame,
    enr_te: pd.DataFrame,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    splits_l1: Sequence[FoldSplit] | None = None,
    splits_l2: Sequence[FoldSplit] | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
    tokenizer: Any | None = None,
    encoder_factory: Callable[[], nn.Module] | None = None,
) -> ModelResult | None:
    """Train, offline-load, or gracefully Fold-0-abort one Session 11 multi-task encoder."""
    return _train_or_load_v3_single_encoder(
        model_name=model_name,
        model_cfg=model_cfg,
        session_cfg=s11_cfg,
        models_dir_key="models_s11_dir",
        family_name="finetuned_encoder_s11",
        monitor_prefix="session11_encoder",
        cfg=cfg,
        profile=profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=deep_v3_tr,
        deep_v3_te=deep_v3_te,
        splits_l1=splits_l1,
        splits_l2=splits_l2,
        rag_emb_tr=rag_emb_tr,
        rag_emb_te=rag_emb_te,
        out_dir=out_dir,
        force_rebuild=force_rebuild,
        tokenizer=tokenizer,
        encoder_factory=encoder_factory,
        write_status_json=True,
    )


def merge_two_seed_encoder_artifacts(
    *,
    base_dir: Path,
    base_name: str,
    seed2_dir: Path,
    seed2_name: str,
    out_dir: Path,
    out_name: str = "ft_bge_m3_long1024_v5_2seed",
    family: str = "finetuned_encoder_s10",
    weight_base: float = 0.50,
    weight_seed2: float = 0.50,
    train_df: pd.DataFrame | None = None,
    cfg: ProjectConfig | None = None,
    id_threshold: int = 713,
    n_trials: int = 1000,
    seed: int = 42,
    target_eval_n: int = 298,
) -> ModelResult:
    """Merge two single-seed encoder `.json/.npz` artifacts cleanly across L1/L2/2494/Test arrays."""
    base_dir = Path(base_dir)
    seed2_dir = Path(seed2_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    w_sum = float(weight_base) + float(weight_seed2)
    if w_sum <= 0.0:
        raise ValueError(f"Expected positive merge weights, got {weight_base}, {weight_seed2}.")
    w1 = float(weight_base) / w_sum
    w2 = float(weight_seed2) / w_sum

    if train_df is None:
        eff_cfg = cfg or load_config("configs/session10.yaml")
        s1_dir = Path(getattr(eff_cfg, "artifacts_dir", eff_cfg.project_root / "artifacts" / "session1"))
        tr_clean_p = s1_dir / "train_clean.parquet"
        if tr_clean_p.exists():
            train_df = pd.read_parquet(tr_clean_p)
        else:
            from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

            raw_tr, _, _ = load_raw_datasets(eff_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_threshold)

    base_res = load_model_result(base_name, base_dir)
    seed2_res = load_model_result(seed2_name, seed2_dir)
    base_ext = load_session7_encoder_extras(base_name, base_dir)
    seed2_ext = load_session7_encoder_extras(seed2_name, seed2_dir)

    def _merge_probs(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        p = w1 * np.asarray(p1, dtype=np.float64) + w2 * np.asarray(p2, dtype=np.float64)
        p = np.clip(p, 1e-6, None)
        p /= np.sum(p, axis=1, keepdims=True)
        return p

    def _merge_arr(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
        return w1 * np.asarray(a1, dtype=np.float64) + w2 * np.asarray(a2, dtype=np.float64)

    oof_probs_l1 = _merge_probs(base_res.oof_probs_l1, seed2_res.oof_probs_l1)
    test_probs_l1 = _merge_probs(base_res.test_probs_l1, seed2_res.test_probs_l1)
    oof_probs_l2 = _merge_probs(base_res.oof_probs_l2, seed2_res.oof_probs_l2)

    oof_p_l1, oof_mu_l1 = probs_to_p_worth_and_mu(oof_probs_l1)
    test_p_l1, test_mu_l1 = probs_to_p_worth_and_mu(test_probs_l1)
    oof_p_l2, oof_mu_l2 = probs_to_p_worth_and_mu(oof_probs_l2)

    oof_probs_all = _merge_probs(base_ext["oof_probs_all2494_l1"], seed2_ext["oof_probs_all2494_l1"])
    oof_p_all, oof_mu_all = probs_to_p_worth_and_mu(oof_probs_all)

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    ge713_mask = ids_all >= int(id_threshold)
    ids_ge = ids_all[ge713_mask]
    y_ge = y_all[ge713_mask]
    force_zero_ge = (
        (train_df["is_non_paper_header"].to_numpy()[ge713_mask] == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    if not np.allclose(oof_probs_all[ge713_mask], oof_probs_l1, atol=1e-12):
        raise AssertionError(f"[{out_name}] Merged full-2494 OOF mismatch against ge713 OOF probabilities.")

    metrics_l1 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=oof_probs_l1,
        p_worth=oof_p_l1,
        mu_gain=oof_mu_l1,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )
    metrics_l2 = evaluate_model_predictions(
        ids_ge=ids_ge,
        y_ge=y_ge,
        force_zero_ge=force_zero_ge,
        probs=oof_probs_l2,
        p_worth=oof_p_l2,
        mu_gain=oof_mu_l2,
        n_trials=n_trials,
        seed=seed,
        use_overrides=False,
        target_eval_n=target_eval_n,
    )

    extra_arrays: dict[str, np.ndarray] = {
        "oof_logits_l1": _probs_to_centered_logits(oof_probs_l1),
        "test_logits_l1": _probs_to_centered_logits(test_probs_l1),
        "oof_logits_l2": _probs_to_centered_logits(oof_probs_l2),
        "oof_logits_ce_l1": _merge_arr(base_ext["oof_logits_ce_l1"], seed2_ext["oof_logits_ce_l1"]),
        "oof_logits_ord_l1": _merge_arr(base_ext["oof_logits_ord_l1"], seed2_ext["oof_logits_ord_l1"]),
        "oof_probs_ce_l1": _merge_probs(base_ext["oof_probs_ce_l1"], seed2_ext["oof_probs_ce_l1"]),
        "oof_probs_ord_l1": _merge_probs(base_ext["oof_probs_ord_l1"], seed2_ext["oof_probs_ord_l1"]),
        "oof_mu_head_l1": _merge_arr(base_ext["oof_mu_head_l1"], seed2_ext["oof_mu_head_l1"]),
        "test_logits_ce_l1": _merge_arr(base_ext["test_logits_ce_l1"], seed2_ext["test_logits_ce_l1"]),
        "test_logits_ord_l1": _merge_arr(base_ext["test_logits_ord_l1"], seed2_ext["test_logits_ord_l1"]),
        "test_probs_ce_l1": _merge_probs(base_ext["test_probs_ce_l1"], seed2_ext["test_probs_ce_l1"]),
        "test_probs_ord_l1": _merge_probs(base_ext["test_probs_ord_l1"], seed2_ext["test_probs_ord_l1"]),
        "test_mu_head_l1": _merge_arr(base_ext["test_mu_head_l1"], seed2_ext["test_mu_head_l1"]),
        "oof_logits_ce_l2": _merge_arr(base_ext["oof_logits_ce_l2"], seed2_ext["oof_logits_ce_l2"]),
        "oof_logits_ord_l2": _merge_arr(base_ext["oof_logits_ord_l2"], seed2_ext["oof_logits_ord_l2"]),
        "oof_probs_ce_l2": _merge_probs(base_ext["oof_probs_ce_l2"], seed2_ext["oof_probs_ce_l2"]),
        "oof_probs_ord_l2": _merge_probs(base_ext["oof_probs_ord_l2"], seed2_ext["oof_probs_ord_l2"]),
        "oof_mu_head_l2": _merge_arr(base_ext["oof_mu_head_l2"], seed2_ext["oof_mu_head_l2"]),
        "oof_probs_all2494_l1": oof_probs_all,
        "oof_logits_all2494_l1": _probs_to_centered_logits(oof_probs_all),
        "oof_logits_ce_all2494_l1": _merge_arr(
            base_ext["oof_logits_ce_all2494_l1"], seed2_ext["oof_logits_ce_all2494_l1"]
        ),
        "oof_logits_ord_all2494_l1": _merge_arr(
            base_ext["oof_logits_ord_all2494_l1"], seed2_ext["oof_logits_ord_all2494_l1"]
        ),
        "oof_probs_ce_all2494_l1": _merge_probs(
            base_ext["oof_probs_ce_all2494_l1"], seed2_ext["oof_probs_ce_all2494_l1"]
        ),
        "oof_probs_ord_all2494_l1": _merge_probs(
            base_ext["oof_probs_ord_all2494_l1"], seed2_ext["oof_probs_ord_all2494_l1"]
        ),
        "oof_mu_head_all2494_l1": _merge_arr(
            base_ext["oof_mu_head_all2494_l1"], seed2_ext["oof_mu_head_all2494_l1"]
        ),
        "oof_p_worth_all2494_l1": oof_p_all,
        "oof_mu_gain_all2494_l1": oof_mu_all,
    }
    for key, arr in extra_arrays.items():
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"[{out_name}] Non-finite values in merged array '{key}'.")

    merged_params = dict(seed2_res.params)
    merged_params.update(
        {
            "merged_from": [
                {"dir": str(base_dir), "name": base_name, "weight": w1},
                {"dir": str(seed2_dir), "name": seed2_name, "weight": w2},
            ],
            "l1_seeds": list(base_res.params.get("l1_seeds", [])) + list(seed2_res.params.get("l1_seeds", [])),
            "l2_seeds": list(base_res.params.get("l2_seeds", [])) + list(seed2_res.params.get("l2_seeds", [])),
            "extra_stage2_keys": list(_EXTRA_STAGE2_ARRAY_KEYS),
            "extra_s7_keys": list(_EXTRA_S7_ARRAY_KEYS),
        }
    )

    res = ModelResult(
        name=out_name,
        family=family,
        formulation=f"{seed2_res.formulation}_2seed_merge",
        oof_probs_l1=oof_probs_l1,
        oof_p_worth_l1=oof_p_l1,
        oof_mu_gain_l1=oof_mu_l1,
        test_probs_l1=test_probs_l1,
        test_p_worth_l1=test_p_l1,
        test_mu_gain_l1=test_mu_l1,
        oof_probs_l2=oof_probs_l2,
        oof_p_worth_l2=oof_p_l2,
        oof_mu_gain_l2=oof_mu_l2,
        metrics_l1=metrics_l1,
        metrics_l2=metrics_l2,
        wall_seconds=float(base_res.wall_seconds) + float(seed2_res.wall_seconds),
        peak_rss_mb=max(float(base_res.peak_rss_mb), float(seed2_res.peak_rss_mb)),
        params=merged_params,
    )
    save_session5_encoder_result(res, out_dir, extra_arrays=extra_arrays)

    status_payload = {
        "model": out_name,
        "status": "COMPLETED",
        "backbone": merged_params.get("backbone", "BAAI/bge-m3"),
        "merged_from": [base_name, seed2_name],
        "weights": [w1, w2],
        "l1_mean_298": float(metrics_l1.get("mean_298", 0.0)),
        "l1_auc": float(metrics_l1.get("binary_auc", 0.0)),
        "l2_mean_298": float(metrics_l2.get("mean_298", 0.0)),
        "l2_auc": float(metrics_l2.get("binary_auc", 0.0)),
    }
    (out_dir / f"{out_name}_status.json").write_text(
        json.dumps(status_payload, indent=2),
        encoding="utf-8",
    )
    _LOGGER.info(
        "[%s] Merged %s (w=%.2f) + %s (w=%.2f): L1 mean_298=%.4f AUC=%.4f | L2 mean_298=%.4f AUC=%.4f",
        out_name,
        base_name,
        w1,
        seed2_name,
        w2,
        float(metrics_l1.get("mean_298", 0.0)),
        float(metrics_l1.get("binary_auc", 0.0)),
        float(metrics_l2.get("mean_298", 0.0)),
        float(metrics_l2.get("binary_auc", 0.0)),
    )
    return res


def _resolve_session7_datasets(
    cfg: ProjectConfig,
    s7_cfg: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load Session 1 clean DataFrames, DOI forensics, v2 enrichment, and v3 deep enrichment."""
    from src.features.doi_forensics import build_doi_forensic_features
    from src.features.scientific_embeddings import _align_enrichment_split
    from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

    s1_dir = Path(getattr(cfg, "artifacts_dir", cfg.project_root / "artifacts" / "session1"))
    id_thresh = int(s7_cfg["id_threshold"])

    if train_df is None:
        p_tr = s1_dir / "train_clean.parquet"
        if p_tr.exists():
            train_df = pd.read_parquet(p_tr)
        else:
            raw_tr, _, _ = load_raw_datasets(cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    if test_df is None:
        p_te = s1_dir / "test_clean.parquet"
        if p_te.exists():
            test_df = pd.read_parquet(p_te)
        else:
            _, raw_te, _ = load_raw_datasets(cfg)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    if doi_train_df is None or doi_test_df is None:
        p_dtr = s1_dir / "doi_forensics_train.parquet"
        p_dte = s1_dir / "doi_forensics_test.parquet"
        if p_dtr.exists() and p_dte.exists():
            doi_train_df = pd.read_parquet(p_dtr) if doi_train_df is None else doi_train_df
            doi_test_df = pd.read_parquet(p_dte) if doi_test_df is None else doi_test_df
        else:
            d_tr, d_te = build_doi_forensic_features(train_df, test_df, cfg)
            doi_train_df = d_tr if doi_train_df is None else doi_train_df
            doi_test_df = d_te if doi_test_df is None else doi_test_df

    if enrichment_df is None:
        enr_path = Path(s7_cfg["external_enrichment_path"])
        if not enr_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found at {enr_path}")
        enrichment_df = pd.read_parquet(enr_path)

    if deep_v3_df is None:
        v3_path = Path(s7_cfg["deep_enrichment_v3_path"])
        if not v3_path.exists():
            raise FileNotFoundError(f"Deep scholarly v3 parquet not found at {v3_path}")
        deep_v3_df = pd.read_parquet(v3_path)

    enr_tr, enr_te = _align_enrichment_split(train_df, test_df, enrichment_df)
    v3_tr = _align_v3_split(train_df, deep_v3_df, "train")
    v3_te = _align_v3_split(test_df, deep_v3_df, "test")
    return train_df, test_df, doi_train_df, doi_test_df, enr_tr, enr_te, v3_tr, v3_te


def _train_or_load_v3_all_encoders(
    *,
    default_config_rel: str,
    loader_fn: Callable[..., dict[str, Any]],
    models_dir_key: str,
    family_name: str,
    monitor_prefix: str,
    session_label: str,
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
    allow_graceful_abort: bool = False,
    write_status_json: bool = False,
) -> list[ModelResult]:
    """Shared orchestrator for Session 7, Session 9, and Session 10 full-2494 multi-task encoders."""
    eff_cfg = cfg or load_config(config_path or default_config_rel)
    active_profile = profile or detect_hardware_profile()
    session_cfg = loader_fn(cfg=eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(session_cfg[models_dir_key])
    save_dir.mkdir(parents=True, exist_ok=True)

    model_specs = dict(session_cfg["models"])
    selected_names = (
        [str(m) for m in models_to_run] if models_to_run is not None else list(model_specs.keys())
    )
    unknown = [m for m in selected_names if m not in model_specs]
    if unknown:
        raise KeyError(f"Unknown {session_label} encoder model(s): {unknown}. Available: {list(model_specs)}")

    def _has_cache(name: str) -> bool:
        return (save_dir / f"{name}.json").exists() and (save_dir / f"{name}.npz").exists()

    def _is_aborted_status(name: str) -> bool:
        if not allow_graceful_abort:
            return False
        sp_path = save_dir / f"{name}_status.json"
        if not sp_path.exists():
            return False
        try:
            payload = json.loads(sp_path.read_text(encoding="utf-8"))
            return str(payload.get("status", "")) == "ABORTED_FOLD0_GUARD"
        except Exception:
            return False

    if (
        (not force_rebuild)
        and (not active_profile.use_gpu)
        and all(_has_cache(m) or _is_aborted_status(m) for m in selected_names)
    ):
        _LOGGER.info(
            "Offline CPU profile: loading cached %s encoders from %s",
            session_label,
            save_dir,
        )
        return [load_model_result(name, save_dir) for name in selected_names if _has_cache(name)]

    tr_df, te_df, d_tr, d_te, enr_tr, enr_te, v3_tr, v3_te = _resolve_session7_datasets(
        eff_cfg,
        session_cfg,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
    )

    splits_l1 = build_joint_2494_l1_splits(
        tr_df,
        n_splits=int(session_cfg["n_splits"]),
        seed=int(session_cfg["seed"]),
        w_lt713=float(session_cfg["w_lt713"]),
        dup_weight=float(session_cfg["dup_weight"]),
        id_threshold=int(session_cfg["id_threshold"]),
    )

    results: list[ModelResult] = []
    for name in selected_names:
        if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu):
            if _has_cache(name):
                _LOGGER.info("Loading cached %s encoder %s from %s", session_label, name, save_dir)
                results.append(load_model_result(name, save_dir))
                continue
            if _is_aborted_status(name):
                _LOGGER.info("Skipping previously Fold-0-aborted %s encoder %s", session_label, name)
                continue

        res = _train_or_load_v3_single_encoder(
            model_name=name,
            model_cfg=model_specs[name],
            session_cfg=session_cfg,
            models_dir_key=models_dir_key,
            family_name=family_name,
            monitor_prefix=monitor_prefix,
            cfg=eff_cfg,
            profile=active_profile,
            train_df=tr_df,
            test_df=te_df,
            doi_train_df=d_tr,
            doi_test_df=d_te,
            enr_tr=enr_tr,
            enr_te=enr_te,
            deep_v3_tr=v3_tr,
            deep_v3_te=v3_te,
            splits_l1=splits_l1,
            out_dir=save_dir,
            force_rebuild=force_rebuild,
            write_status_json=write_status_json,
        )
        if res is not None:
            results.append(res)
        elif not allow_graceful_abort:
            raise RuntimeError(f"[{name}] Returned None unexpectedly.")
    return results


def train_or_load_session7_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train or offline-load all Session 7 full-2494 multi-task encoders from configs/session7.yaml."""
    return _train_or_load_v3_all_encoders(
        default_config_rel="configs/session7.yaml",
        loader_fn=load_session7_encoder_config,
        models_dir_key="models_s7_dir",
        family_name="finetuned_encoder_s7",
        monitor_prefix="session7_encoder",
        session_label="Session 7",
        cfg=cfg,
        profile=profile,
        config_path=config_path,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
        out_dir=out_dir,
        models_to_run=models_to_run,
        force_rebuild=force_rebuild,
        skip_existing_on_gpu=skip_existing_on_gpu,
    )


def train_or_load_session9_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train or offline-load all Session 9 full-2494 SWA-Lite multi-task encoders from configs/session9.yaml."""
    return _train_or_load_v3_all_encoders(
        default_config_rel="configs/session9.yaml",
        loader_fn=load_session9_encoder_config,
        models_dir_key="models_s9_dir",
        family_name="finetuned_encoder_s9",
        monitor_prefix="session9_encoder",
        session_label="Session 9",
        cfg=cfg,
        profile=profile,
        config_path=config_path,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
        out_dir=out_dir,
        models_to_run=models_to_run,
        force_rebuild=force_rebuild,
        skip_existing_on_gpu=skip_existing_on_gpu,
    )


def _train_or_load_v3_all_with_merge(
    *,
    default_config_rel: str,
    loader_fn: Callable[..., dict[str, Any]],
    models_dir_key: str,
    family_name: str,
    monitor_prefix: str,
    session_label: str,
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train/offline-load session encoders and optionally run configured `merge_2seed_spec`."""
    eff_cfg = cfg or load_config(config_path or default_config_rel)
    active_profile = profile or detect_hardware_profile()
    session_cfg = loader_fn(cfg=eff_cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(session_cfg[models_dir_key])
    merge_spec = session_cfg.get("merge_2seed_spec")

    sub_models_to_run: Sequence[str] | None = models_to_run
    merge_only_requested = False
    if models_to_run is not None and merge_spec is not None:
        out_name = str(merge_spec["out_name"])
        filtered = [str(m) for m in models_to_run if str(m) != out_name]
        if len(filtered) != len(list(models_to_run)):
            sub_models_to_run = filtered
            merge_only_requested = len(filtered) == 0

    results: list[ModelResult] = []
    if not merge_only_requested:
        results = _train_or_load_v3_all_encoders(
            default_config_rel=default_config_rel,
            loader_fn=loader_fn,
            models_dir_key=models_dir_key,
            family_name=family_name,
            monitor_prefix=monitor_prefix,
            session_label=session_label,
            cfg=eff_cfg,
            profile=active_profile,
            config_path=config_path,
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
            enrichment_df=enrichment_df,
            deep_v3_df=deep_v3_df,
            out_dir=save_dir,
            models_to_run=sub_models_to_run,
            force_rebuild=force_rebuild,
            skip_existing_on_gpu=skip_existing_on_gpu,
            allow_graceful_abort=True,
            write_status_json=True,
        )

    if merge_spec is not None:
        out_name = str(merge_spec["out_name"])
        base_dir = Path(merge_spec["base_dir"])
        base_name = str(merge_spec["base_name"])
        seed2_dir = Path(merge_spec["seed2_dir"]) if out_dir is None else save_dir
        seed2_name = str(merge_spec["seed2_name"])

        should_merge = (
            models_to_run is None
            or out_name in set(str(m) for m in models_to_run)
            or seed2_name in set(str(m) for m in models_to_run)
        )
        base_exists = (base_dir / f"{base_name}.json").exists() and (base_dir / f"{base_name}.npz").exists()
        seed2_exists = (seed2_dir / f"{seed2_name}.json").exists() and (seed2_dir / f"{seed2_name}.npz").exists()
        out_cached = (save_dir / f"{out_name}.json").exists() and (save_dir / f"{out_name}.npz").exists()

        if should_merge:
            if base_exists and seed2_exists:
                if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu) and out_cached:
                    _LOGGER.info("Loading cached merged encoder %s from %s", out_name, save_dir)
                    results.append(load_model_result(out_name, save_dir))
                else:
                    merged_res = merge_two_seed_encoder_artifacts(
                        base_dir=base_dir,
                        base_name=base_name,
                        seed2_dir=seed2_dir,
                        seed2_name=seed2_name,
                        out_dir=save_dir,
                        out_name=out_name,
                        family=family_name,
                        weight_base=float(merge_spec["weight_base"]),
                        weight_seed2=float(merge_spec["weight_seed2"]),
                        train_df=train_df,
                        cfg=eff_cfg,
                        id_threshold=int(session_cfg["id_threshold"]),
                        n_trials=int(session_cfg["n_sim_trials"]),
                        seed=int(session_cfg["seed"]),
                        target_eval_n=int(session_cfg["target_eval_n"]),
                    )
                    results.append(merged_res)
            else:
                _LOGGER.info(
                    "[%s] Skipping merge %s <- %s + %s (base_exists=%s, seed2_exists=%s).",
                    session_label,
                    out_name,
                    base_name,
                    seed2_name,
                    base_exists,
                    seed2_exists,
                )
    return results


def train_or_load_session10_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train or offline-load all Session 10 encoders + run 2-seed BGE-M3 merge per merge_2seed_spec."""
    return _train_or_load_v3_all_with_merge(
        default_config_rel="configs/session10.yaml",
        loader_fn=load_session10_encoder_config,
        models_dir_key="models_s10_dir",
        family_name="finetuned_encoder_s10",
        monitor_prefix="session10_encoder",
        session_label="Session 10",
        cfg=cfg,
        profile=profile,
        config_path=config_path,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
        out_dir=out_dir,
        models_to_run=models_to_run,
        force_rebuild=force_rebuild,
        skip_existing_on_gpu=skip_existing_on_gpu,
    )


def train_or_load_session11_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train or offline-load all Session 11 encoders + run configured merge_2seed_spec."""
    return _train_or_load_v3_all_with_merge(
        default_config_rel="configs/session11.yaml",
        loader_fn=load_session11_encoder_config,
        models_dir_key="models_s11_dir",
        family_name="finetuned_encoder_s11",
        monitor_prefix="session11_encoder",
        session_label="Session 11",
        cfg=cfg,
        profile=profile,
        config_path=config_path,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
        out_dir=out_dir,
        models_to_run=models_to_run,
        force_rebuild=force_rebuild,
        skip_existing_on_gpu=skip_existing_on_gpu,
    )


def _build_l2_true_splits_for_encoders(
    train_df: pd.DataFrame,
    session_cfg: dict[str, Any],
) -> list[FoldSplit]:
    """Build exact 5-fold L2_true_author_group splits aligned with DM v8/v9/v10 caches."""
    root = Path(session_cfg["project_root"])
    w_lt713 = float(session_cfg["w_lt713"])
    dup_weight = float(session_cfg["dup_weight"])
    id_thresh = int(session_cfg["id_threshold"])
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)

    cand_npzs = [
        root / "artifacts/session17_dm/dm_v10_features_l2_true.npz",
        root / "artifacts/session16_dm/dm_v9_features_l2_true.npz",
        root / "artifacts/session15_dm/dm_v8_features_l2_true.npz",
    ]
    npz_p = next((p for p in cand_npzs if p.exists()), None)
    raw_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if npz_p is not None:
        with np.load(npz_p, allow_pickle=True) as z:
            n_f = int(np.asarray(z["n_folds"]).ravel()[0])
            for fi in range(n_f):
                raw_pairs.append(
                    (z[f"train_idx_{fi}"].astype(np.int64), z[f"val_idx_{fi}"].astype(np.int64))
                )
    else:
        from src.optimization.cv_splitter import build_true_author_group_splits

        raw_sp = build_true_author_group_splits(
            train_df,
            n_splits=int(session_cfg.get("n_splits", 5)),
            seed=int(session_cfg["seed"]),
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )
        raw_pairs = [(np.asarray(sp.train_idx, dtype=np.int64), np.asarray(sp.val_idx, dtype=np.int64)) for sp in raw_sp]

    splits_out: list[FoldSplit] = []
    for fi, (tr_i, va_i) in enumerate(raw_pairs):
        w = np.where(ids_all[tr_i] >= id_thresh, 1.0, w_lt713).astype(np.float32)
        if dup_weight < 1.0:
            seen_g: dict[int, int] = {}
            for pos, r_idx in enumerate(tr_i.tolist()):
                gid = int(dup_groups[r_idx])
                cnt = seen_g.get(gid, 0)
                if cnt > 0:
                    w[pos] *= np.float32(dup_weight)
                seen_g[gid] = cnt + 1
        splits_out.append(
            FoldSplit(
                repeat_idx=0,
                fold_idx=fi,
                train_idx=tr_i,
                val_idx=va_i,
                train_weights=w,
            )
        )
    return splits_out


def train_or_load_session17_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    deep_v4_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train or offline-load Session 17 rich_v4 non-LLM encoders across L1, L2_legacy, and L2_true."""
    from scipy.stats import spearmanr

    eff_cfg = cfg or load_config(config_path or "configs/session17_dm.yaml")
    active_profile = profile or detect_hardware_profile()
    session_cfg = load_session17_encoder_config(cfg=eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(session_cfg["models_s17_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    art17_dir = Path(session_cfg["artifacts_s17_dir"])
    art17_dir.mkdir(parents=True, exist_ok=True)

    model_specs = dict(session_cfg["models"])
    selected_names = (
        [str(m) for m in models_to_run] if models_to_run is not None else list(model_specs.keys())
    )
    unknown = [m for m in selected_names if m not in model_specs]
    if unknown:
        raise KeyError(f"Unknown Session 17 encoder model(s): {unknown}. Available: {list(model_specs)}")

    def _has_cache(name: str) -> bool:
        return (
            (save_dir / f"{name}.json").exists()
            and (save_dir / f"{name}.npz").exists()
            and (save_dir / f"{name}_l2_true.npz").exists()
        )

    if (not force_rebuild) and (not active_profile.use_gpu) and all(_has_cache(m) for m in selected_names):
        _LOGGER.info("Offline CPU profile: loading cached Session 17 rich_v4 encoders from %s", save_dir)
        return [load_model_result(name, save_dir) for name in selected_names]

    tr_df, te_df, d_tr, d_te, enr_tr, enr_te, v3_tr, v3_te = _resolve_session7_datasets(
        eff_cfg,
        session_cfg,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
    )
    if deep_v4_df is None:
        v4_path = Path(session_cfg["deep_enrichment_v4_path"])
        if not v4_path.exists():
            raise FileNotFoundError(f"Deep scholarly v4 parquet not found at {v4_path}")
        deep_v4_df = pd.read_parquet(v4_path)
    v4_tr = _align_v3_split(tr_df, deep_v4_df, "train")
    v4_te = _align_v3_split(te_df, deep_v4_df, "test")

    splits_l1 = build_joint_2494_l1_splits(
        tr_df,
        n_splits=int(session_cfg["n_splits"]),
        seed=int(session_cfg["seed"]),
        w_lt713=float(session_cfg["w_lt713"]),
        dup_weight=float(session_cfg["dup_weight"]),
        id_threshold=int(session_cfg["id_threshold"]),
    )
    splits_l2_true = _build_l2_true_splits_for_encoders(tr_df, session_cfg)

    results: list[ModelResult] = []
    for name in selected_names:
        if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu) and _has_cache(name):
            _LOGGER.info("Loading cached Session 17 encoder %s from %s", name, save_dir)
            results.append(load_model_result(name, save_dir))
            continue

        res = _train_or_load_v3_single_encoder(
            model_name=name,
            model_cfg=model_specs[name],
            session_cfg=session_cfg,
            models_dir_key="models_s17_dir",
            family_name="finetuned_encoder_s17_rich_v4",
            monitor_prefix="session17_encoder",
            cfg=eff_cfg,
            profile=active_profile,
            train_df=tr_df,
            test_df=te_df,
            doi_train_df=d_tr,
            doi_test_df=d_te,
            enr_tr=enr_tr,
            enr_te=enr_te,
            deep_v3_tr=v3_tr,
            deep_v3_te=v3_te,
            deep_v4_tr=v4_tr,
            deep_v4_te=v4_te,
            splits_l1=splits_l1,
            splits_l2_true=splits_l2_true,
            out_dir=save_dir,
            force_rebuild=force_rebuild,
            write_status_json=True,
            enable_fold_resume=True,
        )
        if res is not None:
            results.append(res)

    # Write WP2 audit comparing rich_v4 vs old S7/S9/S10/S11 encoders + Spearman orthogonality
    root = Path(session_cfg["project_root"])
    ref_candidates = [
        ("ft_bge_large_v3", root / "artifacts/session7/models"),
        ("ft_bge_large_v5_compact_swa", root / "artifacts/session10/models"),
        ("ft_cross_encoder_persona_bge_v5", root / "artifacts/session10/models"),
        ("ft_ce_pair_persona_bgem3_v6_3seed", root / "artifacts/session11/models"),
    ]
    ref_loaded: dict[str, ModelResult] = {}
    for rn, rd in ref_candidates:
        if (rd / f"{rn}.json").exists() and (rd / f"{rn}.npz").exists():
            ref_loaded[rn] = load_model_result(rn, rd)

    audit_rows: list[dict[str, Any]] = []
    for res in results:
        sp_map: dict[str, float] = {}
        for rn, rref in ref_loaded.items():
            rho = float(spearmanr(res.oof_mu_gain_l1, rref.oof_mu_gain_l1).statistic)
            sp_map[rn] = round(rho, 5)
        audit_rows.append(
            {
                "model": res.name,
                "backbone": res.params.get("backbone"),
                "prompt_mode": res.params.get("prompt_mode"),
                "max_length": res.params.get("max_length"),
                "l1_mean_298": round(float(res.metrics_l1.get("mean_298", 0.0)), 5),
                "l1_p10_298": round(float(res.metrics_l1.get("p10_298", 0.0)), 5),
                "l1_auc": round(float(res.metrics_l1.get("binary_auc", 0.0)), 5),
                "l1_cal_ll": round(float(res.metrics_l1.get("logloss_cal", 0.0)), 5),
                "l2_legacy_mean_298": round(float(res.metrics_l2.get("mean_298", 0.0)), 5),
                "l2_legacy_auc": round(float(res.metrics_l2.get("binary_auc", 0.0)), 5),
                "l2_true_mean_298": round(float(res.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                "l2_true_auc": round(float(res.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
                "l2_true_cal_ll": round(float(res.metrics_l2.get("l2_true_logloss_cal", 0.0)), 5),
                "wall_seconds": round(float(res.wall_seconds), 2),
                "peak_vram_mb": float(res.params.get("peak_vram_mb", 0.0)),
                "spearman_vs_old_encoders": sp_map,
            }
        )
    ref_rows = [
        {
            "model": rn,
            "l1_mean_298": round(float(r.metrics_l1.get("mean_298", 0.0)), 5),
            "l1_auc": round(float(r.metrics_l1.get("binary_auc", 0.0)), 5),
            "l1_cal_ll": round(float(r.metrics_l1.get("logloss_cal", 0.0)), 5),
            "l2_legacy_mean_298": round(float(r.metrics_l2.get("mean_298", 0.0)), 5),
            "l2_legacy_auc": round(float(r.metrics_l2.get("binary_auc", 0.0)), 5),
        }
        for rn, r in ref_loaded.items()
    ]
    (art17_dir / "wp2_rich_v4_encoders_audit.json").write_text(
        json.dumps({"session17_rich_v4_encoders": audit_rows, "reference_old_encoders": ref_rows}, indent=2),
        encoding="utf-8",
    )
    return results


def train_or_load_session18_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    deep_v4_df: pd.DataFrame | None = None,
    deep_v5_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train seeds [1042, 2042] of BGE-Reranker-v2-M3 on rich_v4_s18 and merge with S17 seed=42 into 3-seed."""
    from scipy.stats import spearmanr

    eff_cfg = cfg or load_config(config_path or "configs/session18_dm.yaml")
    active_profile = profile or detect_hardware_profile()
    session_cfg = load_session18_encoder_config(cfg=eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(session_cfg["models_s18_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    art18_dir = Path(session_cfg["artifacts_s18_dir"])
    art18_dir.mkdir(parents=True, exist_ok=True)
    root = Path(session_cfg["project_root"])

    model_specs = dict(session_cfg["models"])
    selected_names = (
        [str(m) for m in models_to_run] if models_to_run is not None else list(model_specs.keys())
    )

    def _has_cache(name: str) -> bool:
        return (
            (save_dir / f"{name}.json").exists()
            and (save_dir / f"{name}.npz").exists()
            and (save_dir / f"{name}_l2_true.npz").exists()
        )

    if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu) and all(_has_cache(m) for m in selected_names):
        _LOGGER.info("Loading cached Session 18 3-seed encoder(s) from %s", save_dir)
        return [load_model_result(name, save_dir) for name in selected_names]

    tr_df, te_df, d_tr, d_te, enr_tr, enr_te, v3_tr, v3_te = _resolve_session7_datasets(
        eff_cfg,
        session_cfg,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
    )
    if deep_v4_df is None:
        deep_v4_df = pd.read_parquet(session_cfg["deep_enrichment_v4_path"])
    if deep_v5_df is None:
        deep_v5_df = pd.read_parquet(session_cfg["deep_enrichment_v5_path"])
    v4_tr = _align_v3_split(tr_df, deep_v4_df, "train")
    v4_te = _align_v3_split(te_df, deep_v4_df, "test")
    v5_tr = _align_v3_split(tr_df, deep_v5_df, "train")
    v5_te = _align_v3_split(te_df, deep_v5_df, "test")

    splits_l1 = build_joint_2494_l1_splits(
        tr_df,
        n_splits=int(session_cfg["n_splits"]),
        seed=int(session_cfg["seed"]),
        w_lt713=float(session_cfg["w_lt713"]),
        dup_weight=float(session_cfg["dup_weight"]),
        id_threshold=int(session_cfg["id_threshold"]),
    )
    splits_l2_true = _build_l2_true_splits_for_encoders(tr_df, session_cfg)

    ids_all = tr_df["id"].to_numpy(dtype=np.int64)
    y_all = tr_df["Label"].to_numpy(dtype=np.int64)
    id_thresh = int(session_cfg["id_threshold"])
    ge_mask = ids_all >= id_thresh
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    fzm_ge = (
        (tr_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in tr_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    results: list[ModelResult] = []
    audit_seed_rows: list[dict[str, Any]] = []
    for name in selected_names:
        if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu) and _has_cache(name):
            results.append(load_model_result(name, save_dir))
            continue

        spec = dict(model_specs[name])
        s42_name = str(spec.get("reuse_seed42_model_name", "ft_ce_pair_persona_bgem3_v10_v4"))
        s42_dir_raw = Path(str(spec.get("reuse_seed42_dir", "artifacts/session17_dm/models")))
        s42_dir = s42_dir_raw if s42_dir_raw.is_absolute() else (root / s42_dir_raw)
        extra_seeds = [int(s) for s in spec.get("extra_seeds", [1042, 2042])]

        # 1. Load existing seed=42 (L1, L1_all2494, Test, L2_legacy, L2_true)
        res_s42 = load_model_result(s42_name, s42_dir)
        z_s42 = np.load(s42_dir / f"{s42_name}.npz")
        z_s42_l2t = np.load(s42_dir / f"{s42_name}_l2_true.npz")
        seed_records: list[dict[str, Any]] = [
            {
                "seed": 42,
                "name": s42_name,
                "oof_l1": res_s42.oof_probs_l1.astype(np.float64),
                "oof_all2494": z_s42["oof_probs_all2494_l1"].astype(np.float64),
                "test_l1": res_s42.test_probs_l1.astype(np.float64),
                "oof_l2": res_s42.oof_probs_l2.astype(np.float64),
                "oof_l2t": z_s42_l2t["oof_probs_l2_true"].astype(np.float64),
                "wall_seconds": float(res_s42.wall_seconds),
                "peak_vram_mb": float((res_s42.params or {}).get("peak_vram_mb", 0.0)),
                "res": res_s42,
            }
        ]
        audit_seed_rows.append(
            {
                "seed": 42,
                "model": s42_name,
                "l1_mean_298": round(float(res_s42.metrics_l1.get("mean_298", 0.0)), 5),
                "l1_auc": round(float(res_s42.metrics_l1.get("binary_auc", 0.0)), 5),
                "l1_cal_ll": round(float(res_s42.metrics_l1.get("logloss_cal", 0.0)), 5),
                "l2_leg_mean_298": round(float(res_s42.metrics_l2.get("mean_298", 0.0)), 5),
                "l2_true_mean_298": round(float(res_s42.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                "l2_true_auc": round(float(res_s42.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
            }
        )

        # 2. Train each extra seed independently with per-fold checkpoint resume
        total_wall_new = 0.0
        max_vram = seed_records[0]["peak_vram_mb"]
        for sd in extra_seeds:
            sd_name = f"{name}_seed{sd}"
            sd_spec = dict(spec)
            sd_spec["l1_seeds"] = [sd]
            sd_spec["l2_seeds"] = [sd]
            sd_spec["l2_true_seeds"] = [sd]
            if (not force_rebuild) and _has_cache(sd_name):
                _LOGGER.info("Reusing already-trained Session 18 seed model %s", sd_name)
                r_sd = load_model_result(sd_name, save_dir)
            else:
                r_sd = _train_or_load_v3_single_encoder(
                    model_name=sd_name,
                    model_cfg=sd_spec,
                    session_cfg=session_cfg,
                    models_dir_key="models_s18_dir",
                    family_name="finetuned_encoder_s18_rich_v4",
                    monitor_prefix=f"session18_encoder_s{sd}",
                    cfg=eff_cfg,
                    profile=active_profile,
                    train_df=tr_df,
                    test_df=te_df,
                    doi_train_df=d_tr,
                    doi_test_df=d_te,
                    enr_tr=enr_tr,
                    enr_te=enr_te,
                    deep_v3_tr=v3_tr,
                    deep_v3_te=v3_te,
                    deep_v4_tr=v4_tr,
                    deep_v4_te=v4_te,
                    deep_v5_tr=v5_tr,
                    deep_v5_te=v5_te,
                    splits_l1=splits_l1,
                    splits_l2_true=splits_l2_true,
                    out_dir=save_dir,
                    force_rebuild=force_rebuild,
                    write_status_json=True,
                    enable_fold_resume=True,
                )
                if r_sd is None:
                    raise RuntimeError(f"Session 18 seed model {sd_name} aborted by Fold-0 guard.")
            z_sd = np.load(save_dir / f"{sd_name}.npz")
            z_sd_l2t = np.load(save_dir / f"{sd_name}_l2_true.npz")
            total_wall_new += float(r_sd.wall_seconds)
            max_vram = max(max_vram, float((r_sd.params or {}).get("peak_vram_mb", 0.0)))
            seed_records.append(
                {
                    "seed": sd,
                    "name": sd_name,
                    "oof_l1": r_sd.oof_probs_l1.astype(np.float64),
                    "oof_all2494": z_sd["oof_probs_all2494_l1"].astype(np.float64),
                    "test_l1": r_sd.test_probs_l1.astype(np.float64),
                    "oof_l2": r_sd.oof_probs_l2.astype(np.float64),
                    "oof_l2t": z_sd_l2t["oof_probs_l2_true"].astype(np.float64),
                    "wall_seconds": float(r_sd.wall_seconds),
                    "peak_vram_mb": float((r_sd.params or {}).get("peak_vram_mb", 0.0)),
                    "res": r_sd,
                }
            )
            audit_seed_rows.append(
                {
                    "seed": sd,
                    "model": sd_name,
                    "l1_mean_298": round(float(r_sd.metrics_l1.get("mean_298", 0.0)), 5),
                    "l1_auc": round(float(r_sd.metrics_l1.get("binary_auc", 0.0)), 5),
                    "l1_cal_ll": round(float(r_sd.metrics_l1.get("logloss_cal", 0.0)), 5),
                    "l2_leg_mean_298": round(float(r_sd.metrics_l2.get("mean_298", 0.0)), 5),
                    "l2_true_mean_298": round(float(r_sd.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                    "l2_true_auc": round(float(r_sd.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
                }
            )

        # 3. Equal 3-seed probability average across L1, L1_all2494, Test, L2_legacy, L2_true
        def _avg_probs(key: str) -> np.ndarray:
            arr = np.mean([r[key] for r in seed_records], axis=0)
            arr = np.clip(arr, 1e-6, 1.0)
            arr /= arr.sum(axis=1, keepdims=True)
            return arr

        p_l1 = _avg_probs("oof_l1")
        p_all = _avg_probs("oof_all2494")
        p_te = _avg_probs("test_l1")
        p_l2 = _avg_probs("oof_l2")
        p_l2t = _avg_probs("oof_l2t")

        oof_p_l1, oof_mu_l1 = probs_to_p_worth_and_mu(p_l1)
        oof_p_all, oof_mu_all = probs_to_p_worth_and_mu(p_all)
        te_p_l1, te_mu_l1 = probs_to_p_worth_and_mu(p_te)
        oof_p_l2, oof_mu_l2 = probs_to_p_worth_and_mu(p_l2)
        oof_p_l2t, oof_mu_l2t = probs_to_p_worth_and_mu(p_l2t)

        n_trials = int(session_cfg["n_sim_trials"])
        target_eval_n = int(session_cfg["target_eval_n"])
        base_seed = int(session_cfg["seed"])

        m_l1 = evaluate_model_predictions(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge,
            probs=p_l1, p_worth=oof_p_l1, mu_gain=oof_mu_l1,
            n_trials=n_trials, seed=base_seed, use_overrides=False, target_eval_n=target_eval_n,
        )
        m_l2 = evaluate_model_predictions(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge,
            probs=p_l2, p_worth=oof_p_l2, mu_gain=oof_mu_l2,
            n_trials=n_trials, seed=base_seed, use_overrides=False, target_eval_n=target_eval_n,
        )
        m_l2t = evaluate_model_predictions(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge,
            probs=p_l2t, p_worth=oof_p_l2t, mu_gain=oof_mu_l2t,
            n_trials=n_trials, seed=base_seed, use_overrides=False, target_eval_n=target_eval_n,
        )
        m_l2["l2_true_mean_298"] = float(m_l2t["mean_298"])
        m_l2["l2_true_p10_298"] = float(m_l2t["p10_298"])
        m_l2["l2_true_binary_auc"] = float(m_l2t["binary_auc"])
        m_l2["l2_true_logloss_cal"] = float(m_l2t["logloss_cal"])

        np.savez_compressed(
            save_dir / f"{name}_l2_true.npz",
            oof_probs_l2_true=p_l2t.astype(np.float64),
            oof_logits_l2_true=_probs_to_centered_logits(p_l2t).astype(np.float64),
            oof_p_worth_l2_true=oof_p_l2t.astype(np.float64),
            oof_mu_gain_l2_true=oof_mu_l2t.astype(np.float64),
        )

        merged_res = ModelResult(
            name=name,
            family="finetuned_encoder_s18_rich_v4_3seed",
            formulation="pairwise_persona_rich_v4_s18_3seed_nonllm",
            oof_probs_l1=p_l1,
            oof_p_worth_l1=oof_p_l1,
            oof_mu_gain_l1=oof_mu_l1,
            test_probs_l1=p_te,
            test_p_worth_l1=te_p_l1,
            test_mu_gain_l1=te_mu_l1,
            oof_probs_l2=p_l2,
            oof_p_worth_l2=oof_p_l2,
            oof_mu_gain_l2=oof_mu_l2,
            metrics_l1=m_l1,
            metrics_l2=m_l2,
            wall_seconds=round(total_wall_new, 2),
            peak_rss_mb=float(seed_records[-1]["res"].peak_rss_mb),
            params={
                "backbone": spec["backbone"],
                "prompt_mode": spec["prompt_mode"],
                "max_length": int(spec["max_length"]),
                "seeds": [r["seed"] for r in seed_records],
                "peak_vram_mb": max_vram,
                "zero_llm": True,
            },
        )
        extra_arrays = {
            "oof_logits_l1": _probs_to_centered_logits(p_l1),
            "test_logits_l1": _probs_to_centered_logits(p_te),
            "oof_logits_l2": _probs_to_centered_logits(p_l2),
            "oof_probs_all2494_l1": p_all,
            "oof_logits_all2494_l1": _probs_to_centered_logits(p_all),
            "oof_p_worth_all2494_l1": oof_p_all,
            "oof_mu_gain_all2494_l1": oof_mu_all,
        }
        save_session5_encoder_result(merged_res, save_dir, extra_arrays=extra_arrays)
        results.append(merged_res)

        # Write WP2.1 3-seed audit
        ref_map: dict[str, Any] = {}
        for rn, rd in (
            ("ft_ce_pair_persona_bgem3_v10_v4", root / "artifacts/session17_dm/models"),
            ("ft_ce_pair_persona_bgem3_v6_3seed", root / "artifacts/session11/models"),
            ("ft_cross_encoder_persona_bge_v5", root / "artifacts/session10/models"),
            ("ft_bge_large_v5_compact_swa", root / "artifacts/session10/models"),
        ):
            if (rd / f"{rn}.npz").exists():
                rr = load_model_result(rn, rd)
                ref_map[rn] = {
                    "l1_mean_298": round(float(rr.metrics_l1.get("mean_298", 0.0)), 5),
                    "l1_auc": round(float(rr.metrics_l1.get("binary_auc", 0.0)), 5),
                    "l2_leg_mean_298": round(float(rr.metrics_l2.get("mean_298", 0.0)), 5),
                    "spearman_vs_v11_3seed": round(float(spearmanr(merged_res.oof_mu_gain_l1, rr.oof_mu_gain_l1).statistic), 5),
                }
        audit_payload = {
            "model": name,
            "backbone": spec["backbone"],
            "seeds": [r["seed"] for r in seed_records],
            "seed_breakdown": audit_seed_rows,
            "merged_3seed": {
                "l1_mean_298": round(float(m_l1["mean_298"]), 5),
                "l1_p10_298": round(float(m_l1["p10_298"]), 5),
                "l1_auc": round(float(m_l1["binary_auc"]), 5),
                "l1_cal_ll": round(float(m_l1["logloss_cal"]), 5),
                "l2_leg_mean_298": round(float(m_l2["mean_298"]), 5),
                "l2_leg_auc": round(float(m_l2["binary_auc"]), 5),
                "l2_true_mean_298": round(float(m_l2["l2_true_mean_298"]), 5),
                "l2_true_auc": round(float(m_l2["l2_true_binary_auc"]), 5),
                "l2_true_cal_ll": round(float(m_l2["l2_true_logloss_cal"]), 5),
                "wall_seconds_new_2seeds": round(total_wall_new, 2),
                "peak_vram_mb": max_vram,
            },
            "reference_encoders": ref_map,
        }
        (art18_dir / "wp2_rich_v4_3seed_audit.json").write_text(
            json.dumps(audit_payload, indent=2), encoding="utf-8"
        )
    return results


def train_or_load_session19_all_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    deep_v3_df: pd.DataFrame | None = None,
    deep_v4_df: pd.DataFrame | None = None,
    deep_v5_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Session 19 WP1: Train 3 orthogonal non-LLM rich_v4_s18 encoders (<=568M, 0 LLMs, Fold-0 Hard Guard)."""
    import shutil
    from scipy.stats import spearmanr

    eff_cfg = cfg or load_config(config_path or "configs/session19_dm.yaml")
    active_profile = profile or detect_hardware_profile()
    session_cfg = load_session19_encoder_config(cfg=eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(session_cfg["models_s19_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    art19_dir = Path(session_cfg["artifacts_s19_dir"])
    art19_dir.mkdir(parents=True, exist_ok=True)
    root = Path(session_cfg["project_root"])

    model_specs = dict(session_cfg["models"])
    selected_names = (
        [str(m) for m in models_to_run] if models_to_run is not None else list(model_specs.keys())
    )

    def _has_cache(name: str) -> bool:
        return (
            (save_dir / f"{name}.json").exists()
            and (save_dir / f"{name}.npz").exists()
            and (save_dir / f"{name}_l2_true.npz").exists()
        )

    def _is_aborted_cached(name: str) -> bool:
        st_p = save_dir / f"{name}_status.json"
        if not st_p.exists():
            return False
        try:
            st = json.loads(st_p.read_text(encoding="utf-8"))
            return str(st.get("status", "")).upper() == "ABORTED_FOLD0_GUARD"
        except Exception:
            return False

    if (
        (not force_rebuild)
        and ((not active_profile.use_gpu) or skip_existing_on_gpu)
        and all(_has_cache(m) or _is_aborted_cached(m) for m in selected_names)
    ):
        _LOGGER.info("Loading cached Session 19 WP1 encoders from %s", save_dir)
        return [load_model_result(name, save_dir) for name in selected_names if _has_cache(name)]

    tr_df, te_df, d_tr, d_te, enr_tr, enr_te, v3_tr, v3_te = _resolve_session7_datasets(
        eff_cfg,
        session_cfg,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        enrichment_df=enrichment_df,
        deep_v3_df=deep_v3_df,
    )
    if deep_v4_df is None:
        deep_v4_df = pd.read_parquet(session_cfg["deep_enrichment_v4_path"])
    if deep_v5_df is None:
        deep_v5_df = pd.read_parquet(session_cfg["deep_enrichment_v5_path"])
    v4_tr = _align_v3_split(tr_df, deep_v4_df, "train")
    v4_te = _align_v3_split(te_df, deep_v4_df, "test")
    v5_tr = _align_v3_split(tr_df, deep_v5_df, "train")
    v5_te = _align_v3_split(te_df, deep_v5_df, "test")

    splits_l1 = build_joint_2494_l1_splits(
        tr_df,
        n_splits=int(session_cfg["n_splits"]),
        seed=int(session_cfg["seed"]),
        w_lt713=float(session_cfg["w_lt713"]),
        dup_weight=float(session_cfg["dup_weight"]),
        id_threshold=int(session_cfg["id_threshold"]),
    )
    splits_l2_true = _build_l2_true_splits_for_encoders(tr_df, session_cfg)

    ids_all = tr_df["id"].to_numpy(dtype=np.int64)
    y_all = tr_df["Label"].to_numpy(dtype=np.int64)
    id_thresh = int(session_cfg["id_threshold"])
    ge_mask = ids_all >= id_thresh
    ids_ge = ids_all[ge_mask]
    y_ge = y_all[ge_mask]
    venues_ge = tr_df.loc[ge_mask, "venue"].fillna("").astype(str).to_numpy()
    sub_venues_ge = (
        d_tr.loc[ge_mask, "sub_venue"].fillna("").astype(str).to_numpy()
        if d_tr is not None and "sub_venue" in d_tr.columns
        else None
    )
    fzm_ge = (
        (tr_df["is_non_paper_header"].to_numpy()[ge_mask] == 1)
        if "is_non_paper_header" in tr_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    def _subvenue_aucs(probs: np.ndarray) -> dict[str, float]:
        pw = np.clip(1.0 - probs[:, 0], 0.0, 1.0)
        yw = (y_ge > 1).astype(np.int64)
        out_sv: dict[str, float] = {}
        if sub_venues_ge is not None:
            for sv in ("cav_main", "lics_main", "kr_main", "lpnmr_main"):
                m = sub_venues_ge == sv
                if np.sum(m) > 5 and len(np.unique(yw[m])) > 1:
                    out_sv[sv] = round(float(roc_auc_score(yw[m], pw[m])), 5)
        for v in ("cav", "lics", "kr", "lpnmr"):
            m = np.char.lower(venues_ge.astype(str)) == v
            if np.sum(m) > 5 and len(np.unique(yw[m])) > 1:
                out_sv[f"venue_{v}"] = round(float(roc_auc_score(yw[m], pw[m])), 5)
        return out_sv

    results: list[ModelResult] = []
    audit_models: list[dict[str, Any]] = []
    completed_mu_map: dict[str, np.ndarray] = {}

    for name in selected_names:
        spec = dict(model_specs[name])
        if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu):
            if _has_cache(name):
                res = load_model_result(name, save_dir)
                results.append(res)
                completed_mu_map[name] = res.oof_mu_gain_l1.astype(np.float64)
                audit_models.append(
                    {
                        "name": name,
                        "status": "COMPLETED",
                        "backbone": str(spec["backbone"]),
                        "prompt_mode": str(spec["prompt_mode"]),
                        "max_length": int(spec["max_length"]),
                        "precision_mode": str(spec.get("precision_mode", "bf16")),
                        "seeds": [int(s) for s in spec.get("seeds", spec.get("l1_seeds", [42]))],
                        "l1_mean_298": round(float(res.metrics_l1.get("mean_298", 0.0)), 5),
                        "l1_p10_298": round(float(res.metrics_l1.get("p10_298", 0.0)), 5),
                        "l1_auc": round(float(res.metrics_l1.get("binary_auc", 0.0)), 5),
                        "l1_cal_ll": round(float(res.metrics_l1.get("logloss_cal", 0.0)), 5),
                        "l2_leg_mean_298": round(float(res.metrics_l2.get("mean_298", 0.0)), 5),
                        "l2_leg_auc": round(float(res.metrics_l2.get("binary_auc", 0.0)), 5),
                        "l2_true_mean_298": round(float(res.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                        "l2_true_auc": round(float(res.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
                        "l2_true_cal_ll": round(float(res.metrics_l2.get("l2_true_logloss_cal", 0.0)), 5),
                        "subvenue_aucs": _subvenue_aucs(res.oof_probs_l1),
                        "wall_seconds": round(float(res.wall_seconds), 2),
                        "peak_vram_mb": round(float((res.params or {}).get("peak_vram_mb", 0.0)), 2),
                    }
                )
                continue
            if _is_aborted_cached(name):
                st_info = json.loads((save_dir / f"{name}_status.json").read_text(encoding="utf-8"))
                audit_models.append(
                    {
                        "name": name,
                        "status": "ABORTED_FOLD0_GUARD",
                        "backbone": str(spec["backbone"]),
                        "prompt_mode": str(spec["prompt_mode"]),
                        "max_length": int(spec["max_length"]),
                        "precision_mode": str(spec.get("precision_mode", "fp32")),
                        "fold0_auc": round(float(st_info.get("fold0_auc", 0.0)), 5),
                        "fold0_nll": round(float(st_info.get("fold0_nll", 0.0)), 5),
                        "lr_tried": float(st_info.get("lr_tried", 0.0)),
                    }
                )
                continue

        seeds_list = [int(s) for s in spec.get("seeds", spec.get("l1_seeds", [42]))]
        if len(seeds_list) == 1:
            single_spec = dict(spec)
            single_spec["l1_seeds"] = seeds_list
            single_spec["l2_seeds"] = seeds_list
            single_spec["l2_true_seeds"] = seeds_list
            res = _train_or_load_v3_single_encoder(
                model_name=name,
                model_cfg=single_spec,
                session_cfg=session_cfg,
                models_dir_key="models_s19_dir",
                family_name="finetuned_encoder_s19_v12",
                monitor_prefix="session19_encoder",
                cfg=eff_cfg,
                profile=active_profile,
                train_df=tr_df,
                test_df=te_df,
                doi_train_df=d_tr,
                doi_test_df=d_te,
                enr_tr=enr_tr,
                enr_te=enr_te,
                deep_v3_tr=v3_tr,
                deep_v3_te=v3_te,
                deep_v4_tr=v4_tr,
                deep_v4_te=v4_te,
                deep_v5_tr=v5_tr,
                deep_v5_te=v5_te,
                splits_l1=splits_l1,
                splits_l2_true=splits_l2_true,
                out_dir=save_dir,
                force_rebuild=force_rebuild,
                write_status_json=True,
                enable_fold_resume=True,
            )
            if res is None:
                st_p = save_dir / f"{name}_status.json"
                st_info = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
                audit_models.append(
                    {
                        "name": name,
                        "status": "ABORTED_FOLD0_GUARD",
                        "backbone": str(spec["backbone"]),
                        "prompt_mode": str(spec["prompt_mode"]),
                        "max_length": int(spec["max_length"]),
                        "precision_mode": str(spec.get("precision_mode", "fp32")),
                        "fold0_auc": round(float(st_info.get("fold0_auc", 0.0)), 5),
                        "fold0_nll": round(float(st_info.get("fold0_nll", 0.0)), 5),
                        "lr_tried": float(st_info.get("lr_tried", 0.0)),
                    }
                )
                continue
            results.append(res)
            completed_mu_map[name] = res.oof_mu_gain_l1.astype(np.float64)
            audit_models.append(
                {
                    "name": name,
                    "status": "COMPLETED",
                    "backbone": str(spec["backbone"]),
                    "prompt_mode": str(spec["prompt_mode"]),
                    "max_length": int(spec["max_length"]),
                    "precision_mode": str(spec.get("precision_mode", "fp32")),
                    "seeds": seeds_list,
                    "l1_mean_298": round(float(res.metrics_l1.get("mean_298", 0.0)), 5),
                    "l1_p10_298": round(float(res.metrics_l1.get("p10_298", 0.0)), 5),
                    "l1_auc": round(float(res.metrics_l1.get("binary_auc", 0.0)), 5),
                    "l1_cal_ll": round(float(res.metrics_l1.get("logloss_cal", 0.0)), 5),
                    "l2_leg_mean_298": round(float(res.metrics_l2.get("mean_298", 0.0)), 5),
                    "l2_leg_auc": round(float(res.metrics_l2.get("binary_auc", 0.0)), 5),
                    "l2_true_mean_298": round(float(res.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                    "l2_true_auc": round(float(res.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
                    "l2_true_cal_ll": round(float(res.metrics_l2.get("l2_true_logloss_cal", 0.0)), 5),
                    "subvenue_aucs": _subvenue_aucs(res.oof_probs_l1),
                    "wall_seconds": round(float(res.wall_seconds), 2),
                    "peak_vram_mb": round(float((res.params or {}).get("peak_vram_mb", 0.0)), 2),
                }
            )
            continue

        # Multi-seed independent training + exact equal probability average across all 5 splits
        seed_records: list[dict[str, Any]] = []
        seed_breakdown: list[dict[str, Any]] = []
        aborted = False
        total_wall = 0.0
        max_vram = 0.0
        for sd in seeds_list:
            sd_name = f"{name}_seed{sd}"
            sd_spec = dict(spec)
            sd_spec["l1_seeds"] = [sd]
            sd_spec["l2_seeds"] = [sd]
            sd_spec["l2_true_seeds"] = [sd]
            if (not force_rebuild) and _has_cache(sd_name):
                _LOGGER.info("Reusing already-trained Session 19 seed model %s", sd_name)
                r_sd = load_model_result(sd_name, save_dir)
            else:
                r_sd = _train_or_load_v3_single_encoder(
                    model_name=sd_name,
                    model_cfg=sd_spec,
                    session_cfg=session_cfg,
                    models_dir_key="models_s19_dir",
                    family_name="finetuned_encoder_s19_v12",
                    monitor_prefix=f"session19_encoder_s{sd}",
                    cfg=eff_cfg,
                    profile=active_profile,
                    train_df=tr_df,
                    test_df=te_df,
                    doi_train_df=d_tr,
                    doi_test_df=d_te,
                    enr_tr=enr_tr,
                    enr_te=enr_te,
                    deep_v3_tr=v3_tr,
                    deep_v3_te=v3_te,
                    deep_v4_tr=v4_tr,
                    deep_v4_te=v4_te,
                    deep_v5_tr=v5_tr,
                    deep_v5_te=v5_te,
                    splits_l1=splits_l1,
                    splits_l2_true=splits_l2_true,
                    out_dir=save_dir,
                    force_rebuild=force_rebuild,
                    write_status_json=True,
                    enable_fold_resume=True,
                )
            if r_sd is None:
                st_sd_p = save_dir / f"{sd_name}_status.json"
                st_info = json.loads(st_sd_p.read_text(encoding="utf-8")) if st_sd_p.exists() else {}
                st_info["model"] = name
                (save_dir / f"{name}_status.json").write_text(json.dumps(st_info, indent=2), encoding="utf-8")
                audit_models.append(
                    {
                        "name": name,
                        "status": "ABORTED_FOLD0_GUARD",
                        "backbone": str(spec["backbone"]),
                        "prompt_mode": str(spec["prompt_mode"]),
                        "max_length": int(spec["max_length"]),
                        "precision_mode": str(spec.get("precision_mode", "bf16")),
                        "fold0_auc": round(float(st_info.get("fold0_auc", 0.0)), 5),
                        "fold0_nll": round(float(st_info.get("fold0_nll", 0.0)), 5),
                        "lr_tried": float(st_info.get("lr_tried", 0.0)),
                    }
                )
                aborted = True
                break
            z_sd = np.load(save_dir / f"{sd_name}.npz")
            z_sd_l2t = np.load(save_dir / f"{sd_name}_l2_true.npz")
            total_wall += float(r_sd.wall_seconds)
            max_vram = max(max_vram, float((r_sd.params or {}).get("peak_vram_mb", 0.0)))
            seed_records.append(
                {
                    "seed": sd,
                    "name": sd_name,
                    "oof_l1": r_sd.oof_probs_l1.astype(np.float64),
                    "oof_all2494": z_sd["oof_probs_all2494_l1"].astype(np.float64),
                    "test_l1": r_sd.test_probs_l1.astype(np.float64),
                    "oof_l2": r_sd.oof_probs_l2.astype(np.float64),
                    "oof_l2t": z_sd_l2t["oof_probs_l2_true"].astype(np.float64),
                    "res": r_sd,
                }
            )
            seed_breakdown.append(
                {
                    "seed": sd,
                    "model": sd_name,
                    "l1_mean_298": round(float(r_sd.metrics_l1.get("mean_298", 0.0)), 5),
                    "l1_auc": round(float(r_sd.metrics_l1.get("binary_auc", 0.0)), 5),
                    "l1_cal_ll": round(float(r_sd.metrics_l1.get("logloss_cal", 0.0)), 5),
                    "l2_leg_mean_298": round(float(r_sd.metrics_l2.get("mean_298", 0.0)), 5),
                    "l2_true_mean_298": round(float(r_sd.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                    "l2_true_auc": round(float(r_sd.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
                }
            )
        if aborted or not seed_records:
            continue

        def _avg_probs(key: str) -> np.ndarray:
            arr = np.mean([r[key] for r in seed_records], axis=0)
            arr = np.clip(arr, 1e-6, 1.0)
            arr /= arr.sum(axis=1, keepdims=True)
            return arr

        p_l1 = _avg_probs("oof_l1")
        p_all = _avg_probs("oof_all2494")
        p_te = _avg_probs("test_l1")
        p_l2 = _avg_probs("oof_l2")
        p_l2t = _avg_probs("oof_l2t")

        oof_p_l1, oof_mu_l1 = probs_to_p_worth_and_mu(p_l1)
        oof_p_all, oof_mu_all = probs_to_p_worth_and_mu(p_all)
        te_p_l1, te_mu_l1 = probs_to_p_worth_and_mu(p_te)
        oof_p_l2, oof_mu_l2 = probs_to_p_worth_and_mu(p_l2)
        oof_p_l2t, oof_mu_l2t = probs_to_p_worth_and_mu(p_l2t)

        n_trials = int(session_cfg["n_sim_trials"])
        target_eval_n = int(session_cfg["target_eval_n"])
        base_seed = int(session_cfg["seed"])

        m_l1 = evaluate_model_predictions(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge,
            probs=p_l1, p_worth=oof_p_l1, mu_gain=oof_mu_l1,
            n_trials=n_trials, seed=base_seed, use_overrides=False, target_eval_n=target_eval_n,
        )
        m_l2 = evaluate_model_predictions(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge,
            probs=p_l2, p_worth=oof_p_l2, mu_gain=oof_mu_l2,
            n_trials=n_trials, seed=base_seed, use_overrides=False, target_eval_n=target_eval_n,
        )
        m_l2t = evaluate_model_predictions(
            ids_ge=ids_ge, y_ge=y_ge, force_zero_ge=fzm_ge,
            probs=p_l2t, p_worth=oof_p_l2t, mu_gain=oof_mu_l2t,
            n_trials=n_trials, seed=base_seed, use_overrides=False, target_eval_n=target_eval_n,
        )
        m_l2["l2_true_mean_298"] = float(m_l2t["mean_298"])
        m_l2["l2_true_p10_298"] = float(m_l2t["p10_298"])
        m_l2["l2_true_binary_auc"] = float(m_l2t["binary_auc"])
        m_l2["l2_true_logloss_cal"] = float(m_l2t["logloss_cal"])

        np.savez_compressed(
            save_dir / f"{name}_l2_true.npz",
            oof_probs_l2_true=p_l2t.astype(np.float64),
            oof_logits_l2_true=_probs_to_centered_logits(p_l2t).astype(np.float64),
            oof_p_worth_l2_true=oof_p_l2t.astype(np.float64),
            oof_mu_gain_l2_true=oof_mu_l2t.astype(np.float64),
        )
        merged_res = ModelResult(
            name=name,
            family="finetuned_encoder_s19_v12",
            formulation=f"{spec['prompt_mode']}_{len(seed_records)}seed_nonllm",
            oof_probs_l1=p_l1,
            oof_p_worth_l1=oof_p_l1,
            oof_mu_gain_l1=oof_mu_l1,
            test_probs_l1=p_te,
            test_p_worth_l1=te_p_l1,
            test_mu_gain_l1=te_mu_l1,
            oof_probs_l2=p_l2,
            oof_p_worth_l2=oof_p_l2,
            oof_mu_gain_l2=oof_mu_l2,
            metrics_l1=m_l1,
            metrics_l2=m_l2,
            wall_seconds=round(total_wall, 2),
            peak_rss_mb=float(seed_records[-1]["res"].peak_rss_mb),
            params={
                "backbone": spec["backbone"],
                "prompt_mode": spec["prompt_mode"],
                "max_length": int(spec["max_length"]),
                "precision_mode": str(spec.get("precision_mode", "bf16")),
                "seeds": [r["seed"] for r in seed_records],
                "peak_vram_mb": max_vram,
                "zero_llm": True,
            },
        )
        extra_arrays = {
            "oof_logits_l1": _probs_to_centered_logits(p_l1),
            "test_logits_l1": _probs_to_centered_logits(p_te),
            "oof_logits_l2": _probs_to_centered_logits(p_l2),
            "oof_probs_all2494_l1": p_all,
            "oof_logits_all2494_l1": _probs_to_centered_logits(p_all),
            "oof_p_worth_all2494_l1": oof_p_all,
            "oof_mu_gain_all2494_l1": oof_mu_all,
        }
        save_session5_encoder_result(merged_res, save_dir, extra_arrays=extra_arrays)
        results.append(merged_res)
        completed_mu_map[name] = oof_mu_l1.astype(np.float64)
        audit_models.append(
            {
                "name": name,
                "status": "COMPLETED",
                "backbone": str(spec["backbone"]),
                "prompt_mode": str(spec["prompt_mode"]),
                "max_length": int(spec["max_length"]),
                "precision_mode": str(spec.get("precision_mode", "bf16")),
                "seeds": [r["seed"] for r in seed_records],
                "seed_breakdown": seed_breakdown,
                "l1_mean_298": round(float(m_l1["mean_298"]), 5),
                "l1_p10_298": round(float(m_l1["p10_298"]), 5),
                "l1_auc": round(float(m_l1["binary_auc"]), 5),
                "l1_cal_ll": round(float(m_l1["logloss_cal"]), 5),
                "l2_leg_mean_298": round(float(m_l2["mean_298"]), 5),
                "l2_leg_auc": round(float(m_l2["binary_auc"]), 5),
                "l2_true_mean_298": round(float(m_l2["l2_true_mean_298"]), 5),
                "l2_true_auc": round(float(m_l2["l2_true_binary_auc"]), 5),
                "l2_true_cal_ll": round(float(m_l2["l2_true_logloss_cal"]), 5),
                "subvenue_aucs": _subvenue_aucs(p_l1),
                "wall_seconds": round(total_wall, 2),
                "peak_vram_mb": round(max_vram, 2),
            }
        )

    # Remove temporary fold_ckpts directory once all selected encoders finish
    fold_ckpt_dir = save_dir / "fold_ckpts"
    if fold_ckpt_dir.exists() and len(selected_names) == len(model_specs):
        shutil.rmtree(fold_ckpt_dir, ignore_errors=True)

    # Diversity Spearman matrix against S18 3-seed CE & S10 BGE-Large SWA
    ref_mu_map: dict[str, np.ndarray] = dict(completed_mu_map)
    ref_metrics: dict[str, Any] = {}
    for rn, rd in (
        ("ft_ce_pair_persona_bgem3_v11_v4_3seed", root / "artifacts/session18_dm/models"),
        ("ft_bge_large_v5_compact_swa", root / "artifacts/session10/models"),
        ("ft_cross_encoder_persona_bge_v5", root / "artifacts/session10/models"),
        ("ft_bge_large_v3", root / "artifacts/session7/models"),
    ):
        if (rd / f"{rn}.npz").exists():
            rr = load_model_result(rn, rd)
            ref_mu_map[rn] = rr.oof_mu_gain_l1.astype(np.float64)
            ref_metrics[rn] = {
                "l1_mean_298": round(float(rr.metrics_l1.get("mean_298", 0.0)), 5),
                "l1_auc": round(float(rr.metrics_l1.get("binary_auc", 0.0)), 5),
                "l1_cal_ll": round(float(rr.metrics_l1.get("logloss_cal", 0.0)), 5),
                "l2_leg_mean_298": round(float(rr.metrics_l2.get("mean_298", 0.0)), 5),
                "l2_true_mean_298": round(float(rr.metrics_l2.get("l2_true_mean_298", 0.0)), 5),
                "l2_true_auc": round(float(rr.metrics_l2.get("l2_true_binary_auc", 0.0)), 5),
                "subvenue_aucs": _subvenue_aucs(rr.oof_probs_l1),
            }

    all_keys = list(ref_mu_map.keys())
    spearman_matrix: dict[str, dict[str, float]] = {}
    for k1 in all_keys:
        spearman_matrix[k1] = {}
        for k2 in all_keys:
            spearman_matrix[k1][k2] = round(float(spearmanr(ref_mu_map[k1], ref_mu_map[k2]).statistic), 5)

    audit_payload = {
        "session": "session19_dm",
        "zero_llm": True,
        "models": audit_models,
        "reference_encoders": ref_metrics,
        "spearman_matrix_mu": spearman_matrix,
    }
    (art19_dir / "wp1_encoders_v12_audit.json").write_text(
        json.dumps(audit_payload, indent=2), encoding="utf-8"
    )
    return results


def _cli_main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point supporting Session 11, Session 10, Session 9, Session 7, and Session 5 configs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Train or load Session 11 / Session 10 / Session 9 / Session 7 / Session 5 fine-tuned encoders."
    )
    parser.add_argument("--config", type=str, default="configs/session7.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional list (space- or comma-separated) of encoder model names to run.",
    )
    parser.add_argument("--force-rebuild", action="store_true", help="Retrain even if cached artifacts exist.")
    parser.add_argument("--force-cpu", action="store_true", help="Force offline CPU profile.")
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Do not skip existing cached models on GPU.",
    )
    args = parser.parse_args(argv)

    selected: list[str] | None = None
    if args.models:
        selected = []
        for item in args.models:
            selected.extend([part.strip() for part in str(item).split(",") if part.strip()])

    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=bool(args.force_cpu))

    yaml_path = Path(args.config)
    if not yaml_path.is_absolute():
        yaml_path = cfg.project_root / yaml_path
    with yaml_path.open("r", encoding="utf-8") as fh:
        raw_yaml = yaml.safe_load(fh) or {}

    if "finetuned_encoders_s19" in raw_yaml:
        results = train_or_load_session19_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    elif "finetuned_encoders_s18" in raw_yaml:
        results = train_or_load_session18_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    elif "finetuned_encoders_s17" in raw_yaml:
        results = train_or_load_session17_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    elif "finetuned_encoders_s11" in raw_yaml:
        results = train_or_load_session11_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    elif "finetuned_encoders_s10" in raw_yaml:
        results = train_or_load_session10_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    elif "finetuned_encoders_s9" in raw_yaml:
        results = train_or_load_session9_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    elif "finetuned_encoders_s7" in raw_yaml:
        results = train_or_load_session7_all_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )
    else:
        from src.models.finetuned_encoder import run_session5_all_finetuned_encoders

        results = run_session5_all_finetuned_encoders(
            cfg=cfg,
            profile=profile,
            config_path=yaml_path,
            models_to_run=selected,
            force_rebuild=bool(args.force_rebuild),
            skip_existing_on_gpu=not bool(args.no_skip_existing),
        )

    for res in results:
        _LOGGER.info(
            "Model %s: L1 mean_298=%.4f AUC=%.4f | L2 mean_298=%.4f AUC=%.4f",
            res.name,
            float(res.metrics_l1.get("mean_298", 0.0)),
            float(res.metrics_l1.get("binary_auc", 0.0)),
            float(res.metrics_l2.get("mean_298", 0.0)),
            float(res.metrics_l2.get("binary_auc", 0.0)),
        )


if __name__ == "__main__":
    _cli_main()

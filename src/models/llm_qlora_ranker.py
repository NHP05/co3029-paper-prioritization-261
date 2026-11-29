"""Method-5 / Session 12 Unified Open-Weight LLM & Reranker QLoRA/LoRA Multi-Task Engine.

Supports:
- Local open-weight checkpoints stored strictly outside the repo (`../llmmodels/<local_subdir>`)
  with `local_files_only=True` during training/evaluation.
- Both `bf16_lora` and `4-bit NF4 QLoRA` (`nf4_qlora`) modes on CUDA Blackwell.
- Two pooling/architecture modes:
  1. `causal_last_token`: last non-pad hidden state (left/right-pad-safe) + attention pooling
  2. `seq_cls_bidirectional`: mean-pooled + last-token hidden state
- Multi-task float32 heads (`ce_head: 5`, `ord_head: 4`, `gain_head: 1`) + 5-way MSD + LayerNorm.
- Dynamic batch padding (rounded to multiple of 8), length-sorted evaluation, SWA-Lite Top-2
  trainable-adapter averaging, per-fold disk checkpointing/resume, and Fold-0 Early Guard.
- Strict zero-leakage fold-local `global_persona_summary` + Rich-v4 prompt construction.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.features.doi_forensics import build_doi_forensic_features
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_model_result,
)
from src.models.deberta_encoders import (
    _EXTRA_S7_ARRAY_KEYS,
    FoldPredictions,
    MultiTaskEncoderOutput,
    _align_v3_split,
    _average_seed_predictions,
    _clean_list_str,
    _load_rag_embeddings_aligned,
    _logits_to_ce_and_ord_probs,
    aggregate_and_save_session7_encoder_result,
    build_fold_persona_query,
    build_fold_venue_persona_queries,
    build_fold_venue_rag_queries,
    build_joint_2494_l1_splits,
    compute_multitask_loss,
    compute_within_vy_citation_buckets,
    format_natural_authors,
)
from src.optimization.cv_splitter import FoldSplit, build_layer2_author_group_splits
from src.optimization.iterative_search import _compute_canonical_subvenue_aucs
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.download_llm_models import resolve_external_llm_dir
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_VALID_LLM_ARCH_MODES: tuple[str, ...] = (
    "causal_last_token",
    "seq_cls_bidirectional",
)
_VALID_LLM_PROMPT_TEMPLATES: tuple[str, ...] = (
    "qwen3_reranker_v4",
    "nemotron_rerank_v4",
    "nemotron_venue_rag_v4",
    "llm_structured_v4",
)

QWEN3_RERANKER_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
)
QWEN3_RERANKER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_INSTRUCT_PREFIX = (
    "<|im_start|>system\n"
    "You are an expert academic paper triage assistant. Assess the reading priority of the paper "
    "for this researcher from 1 (skip) to 5 (must-read).<|im_end|>\n"
    "<|im_start|>user\n"
)
QWEN3_INSTRUCT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

_PROMPT_PRESERVE_SUFFIX: dict[str, str | None] = {
    "qwen3_reranker_v4": QWEN3_RERANKER_SUFFIX,
    "llm_structured_v4": QWEN3_INSTRUCT_SUFFIX,
    "nemotron_rerank_v4": None,
    "nemotron_venue_rag_v4": None,
}


def load_session12_m5_llm_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load `configs/session12_m5.yaml` settings for M5 Open-Weight LLM / Reranker training."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session12_m5.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 12 M5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    llm_cfg = dict(raw.get("llm_qlora_m5", {}) or {})
    shared_cfg = dict(llm_cfg.get("shared", {}) or {})
    raw_models = dict(llm_cfg.get("models", {}) or {})
    if not raw_models:
        raise ValueError(f"No models configured under llm_qlora_m5.models in {yaml_path}")

    def _resolve_path(key: str, default_rel: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default_rel))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    ext_dir_raw = llm_cfg.get("external_llm_models_dir", raw.get("external_llm_models_dir", "../llmmodels"))
    external_llm_dir = resolve_external_llm_dir(root, ext_dir_raw)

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
        "artifacts_dir": _resolve_path("artifacts_dir", "artifacts/session1"),
        "artifacts_s12_dir": _resolve_path("artifacts_s12_dir", "artifacts/session12_m5"),
        "models_s12_dir": _resolve_path("models_s12_dir", "artifacts/session12_m5/models"),
        "external_llm_models_dir": external_llm_dir,
        "external_enrichment_path": _resolve_path(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "deep_enrichment_v3_path": _resolve_path(
            "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"
        ),
        "shared": shared_cfg,
        "models": merged_models,
    }


def resolve_local_model_dir(
    external_llm_dir: Path,
    model_spec: dict[str, Any],
) -> tuple[Path, str]:
    """Resolve active local model directory inside `../llmmodels`, supporting verified fallback."""
    primary_sub = str(model_spec["local_subdir"])
    primary_dir = Path(external_llm_dir) / primary_sub
    primary_repo = str(model_spec.get("repo_id", primary_sub))

    fallback_sub = model_spec.get("fallback_local_subdir")
    fallback_repo = model_spec.get("fallback_repo_id")

    if bool(model_spec.get("force_use_fallback", False)) and fallback_sub:
        fb_dir = Path(external_llm_dir) / str(fallback_sub)
        if (fb_dir / "config.json").exists():
            return fb_dir, str(fallback_repo or fallback_sub)

    if (primary_dir / "config.json").exists():
        return primary_dir, primary_repo

    if fallback_sub:
        fb_dir = Path(external_llm_dir) / str(fallback_sub)
        if (fb_dir / "config.json").exists():
            return fb_dir, str(fallback_repo or fallback_sub)

    raise FileNotFoundError(
        f"Local open-weight model directory not found under {external_llm_dir}: "
        f"checked '{primary_sub}'"
        + (f" and fallback '{fallback_sub}'" if fallback_sub else "")
        + ". Run WP0 downloader first (`uv run python -m src.utils.download_llm_models`)."
    )


def _format_h_index_bucket(max_h: Any, has_profile: Any) -> str:
    try:
        hp = bool(int(has_profile)) if has_profile is not None and not pd.isna(has_profile) else False
    except (TypeError, ValueError):
        hp = bool(has_profile)
    if not hp or max_h is None or pd.isna(max_h):
        return "unknown"
    try:
        val = float(max_h)
    except (TypeError, ValueError):
        return "unknown"
    if not math.isfinite(val) or val < 0:
        return "unknown"
    if val >= 60:
        return "top (h>=60)"
    if val >= 30:
        return "senior (30-59)"
    if val >= 10:
        return "established (10-29)"
    return "early (<10)"


def build_llm_rich_v4_paper_cards(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
    enr_tr: pd.DataFrame | None,
    enr_te: pd.DataFrame | None,
    *,
    deep_v3_tr: pd.DataFrame | None = None,
    deep_v3_te: pd.DataFrame | None = None,
    max_authors: int = 6,
    max_topics: int = 5,
    max_venues: int = 4,
) -> tuple[list[str], list[str]]:
    """Build label-free Rich-v4 structured academic paper cards for train and test splits."""
    eff_enr_tr = enr_tr if enr_tr is not None else pd.DataFrame(index=range(len(train_df)))
    eff_enr_te = enr_te if enr_te is not None else pd.DataFrame(index=range(len(test_df)))
    v3_tr = _align_v3_split(train_df, deep_v3_tr, "train")
    v3_te = _align_v3_split(test_df, deep_v3_te, "test")

    _, _, buckets_tr, buckets_te = compute_within_vy_citation_buckets(
        train_df=train_df,
        test_df=test_df,
        enr_tr=eff_enr_tr,
        enr_te=eff_enr_te,
    )

    def _format_split(
        df: pd.DataFrame,
        doi_df: pd.DataFrame | None,
        enr_df: pd.DataFrame,
        v3_df: pd.DataFrame,
        cit_buckets: Sequence[str],
    ) -> list[str]:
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
        raw_auths = (
            df["authors"].tolist()
            if "authors" in df.columns
            else (df["canonical_authors"].tolist() if "canonical_authors" in df.columns else [""] * n)
        )
        missing_col = (
            df["is_author_missing"].tolist()
            if "is_author_missing" in df.columns
            else (
                enr_df["is_author_missing_raw"].tolist()
                if "is_author_missing_raw" in enr_df.columns
                else [None] * n
            )
        )
        disp_auths = (
            v3_df["author_display_names_json"].tolist()
            if "author_display_names_json" in v3_df.columns
            else ["[]"] * n
        )
        rec_auths = (
            enr_df["recovered_authors_json"].tolist()
            if "recovered_authors_json" in enr_df.columns
            else ["[]"] * n
        )
        areas_col = (
            v3_df["author_career_topics_summary"].tolist()
            if "author_career_topics_summary" in v3_df.columns
            else [""] * n
        )
        max_h_col = v3_df["max_auth_h_index"].tolist() if "max_auth_h_index" in v3_df.columns else [None] * n
        has_prof_col = (
            v3_df["has_author_profile"].tolist() if "has_author_profile" in v3_df.columns else [0] * n
        )
        citing_col = v3_df["citing_venues_top5"].tolist() if "citing_venues_top5" in v3_df.columns else [""] * n
        cited_col = v3_df["cited_venues_top5"].tolist() if "cited_venues_top5" in v3_df.columns else [""] * n
        topics_col = enr_df["topics_json"].tolist() if "topics_json" in enr_df.columns else ["[]"] * n
        tldrs = enr_df["tldr"].fillna("").astype(str).str.strip().tolist() if "tldr" in enr_df.columns else [""] * n
        abs_enr = enr_df["abstract"].fillna("").astype(str).str.strip().tolist() if "abstract" in enr_df.columns else [""] * n
        abs_v3 = (
            v3_df["recovered_abstract_v3"].fillna("").astype(str).str.strip().tolist()
            if "recovered_abstract_v3" in v3_df.columns
            else [""] * n
        )
        intros_v3 = (
            v3_df["oa_intro_snippet"].fillna("").astype(str).str.strip().tolist()
            if "oa_intro_snippet" in v3_df.columns
            else [""] * n
        )

        cards: list[str] = []
        for idx in range(n):
            title_s = titles[idx] or "none"
            authors_str, missing_str = format_natural_authors(
                raw_authors=raw_auths[idx],
                display_names_json=disp_auths[idx],
                recovered_authors_json=rec_auths[idx],
                is_missing_raw=missing_col[idx],
                max_authors=max_authors,
            )
            areas_s = _clean_list_str(areas_col[idx], max_topics)
            h_bucket = _format_h_index_bucket(max_h_col[idx], has_prof_col[idx])
            citing_s = _clean_list_str(citing_col[idx], max_venues)
            cited_s = _clean_list_str(cited_col[idx], max_venues)
            topics_s = _clean_list_str(topics_col[idx], max_topics)
            tldr_s = tldrs[idx] or "none"
            abs_s = abs_enr[idx] or abs_v3[idx] or "none"
            intro_s = intros_v3[idx] or "none"
            cards.append(
                f"Title: {title_s}\n"
                f"Venue: {venues[idx]} ({years[idx]}, {sub_venues[idx]})\n"
                f"Authors: {authors_str} (raw_missing={missing_str})\n"
                f"Author Research Areas: {areas_s} | Author h-index: {h_bucket}\n"
                f"Citation Impact: {cit_buckets[idx]}\n"
                f"Cited By / References Venues: {citing_s} / {cited_s}\n"
                f"Topics: {topics_s}\n"
                f"TLDR: {tldr_s}\n"
                f"Abstract: {abs_s}\n"
                f"OA Intro: {intro_s}"
            )
        return cards

    return (
        _format_split(train_df, doi_train_df, eff_enr_tr, v3_tr, buckets_tr),
        _format_split(test_df, doi_test_df, eff_enr_te, v3_te, buckets_te),
    )


def format_llm_prompt_with_persona(
    persona_summary: str,
    paper_card: str,
    *,
    prompt_template: str,
) -> str:
    """Wrap `(global_persona_summary, paper_rich_v4)` cleanly according to backbone prompt family."""
    if prompt_template == "qwen3_reranker_v4":
        return (
            f"{QWEN3_RERANKER_PREFIX}"
            "<Instruct>: Given a researcher's reading profile, judge whether this academic paper is worth reading (yes) or should be skipped (no).\n"
            f"<Query>: {persona_summary}\n"
            f"<Document>: {paper_card}"
            f"{QWEN3_RERANKER_SUFFIX}"
        )
    if prompt_template in ("nemotron_rerank_v4", "nemotron_venue_rag_v4"):
        return f"Query: {persona_summary}\nPassage: {paper_card}"
    if prompt_template == "llm_structured_v4":
        return (
            f"{QWEN3_INSTRUCT_PREFIX}"
            "<Researcher Profile>\n"
            f"{persona_summary}\n"
            "</Researcher Profile>\n"
            "<Paper>\n"
            f"{paper_card}\n"
            "</Paper>\n"
            "Assess reading priority (1=skip to 5=must-read):"
            f"{QWEN3_INSTRUCT_SUFFIX}"
        )
    raise ValueError(
        f"Unsupported prompt_template '{prompt_template}'. Expected one of {_VALID_LLM_PROMPT_TEMPLATES}."
    )


def build_llm_fold_prompt_texts(
    paper_cards: Sequence[str],
    y_all: np.ndarray,
    persona_pool_idx: np.ndarray,
    target_indices: Sequence[int] | np.ndarray,
    *,
    prompt_template: str,
    top_l5: int = 20,
    top_l1: int = 15,
    max_features: int = 3000,
    min_df: int = 2,
    persona_source_cards: Sequence[str] | None = None,
    train_df: pd.DataFrame | None = None,
    deep_v3: pd.DataFrame | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    dup_groups: np.ndarray | None = None,
    venues_query: Sequence[str] | None = None,
    target_cards: Sequence[str] | None = None,
    is_test_query: bool = False,
    rag_top_k_l5: int = 2,
    rag_top_k_l1: int = 2,
) -> tuple[str, list[str]]:
    """Build strictly fold-local persona (or Venue-RAG) queries from `persona_pool_idx` and format `target_indices`."""
    tgt_arr = np.asarray(target_indices, dtype=np.int64)
    tgt_cards = paper_cards if target_cards is None else target_cards
    if (
        prompt_template == "nemotron_venue_rag_v4"
        and train_df is not None
        and rag_emb_tr is not None
        and dup_groups is not None
    ):
        v_queries = build_fold_venue_persona_queries(
            train_df,
            deep_v3,
            y_all,
            np.asarray(persona_pool_idx, dtype=np.int64),
            max_features=max_features,
            min_df=min_df,
        )
        venues_all = train_df["venue"].fillna("").astype(str).tolist()
        title_col = "clean_title" if "clean_title" in train_df.columns else "title"
        titles_all = train_df[title_col].fillna("").astype(str).tolist()
        if venues_query is None:
            venues_query_eff = [venues_all[int(i)] for i in tgt_arr.tolist()]
        else:
            venues_query_eff = list(venues_query)
        rag_q = build_fold_venue_rag_queries(
            venue_persona_queries=v_queries,
            venues_query=venues_query_eff,
            emb_tr=rag_emb_tr,
            emb_te=rag_emb_te,
            pool_idx=np.asarray(persona_pool_idx, dtype=np.int64),
            query_idx=tgt_arr,
            is_test_query=bool(is_test_query),
            y_all=y_all,
            venues_all=venues_all,
            titles_all=titles_all,
            dup_groups=dup_groups,
            top_k_l5=rag_top_k_l5,
            top_k_l1=rag_top_k_l1,
        )
        prompts = [
            format_llm_prompt_with_persona(
                q_str,
                tgt_cards[int(idx)],
                prompt_template=prompt_template,
            )
            for q_str, idx in zip(rag_q, tgt_arr.tolist())
        ]
        return v_queries.get("__default__", ""), prompts

    src_cards = paper_cards if persona_source_cards is None else persona_source_cards
    persona_summary = build_fold_persona_query(
        src_cards,
        y_all,
        persona_pool_idx,
        top_l5=top_l5,
        top_l1=top_l1,
        max_features=max_features,
        min_df=min_df,
    )
    prompts = [
        format_llm_prompt_with_persona(
            persona_summary,
            paper_cards[int(idx)],
            prompt_template=prompt_template,
        )
        for idx in tgt_arr.tolist()
    ]
    return persona_summary, prompts


class _TokenizedListDataset(Dataset):
    """Dataset holding variable-length tokenized examples for dynamic padding."""

    def __init__(
        self,
        input_ids_list: Sequence[list[int]],
        y: np.ndarray | None = None,
        w: np.ndarray | None = None,
    ) -> None:
        self.input_ids_list = list(input_ids_list)
        self.y = None if y is None else np.asarray(y, dtype=np.int64)
        self.w = None if w is None else np.asarray(w, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.input_ids_list)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"input_ids": self.input_ids_list[idx]}
        if self.y is not None:
            item["y"] = int(self.y[idx])
        if self.w is not None:
            item["w"] = float(self.w[idx])
        return item


class LengthBucketBatchSampler:
    """Noisy length-bucketed batch sampler to minimize dynamic padding FLOPs without epoch bias."""

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        batch_size: int,
        seed: int = 42,
        jitter_tokens: float = 64.0,
    ) -> None:
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.jitter_tokens = float(jitter_tokens)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size) if len(self.lengths) > 0 else 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1009 * self.epoch)
        noisy_lens = self.lengths + rng.uniform(-self.jitter_tokens, self.jitter_tokens, size=len(self.lengths))
        order = np.argsort(noisy_lens, kind="stable").tolist()
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        perm = rng.permutation(len(batches))
        for idx in perm.tolist():
            yield batches[idx]


class DynamicPadCollator:
    """Pad each micro-batch dynamically to `ceil(max_len / pad_to_multiple_of) * pad_to_multiple_of`."""

    def __init__(
        self,
        pad_token_id: int,
        *,
        pad_to_multiple_of: int = 8,
        padding_side: str = "right",
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))
        self.padding_side = str(padding_side).lower()
        if self.padding_side not in ("right", "left"):
            raise ValueError(f"Invalid padding_side '{padding_side}'")

    def __call__(self, batch: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_raw = max(max(1, len(item["input_ids"])) for item in batch)
        mult = self.pad_to_multiple_of
        target_len = ((max_raw + mult - 1) // mult) * mult

        bsz = len(batch)
        input_ids = torch.full((bsz, target_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, target_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq = item["input_ids"]
            L = len(seq)
            if L == 0:
                continue
            t = torch.tensor(seq, dtype=torch.long)
            if self.padding_side == "right":
                input_ids[i, :L] = t
                attention_mask[i, :L] = 1
            else:
                input_ids[i, target_len - L :] = t
                attention_mask[i, target_len - L :] = 1

        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "y" in batch[0]:
            out["y"] = torch.tensor([int(item["y"]) for item in batch], dtype=torch.long)
        if "w" in batch[0]:
            out["w"] = torch.tensor([float(item["w"]) for item in batch], dtype=torch.float32)
        return out


def _extract_last_non_pad_hidden(
    hidden_f32: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract last non-pad token state safely under both right-padding and left-padding."""
    bsz, seq_len, _ = hidden_f32.shape
    pos = torch.arange(seq_len, device=hidden_f32.device, dtype=torch.long).unsqueeze(0)
    masked_pos = torch.where(attention_mask > 0, pos, torch.full_like(pos, -1))
    last_idx = masked_pos.max(dim=1).values.clamp(min=0, max=max(0, seq_len - 1))
    batch_idx = torch.arange(bsz, device=hidden_f32.device, dtype=torch.long)
    return hidden_f32[batch_idx, last_idx, :]


def _infer_hidden_size(backbone: nn.Module) -> int:
    cfg = getattr(backbone, "config", None)
    if cfg is not None:
        if getattr(cfg, "hidden_size", None) is not None:
            return int(cfg.hidden_size)
        txt_cfg = getattr(cfg, "text_config", None)
        if txt_cfg is not None and getattr(txt_cfg, "hidden_size", None) is not None:
            return int(txt_cfg.hidden_size)
    for attr in ("embed_tokens", "wte", "tok_embeddings"):
        mod = getattr(backbone, attr, None)
        if mod is not None and hasattr(mod, "weight"):
            return int(mod.weight.shape[1])
    raise ValueError("Unable to infer hidden_size from LLM backbone config.")


def _unwrap_text_backbone(model: nn.Module) -> nn.Module:
    """Unwrap multimodal, CausalLM, or SequenceClassification wrappers to bare text transformer."""
    # Gemma4ForConditionalGeneration / multimodal wrapper exposes .model.language_model or .language_model
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    # SequenceClassification (e.g., LlamaBidirectionalForSequenceClassification) or CausalLM wrappers
    if hasattr(model, "model") and (hasattr(model, "score") or hasattr(model, "classifier") or hasattr(model, "lm_head")):
        return model.model
    return model


def _load_tokenizer_local(
    local_dir: Path,
    *,
    trust_remote_code: bool,
) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(local_dir),
        local_files_only=True,
        trust_remote_code=bool(trust_remote_code),
    )
    if tok.pad_token_id is None:
        if tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        elif tok.unk_token_id is not None:
            tok.pad_token = tok.unk_token
        else:
            tok.add_special_tokens({"pad_token": "<|pad|>"})
    return tok


def load_peft_llm_backbone_local(
    local_dir: Path,
    *,
    precision_mode: str,
    trust_remote_code: bool,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_target_modules: Sequence[str],
    grad_checkpointing: bool,
) -> nn.Module:
    """Load local open-weight backbone from disk (`local_files_only=True`) and apply LoRA/QLoRA."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModel, AutoModelForSequenceClassification, BitsAndBytesConfig

    pm = str(precision_mode).strip().lower()
    is_kbit = pm in ("nf4", "nf4_qlora", "4bit")

    load_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": bool(trust_remote_code),
        "low_cpu_mem_usage": True,
    }
    if not trust_remote_code:
        load_kwargs["attn_implementation"] = "sdpa"
    if is_kbit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if torch.cuda.is_available():
            load_kwargs["device_map"] = {"": 0}
        load_kwargs["dtype"] = torch.bfloat16
    elif pm in ("bf16", "bf16_lora"):
        load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    else:
        load_kwargs["dtype"] = torch.float32

    def _load_with_cls(cls: Any) -> nn.Module:
        kw = dict(load_kwargs)
        try:
            return cls.from_pretrained(str(local_dir), **kw)
        except (TypeError, ValueError):
            kw.pop("attn_implementation", None)
            try:
                return cls.from_pretrained(str(local_dir), **kw)
            except TypeError:
                dtype_val = kw.pop("dtype", None)
                if dtype_val is not None:
                    kw["torch_dtype"] = dtype_val
                return cls.from_pretrained(str(local_dir), **kw)

    try:
        raw_model = _load_with_cls(AutoModel)
    except ValueError:
        raw_model = _load_with_cls(AutoModelForSequenceClassification)

    backbone = _unwrap_text_backbone(raw_model)
    if backbone is not raw_model:
        # Release unused multimodal / vision towers immediately
        del raw_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if hasattr(backbone, "config") and hasattr(backbone.config, "use_cache"):
        backbone.config.use_cache = False

    if is_kbit:
        backbone = prepare_model_for_kbit_training(
            backbone,
            use_gradient_checkpointing=bool(grad_checkpointing),
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        for p in backbone.parameters():
            p.requires_grad = False
        if grad_checkpointing and hasattr(backbone, "gradient_checkpointing_enable"):
            try:
                backbone.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                backbone.gradient_checkpointing_enable()
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()

    # Match requested target module leaf names against actual linear layers in backbone
    available_leaves = {
        name.split(".")[-1]
        for name, mod in backbone.named_modules()
        if ("Linear" in type(mod).__name__) and not isinstance(mod, nn.LayerNorm)
    }
    matched_targets = [m for m in lora_target_modules if m in available_leaves]
    if not matched_targets:
        matched_targets = sorted(
            {
                t
                for t in available_leaves
                if any(k in t.lower() for k in ("proj", "fc", "dense", "qkv"))
            }
        )
    if not matched_targets:
        raise ValueError(f"Could not locate any linear LoRA target modules in {local_dir}. Found leaves: {sorted(available_leaves)[:20]}")

    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=matched_targets,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
    )
    peft_backbone = get_peft_model(backbone, lora_cfg)
    return peft_backbone


class MultiTaskLLMRankerModel(nn.Module):
    """Unified Multi-Task Ranker on top of a PEFT LoRA / QLoRA LLM or Bidirectional Reranker."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        architecture_mode: str = "causal_last_token",
        dropout_ps: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
        yn_direction: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if architecture_mode not in _VALID_LLM_ARCH_MODES:
            raise ValueError(
                f"Unsupported architecture_mode '{architecture_mode}'. Expected one of {_VALID_LLM_ARCH_MODES}."
            )
        self.backbone = backbone
        self.architecture_mode = str(architecture_mode)
        hidden_size = _infer_hidden_size(backbone)

        if self.architecture_mode == "causal_last_token":
            pooled_dim = hidden_size
            self.attn_pool = None
        else:
            pooled_dim = 2 * hidden_size
            self.attn_pool = nn.Linear(hidden_size, 1, dtype=torch.float32)

        self.pool_norm = nn.LayerNorm(pooled_dim, dtype=torch.float32)
        self.dropouts = nn.ModuleList([nn.Dropout(float(p)) for p in dropout_ps])
        if len(self.dropouts) == 0:
            self.dropouts = nn.ModuleList([nn.Dropout(0.0)])

        self.ce_head = nn.Linear(pooled_dim, 5, dtype=torch.float32)
        self.ord_head = nn.Linear(pooled_dim, 4, dtype=torch.float32)
        self.gain_head = nn.Linear(pooled_dim, 1, dtype=torch.float32)

        if yn_direction is not None:
            self.register_buffer("yn_direction", yn_direction.float().view(-1))
            self.yn_ce = nn.Linear(1, 5, bias=False, dtype=torch.float32)
            self.yn_ord = nn.Linear(1, 4, bias=False, dtype=torch.float32)
            self.yn_gain = nn.Linear(1, 1, bias=False, dtype=torch.float32)
            with torch.no_grad():
                self.yn_ce.weight.copy_(torch.tensor([[-0.2], [-0.1], [0.0], [0.1], [0.2]], dtype=torch.float32))
                self.yn_ord.weight.copy_(torch.full((4, 1), 0.15, dtype=torch.float32))
                self.yn_gain.weight.fill_(0.15)
        else:
            self.register_buffer("yn_direction", None)
            self.yn_ce = None
            self.yn_ord = None
            self.yn_gain = None

    def move_to_device(self, device: torch.device, *, is_kbit: bool = False) -> "MultiTaskLLMRankerModel":
        """Move model safely to `device`, keeping 4-bit/8-bit bnb backbone placement untouched."""
        if is_kbit:
            if self.attn_pool is not None:
                self.attn_pool.to(device)
            self.pool_norm.to(device)
            self.ce_head.to(device)
            self.ord_head.to(device)
            self.gain_head.to(device)
            if self.yn_direction is not None:
                self.yn_direction = self.yn_direction.to(device)
            if self.yn_ce is not None:
                self.yn_ce.to(device)
            if self.yn_ord is not None:
                self.yn_ord.to(device)
            if self.yn_gain is not None:
                self.yn_gain.to(device)
            return self
        return self.to(device)

    def _forward_backbone(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        base = self.backbone.get_base_model() if hasattr(self.backbone, "get_base_model") else self.backbone
        try:
            outputs = base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                return_dict=True,
                use_cache=False,
            )
        except TypeError:
            outputs = base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
            )
        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            return outputs.last_hidden_state
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            return outputs.hidden_states[-1]
        return outputs[0]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> MultiTaskEncoderOutput:
        hidden = self._forward_backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden_f32 = hidden.float()
        mask_f32 = attention_mask.float()

        last_hidden = _extract_last_non_pad_hidden(hidden_f32, attention_mask)

        if self.architecture_mode == "causal_last_token":
            pooled = self.pool_norm(last_hidden)
        else:
            mask_exp = mask_f32.unsqueeze(-1)
            second_hidden = (hidden_f32 * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-6)
            pooled = self.pool_norm(torch.cat([last_hidden, second_hidden], dim=-1))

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

        ce_out = ce_acc / n_drops
        ord_out = ord_acc / n_drops
        gain_logit = gain_acc / n_drops

        if self.yn_direction is not None and self.yn_ce is not None:
            yn_raw = torch.matmul(last_hidden, self.yn_direction).clamp(-20.0, 20.0).unsqueeze(-1)
            ce_out = ce_out + self.yn_ce(yn_raw)
            ord_out = ord_out + self.yn_ord(yn_raw)
            gain_logit = gain_logit + self.yn_gain(yn_raw)

        return MultiTaskEncoderOutput(
            ce_logits=ce_out,
            ord_logits=ord_out,
            aux_gain=torch.sigmoid(gain_logit.squeeze(-1)),
        )


def build_lora_head_param_groups(
    model: MultiTaskLLMRankerModel,
    *,
    lr_lora: float,
    lr_head: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups cleanly separating LoRA adapters and float32 heads."""
    lora_decay: list[torch.nn.Parameter] = []
    lora_no_decay: list[torch.nn.Parameter] = []
    head_decay: list[torch.nn.Parameter] = []
    head_no_decay: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        nl = name.lower()
        is_no_decay = ("bias" in nl) or ("norm" in nl) or (param.ndim < 2)
        if name.startswith("backbone."):
            if is_no_decay:
                lora_no_decay.append(param)
            else:
                lora_decay.append(param)
        else:
            if is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)

    groups: list[dict[str, Any]] = []
    wd = float(weight_decay)
    if lora_decay:
        groups.append({"params": lora_decay, "lr": float(lr_lora), "weight_decay": wd, "role": "lora_decay"})
    if lora_no_decay:
        groups.append({"params": lora_no_decay, "lr": float(lr_lora), "weight_decay": 0.0, "role": "lora_no_decay"})
    if head_decay:
        groups.append({"params": head_decay, "lr": float(lr_head), "weight_decay": wd, "role": "head_decay"})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": float(lr_head), "weight_decay": 0.0, "role": "head_no_decay"})
    return groups


def _tokenize_prompt_list(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    max_length: int,
    preserve_suffix: str | None = None,
) -> list[list[int]]:
    """Pre-tokenize prompts without padding; when `preserve_suffix` is given, truncate body so suffix stays intact."""
    if not preserve_suffix:
        enc = tokenizer(
            list(texts),
            padding=False,
            truncation=True,
            max_length=int(max_length),
            return_token_type_ids=False,
        )
        return [list(ids) for ids in enc["input_ids"]]

    suffix_ids = list(tokenizer.encode(preserve_suffix, add_special_tokens=False))
    body_budget = max(16, int(max_length) - len(suffix_ids))
    bodies = [
        txt[: -len(preserve_suffix)] if txt.endswith(preserve_suffix) else txt
        for txt in texts
    ]
    enc = tokenizer(
        bodies,
        padding=False,
        truncation=True,
        max_length=body_budget,
        add_special_tokens=False,
        return_token_type_ids=False,
    )
    return [list(ids) + suffix_ids for ids in enc["input_ids"]]


def _eval_llm_batches_length_sorted(
    model: MultiTaskLLMRankerModel,
    ids_list: Sequence[list[int]],
    *,
    collator: DynamicPadCollator,
    batch_size: int,
    device: torch.device,
    use_cuda: bool,
    use_bf16: bool,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run length-sorted inference for maximal throughput and restore exact original row order."""
    n = len(ids_list)
    if n == 0:
        return (
            np.empty((0, 5), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    order = np.argsort([len(s) for s in ids_list], kind="stable")
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    sorted_ids = [ids_list[int(i)] for i in order.tolist()]

    eval_ds = _TokenizedListDataset(sorted_ids)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(4, int(batch_size) * 2),
        shuffle=False,
        collate_fn=collator,
        num_workers=int(num_workers),
    )
    ce_chunks: list[np.ndarray] = []
    ord_chunks: list[np.ndarray] = []
    mu_chunks: list[np.ndarray] = []

    autocast_enabled = bool(use_cuda and use_bf16)
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for batch in eval_loader:
            b_ids = batch["input_ids"].to(device)
            b_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
                out = model(b_ids, b_mask)
            ce_chunks.append(out.ce_logits.float().cpu().numpy())
            ord_chunks.append(out.ord_logits.float().cpu().numpy())
            mu_chunks.append(out.aux_gain.float().cpu().numpy())
    if was_training:
        model.train()

    ce_sorted = np.vstack(ce_chunks)
    ord_sorted = np.vstack(ord_chunks)
    mu_sorted = np.concatenate(mu_chunks)
    return ce_sorted[inv_order], ord_sorted[inv_order], mu_sorted[inv_order]


def _compute_zero_shot_yn_auc(
    model: MultiTaskLLMRankerModel,
    ids_list: Sequence[list[int]],
    y_true: np.ndarray,
    *,
    collator: DynamicPadCollator,
    batch_size: int,
    device: torch.device,
    use_cuda: bool,
    use_bf16: bool,
    num_workers: int = 0,
) -> float | None:
    """Measure pre-training zero-shot ROC-AUC from `(last_hidden @ yn_direction)` if present."""
    if model.yn_direction is None or len(ids_list) == 0:
        return None
    yw = (np.asarray(y_true, dtype=np.int64) > 1).astype(np.int64)
    if len(np.unique(yw)) < 2:
        return None

    n = len(ids_list)
    order = np.argsort([len(s) for s in ids_list], kind="stable")
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    eval_ds = _TokenizedListDataset([ids_list[int(i)] for i in order.tolist()])
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(4, int(batch_size) * 2),
        shuffle=False,
        collate_fn=collator,
        num_workers=int(num_workers),
    )
    autocast_enabled = bool(use_cuda and use_bf16)
    was_training = model.training
    model.eval()
    scores_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in eval_loader:
            b_ids = batch["input_ids"].to(device)
            b_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
                hid = model._forward_backbone(input_ids=b_ids, attention_mask=b_mask)
            last_h = _extract_last_non_pad_hidden(hid.float(), b_mask)
            yn_s = torch.matmul(last_h, model.yn_direction).float().cpu().numpy()
            scores_chunks.append(yn_s)
    if was_training:
        model.train()
    scores = np.concatenate(scores_chunks)[inv_order]
    return float(roc_auc_score(yw, scores))


def _extract_trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot ONLY trainable parameters (`requires_grad=True`) on CPU (~tens of MB)."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def _load_trainable_state_dict(model: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    """Copy trainable parameters back onto `model` on `device`."""
    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for name, tensor_cpu in state.items():
            if name in param_map:
                p = param_map[name]
                p.copy_(tensor_cpu.to(device=p.device, dtype=p.dtype))


def _fold_preds_from_npz(path: Path) -> FoldPredictions:
    with np.load(path, allow_pickle=False) as d:
        return FoldPredictions(
            probs_blend=np.asarray(d["probs_blend"], dtype=np.float64),
            probs_ce=np.asarray(d["probs_ce"], dtype=np.float64),
            probs_ord=np.asarray(d["probs_ord"], dtype=np.float64),
            logits_ce=np.asarray(d["logits_ce"], dtype=np.float64),
            logits_ord=np.asarray(d["logits_ord"], dtype=np.float64),
            mu_head=np.asarray(d["mu_head"], dtype=np.float64),
        )


def _save_fold_preds_to_ckpt(
    ckpt_dir: Path,
    tag: str,
    val_preds: FoldPredictions,
    test_preds: FoldPredictions | None,
    meta: dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    va_path = ckpt_dir / f"{tag}_val.npz"
    np.savez_compressed(
        va_path,
        probs_blend=val_preds.probs_blend,
        probs_ce=val_preds.probs_ce,
        probs_ord=val_preds.probs_ord,
        logits_ce=val_preds.logits_ce,
        logits_ord=val_preds.logits_ord,
        mu_head=val_preds.mu_head,
    )
    if test_preds is not None:
        te_path = ckpt_dir / f"{tag}_test.npz"
        np.savez_compressed(
            te_path,
            probs_blend=test_preds.probs_blend,
            probs_ce=test_preds.probs_ce,
            probs_ord=test_preds.probs_ord,
            logits_ce=test_preds.logits_ce,
            logits_ord=test_preds.logits_ord,
            mu_head=test_preds.mu_head,
        )
    (ckpt_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _try_load_fold_ckpt(
    ckpt_dir: Path,
    tag: str,
    *,
    need_test: bool,
) -> tuple[FoldPredictions, FoldPredictions | None] | None:
    va_path = ckpt_dir / f"{tag}_val.npz"
    te_path = ckpt_dir / f"{tag}_test.npz"
    if not va_path.exists():
        return None
    if need_test and not te_path.exists():
        return None
    val_preds = _fold_preds_from_npz(va_path)
    test_preds = _fold_preds_from_npz(te_path) if (need_test and te_path.exists()) else None
    return val_preds, test_preds


def _train_predict_llm_fold(
    *,
    local_model_dir: Path,
    tokenizer: Any,
    cards_tr: Sequence[str],
    cards_te: Sequence[str],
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
    lr_lora_override: float | None = None,
    log_zero_shot: bool = False,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    deep_v3: pd.DataFrame | None = None,
    rag_emb_tr: np.ndarray | None = None,
    rag_emb_te: np.ndarray | None = None,
    dup_groups: np.ndarray | None = None,
) -> tuple[FoldPredictions, FoldPredictions | None, float]:
    """Fine-tune one fold using dynamic padding, SWA-Lite trainable state averaging, and zero-leakage prompts."""
    from transformers import get_cosine_schedule_with_warmup

    t_fold = time.perf_counter()
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")

    if use_cuda and bool(model_cfg.get("use_tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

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

    prompt_template = str(model_cfg["prompt_template"])
    top_l5 = int(model_cfg.get("persona_top_l5", 20))
    top_l1 = int(model_cfg.get("persona_top_l1", 15))
    max_features = int(model_cfg.get("persona_max_features", 3000))
    min_df = int(model_cfg.get("persona_min_df", 2))
    max_length = int(model_cfg.get("max_length", 1024))

    # Zero-leakage fold-local persona / Venue-RAG queries
    if prompt_template == "nemotron_venue_rag_v4":
        if train_df is None or rag_emb_tr is None or dup_groups is None:
            raise ValueError(
                "nemotron_venue_rag_v4 requires train_df, rag_emb_tr, and dup_groups."
            )
        rag_l5 = int(model_cfg.get("rag_top_k_l5", 2))
        rag_l1 = int(model_cfg.get("rag_top_k_l1", 2))
        _, sub_tr_prompts = build_llm_fold_prompt_texts(
            cards_tr,
            y_all,
            sub_tr_global,
            sub_tr_global,
            prompt_template=prompt_template,
            max_features=max_features,
            min_df=min_df,
            train_df=train_df,
            deep_v3=deep_v3,
            rag_emb_tr=rag_emb_tr,
            rag_emb_te=rag_emb_te,
            dup_groups=dup_groups,
            is_test_query=False,
            rag_top_k_l5=rag_l5,
            rag_top_k_l1=rag_l1,
        )
        _, sub_va_prompts = build_llm_fold_prompt_texts(
            cards_tr,
            y_all,
            sub_tr_global,
            sub_va_global,
            prompt_template=prompt_template,
            max_features=max_features,
            min_df=min_df,
            train_df=train_df,
            deep_v3=deep_v3,
            rag_emb_tr=rag_emb_tr,
            rag_emb_te=rag_emb_te,
            dup_groups=dup_groups,
            is_test_query=False,
            rag_top_k_l5=rag_l5,
            rag_top_k_l1=rag_l1,
        )
        _, va_prompts = build_llm_fold_prompt_texts(
            cards_tr,
            y_all,
            tr_idx,
            va_idx,
            prompt_template=prompt_template,
            max_features=max_features,
            min_df=min_df,
            train_df=train_df,
            deep_v3=deep_v3,
            rag_emb_tr=rag_emb_tr,
            rag_emb_te=rag_emb_te,
            dup_groups=dup_groups,
            is_test_query=False,
            rag_top_k_l5=rag_l5,
            rag_top_k_l1=rag_l1,
        )
        te_prompts: list[str] = []
        if eval_test:
            if test_df is None or rag_emb_te is None:
                raise ValueError("nemotron_venue_rag_v4 eval_test requires test_df and rag_emb_te.")
            te_venues = test_df["venue"].fillna("").astype(str).tolist()
            _, te_prompts = build_llm_fold_prompt_texts(
                cards_tr,
                y_all,
                tr_idx,
                np.arange(len(cards_te), dtype=np.int64),
                prompt_template=prompt_template,
                max_features=max_features,
                min_df=min_df,
                train_df=train_df,
                deep_v3=deep_v3,
                rag_emb_tr=rag_emb_tr,
                rag_emb_te=rag_emb_te,
                dup_groups=dup_groups,
                venues_query=te_venues,
                target_cards=cards_te,
                is_test_query=True,
                rag_top_k_l5=rag_l5,
                rag_top_k_l1=rag_l1,
            )
    else:
        persona_str, sub_tr_prompts = build_llm_fold_prompt_texts(
            cards_tr,
            y_all,
            sub_tr_global,
            sub_tr_global,
            prompt_template=prompt_template,
            top_l5=top_l5,
            top_l1=top_l1,
            max_features=max_features,
            min_df=min_df,
        )
        sub_va_prompts = [
            format_llm_prompt_with_persona(persona_str, cards_tr[int(i)], prompt_template=prompt_template)
            for i in sub_va_global.tolist()
        ]
        va_prompts = [
            format_llm_prompt_with_persona(persona_str, cards_tr[int(i)], prompt_template=prompt_template)
            for i in va_idx.tolist()
        ]
        te_prompts = (
            [
                format_llm_prompt_with_persona(persona_str, card, prompt_template=prompt_template)
                for card in cards_te
            ]
            if eval_test
            else []
        )

    preserve_suffix = _PROMPT_PRESERVE_SUFFIX.get(prompt_template)
    sub_tr_ids = _tokenize_prompt_list(
        tokenizer, sub_tr_prompts, max_length=max_length, preserve_suffix=preserve_suffix
    )
    sub_va_ids = _tokenize_prompt_list(
        tokenizer, sub_va_prompts, max_length=max_length, preserve_suffix=preserve_suffix
    )
    va_ids = _tokenize_prompt_list(
        tokenizer, va_prompts, max_length=max_length, preserve_suffix=preserve_suffix
    )
    te_ids: list[list[int]] | None = None
    if eval_test:
        te_ids = _tokenize_prompt_list(
            tokenizer, te_prompts, max_length=max_length, preserve_suffix=preserve_suffix
        )

    precision_mode = str(model_cfg.get("preferred_mode", "bf16_lora"))
    if precision_mode == "auto_from_smoke_test":
        precision_mode = "nf4_qlora"
    if not use_cuda:
        precision_mode = "fp32"
    use_bf16 = bool(use_cuda and precision_mode in ("bf16_lora", "nf4_qlora", "bf16", "4bit"))

    is_kbit = precision_mode in ("nf4", "nf4_qlora", "4bit")
    backbone = load_peft_llm_backbone_local(
        local_dir=local_model_dir,
        precision_mode=precision_mode,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        lora_r=int(model_cfg.get("lora_r", 16)),
        lora_alpha=int(model_cfg.get("lora_alpha", 32)),
        lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
        lora_target_modules=list(model_cfg.get("lora_target_modules", [])),
        grad_checkpointing=bool(model_cfg.get("gradient_checkpointing", True)),
    )
    if hasattr(backbone, "config") and getattr(backbone.config, "pad_token_id", None) is None:
        backbone.config.pad_token_id = int(tokenizer.pad_token_id)

    yn_vec: torch.Tensor | None = None
    if prompt_template == "qwen3_reranker_v4":
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        unk_id = getattr(tokenizer, "unk_token_id", -1)
        base_m = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
        emb_layer = base_m.get_input_embeddings() if hasattr(base_m, "get_input_embeddings") else None
        if (
            isinstance(yes_id, int)
            and isinstance(no_id, int)
            and yes_id >= 0
            and no_id >= 0
            and yes_id != no_id
            and yes_id != unk_id
            and no_id != unk_id
            and emb_layer is not None
            and hasattr(emb_layer, "weight")
        ):
            w_emb = emb_layer.weight
            yn_vec = ((w_emb[yes_id].detach().float() - w_emb[no_id].detach().float()) / 10.0).cpu()

    model = MultiTaskLLMRankerModel(
        backbone=backbone,
        architecture_mode=str(model_cfg.get("architecture_mode", "causal_last_token")),
        dropout_ps=[float(p) for p in model_cfg.get("multi_sample_dropouts", (0.1, 0.2, 0.3, 0.4, 0.5))],
        yn_direction=yn_vec,
    ).move_to_device(device, is_kbit=is_kbit)

    lr_lora = float(lr_lora_override if lr_lora_override is not None else model_cfg["lr_lora"])
    lr_head = float(model_cfg["lr_head"])
    weight_decay = float(model_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(model_cfg.get("warmup_ratio", 0.10))
    grad_clip = float(model_cfg.get("grad_clip", 1.0))
    label_smoothing = float(model_cfg.get("label_smoothing", 0.03))
    loss_weights = {k: float(v) for k, v in dict(model_cfg["loss_weights"]).items()}
    pairwise_margin = float(model_cfg.get("pairwise_margin", 0.15))
    pairwise_high_low_weight = float(model_cfg.get("pairwise_high_low_weight", 2.0))
    pairwise_queue_size = max(0, int(model_cfg.get("pairwise_queue_size", 24)))
    batch_size = int(model_cfg.get("batch_size", 2))
    grad_accum_steps = max(1, int(model_cfg.get("grad_accum_steps", 8)))
    epochs = int(model_cfg.get("epochs", 4))
    eval_per_epoch = max(1, int(model_cfg.get("eval_per_epoch", 2)))
    patience_evals = max(1, int(model_cfg.get("patience_evals", 4)))
    blend_alpha = float(model_cfg.get("ce_ord_blend_alpha", 0.50))
    sel_nll_weight = float(model_cfg.get("sel_nll_weight", 1.0))
    sel_auc_weight = float(model_cfg.get("sel_auc_weight", 0.35))
    swa_top_k = max(1, int(model_cfg.get("swa_top_k_checkpoints", 2)))
    num_workers = int(model_cfg.get("num_workers", 0))
    pad_mult = int(model_cfg.get("pad_to_multiple_of", 8))

    collator = DynamicPadCollator(
        pad_token_id=int(tokenizer.pad_token_id),
        pad_to_multiple_of=pad_mult,
        padding_side="right",
    )
    ds_tr = _TokenizedListDataset(sub_tr_ids, y=y_all[sub_tr_global], w=sub_tr_w)
    train_lengths = [len(seq) for seq in sub_tr_ids]
    batch_sampler = LengthBucketBatchSampler(
        train_lengths,
        batch_size=min(batch_size, max(1, len(ds_tr))),
        seed=int(seed),
        jitter_tokens=64.0,
    )
    loader_tr = DataLoader(
        ds_tr,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=num_workers,
    )

    param_groups = build_lora_head_param_groups(
        model,
        lr_lora=lr_lora,
        lr_head=lr_head,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups)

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

    y_sub_va = y_all[sub_va_global]
    if log_zero_shot and model.yn_direction is not None:
        zs_auc = _compute_zero_shot_yn_auc(
            model,
            sub_va_ids,
            y_sub_va,
            collator=collator,
            batch_size=batch_size,
            device=device,
            use_cuda=use_cuda,
            use_bf16=use_bf16,
            num_workers=num_workers,
        )
        if zs_auc is not None:
            _LOGGER.info("  [zero-shot yes/no sanity] inner-val AUC=%.5f (n=%d)", zs_auc, len(sub_va_global))

    best_sel_score = float("inf")
    best_state = _extract_trainable_state_dict(model)
    top_checkpoints: list[tuple[float, dict[str, torch.Tensor]]] = []
    no_improve = 0
    stop_training = False

    def _run_inner_val_check(cur_epoch_frac: float) -> bool:
        nonlocal best_sel_score, best_state, no_improve
        if len(y_sub_va) == 0:
            best_state = _extract_trainable_state_dict(model)
            return False
        va_ce, va_ord, _ = _eval_llm_batches_length_sorted(
            model,
            sub_va_ids,
            collator=collator,
            batch_size=batch_size,
            device=device,
            use_cuda=use_cuda,
            use_bf16=use_bf16,
            num_workers=num_workers,
        )
        probs_blend, _, _ = _logits_to_ce_and_ord_probs(va_ce, va_ord, blend_alpha)
        val_nll = float(log_loss(y_sub_va, probs_blend, labels=[1, 2, 3, 4, 5]))
        y_worth = (y_sub_va > 1).astype(np.int64)
        p_worth = np.clip(1.0 - probs_blend[:, 0], 0.0, 1.0)
        val_auc = float(roc_auc_score(y_worth, p_worth)) if len(np.unique(y_worth)) > 1 else 0.5
        sel_score = sel_nll_weight * val_nll - sel_auc_weight * val_auc

        ckpt_state: dict[str, torch.Tensor] | None = None
        if swa_top_k > 1:
            if len(top_checkpoints) < swa_top_k or sel_score < top_checkpoints[-1][0]:
                ckpt_state = _extract_trainable_state_dict(model)
                top_checkpoints.append((float(sel_score), ckpt_state))
                top_checkpoints.sort(key=lambda item: item[0])
                if len(top_checkpoints) > swa_top_k:
                    del top_checkpoints[swa_top_k:]

        if sel_score < best_sel_score - 1e-6:
            best_sel_score = sel_score
            best_state = ckpt_state if ckpt_state is not None else _extract_trainable_state_dict(model)
            no_improve = 0
        else:
            no_improve += 1
        _LOGGER.info(
            "  [inner-eval ep=%.2f] val_nll=%.4f val_auc=%.4f sel=%.5f (best=%.5f, no_imp=%d/%d)",
            cur_epoch_frac,
            val_nll,
            val_auc,
            sel_score,
            best_sel_score,
            no_improve,
            patience_evals,
        )
        return no_improve >= patience_evals

    for _epoch in range(epochs):
        if stop_training:
            break
        batch_sampler.set_epoch(_epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        opt_step_in_epoch = 0
        bank_g_q: torch.Tensor | None = None
        bank_y_q: torch.Tensor | None = None
        bank_w_q: torch.Tensor | None = None

        for batch_idx, batch in enumerate(loader_tr):
            b_ids = batch["input_ids"].to(device)
            b_mask = batch["attention_mask"].to(device)
            b_y = batch["y"].to(device)
            b_w = batch["w"].to(device)

            chunk_start = (batch_idx // grad_accum_steps) * grad_accum_steps
            chunk_len = min(grad_accum_steps, n_batches - chunk_start)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
            (loss / float(max(1, chunk_len))).backward()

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
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=grad_clip,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step_in_epoch += 1

                if opt_step_in_epoch in eval_opt_steps_in_epoch:
                    ep_frac = float(_epoch) + float(opt_step_in_epoch) / float(max(1, n_opt_steps_epoch))
                    if _run_inner_val_check(ep_frac):
                        stop_training = True
                        break

    if swa_top_k > 1 and len(top_checkpoints) >= 2:
        used_ckpts = top_checkpoints[:swa_top_k]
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
            "SWA-Lite averaged top-%d LoRA+head checkpoints (scores=%s)",
            len(used_ckpts),
            [round(sc, 5) for sc, _ in used_ckpts],
        )
    top_checkpoints.clear()

    _load_trainable_state_dict(model, best_state, device=device)
    del best_state

    va_ce, va_ord, va_mu_head = _eval_llm_batches_length_sorted(
        model,
        va_ids,
        collator=collator,
        batch_size=batch_size,
        device=device,
        use_cuda=use_cuda,
        use_bf16=use_bf16,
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
    if eval_test and te_ids is not None:
        te_ce, te_ord, te_mu_head = _eval_llm_batches_length_sorted(
            model,
            te_ids,
            collator=collator,
            batch_size=batch_size,
            device=device,
            use_cuda=use_cuda,
            use_bf16=use_bf16,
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

    elapsed_s = float(time.perf_counter() - t_fold)
    del model, backbone, optimizer, scheduler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return val_preds, test_preds, elapsed_s


def _load_clean_and_enrichment_data(
    cfg: ProjectConfig,
    s12_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    id_thresh = int(s12_cfg["id_threshold"])
    s1_dir = Path(s12_cfg["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    p_te = s1_dir / "test_clean.parquet"
    if p_tr.exists() and p_te.exists():
        train_df = pd.read_parquet(p_tr)
        test_df = pd.read_parquet(p_te)
    else:
        raw_tr, raw_te, _ = load_raw_datasets(cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
        test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

    doi_tr_p = s1_dir / "doi_forensics_train.parquet"
    doi_te_p = s1_dir / "doi_forensics_test.parquet"
    if doi_tr_p.exists() and doi_te_p.exists():
        doi_tr_df = pd.read_parquet(doi_tr_p)
        doi_te_df = pd.read_parquet(doi_te_p)
    else:
        doi_tr_df, doi_te_df = build_doi_forensic_features(train_df, test_df, cfg)

    enr_p = Path(s12_cfg["external_enrichment_path"])
    enr_tr = enr_te = None
    if enr_p.exists():
        enr_all = pd.read_parquet(enr_p)
        if "split" in enr_all.columns:
            enr_tr = enr_all[enr_all["split"] == "train"].sort_values("row_idx").reset_index(drop=True)
            enr_te = enr_all[enr_all["split"] == "test"].sort_values("row_idx").reset_index(drop=True)
        else:
            enr_tr = enr_all.iloc[: len(train_df)].reset_index(drop=True)
            enr_te = enr_all.iloc[len(train_df) : len(train_df) + len(test_df)].reset_index(drop=True)

    v3_p = Path(s12_cfg["deep_enrichment_v3_path"])
    deep_v3 = pd.read_parquet(v3_p) if v3_p.exists() else None
    return train_df, test_df, doi_tr_df, doi_te_df, enr_tr, enr_te, deep_v3


def train_or_load_session12_single_llm(
    model_name: str,
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session12_m5.yaml",
    force_retrain: bool = False,
    fold0_only: bool = False,
) -> ModelResult | None:
    """Train (or load cached) one M5 open-weight LLM/Reranker on L1 Joint-2494 + L2 Author-GroupKFold."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_llm_config(active_cfg, config_path=config_path)
    if model_name not in s12["models"]:
        raise KeyError(f"Unknown M5 LLM model '{model_name}'. Available: {list(s12['models'].keys())}")

    model_cfg = dict(s12["models"][model_name])
    if not bool(model_cfg.get("enabled", True)):
        _LOGGER.info("[%s] Disabled in config (enabled=false); skipping training.", model_name)
        return None
    save_dir = Path(s12["models_s12_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    npz_path = save_dir / f"{model_name}.npz"
    json_path = save_dir / f"{model_name}.json"
    status_path = save_dir / f"{model_name}_status.json"

    if not force_retrain and npz_path.exists() and json_path.exists():
        from src.models.base import load_model_result
        res = load_model_result(model_name, save_dir)
        _LOGGER.info("[%s] Loaded cached M5 LLM artifact from %s", model_name, npz_path)
        return res

    if not force_retrain and status_path.exists():
        try:
            st_obj = json.loads(status_path.read_text(encoding="utf-8"))
            if st_obj.get("status") == "ABORTED_FOLD0_GUARD":
                _LOGGER.warning("[%s] Skipping previously Fold-0 aborted model.", model_name)
                return None
        except Exception:
            pass

    rt_profile = profile if profile is not None else detect_hardware_profile()
    if not rt_profile.use_gpu:
        raise RuntimeError(
            f"[{model_name}] Training open-weight LLM requires GPU/PC mode (and cached artifacts for laptop CPU mode)."
        )

    local_dir, active_repo = resolve_local_model_dir(s12["external_llm_models_dir"], model_cfg)
    tokenizer = _load_tokenizer_local(
        local_dir,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )

    train_df, test_df, doi_tr_df, doi_te_df, enr_tr, enr_te, deep_v3 = _load_clean_and_enrichment_data(
        active_cfg, s12
    )
    cards_tr, cards_te = build_llm_rich_v4_paper_cards(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_tr_df,
        doi_test_df=doi_te_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=deep_v3,
        deep_v3_te=deep_v3,
        max_authors=int(model_cfg.get("max_authors_prompt", 6)),
        max_topics=int(model_cfg.get("max_topics_prompt", 5)),
        max_venues=int(model_cfg.get("max_venues_prompt", 4)),
    )

    base_seed = int(s12["seed"])
    id_thresh = int(s12["id_threshold"])
    n_splits = int(s12["n_splits"])
    w_lt713 = float(s12["w_lt713"])
    dup_weight = float(s12["dup_weight"])
    inner_val_frac = float(s12["inner_val_frac"])
    n_trials = int(s12["n_sim_trials"])
    target_eval_n = int(s12["target_eval_n"])
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)

    splits_l1 = build_joint_2494_l1_splits(
        train_df,
        n_splits=n_splits,
        seed=base_seed,
        w_lt713=w_lt713,
        dup_weight=dup_weight,
        id_threshold=id_thresh,
    )
    splits_l2 = build_layer2_author_group_splits(
        train_df,
        n_splits=n_splits,
        seed=base_seed,
        w_lt713=w_lt713,
        id_threshold=id_thresh,
    )

    l1_seeds = [int(s) for s in model_cfg.get("l1_seeds", [42])]
    l2_seeds = [int(s) for s in model_cfg.get("l2_seeds", [42])]
    fold0_min_auc = float(model_cfg.get("fold0_min_auc", 0.805))
    fold0_hard_abort_auc = float(model_cfg.get("fold0_hard_abort_auc", 0.775))
    fallback_lr_lora = model_cfg.get("fallback_lr_lora")
    graceful_abort = bool(model_cfg.get("graceful_abort_on_guard", True))

    ckpt_dir = save_dir / model_name / "fold_ckpts"
    if force_retrain and ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    rag_emb_tr: np.ndarray | None = None
    rag_emb_te: np.ndarray | None = None
    dup_groups_tr: np.ndarray | None = None
    if str(model_cfg.get("prompt_template", "")) == "nemotron_venue_rag_v4":
        rag_rel = str(model_cfg.get("rag_embeddings_path", "artifacts/session5/embeddings/bge_large__view_f.npz"))
        rag_p = Path(rag_rel) if Path(rag_rel).is_absolute() else (active_cfg.project_root / rag_rel)
        rag_emb_tr, rag_emb_te = _load_rag_embeddings_aligned(rag_p, train_df, test_df)
        dup_groups_tr = build_duplicate_group_ids(train_df)

    torch.cuda.reset_peak_memory_stats()
    l1_va_idx: list[np.ndarray] = []
    l1_va_preds: list[FoldPredictions] = []
    l1_te_preds: list[FoldPredictions] = []
    l2_va_idx: list[np.ndarray] = []
    l2_va_preds: list[FoldPredictions] = []
    chosen_lr_lora = float(model_cfg["lr_lora"])
    aborted = False
    abort_reason = ""
    fold0_auc_observed = 0.0

    with resource_monitor(f"train_m5_llm_{model_name}", _LOGGER) as st:
        # L1 5-fold Joint Full-2494
        for fold_k, sp in enumerate(splits_l1):
            va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
            va_seed_list: list[FoldPredictions] = []
            te_seed_list: list[FoldPredictions] = []

            for s_idx, run_seed in enumerate(l1_seeds):
                tag = f"l1_fold{fold_k}_seed{run_seed}"
                loaded = _try_load_fold_ckpt(ckpt_dir, tag, need_test=True)
                if loaded is not None:
                    va_p, te_p = loaded
                    assert te_p is not None
                    meta_p = ckpt_dir / f"{tag}_meta.json"
                    if fold_k == 0 and s_idx == 0 and meta_p.exists():
                        try:
                            meta_obj = json.loads(meta_p.read_text(encoding="utf-8"))
                            if "lr_lora" in meta_obj:
                                chosen_lr_lora = float(meta_obj["lr_lora"])
                        except Exception:
                            pass
                    _LOGGER.info("[%s] Resumed %s from checkpoint (lr_lora=%.2e)", model_name, tag, chosen_lr_lora)
                else:
                    va_p, te_p, elapsed_s = _train_predict_llm_fold(
                        local_model_dir=local_dir,
                        tokenizer=tokenizer,
                        cards_tr=cards_tr,
                        cards_te=cards_te,
                        tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                        va_idx=va_idx_arr,
                        w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                        y_all=y_all,
                        ids_all=ids_all,
                        profile=rt_profile,
                        model_cfg=model_cfg,
                        id_threshold=id_thresh,
                        inner_val_frac=inner_val_frac,
                        seed=int(run_seed) + fold_k * 10 + s_idx,
                        eval_test=True,
                        lr_lora_override=chosen_lr_lora,
                        log_zero_shot=(fold_k == 0 and s_idx == 0),
                        train_df=train_df,
                        test_df=test_df,
                        deep_v3=deep_v3,
                        rag_emb_tr=rag_emb_tr,
                        rag_emb_te=rag_emb_te,
                        dup_groups=dup_groups_tr,
                    )
                    assert te_p is not None

                    # Fold-0 Guard check on first seed
                    if fold_k == 0 and s_idx == 0:
                        ge_f0 = ids_all[va_idx_arr] >= id_thresh
                        y_f0 = y_all[va_idx_arr[ge_f0]]
                        p_f0 = va_p.probs_blend[ge_f0]
                        yw_f0 = (y_f0 > 1).astype(np.int64)
                        fold0_auc_observed = (
                            float(roc_auc_score(yw_f0, 1.0 - p_f0[:, 0]))
                            if len(np.unique(yw_f0)) > 1
                            else 0.5
                        )
                        _LOGGER.info("[%s] Fold-0 L1 AUC=%.5f (guard min=%.3f, hard_abort=%.3f)", model_name, fold0_auc_observed, fold0_min_auc, fold0_hard_abort_auc)
                        if fold0_auc_observed < fold0_min_auc and fallback_lr_lora is not None:
                            fb_lr = float(fallback_lr_lora)
                            _LOGGER.warning("[%s] Fold-0 AUC %.5f < %.3f -> retrying Fold-0 with fallback_lr_lora=%.2e", model_name, fold0_auc_observed, fold0_min_auc, fb_lr)
                            va_fb, te_fb, elapsed_fb = _train_predict_llm_fold(
                                local_model_dir=local_dir,
                                tokenizer=tokenizer,
                                cards_tr=cards_tr,
                                cards_te=cards_te,
                                tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                                va_idx=va_idx_arr,
                                w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                                y_all=y_all,
                                ids_all=ids_all,
                                profile=rt_profile,
                                model_cfg=model_cfg,
                                id_threshold=id_thresh,
                                inner_val_frac=inner_val_frac,
                                seed=int(run_seed) + fold_k * 10 + s_idx,
                                eval_test=True,
                                lr_lora_override=fb_lr,
                                train_df=train_df,
                                test_df=test_df,
                                deep_v3=deep_v3,
                                rag_emb_tr=rag_emb_tr,
                                rag_emb_te=rag_emb_te,
                                dup_groups=dup_groups_tr,
                            )
                            assert te_fb is not None
                            auc_fb = (
                                float(roc_auc_score(yw_f0, 1.0 - va_fb.probs_blend[ge_f0][:, 0]))
                                if len(np.unique(yw_f0)) > 1
                                else 0.5
                            )
                            _LOGGER.info("[%s] Fold-0 fallback AUC=%.5f", model_name, auc_fb)
                            if auc_fb > fold0_auc_observed:
                                va_p, te_p = va_fb, te_fb
                                fold0_auc_observed = auc_fb
                                chosen_lr_lora = fb_lr
                            elapsed_s += elapsed_fb

                        if fold0_auc_observed < fold0_hard_abort_auc:
                            aborted = True
                            abort_reason = f"fold0_auc={fold0_auc_observed:.5f} < hard_abort={fold0_hard_abort_auc:.5f}"
                            _LOGGER.error("[%s] ABORTED_FOLD0_GUARD: %s", model_name, abort_reason)
                            status_path.write_text(
                                json.dumps(
                                    {
                                        "model": model_name,
                                        "active_repo": active_repo,
                                        "status": "ABORTED_FOLD0_GUARD",
                                        "reason": abort_reason,
                                        "fold0_auc": fold0_auc_observed,
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                            if graceful_abort:
                                return None
                            raise RuntimeError(f"[{model_name}] {abort_reason}")

                    _save_fold_preds_to_ckpt(
                        ckpt_dir,
                        tag,
                        va_p,
                        te_p,
                        {"tag": tag, "elapsed_seconds": elapsed_s, "lr_lora": chosen_lr_lora},
                    )
                    _LOGGER.info("[%s] %s completed in %.2fs", model_name, tag, elapsed_s)

                va_seed_list.append(va_p)
                te_seed_list.append(te_p)

            va_avg = _average_seed_predictions(va_seed_list)
            te_avg = _average_seed_predictions(te_seed_list)
            ge_f = ids_all[va_idx_arr] >= id_thresh
            if np.any(ge_f):
                y_f = y_all[va_idx_arr[ge_f]]
                p_f = va_avg.probs_blend[ge_f]
                f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                yw_f = (y_f > 1).astype(np.int64)
                f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                _LOGGER.info("[%s] L1 fold=%d summary: AUC=%.4f NLL=%.4f", model_name, fold_k, f_auc, f_nll)
            l1_va_idx.append(va_idx_arr)
            l1_va_preds.append(va_avg)
            l1_te_preds.append(te_avg)

            if fold0_only and fold_k == 0:
                _LOGGER.info(
                    "[%s] --fold0-only complete: fold0_auc=%.5f checkpointed at %s. Returning early.",
                    model_name,
                    fold0_auc_observed,
                    ckpt_dir,
                )
                return None

        # L2 5-fold Author-GroupKFold
        for fold_k, sp in enumerate(splits_l2):
            va_idx_arr = np.asarray(sp.val_idx, dtype=np.int64)
            va_seed_list = []
            for s_idx, run_seed in enumerate(l2_seeds):
                tag = f"l2_fold{fold_k}_seed{run_seed}"
                loaded = _try_load_fold_ckpt(ckpt_dir, tag, need_test=False)
                if loaded is not None:
                    va_p, _ = loaded
                    _LOGGER.info("[%s] Resumed %s from checkpoint", model_name, tag)
                else:
                    va_p, _, elapsed_s = _train_predict_llm_fold(
                        local_model_dir=local_dir,
                        tokenizer=tokenizer,
                        cards_tr=cards_tr,
                        cards_te=cards_te,
                        tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                        va_idx=va_idx_arr,
                        w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                        y_all=y_all,
                        ids_all=ids_all,
                        profile=rt_profile,
                        model_cfg=model_cfg,
                        id_threshold=id_thresh,
                        inner_val_frac=inner_val_frac,
                        seed=int(run_seed) + 500 + fold_k * 10 + s_idx,
                        eval_test=False,
                        lr_lora_override=chosen_lr_lora,
                        train_df=train_df,
                        test_df=test_df,
                        deep_v3=deep_v3,
                        rag_emb_tr=rag_emb_tr,
                        rag_emb_te=rag_emb_te,
                        dup_groups=dup_groups_tr,
                    )
                    _save_fold_preds_to_ckpt(
                        ckpt_dir,
                        tag,
                        va_p,
                        None,
                        {"tag": tag, "elapsed_seconds": elapsed_s, "lr_lora": chosen_lr_lora},
                    )
                    _LOGGER.info("[%s] %s completed in %.2fs", model_name, tag, elapsed_s)
                va_seed_list.append(va_p)

            va_avg = _average_seed_predictions(va_seed_list)
            ge_f = ids_all[va_idx_arr] >= id_thresh
            if np.any(ge_f):
                y_f = y_all[va_idx_arr[ge_f]]
                p_f = va_avg.probs_blend[ge_f]
                f_nll = float(log_loss(y_f, p_f, labels=[1, 2, 3, 4, 5]))
                yw_f = (y_f > 1).astype(np.int64)
                f_auc = float(roc_auc_score(yw_f, 1.0 - p_f[:, 0])) if len(np.unique(yw_f)) > 1 else 0.5
                _LOGGER.info("[%s] L2 fold=%d summary: AUC=%.4f NLL=%.4f", model_name, fold_k, f_auc, f_nll)
            l2_va_idx.append(va_idx_arr)
            l2_va_preds.append(va_avg)

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
    wall_s = float(st["wall_seconds"])
    res = aggregate_and_save_session7_encoder_result(
        name=model_name,
        family="llm_qlora_m5",
        formulation=f"{model_cfg['prompt_template']}_{model_cfg['architecture_mode']}_{model_cfg.get('preferred_mode', 'bf16_lora')}",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_preds=l1_va_preds,
        l1_test_preds=l1_te_preds,
        l2_val_idx=l2_va_idx,
        l2_val_preds=l2_va_preds,
        n_trials=n_trials,
        seed=base_seed,
        target_eval_n=target_eval_n,
        wall_seconds=wall_s,
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "active_repo": active_repo,
            "local_subdir": local_dir.name,
            "license": str(model_cfg.get("license", "")),
            "architecture_mode": str(model_cfg["architecture_mode"]),
            "prompt_template": str(model_cfg["prompt_template"]),
            "precision_mode": str(model_cfg.get("preferred_mode", "bf16_lora")),
            "max_length": int(model_cfg["max_length"]),
            "lora_r": int(model_cfg["lora_r"]),
            "lora_alpha": int(model_cfg["lora_alpha"]),
            "lr_lora": float(chosen_lr_lora),
            "lr_head": float(model_cfg["lr_head"]),
            "epochs": int(model_cfg["epochs"]),
            "batch_size": int(model_cfg["batch_size"]),
            "grad_accum_steps": int(model_cfg["grad_accum_steps"]),
            "l1_seeds": l1_seeds,
            "l2_seeds": l2_seeds,
            "peak_vram_mb": peak_vram_mb,
            "extra_s7_keys": list(_EXTRA_S7_ARRAY_KEYS),
        },
        out_dir=save_dir,
    )
    status_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "active_repo": active_repo,
                "local_subdir": local_dir.name,
                "status": "COMPLETED",
                "wall_seconds": round(wall_s, 2),
                "peak_vram_mb": peak_vram_mb,
                "l1_metrics": res.metrics_l1,
                "l2_metrics": res.metrics_l2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return res


def train_or_load_session12_all_llms(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session12_m5.yaml",
    model_names: Sequence[str] | None = None,
    force_retrain: bool = False,
    fold0_only: bool = False,
) -> dict[str, ModelResult | None]:
    """Train or load all M5 open-weight LLMs sequentially."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_llm_config(active_cfg, config_path=config_path)
    targets = list(model_names) if model_names is not None else list(s12["models"].keys())
    out: dict[str, ModelResult | None] = {}
    for name in targets:
        out[name] = train_or_load_session12_single_llm(
            model_name=name,
            cfg=active_cfg,
            profile=profile,
            config_path=config_path,
            force_retrain=force_retrain,
            fold0_only=fold0_only,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def build_wp2_llm_comparison(
    cfg: ProjectConfig | None = None,
    *,
    config_path: str | Path = "configs/session12_m5.yaml",
) -> dict[str, Any]:
    """Compare all Method-5 LLM/probe/fusion models against Method-4 anchors (`wp2_llm_comparison.json`)."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s12 = load_session12_m5_llm_config(active_cfg, config_path=config_path)
    raw = s12["raw"]
    root = active_cfg.project_root
    id_thresh = int(s12["id_threshold"])

    s1_dir = Path(s12["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    if p_tr.exists():
        train_df = pd.read_parquet(p_tr)
    else:
        raw_tr, _, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
    train_ge_df = train_df[train_df["id"].to_numpy(dtype=np.int64) >= id_thresh].reset_index(drop=True)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    sv_ge = (
        train_ge_df["sub_venue"].fillna("").astype(str).to_numpy()
        if "sub_venue" in train_ge_df.columns
        else None
    )
    vn_ge = (
        train_ge_df["venue"].fillna("").astype(str).to_numpy()
        if "venue" in train_ge_df.columns
        else None
    )

    models_s12_dir = Path(s12["models_s12_dir"])
    m4_anchors: list[tuple[str, Path]] = [
        ("ft_ce_pair_persona_bgem3_v6_3seed", root / "artifacts/session11/models"),
        ("ft_arctic_embed_l_v2_v6", root / "artifacts/session11/models"),
        ("lgbm_v6_residual_bc_clean", root / "artifacts/session11/models"),
        ("venue_specialist_routed_v6", root / "artifacts/session11/models"),
        ("ft_cross_encoder_persona_bge_v5", root / "artifacts/session10/models"),
        ("ft_bge_large_v5_compact_swa", root / "artifacts/session10/models"),
        ("lgbm_v5_ordinal_deepv3", root / "artifacts/session10/models"),
    ]

    anchor_results: dict[str, ModelResult] = {}
    anchor_rows: list[dict[str, Any]] = []
    for a_name, a_dir in m4_anchors:
        if (a_dir / f"{a_name}.npz").exists() and (a_dir / f"{a_name}.json").exists():
            res = load_model_result(a_name, a_dir)
            anchor_results[a_name] = res
            p_w = np.clip(1.0 - res.oof_probs_l1[:, 0], 0.0, 1.0)
            sub_v = _compute_canonical_subvenue_aucs(y_ge, p_w, sv_ge, vn_ge)
            anchor_rows.append(
                {
                    "name": a_name,
                    "family": res.family,
                    "l1_mean_298": float(res.metrics_l1.get("mean_298", 0.0)),
                    "l1_p10_298": float(res.metrics_l1.get("p10_298", 0.0)),
                    "l1_auc": float(res.metrics_l1.get("binary_auc", 0.0)),
                    "l1_cal_ll": float(res.metrics_l1.get("logloss_cal", 0.0)),
                    "l2_mean_298": float(res.metrics_l2.get("mean_298", 0.0)),
                    "l2_auc": float(res.metrics_l2.get("binary_auc", 0.0)),
                    "subvenue_aucs": sub_v,
                }
            )

    probe_models = dict((raw.get("llm_frozen_probes_m5", {}) or {}).get("models", {}) or {})
    m5_candidates: list[str] = list(
        dict.fromkeys(
            list(s12["models"].keys()) + list(probe_models.keys()) + ["lgbm_v7_llm4b_fusion"]
        )
    )

    m5_rows: list[dict[str, Any]] = []
    spearman_matrix: dict[str, dict[str, Any]] = {}
    for m_name in m5_candidates:
        npz_p = models_s12_dir / f"{m_name}.npz"
        json_p = models_s12_dir / f"{m_name}.json"
        status_p = models_s12_dir / f"{m_name}_status.json"
        st_obj: dict[str, Any] = {}
        if status_p.exists():
            try:
                st_obj = json.loads(status_p.read_text(encoding="utf-8"))
            except Exception:
                st_obj = {}

        if npz_p.exists() and json_p.exists():
            res = load_model_result(m_name, models_s12_dir)
            p_w = np.clip(1.0 - res.oof_probs_l1[:, 0], 0.0, 1.0)
            mu_l1 = np.asarray(res.oof_mu_gain_l1, dtype=np.float64)
            sub_v = _compute_canonical_subvenue_aucs(y_ge, p_w, sv_ge, vn_ge)
            sp_map: dict[str, dict[str, float]] = {}
            for a_name, a_res in anchor_results.items():
                ap_w = np.clip(1.0 - a_res.oof_probs_l1[:, 0], 0.0, 1.0)
                amu = np.asarray(a_res.oof_mu_gain_l1, dtype=np.float64)
                r_pw = float(spearmanr(p_w, ap_w).statistic)
                r_mu = float(spearmanr(mu_l1, amu).statistic)
                sp_map[a_name] = {
                    "spearman_p_worth": round(r_pw, 5) if np.isfinite(r_pw) else 0.0,
                    "spearman_mu_gain": round(r_mu, 5) if np.isfinite(r_mu) else 0.0,
                }
            spearman_matrix[m_name] = sp_map
            m5_rows.append(
                {
                    "name": m_name,
                    "family": res.family,
                    "formulation": res.formulation,
                    "status": st_obj.get("status", "COMPLETED"),
                    "active_repo": res.params.get("active_repo", st_obj.get("active_repo", "")),
                    "license": res.params.get("license", ""),
                    "wall_seconds": float(res.wall_seconds),
                    "peak_vram_mb": float(res.params.get("peak_vram_mb", st_obj.get("peak_vram_mb", 0.0))),
                    "l1_mean_298": float(res.metrics_l1.get("mean_298", 0.0)),
                    "l1_p10_298": float(res.metrics_l1.get("p10_298", 0.0)),
                    "l1_auc": float(res.metrics_l1.get("binary_auc", 0.0)),
                    "l1_cal_ll": float(res.metrics_l1.get("logloss_cal", 0.0)),
                    "l2_mean_298": float(res.metrics_l2.get("mean_298", 0.0)),
                    "l2_auc": float(res.metrics_l2.get("binary_auc", 0.0)),
                    "subvenue_aucs": sub_v,
                }
            )
        else:
            m5_rows.append(
                {
                    "name": m_name,
                    "status": st_obj.get("status", "NOT_RUN"),
                    "active_repo": st_obj.get("active_repo", ""),
                    "reason": st_obj.get("reason", ""),
                    "fold0_auc": st_obj.get("fold0_auc"),
                }
            )

    payload = {
        "session": "session12_m5_wp2",
        "m5_models": m5_rows,
        "m4_anchors": anchor_rows,
        "spearman_vs_m4": spearman_matrix,
    }
    out_path = Path(s12["artifacts_s12_dir"]) / "wp2_llm_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _LOGGER.info("Saved Method-5 WP2 comparison audit to %s", out_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Method-5 / Session 12 Open-Weight LLM QLoRA Engine")
    parser.add_argument("--config", type=str, default="configs/session12_m5.yaml")
    parser.add_argument("--model", type=str, default="all", help="Model name or 'all'")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "pc", "laptop"])
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--fold0-only", action="store_true", help="Train/verify only Fold 0 L1 and checkpoint early")
    parser.add_argument("--build-comparison", action="store_true", help="Build artifacts/session12_m5/wp2_llm_comparison.json")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    force_cpu = args.profile == "laptop"
    profile = detect_hardware_profile(force_cpu=force_cpu)
    cfg = load_config(args.config)
    s12 = load_session12_m5_llm_config(cfg, config_path=args.config)
    if args.build_comparison:
        build_wp2_llm_comparison(cfg, config_path=args.config)
        return 0
    targets = list(s12["models"].keys()) if args.model == "all" else [args.model]
    train_or_load_session12_all_llms(
        cfg=cfg,
        profile=profile,
        config_path=args.config,
        model_names=targets,
        force_retrain=bool(args.force_retrain),
        fold0_only=bool(args.fold0_only),
    )
    if args.model == "all" and not args.fold0_only:
        build_wp2_llm_comparison(cfg, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

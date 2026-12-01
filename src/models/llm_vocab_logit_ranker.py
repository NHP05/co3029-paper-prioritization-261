"""Method-5 / Session 13 CausalLM Vocab-Logit Ranker Engine (Zero-Random-Head Fix).

Fixes all 4 Session 12 failures on causal LLMs & Rerankers:
1. Preserves AutoModelForCausalLM's pre-trained `lm_head` and extracts vocabulary logits directly
   at the final position `[:, -1, :]` with `logits_to_keep=1` (0 random linear heads!).
2. Enforces `padding_side="left"` on both tokenizer and DynamicPadCollator so token `-1` is always
   the true sequence end with contiguous `position_ids`.
3. Builds strictly fold-local `fewshot_analogy_v5` prompts retrieving Top-3 Loved (L5) and Top-3
   Skipped (L1) examples from `pool_idx` (same-venue priority, self + duplicate groups excluded).
4. Applies Full 7-Module LoRA (`q,k,v,o,gate,up,down_proj`, r=16, alpha=32) + mandatory 2-minute
   pre-training Zero-Shot Gate (`zero_shot_auc >= 0.70`) + SWA-Lite Top-2 checkpoint averaging.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import logging
import math
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader

from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_model_result,
)
from src.models.deberta_encoders import (
    _EXTRA_S7_ARRAY_KEYS,
    FoldPredictions,
    _align_v3_split,
    _average_seed_predictions,
    _clean_list_str,
    _load_rag_embeddings_aligned,
    _logits_to_ce_and_ord_probs,
    aggregate_and_save_session7_encoder_result,
    build_fold_persona_query,
    build_joint_2494_l1_splits,
    compute_multitask_loss,
    merge_two_seed_encoder_artifacts,
)
from src.models.llm_qlora_ranker import (
    DynamicPadCollator,
    LengthBucketBatchSampler,
    QWEN3_RERANKER_PREFIX,
    QWEN3_RERANKER_SUFFIX,
    _TokenizedListDataset,
    _extract_trainable_state_dict,
    _load_clean_and_enrichment_data,
    _load_tokenizer_local,
    _load_trainable_state_dict,
    _save_fold_preds_to_ckpt,
    _tokenize_prompt_list,
    _train_predict_llm_fold,
    _try_load_fold_ckpt,
    build_llm_rich_v4_paper_cards,
    resolve_local_model_dir,
    train_or_load_session12_single_llm,
)
from src.optimization.cv_splitter import build_layer2_author_group_splits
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

_VALID_OUTPUT_MODES: tuple[str, ...] = (
    "lm_head_5class",
    "lm_head_yesno_plus_5class",
)
_VALID_FEWSHOT_TEMPLATES: tuple[str, ...] = (
    "qwen3_instruct_fewshot_v5",
    "qwen3_reranker_fewshot_v5",
)

QWEN3_INSTRUCT_FEWSHOT_SYSTEM = (
    "<|im_start|>system\n"
    "You predict a researcher's reading priority (1=skip, 2=low, 3=medium, 4=high, 5=must-read) "
    "for an academic paper. Output ONLY a single digit: 1, 2, 3, 4, or 5.<|im_end|>\n"
    "<|im_start|>user\n"
)
QWEN3_INSTRUCT_FEWSHOT_SUFFIX_THINK = "\nRating (1-5):<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_INSTRUCT_FEWSHOT_SUFFIX_PLAIN = "\nRating (1-5):<|im_end|>\n<|im_start|>assistant\n"


@dataclass
class VocabLogitRankerOutput:
    """Output container matching MultiTaskEncoderOutput plus optional native yes/no logit."""

    ce_logits: torch.Tensor
    ord_logits: torch.Tensor
    aux_gain: torch.Tensor
    z_yesno: torch.Tensor | None = None


def load_session13_m5_vocab_config(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load `configs/session13_m5.yaml` settings for M5 CausalLM Vocab-Logit Ranker training."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session13_m5.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 13 M5 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    vocab_cfg = dict(raw.get("llm_vocab_m5", {}) or {})
    shared_cfg = dict(vocab_cfg.get("shared", {}) or {})
    raw_models = dict(vocab_cfg.get("models", {}) or {})
    if not raw_models:
        raise ValueError(f"No models configured under llm_vocab_m5.models in {yaml_path}")

    def _resolve_path(key: str, default_rel: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default_rel))
        p_val = Path(str(val))
        return p_val if p_val.is_absolute() else (root / p_val)

    ext_dir_raw = vocab_cfg.get("external_llm_models_dir", raw.get("external_llm_models_dir", "../llmmodels"))
    external_llm_dir = resolve_external_llm_dir(root, ext_dir_raw)

    merged_models: dict[str, dict[str, Any]] = {}
    for model_name, model_spec in raw_models.items():
        spec = dict(shared_cfg)
        spec.update(dict(model_spec or {}))
        merged_models[str(model_name)] = spec

    rag_rel = str(vocab_cfg.get("rag_embeddings_path", "artifacts/session5/embeddings/bge_large__view_f.npz"))
    rag_path = Path(rag_rel) if Path(rag_rel).is_absolute() else (root / rag_rel)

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
        "artifacts_s13_dir": _resolve_path("artifacts_s13_dir", "artifacts/session13_m5"),
        "models_s12_dir": _resolve_path("models_s12_dir", "artifacts/session12_m5/models"),
        "models_s13_dir": _resolve_path("models_s13_dir", "artifacts/session13_m5/models"),
        "external_llm_models_dir": external_llm_dir,
        "external_enrichment_path": _resolve_path(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "deep_enrichment_v3_path": _resolve_path(
            "deep_enrichment_v3_path", "data/external/deep_scholarly_v3.parquet"
        ),
        "rag_embeddings_path": rag_path,
        "shared": shared_cfg,
        "models": merged_models,
        "nemotron_seed2_m5": dict(raw.get("nemotron_seed2_m5", {}) or {}),
    }


def resolve_vocab_token_ids(tokenizer: Any) -> dict[str, Any]:
    """Enforce left-padding and resolve exact single-token IDs for `'1'..'5'`, `'yes'`, and `'no'`."""
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        if getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token_id = int(tokenizer.eos_token_id)
        elif getattr(tokenizer, "unk_token_id", None) is not None:
            tokenizer.pad_token_id = int(tokenizer.unk_token_id)

    rating_ids: list[int] = []
    for digit in ("1", "2", "3", "4", "5"):
        ids = list(tokenizer.encode(digit, add_special_tokens=False))
        if len(ids) != 1:
            raise ValueError(f"Expected digit '{digit}' to map to 1 token, got {ids}")
        rating_ids.append(int(ids[0]))
    if len(set(rating_ids)) != 5:
        raise ValueError(f"Expected 5 distinct rating token IDs for '1'..'5', got {rating_ids}")

    yes_ids = list(tokenizer.encode("yes", add_special_tokens=False))
    no_ids = list(tokenizer.encode("no", add_special_tokens=False))
    if len(yes_ids) != 1 or len(no_ids) != 1 or int(yes_ids[0]) == int(no_ids[0]):
        raise ValueError(f"Expected distinct single tokens for 'yes'/'no', got yes={yes_ids}, no={no_ids}")

    return {
        "rating_ids": rating_ids,
        "yes_id": int(yes_ids[0]),
        "no_id": int(no_ids[0]),
        "pad_token_id": int(tokenizer.pad_token_id),
    }


def build_compact_fewshot_lines(
    train_df: pd.DataFrame,
    deep_v3: pd.DataFrame | None,
    *,
    max_title_chars: int = 140,
    max_areas_chars: int = 80,
) -> list[str]:
    """Build compact label-free single-line paper descriptions for few-shot analogy blocks."""
    n = len(train_df)
    if n == 0:
        return []
    v3_tr = _align_v3_split(train_df, deep_v3, "train")
    titles = (
        train_df["clean_title"].fillna("").astype(str).str.strip().tolist()
        if "clean_title" in train_df.columns
        else train_df["title"].fillna("").astype(str).str.strip().tolist()
    )
    venues = (
        train_df["venue"].fillna("unknown").astype(str).str.strip().tolist()
        if "venue" in train_df.columns
        else ["unknown"] * n
    )
    years = (
        pd.to_numeric(train_df["year"], errors="coerce").fillna(0).astype(int).tolist()
        if "year" in train_df.columns
        else [0] * n
    )
    areas_col = (
        v3_tr["author_career_topics_summary"].tolist()
        if "author_career_topics_summary" in v3_tr.columns
        else [""] * n
    )

    lines: list[str] = []
    for i in range(n):
        t_clean = " ".join((titles[i] or "none").split())[: int(max_title_chars)]
        a_clean = _clean_list_str(areas_col[i], max_items=4)[: int(max_areas_chars)]
        lines.append(f"{t_clean} [{venues[i]} {years[i]}] (Areas: {a_clean})")
    return lines


def _normalize_rows_f32(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms


def build_fewshot_analogy_v5_prompts(
    *,
    train_df: pd.DataFrame,
    deep_v3: pd.DataFrame | None,
    cards_tr: Sequence[str],
    y_all: np.ndarray,
    emb_tr: np.ndarray,
    dup_groups: np.ndarray,
    pool_idx: Sequence[int] | np.ndarray,
    query_idx: Sequence[int] | np.ndarray,
    prompt_template: str,
    target_cards: Sequence[str] | None = None,
    emb_query: np.ndarray | None = None,
    venues_query: Sequence[str] | None = None,
    is_test_query: bool = False,
    top_k_l5: int = 3,
    top_k_l1: int = 3,
    max_title_chars: int = 140,
    max_areas_chars: int = 80,
    instruct_use_empty_think_suffix: bool = False,
    include_global_persona: bool = True,
    include_sim_scores: bool = True,
    reranker_positive_only_query: bool = False,
    persona_top_l5: int = 10,
    persona_top_l1: int = 8,
    persona_max_features: int = 2500,
    persona_min_df: int = 2,
    compact_lines: Sequence[str] | None = None,
) -> tuple[list[str], str]:
    """Construct zero-leakage fold-local Few-Shot Analogy v5 prompts and return `(prompts, preserve_suffix)`."""
    if prompt_template not in _VALID_FEWSHOT_TEMPLATES:
        raise ValueError(f"Unsupported prompt_template '{prompt_template}'. Expected {_VALID_FEWSHOT_TEMPLATES}")

    pool_arr = np.asarray(pool_idx, dtype=np.int64)
    q_arr = np.asarray(query_idx, dtype=np.int64)
    y_arr = np.asarray(y_all, dtype=np.int64)
    dup_arr = np.asarray(dup_groups, dtype=np.int64)

    pool_y = y_arr[pool_arr]
    pool_l5_pos = np.flatnonzero(pool_y == 5)
    pool_l1_pos = np.flatnonzero(pool_y == 1)

    venues_tr = (
        train_df["venue"].fillna("").astype(str).str.strip().str.lower().tolist()
        if "venue" in train_df.columns
        else [""] * len(train_df)
    )
    pool_venues = [venues_tr[int(gi)] for gi in pool_arr.tolist()]
    if venues_query is None:
        q_venues = [venues_tr[int(gi)] for gi in q_arr.tolist()]
    else:
        q_venues = [str(venues_query[int(qi)]).strip().lower() for qi in q_arr.tolist()]

    pool_worth = (pool_y > 1).astype(np.float64)
    overall_worth_rate = float(np.mean(pool_worth)) if len(pool_worth) > 0 else 0.5
    pool_v_arr = np.asarray(pool_venues, dtype=object)
    venue_worth_rate_map: dict[str, float] = {}
    for v_name in set(pool_venues):
        vm = pool_v_arr == v_name
        venue_worth_rate_map[v_name] = float(np.mean(pool_worth[vm])) if np.any(vm) else overall_worth_rate

    persona_summary = ""
    if include_global_persona:
        persona_summary = build_fold_persona_query(
            cards_tr,
            y_arr,
            pool_arr,
            top_l5=int(persona_top_l5),
            top_l1=int(persona_top_l1),
            max_features=int(persona_max_features),
            min_df=int(persona_min_df),
        )

    lines_all = (
        list(compact_lines)
        if compact_lines is not None
        else build_compact_fewshot_lines(
            train_df,
            deep_v3,
            max_title_chars=max_title_chars,
            max_areas_chars=max_areas_chars,
        )
    )
    tgt_cards = cards_tr if target_cards is None else target_cards

    emb_tr_norm = _normalize_rows_f32(emb_tr)
    emb_pool = emb_tr_norm[pool_arr]
    if is_test_query:
        if emb_query is None:
            raise ValueError("is_test_query=True requires emb_query.")
        emb_q_norm = _normalize_rows_f32(emb_query)[q_arr]
    else:
        emb_q_norm = emb_tr_norm[q_arr]

    sim_matrix = np.matmul(emb_q_norm, emb_pool.T)

    if prompt_template == "qwen3_instruct_fewshot_v5":
        preserve_suffix = (
            QWEN3_INSTRUCT_FEWSHOT_SUFFIX_THINK
            if bool(instruct_use_empty_think_suffix)
            else QWEN3_INSTRUCT_FEWSHOT_SUFFIX_PLAIN
        )
    else:
        preserve_suffix = QWEN3_RERANKER_SUFFIX

    prompts: list[str] = []
    for row_i, qg in enumerate(q_arr.tolist()):
        qg_int = int(qg)
        qv = q_venues[row_i]
        sim_row = sim_matrix[row_i]
        if is_test_query:
            elig_mask = np.ones(len(pool_arr), dtype=bool)
        else:
            dg = int(dup_arr[qg_int])
            elig_mask = (pool_arr != qg_int) & (dup_arr[pool_arr] != dg)

        def _pick_top_k(class_pos: np.ndarray, k_want: int) -> list[tuple[float, str]]:
            if k_want <= 0 or len(class_pos) == 0:
                return []
            valid = class_pos[elig_mask[class_pos]]
            if len(valid) == 0:
                return []
            same_venue: list[tuple[float, int, float]] = []
            other_venue: list[tuple[float, int, float]] = []
            for p_slot in valid.tolist():
                g_slot = int(pool_arr[p_slot])
                s_val = float(sim_row[p_slot])
                item = (-s_val, g_slot, s_val)
                if pool_venues[p_slot] == qv:
                    same_venue.append(item)
                else:
                    other_venue.append(item)
            same_venue.sort()
            other_venue.sort()
            picked = (same_venue + other_venue)[:k_want]
            out_items: list[tuple[float, str]] = []
            for _, g_idx, s_val in picked:
                txt = lines_all[g_idx]
                if include_sim_scores:
                    txt = f"{txt} (sim={s_val:.2f})"
                out_items.append((s_val, txt))
            return out_items

        ex_l5 = _pick_top_k(pool_l5_pos, int(top_k_l5))
        ex_l1 = _pick_top_k(pool_l1_pos, int(top_k_l1))
        m5 = float(np.mean([s for s, _ in ex_l5])) if ex_l5 else 0.0
        m1 = float(np.mean([s for s, _ in ex_l1])) if ex_l1 else 0.0
        v_rate = venue_worth_rate_map.get(qv, overall_worth_rate)
        analogy_line = (
            f"Analogy Signal: mean_sim_loved={m5:.2f} vs mean_sim_skipped={m1:.2f} "
            f"(margin={m5 - m1:+.2f}); venue_base_worth={v_rate:.0%}"
        )
        card = tgt_cards[qg_int]

        if prompt_template == "qwen3_instruct_fewshot_v5":
            l5_block = "\n".join(f"{j + 1}. {txt}" for j, (_, txt) in enumerate(ex_l5)) or "1. none"
            l1_block = "\n".join(f"{j + 1}. {txt}" for j, (_, txt) in enumerate(ex_l1)) or "1. none"
            prof_block = ""
            if include_global_persona and persona_summary:
                prof_block = f"## Researcher Profile:\n{persona_summary}\n"
            if include_sim_scores:
                prof_block += f"{analogy_line}\n"
            prompts.append(
                f"{QWEN3_INSTRUCT_FEWSHOT_SYSTEM}"
                f"{prof_block}"
                f"## Examples the researcher LOVED (Rating 5):\n{l5_block}\n"
                f"## Examples the researcher SKIPPED (Rating 1):\n{l1_block}\n"
                f"## Target Paper to Rate:\n{card}"
                f"{preserve_suffix}"
            )
        else:
            l5_inline = "; ".join(f"{j + 1}) {txt}" for j, (_, txt) in enumerate(ex_l5)) or "none"
            l1_inline = "; ".join(f"{j + 1}) {txt}" for j, (_, txt) in enumerate(ex_l1)) or "none"
            q_parts: list[str] = []
            if include_global_persona and persona_summary:
                q_parts.append(persona_summary)
            if include_sim_scores:
                q_parts.append(analogy_line)
            if reranker_positive_only_query:
                q_parts.append(f"Loved (5): {l5_inline}")
                instruct_txt = (
                    "Judge whether the researcher wants to read this paper based on their reading profile, "
                    "analogy signal, and papers they loved (Rating 5)."
                )
            else:
                q_parts.append(f"Loved (5): {l5_inline} | Skipped (1): {l1_inline}")
                instruct_txt = (
                    "Judge whether the researcher wants to read this paper based on their reading profile, "
                    "analogy signal, and examples loved (Rating 5) vs skipped (Rating 1)."
                )
            query_str = " | ".join(q_parts)
            prompts.append(
                f"{QWEN3_RERANKER_PREFIX}"
                f"<Instruct>: {instruct_txt}\n"
                f"<Query>: {query_str}\n"
                f"<Document>: {card}"
                f"{preserve_suffix}"
            )

    return prompts, preserve_suffix


def load_peft_causallm_local(
    local_dir: Path,
    *,
    precision_mode: str,
    trust_remote_code: bool,
    pad_token_id: int,
    apply_lora: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    grad_checkpointing: bool = True,
) -> nn.Module:
    """Load `AutoModelForCausalLM` with `local_files_only=True` keeping pre-trained `lm_head` intact."""
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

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

    try:
        causal_lm = AutoModelForCausalLM.from_pretrained(str(local_dir), **load_kwargs)
    except (TypeError, ValueError):
        load_kwargs.pop("attn_implementation", None)
        try:
            causal_lm = AutoModelForCausalLM.from_pretrained(str(local_dir), **load_kwargs)
        except TypeError:
            dtype_val = load_kwargs.pop("dtype", None)
            if dtype_val is not None:
                load_kwargs["torch_dtype"] = dtype_val
            causal_lm = AutoModelForCausalLM.from_pretrained(str(local_dir), **load_kwargs)

    if hasattr(causal_lm, "config"):
        if hasattr(causal_lm.config, "use_cache"):
            causal_lm.config.use_cache = False
        causal_lm.config.pad_token_id = int(pad_token_id)

    if not apply_lora:
        for p in causal_lm.parameters():
            p.requires_grad = False
        return causal_lm

    if is_kbit:
        causal_lm = prepare_model_for_kbit_training(
            causal_lm,
            use_gradient_checkpointing=bool(grad_checkpointing),
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        for p in causal_lm.parameters():
            p.requires_grad = False
        if grad_checkpointing and hasattr(causal_lm, "gradient_checkpointing_enable"):
            try:
                causal_lm.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                causal_lm.gradient_checkpointing_enable()
        if hasattr(causal_lm, "enable_input_require_grads"):
            causal_lm.enable_input_require_grads()

    available_leaves = {
        name.split(".")[-1]
        for name, mod in causal_lm.named_modules()
        if ("Linear" in type(mod).__name__) and not isinstance(mod, nn.LayerNorm) and "lm_head" not in name
    }
    matched_targets = [m for m in lora_target_modules if m in available_leaves]
    if not matched_targets:
        raise ValueError(f"Could not locate requested LoRA targets {lora_target_modules} in {local_dir}")

    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=matched_targets,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_lm = get_peft_model(causal_lm, lora_cfg)
    for name, p in peft_lm.named_parameters():
        if "lm_head" in name and "lora" not in name.lower():
            p.requires_grad = False
    return peft_lm


class CausalLMVocabLogitRanker(nn.Module):
    """Zero-random-head wrapper extracting `'1'..'5'` and `'yes'/'no'` logits from pre-trained `lm_head`."""

    def __init__(
        self,
        causal_lm: nn.Module,
        *,
        output_mode: str,
        rating_ids: Sequence[int],
        yes_id: int | None = None,
        no_id: int | None = None,
        z5_init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if output_mode not in _VALID_OUTPUT_MODES:
            raise ValueError(f"Invalid output_mode '{output_mode}'. Expected {_VALID_OUTPUT_MODES}")
        if len(rating_ids) != 5:
            raise ValueError(f"Expected 5 rating_ids, got {rating_ids}")
        if output_mode == "lm_head_yesno_plus_5class" and (yes_id is None or no_id is None):
            raise ValueError("lm_head_yesno_plus_5class requires yes_id and no_id.")

        self.causal_lm = causal_lm
        self.output_mode = str(output_mode)
        self.register_buffer("rating_ids", torch.tensor([int(x) for x in rating_ids], dtype=torch.long))
        self.yes_id = None if yes_id is None else int(yes_id)
        self.no_id = None if no_id is None else int(no_id)
        self.z5_init_scale = float(z5_init_scale)
        self.register_buffer("gain_vec", torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], dtype=torch.float32))
        self.register_buffer("worth_mask", torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32))

        if self.output_mode == "lm_head_yesno_plus_5class":
            # Only 1 learnable scalar parameter (no random 2560-dim linear heads!)
            self.alpha_yn = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.alpha_yn = None

    def move_to_device(self, device: torch.device, *, is_kbit: bool = False) -> "CausalLMVocabLogitRanker":
        if is_kbit:
            self.rating_ids = self.rating_ids.to(device)
            self.gain_vec = self.gain_vec.to(device)
            self.worth_mask = self.worth_mask.to(device)
            if self.alpha_yn is not None:
                self.alpha_yn = nn.Parameter(self.alpha_yn.detach().to(device=device, dtype=torch.float32))
            return self
        return self.to(device)

    def _call_lm_last_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        try:
            outputs = self.causal_lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
        except TypeError:
            outputs = self.causal_lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        return logits[:, -1, :].float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> VocabLogitRankerOutput:
        last_logits = self._call_lm_last_logits(input_ids=input_ids, attention_mask=attention_mask)
        z_5 = last_logits.index_select(dim=1, index=self.rating_ids)
        if self.z5_init_scale != 1.0:
            z_5 = z_5 * self.z5_init_scale

        z_yesno: torch.Tensor | None = None
        if self.output_mode == "lm_head_yesno_plus_5class":
            assert self.yes_id is not None and self.no_id is not None and self.alpha_yn is not None
            z_yesno = last_logits[:, self.yes_id] - last_logits[:, self.no_id]
            ce_logits = z_5 + (self.alpha_yn * z_yesno).unsqueeze(-1) * self.worth_mask.unsqueeze(0)
        else:
            ce_logits = z_5

        probs = torch.softmax(ce_logits, dim=-1)
        p_gt = torch.stack(
            [
                probs[:, 1:].sum(dim=-1),
                probs[:, 2:].sum(dim=-1),
                probs[:, 3:].sum(dim=-1),
                probs[:, 4:].sum(dim=-1),
            ],
            dim=-1,
        ).clamp(1e-6, 1.0 - 1e-6)
        ord_logits = torch.logit(p_gt)
        aux_gain = (probs * self.gain_vec.unsqueeze(0)).sum(dim=-1)
        return VocabLogitRankerOutput(
            ce_logits=ce_logits,
            ord_logits=ord_logits,
            aux_gain=aux_gain,
            z_yesno=z_yesno,
        )


def build_vocab_lora_param_groups(
    model: CausalLMVocabLogitRanker,
    *,
    lr_lora: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups cleanly separating LoRA adapters and optional scalar `alpha_yn`."""
    lora_decay: list[torch.nn.Parameter] = []
    lora_no_decay: list[torch.nn.Parameter] = []
    scalar_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == "alpha_yn" or param.ndim == 0:
            scalar_params.append(param)
            continue
        nl = name.lower()
        if ("bias" in nl) or ("norm" in nl) or (param.ndim < 2):
            lora_no_decay.append(param)
        else:
            lora_decay.append(param)

    groups: list[dict[str, Any]] = []
    wd = float(weight_decay)
    if lora_decay:
        groups.append({"params": lora_decay, "lr": float(lr_lora), "weight_decay": wd, "role": "lora_decay"})
    if lora_no_decay:
        groups.append({"params": lora_no_decay, "lr": float(lr_lora), "weight_decay": 0.0, "role": "lora_no_decay"})
    if scalar_params:
        groups.append({"params": scalar_params, "lr": float(lr_lora) * 5.0, "weight_decay": 0.0, "role": "alpha_yn"})
    return groups


def _eval_vocab_batches_length_sorted(
    model: CausalLMVocabLogitRanker,
    ids_list: Sequence[list[int]],
    *,
    collator: DynamicPadCollator,
    batch_size: int,
    device: torch.device,
    use_cuda: bool,
    use_bf16: bool,
    num_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Run length-sorted CausalLM vocab-logit inference with left-padding and restore row order."""
    n = len(ids_list)
    if n == 0:
        return (
            np.empty((0, 5), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            None,
        )

    order = np.argsort([len(s) for s in ids_list], kind="stable")
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)
    eval_ds = _TokenizedListDataset([ids_list[int(i)] for i in order.tolist()])
    eval_loader = DataLoader(
        eval_ds,
        batch_size=max(2, int(batch_size) * 2),
        shuffle=False,
        collate_fn=collator,
        num_workers=int(num_workers),
    )

    ce_chunks: list[np.ndarray] = []
    ord_chunks: list[np.ndarray] = []
    mu_chunks: list[np.ndarray] = []
    yn_chunks: list[np.ndarray] = []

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
            if out.z_yesno is not None:
                yn_chunks.append(out.z_yesno.float().cpu().numpy())
    if was_training:
        model.train()

    ce_arr = np.vstack(ce_chunks)[inv_order]
    ord_arr = np.vstack(ord_chunks)[inv_order]
    mu_arr = np.concatenate(mu_chunks)[inv_order]
    yn_arr = np.concatenate(yn_chunks)[inv_order] if yn_chunks else None
    return ce_arr, ord_arr, mu_arr, yn_arr


def _compute_zero_shot_metrics(
    ce_logits: np.ndarray,
    ord_logits: np.ndarray,
    aux_gain: np.ndarray,
    z_yesno: np.ndarray | None,
    y_true: np.ndarray,
    *,
    blend_alpha: float = 0.50,
) -> dict[str, Any]:
    y_arr = np.asarray(y_true, dtype=np.int64)
    yw = (y_arr > 1).astype(np.int64)
    probs_blend, _, _ = _logits_to_ce_and_ord_probs(ce_logits, ord_logits, blend_alpha)
    p_worth = np.clip(1.0 - probs_blend[:, 0], 0.0, 1.0)
    combined_auc = float(roc_auc_score(yw, p_worth)) if len(np.unique(yw)) > 1 else 0.5
    combined_rho = float(spearmanr(y_arr, aux_gain).statistic)
    if not np.isfinite(combined_rho):
        combined_rho = 0.0

    yn_auc: float | None = None
    yn_rho: float | None = None
    if z_yesno is not None and len(z_yesno) == len(y_arr):
        yn_auc = float(roc_auc_score(yw, z_yesno)) if len(np.unique(yw)) > 1 else 0.5
        rho_val = float(spearmanr(y_arr, z_yesno).statistic)
        yn_rho = rho_val if np.isfinite(rho_val) else 0.0

    eff_auc = yn_auc if (yn_auc is not None and yn_auc > combined_auc) else combined_auc
    eff_rho = yn_rho if (yn_auc is not None and yn_auc > combined_auc and yn_rho is not None) else combined_rho
    return {
        "effective_auc": float(eff_auc),
        "effective_spearman": float(eff_rho),
        "combined_auc": float(combined_auc),
        "combined_spearman": float(combined_rho),
        "yesno_auc": None if yn_auc is None else float(yn_auc),
        "yesno_spearman": None if yn_rho is None else float(yn_rho),
    }


def _fewshot_prompt_kwargs(model_cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract config-driven prompt builder kwargs cleanly without hardcoding."""
    return {
        "top_k_l5": int(model_cfg.get("fewshot_top_k_l5", 3)),
        "top_k_l1": int(model_cfg.get("fewshot_top_k_l1", 3)),
        "max_title_chars": int(model_cfg.get("fewshot_max_title_chars", 140)),
        "max_areas_chars": int(model_cfg.get("fewshot_max_areas_chars", 80)),
        "instruct_use_empty_think_suffix": bool(model_cfg.get("instruct_use_empty_think_suffix", False)),
        "include_global_persona": bool(model_cfg.get("include_global_persona", True)),
        "include_sim_scores": bool(model_cfg.get("include_sim_scores", True)),
        "reranker_positive_only_query": bool(model_cfg.get("reranker_positive_only_query", False)),
        "persona_top_l5": int(model_cfg.get("persona_top_l5", 10)),
        "persona_top_l1": int(model_cfg.get("persona_top_l1", 8)),
        "persona_max_features": int(model_cfg.get("persona_max_features", 2500)),
        "persona_min_df": int(model_cfg.get("persona_min_df", 2)),
    }


def _evaluate_zero_shot_single(
    *,
    model_name: str,
    model_cfg: dict[str, Any],
    s13: dict[str, Any],
    train_df: pd.DataFrame,
    cards_tr: Sequence[str],
    deep_v3: pd.DataFrame | None,
    emb_tr: np.ndarray,
    dup_groups_tr: np.ndarray,
    tr_idx_f0: np.ndarray,
    va_idx_f0: np.ndarray,
    profile: RuntimeProfile,
) -> dict[str, Any]:
    """Run mandatory pre-training Zero-Shot sanity check on Fold 0 val (`id >= 713` + full Fold 0)."""
    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    local_dir, active_repo = resolve_local_model_dir(s13["external_llm_models_dir"], model_cfg)
    tokenizer = _load_tokenizer_local(
        local_dir,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    vocab_ids = resolve_vocab_token_ids(tokenizer)
    precision_mode = str(model_cfg.get("preferred_mode", "bf16_lora"))
    if not use_cuda:
        precision_mode = "fp32"
    is_kbit = precision_mode in ("nf4", "nf4_qlora", "4bit")
    use_bf16 = bool(use_cuda and precision_mode in ("bf16_lora", "nf4_qlora", "bf16", "4bit"))

    if use_cuda and bool(model_cfg.get("use_tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    causal_lm = load_peft_causallm_local(
        local_dir=local_dir,
        precision_mode=precision_mode,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        pad_token_id=int(vocab_ids["pad_token_id"]),
        apply_lora=False,
    )
    ranker = CausalLMVocabLogitRanker(
        causal_lm=causal_lm,
        output_mode=str(model_cfg["output_mode"]),
        rating_ids=vocab_ids["rating_ids"],
        yes_id=vocab_ids["yes_id"],
        no_id=vocab_ids["no_id"],
        z5_init_scale=float(model_cfg.get("z5_init_scale", 1.0)),
    ).move_to_device(device, is_kbit=is_kbit)

    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    y_all = train_df["Label"].to_numpy(dtype=np.int64)
    id_thresh = int(s13["id_threshold"])
    ge_mask = ids_all[va_idx_f0] >= id_thresh
    y_va_all = y_all[va_idx_f0]
    y_va_ge = y_va_all[ge_mask]

    compact_lines = build_compact_fewshot_lines(
        train_df,
        deep_v3,
        max_title_chars=int(model_cfg.get("fewshot_max_title_chars", 140)),
        max_areas_chars=int(model_cfg.get("fewshot_max_areas_chars", 80)),
    )
    collator = DynamicPadCollator(
        pad_token_id=int(vocab_ids["pad_token_id"]),
        pad_to_multiple_of=int(model_cfg.get("pad_to_multiple_of", 8)),
        padding_side="left",
    )
    prompt_template = str(model_cfg["prompt_template"])
    max_length = int(model_cfg.get("max_length", 896))
    batch_size = int(model_cfg.get("batch_size", 2))
    blend_alpha = float(model_cfg.get("ce_ord_blend_alpha", 0.50))
    base_p_kw = _fewshot_prompt_kwargs(model_cfg)

    if prompt_template == "qwen3_instruct_fewshot_v5":
        variant_specs = [
            ("plain_assistant_suffix", {**base_p_kw, "instruct_use_empty_think_suffix": False}),
            ("empty_think_suffix", {**base_p_kw, "instruct_use_empty_think_suffix": True}),
        ]
    else:
        variant_specs = [
            ("both_loved_skipped", {**base_p_kw, "reranker_positive_only_query": False}),
            ("positive_only_query", {**base_p_kw, "reranker_positive_only_query": True}),
        ]

    variant_reports: dict[str, Any] = {}
    t0 = time.perf_counter()
    for v_key, v_kw in variant_specs:
        prompts_va, preserve_sfx = build_fewshot_analogy_v5_prompts(
            train_df=train_df,
            deep_v3=deep_v3,
            cards_tr=cards_tr,
            y_all=y_all,
            emb_tr=emb_tr,
            dup_groups=dup_groups_tr,
            pool_idx=tr_idx_f0,
            query_idx=va_idx_f0,
            prompt_template=prompt_template,
            compact_lines=compact_lines,
            **v_kw,
        )
        ids_va = _tokenize_prompt_list(tokenizer, prompts_va, max_length=max_length, preserve_suffix=preserve_sfx)
        ce_va, ord_va, mu_va, yn_va = _eval_vocab_batches_length_sorted(
            ranker,
            ids_va,
            collator=collator,
            batch_size=batch_size,
            device=device,
            use_cuda=use_cuda,
            use_bf16=use_bf16,
            num_workers=int(model_cfg.get("num_workers", 0)),
        )
        m_ge = _compute_zero_shot_metrics(
            ce_va[ge_mask],
            ord_va[ge_mask],
            mu_va[ge_mask],
            None if yn_va is None else yn_va[ge_mask],
            y_va_ge,
            blend_alpha=blend_alpha,
        )
        m_all = _compute_zero_shot_metrics(
            ce_va, ord_va, mu_va, yn_va, y_va_all, blend_alpha=blend_alpha
        )
        variant_reports[v_key] = {
            "use_empty_think_suffix": bool(v_kw["instruct_use_empty_think_suffix"]),
            "reranker_positive_only_query": bool(v_kw["reranker_positive_only_query"]),
            "fold0_ge713": m_ge,
            "fold0_all2494": m_all,
        }

    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_vram = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2) if use_cuda else 0.0

    best_key = max(
        variant_reports.keys(),
        key=lambda k: float(variant_reports[k]["fold0_ge713"]["effective_auc"]),
    )
    best_m = variant_reports[best_key]["fold0_ge713"]
    zs_min_auc = float(model_cfg.get("zero_shot_min_auc", 0.65))

    del ranker, causal_lm
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "active_repo": active_repo,
        "local_subdir": local_dir.name,
        "output_mode": str(model_cfg["output_mode"]),
        "prompt_template": prompt_template,
        "precision_mode": precision_mode,
        "wall_seconds": elapsed_s,
        "peak_vram_mb": peak_vram,
        "zero_shot_min_auc": zs_min_auc,
        "best_variant": best_key,
        "recommended_instruct_empty_think_suffix": bool(variant_reports[best_key]["use_empty_think_suffix"]),
        "recommended_reranker_positive_only_query": bool(variant_reports[best_key]["reranker_positive_only_query"]),
        "zero_shot_auc": float(best_m["effective_auc"]),
        "zero_shot_spearman": float(best_m["effective_spearman"]),
        "zero_shot_combined_auc": float(best_m["combined_auc"]),
        "zero_shot_yesno_auc": best_m["yesno_auc"],
        "passed_zero_shot_gate": bool(float(best_m["effective_auc"]) >= zs_min_auc),
        "variants": variant_reports,
    }


def run_zero_shot_gate(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session13_m5.yaml",
    model_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run mandatory 2-minute pre-training Zero-Shot sanity gate on Fold 0 val (`zero_shot_auc >= 0.70`)."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s13 = load_session13_m5_vocab_config(active_cfg, config_path=config_path)
    rt_profile = profile if profile is not None else detect_hardware_profile()
    if not rt_profile.use_gpu:
        raise RuntimeError("Zero-shot gate requires GPU/PC mode.")

    train_df, test_df, doi_tr_df, doi_te_df, enr_tr, enr_te, deep_v3 = _load_clean_and_enrichment_data(
        active_cfg, s13
    )
    shared = s13["shared"]
    cards_tr, _ = build_llm_rich_v4_paper_cards(
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_tr_df,
        doi_test_df=doi_te_df,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=deep_v3,
        deep_v3_te=deep_v3,
        max_authors=int(shared.get("max_authors_prompt", 6)),
        max_topics=int(shared.get("max_topics_prompt", 5)),
        max_venues=int(shared.get("max_venues_prompt", 4)),
    )
    emb_tr, _ = _load_rag_embeddings_aligned(Path(s13["rag_embeddings_path"]), train_df, test_df)
    dup_groups_tr = build_duplicate_group_ids(train_df)
    splits_l1 = build_joint_2494_l1_splits(
        train_df,
        n_splits=int(s13["n_splits"]),
        seed=int(s13["seed"]),
        w_lt713=float(s13["w_lt713"]),
        dup_weight=float(s13["dup_weight"]),
        id_threshold=int(s13["id_threshold"]),
    )
    sp0 = splits_l1[0]
    tr_idx_f0 = np.asarray(sp0.train_idx, dtype=np.int64)
    va_idx_f0 = np.asarray(sp0.val_idx, dtype=np.int64)

    if model_names is None:
        targets = ["llm_qwen3_4b_instruct_vocab_v2", "llm_qwen3_reranker_4b_vocab_v2"]
        targets = [m for m in targets if m in s13["models"] and bool(s13["models"][m].get("enabled", True))]
    else:
        targets = list(model_names)

    results: dict[str, Any] = {}
    for m_name in targets:
        m_cfg = dict(s13["models"][m_name])
        res = _evaluate_zero_shot_single(
            model_name=m_name,
            model_cfg=m_cfg,
            s13=s13,
            train_df=train_df,
            cards_tr=cards_tr,
            deep_v3=deep_v3,
            emb_tr=emb_tr,
            dup_groups_tr=dup_groups_tr,
            tr_idx_f0=tr_idx_f0,
            va_idx_f0=va_idx_f0,
            profile=rt_profile,
        )
        results[m_name] = res
        _LOGGER.info(
            "[Zero-Shot Gate] %s (%s): auc=%.5f (min=%.3f, pass=%s) spearman=%.5f yesno_auc=%s comb_auc=%.5f vram=%.0fMB wall=%.1fs",
            m_name,
            res["best_variant"],
            res["zero_shot_auc"],
            res["zero_shot_min_auc"],
            res["passed_zero_shot_gate"],
            res["zero_shot_spearman"],
            f"{res['zero_shot_yesno_auc']:.5f}" if res["zero_shot_yesno_auc"] is not None else "n/a",
            res["zero_shot_combined_auc"],
            res["peak_vram_mb"],
            res["wall_seconds"],
        )

    art_dir = Path(s13["artifacts_s13_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)
    gate_path = art_dir / "zero_shot_gate.json"
    existing: dict[str, Any] = {}
    if gate_path.exists():
        try:
            existing = dict((json.loads(gate_path.read_text(encoding="utf-8"))).get("models", {}) or {})
        except Exception:
            existing = {}
    existing.update(results)
    all_passed = all(bool(v.get("passed_zero_shot_gate", False)) for v in existing.values()) if existing else False
    payload = {"session": "session13_m5", "all_passed": all_passed, "models": existing}
    gate_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _compute_vocab_multitask_loss(
    outputs: VocabLogitRankerOutput,
    y_true: torch.Tensor,
    sample_weights: torch.Tensor,
    *,
    label_smoothing: float,
    loss_weights: dict[str, float],
    pairwise_margin: float,
    pairwise_high_low_weight: float,
    bank_gains: torch.Tensor | None,
    bank_y: torch.Tensor | None,
    bank_w: torch.Tensor | None,
) -> torch.Tensor:
    loss = compute_multitask_loss(
        outputs=outputs,
        y_true=y_true,
        sample_weights=sample_weights,
        label_smoothing=label_smoothing,
        loss_weights=loss_weights,
        pairwise_margin=pairwise_margin,
        pairwise_high_low_weight=pairwise_high_low_weight,
        bank_gains=bank_gains,
        bank_y=bank_y,
        bank_w=bank_w,
    )
    w_yn = float(loss_weights.get("yesno_bce", 0.0))
    if outputs.z_yesno is not None and w_yn > 0.0:
        w = sample_weights.float()
        w_sum = torch.clamp(w.sum(), min=1e-8)
        y_worth = (y_true.long() > 1).float()
        yn_per_row = F.binary_cross_entropy_with_logits(outputs.z_yesno.float(), y_worth, reduction="none")
        loss_yn = (yn_per_row * w).sum() / w_sum
        loss = loss + w_yn * loss_yn
    return loss


def _train_predict_vocab_logit_fold(
    *,
    local_model_dir: Path,
    tokenizer: Any,
    vocab_ids: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    deep_v3: pd.DataFrame | None,
    cards_tr: Sequence[str],
    cards_te: Sequence[str],
    compact_lines: Sequence[str],
    emb_tr: np.ndarray,
    emb_te: np.ndarray | None,
    dup_groups_tr: np.ndarray,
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
) -> tuple[FoldPredictions, FoldPredictions | None, float]:
    """Fine-tune one fold using zero-random-head vocab logits, left-padding, and SWA-Lite Top-2 adapters."""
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
    output_mode = str(model_cfg["output_mode"])
    max_length = int(model_cfg.get("max_length", 896))
    p_kw = _fewshot_prompt_kwargs(model_cfg)

    sub_tr_prompts, preserve_sfx = build_fewshot_analogy_v5_prompts(
        train_df=train_df,
        deep_v3=deep_v3,
        cards_tr=cards_tr,
        y_all=y_all,
        emb_tr=emb_tr,
        dup_groups=dup_groups_tr,
        pool_idx=sub_tr_global,
        query_idx=sub_tr_global,
        prompt_template=prompt_template,
        compact_lines=compact_lines,
        **p_kw,
    )
    sub_va_prompts, _ = build_fewshot_analogy_v5_prompts(
        train_df=train_df,
        deep_v3=deep_v3,
        cards_tr=cards_tr,
        y_all=y_all,
        emb_tr=emb_tr,
        dup_groups=dup_groups_tr,
        pool_idx=sub_tr_global,
        query_idx=sub_va_global,
        prompt_template=prompt_template,
        compact_lines=compact_lines,
        **p_kw,
    )
    va_prompts, _ = build_fewshot_analogy_v5_prompts(
        train_df=train_df,
        deep_v3=deep_v3,
        cards_tr=cards_tr,
        y_all=y_all,
        emb_tr=emb_tr,
        dup_groups=dup_groups_tr,
        pool_idx=tr_idx,
        query_idx=va_idx,
        prompt_template=prompt_template,
        compact_lines=compact_lines,
        **p_kw,
    )
    te_prompts: list[str] = []
    if eval_test:
        if test_df is None or emb_te is None:
            raise ValueError("eval_test=True requires test_df and emb_te.")
        te_venues = test_df["venue"].fillna("").astype(str).tolist()
        te_prompts, _ = build_fewshot_analogy_v5_prompts(
            train_df=train_df,
            deep_v3=deep_v3,
            cards_tr=cards_tr,
            y_all=y_all,
            emb_tr=emb_tr,
            dup_groups=dup_groups_tr,
            pool_idx=tr_idx,
            query_idx=np.arange(len(cards_te), dtype=np.int64),
            prompt_template=prompt_template,
            target_cards=cards_te,
            emb_query=emb_te,
            venues_query=te_venues,
            is_test_query=True,
            compact_lines=compact_lines,
            **p_kw,
        )

    sub_tr_ids = _tokenize_prompt_list(tokenizer, sub_tr_prompts, max_length=max_length, preserve_suffix=preserve_sfx)
    sub_va_ids = _tokenize_prompt_list(tokenizer, sub_va_prompts, max_length=max_length, preserve_suffix=preserve_sfx)
    va_ids = _tokenize_prompt_list(tokenizer, va_prompts, max_length=max_length, preserve_suffix=preserve_sfx)
    te_ids = (
        _tokenize_prompt_list(tokenizer, te_prompts, max_length=max_length, preserve_suffix=preserve_sfx)
        if eval_test
        else None
    )

    precision_mode = str(model_cfg.get("preferred_mode", "bf16_lora"))
    if not use_cuda:
        precision_mode = "fp32"
    is_kbit = precision_mode in ("nf4", "nf4_qlora", "4bit")
    use_bf16 = bool(use_cuda and precision_mode in ("bf16_lora", "nf4_qlora", "bf16", "4bit"))

    causal_lm = load_peft_causallm_local(
        local_dir=local_model_dir,
        precision_mode=precision_mode,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        pad_token_id=int(vocab_ids["pad_token_id"]),
        apply_lora=True,
        lora_r=int(model_cfg.get("lora_r", 16)),
        lora_alpha=int(model_cfg.get("lora_alpha", 32)),
        lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
        lora_target_modules=list(model_cfg.get("lora_target_modules", [])),
        grad_checkpointing=bool(model_cfg.get("gradient_checkpointing", True)),
    )
    model = CausalLMVocabLogitRanker(
        causal_lm=causal_lm,
        output_mode=output_mode,
        rating_ids=vocab_ids["rating_ids"],
        yes_id=vocab_ids["yes_id"],
        no_id=vocab_ids["no_id"],
        z5_init_scale=float(model_cfg.get("z5_init_scale", 1.0)),
    ).move_to_device(device, is_kbit=is_kbit)

    lr_lora = float(lr_lora_override if lr_lora_override is not None else model_cfg["lr_lora"])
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
    epochs = int(model_cfg.get("epochs", 3))
    eval_per_epoch = max(1, int(model_cfg.get("eval_per_epoch", 2)))
    patience_evals = max(1, int(model_cfg.get("patience_evals", 3)))
    blend_alpha = float(model_cfg.get("ce_ord_blend_alpha", 0.50))
    sel_nll_weight = float(model_cfg.get("sel_nll_weight", 1.0))
    sel_auc_weight = float(model_cfg.get("sel_auc_weight", 0.35))
    swa_top_k = max(1, int(model_cfg.get("swa_top_k_checkpoints", 2)))
    num_workers = int(model_cfg.get("num_workers", 0))
    pad_mult = int(model_cfg.get("pad_to_multiple_of", 8))

    collator = DynamicPadCollator(
        pad_token_id=int(vocab_ids["pad_token_id"]),
        pad_to_multiple_of=pad_mult,
        padding_side="left",
    )
    ds_tr = _TokenizedListDataset(sub_tr_ids, y=y_all[sub_tr_global], w=sub_tr_w)
    batch_sampler = LengthBucketBatchSampler(
        [len(s) for s in sub_tr_ids],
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

    param_groups = build_vocab_lora_param_groups(model, lr_lora=lr_lora, weight_decay=weight_decay)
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
        {max(1, min(n_opt_steps_epoch, round(k * n_opt_steps_epoch / eval_per_epoch))) for k in range(1, eval_per_epoch + 1)}
    )

    y_sub_va = y_all[sub_va_global]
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
        va_ce, va_ord, _, _ = _eval_vocab_batches_length_sorted(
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
        yw = (y_sub_va > 1).astype(np.int64)
        p_w = np.clip(1.0 - probs_blend[:, 0], 0.0, 1.0)
        val_auc = float(roc_auc_score(yw, p_w)) if len(np.unique(yw)) > 1 else 0.5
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

            loss = _compute_vocab_multitask_loss(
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
            "SWA-Lite averaged top-%d vocab LoRA checkpoints (scores=%s)",
            len(used_ckpts),
            [round(sc, 5) for sc, _ in used_ckpts],
        )
    top_checkpoints.clear()

    _load_trainable_state_dict(model, best_state, device=device)
    del best_state

    va_ce, va_ord, va_mu_head, _ = _eval_vocab_batches_length_sorted(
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
        te_ce, te_ord, te_mu_head, _ = _eval_vocab_batches_length_sorted(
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
    del model, causal_lm, optimizer, scheduler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return val_preds, test_preds, elapsed_s


def train_or_load_session13_single_vocab_llm(
    model_name: str,
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session13_m5.yaml",
    force_retrain: bool = False,
    fold0_only: bool = False,
) -> ModelResult | None:
    """Train (or load cached) one M5 CausalLM Vocab-Logit Ranker on L1 Joint-2494 + L2 Author-GroupKFold."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s13 = load_session13_m5_vocab_config(active_cfg, config_path=config_path)
    if model_name not in s13["models"]:
        raise KeyError(f"Unknown Session 13 LLM '{model_name}'. Available: {list(s13['models'].keys())}")

    model_cfg = dict(s13["models"][model_name])
    if not bool(model_cfg.get("enabled", True)):
        _LOGGER.info("[%s] Disabled in config (enabled=false); skipping.", model_name)
        return None

    save_dir = Path(s13["models_s13_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    npz_path = save_dir / f"{model_name}.npz"
    json_path = save_dir / f"{model_name}.json"
    status_path = save_dir / f"{model_name}_status.json"

    if not force_retrain and npz_path.exists() and json_path.exists():
        res = load_model_result(model_name, save_dir)
        _LOGGER.info("[%s] Loaded cached Session 13 LLM artifact from %s", model_name, npz_path)
        return res

    if not force_retrain and status_path.exists():
        try:
            st_obj = json.loads(status_path.read_text(encoding="utf-8"))
            if st_obj.get("status") in ("ABORTED_FOLD0_GUARD", "SKIPPED_4B_BELOW_0815"):
                _LOGGER.warning("[%s] Skipping previously flagged model (%s).", model_name, st_obj.get("status"))
                return None
        except Exception:
            pass

    rt_profile = profile if profile is not None else detect_hardware_profile()
    if not rt_profile.use_gpu:
        raise RuntimeError(
            f"[{model_name}] Training open-weight LLM requires GPU/PC mode (laptop mode uses cached .npz/.json)."
        )

    cond_min_auc = model_cfg.get("conditional_on_4b_min_auc")
    if cond_min_auc is not None:
        ref_4b_names = ["llm_qwen3_4b_instruct_vocab_v2", "llm_qwen3_reranker_4b_vocab_v2"]
        aucs_4b: list[float] = []
        for rname in ref_4b_names:
            rp = save_dir / f"{rname}.json"
            if rp.exists():
                aucs_4b.append(float(load_model_result(rname, save_dir).metrics_l1.get("binary_auc", 0.0)))
        best_4b = max(aucs_4b) if aucs_4b else 0.0
        if best_4b < float(cond_min_auc):
            reason = f"best_4b_l1_auc={best_4b:.5f} < conditional_on_4b_min_auc={float(cond_min_auc):.5f}"
            _LOGGER.warning("[%s] SKIPPED_4B_BELOW_0815: %s", model_name, reason)
            status_path.write_text(
                json.dumps({"model": model_name, "status": "SKIPPED_4B_BELOW_0815", "reason": reason}, indent=2),
                encoding="utf-8",
            )
            return None

    local_dir, active_repo = resolve_local_model_dir(s13["external_llm_models_dir"], model_cfg)
    tokenizer = _load_tokenizer_local(
        local_dir,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    vocab_ids = resolve_vocab_token_ids(tokenizer)

    train_df, test_df, doi_tr_df, doi_te_df, enr_tr, enr_te, deep_v3 = _load_clean_and_enrichment_data(
        active_cfg, s13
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
    compact_lines = build_compact_fewshot_lines(
        train_df,
        deep_v3,
        max_title_chars=int(model_cfg.get("fewshot_max_title_chars", 140)),
        max_areas_chars=int(model_cfg.get("fewshot_max_areas_chars", 80)),
    )
    emb_tr, emb_te = _load_rag_embeddings_aligned(Path(s13["rag_embeddings_path"]), train_df, test_df)
    dup_groups_tr = build_duplicate_group_ids(train_df)

    base_seed = int(s13["seed"])
    id_thresh = int(s13["id_threshold"])
    n_splits = int(s13["n_splits"])
    w_lt713 = float(s13["w_lt713"])
    dup_weight = float(s13["dup_weight"])
    inner_val_frac = float(s13["inner_val_frac"])
    n_trials = int(s13["n_sim_trials"])
    target_eval_n = int(s13["target_eval_n"])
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
    fold0_min_auc = float(model_cfg.get("fold0_min_auc", 0.810))
    fold0_hard_abort_auc = float(model_cfg.get("fold0_hard_abort_auc", 0.785))
    fallback_lr_lora = model_cfg.get("fallback_lr_lora")
    graceful_abort = bool(model_cfg.get("graceful_abort_on_guard", True))

    ckpt_dir = save_dir / model_name / "fold_ckpts"
    if force_retrain and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    torch.cuda.reset_peak_memory_stats()
    l1_va_idx: list[np.ndarray] = []
    l1_va_preds: list[FoldPredictions] = []
    l1_te_preds: list[FoldPredictions] = []
    l2_va_idx: list[np.ndarray] = []
    l2_va_preds: list[FoldPredictions] = []
    chosen_lr_lora = float(model_cfg["lr_lora"])
    fold0_auc_observed = 0.0

    with resource_monitor(f"train_m5_s13_{model_name}", _LOGGER) as st:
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
                    va_p, te_p, elapsed_s = _train_predict_vocab_logit_fold(
                        local_model_dir=local_dir,
                        tokenizer=tokenizer,
                        vocab_ids=vocab_ids,
                        train_df=train_df,
                        test_df=test_df,
                        deep_v3=deep_v3,
                        cards_tr=cards_tr,
                        cards_te=cards_te,
                        compact_lines=compact_lines,
                        emb_tr=emb_tr,
                        emb_te=emb_te,
                        dup_groups_tr=dup_groups_tr,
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
                    )
                    assert te_p is not None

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
                        _LOGGER.info(
                            "[%s] Fold-0 L1 AUC=%.5f (guard min=%.3f, hard_abort=%.3f)",
                            model_name,
                            fold0_auc_observed,
                            fold0_min_auc,
                            fold0_hard_abort_auc,
                        )
                        if fold0_auc_observed < fold0_min_auc and fallback_lr_lora is not None:
                            fb_lr = float(fallback_lr_lora)
                            _LOGGER.warning(
                                "[%s] Fold-0 AUC %.5f < %.3f -> retrying Fold-0 with fallback_lr_lora=%.2e",
                                model_name,
                                fold0_auc_observed,
                                fold0_min_auc,
                                fb_lr,
                            )
                            va_fb, te_fb, elapsed_fb = _train_predict_vocab_logit_fold(
                                local_model_dir=local_dir,
                                tokenizer=tokenizer,
                                vocab_ids=vocab_ids,
                                train_df=train_df,
                                test_df=test_df,
                                deep_v3=deep_v3,
                                cards_tr=cards_tr,
                                cards_te=cards_te,
                                compact_lines=compact_lines,
                                emb_tr=emb_tr,
                                emb_te=emb_te,
                                dup_groups_tr=dup_groups_tr,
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
                            reason = f"fold0_auc={fold0_auc_observed:.5f} < hard_abort={fold0_hard_abort_auc:.5f}"
                            _LOGGER.error("[%s] ABORTED_FOLD0_GUARD: %s", model_name, reason)
                            status_path.write_text(
                                json.dumps(
                                    {
                                        "model": model_name,
                                        "active_repo": active_repo,
                                        "status": "ABORTED_FOLD0_GUARD",
                                        "reason": reason,
                                        "fold0_auc": fold0_auc_observed,
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                            if graceful_abort:
                                return None
                            raise RuntimeError(f"[{model_name}] {reason}")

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
                _LOGGER.info("[%s] --fold0-only complete: fold0_auc=%.5f", model_name, fold0_auc_observed)
                return None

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
                    va_p, _, elapsed_s = _train_predict_vocab_logit_fold(
                        local_model_dir=local_dir,
                        tokenizer=tokenizer,
                        vocab_ids=vocab_ids,
                        train_df=train_df,
                        test_df=test_df,
                        deep_v3=deep_v3,
                        cards_tr=cards_tr,
                        cards_te=cards_te,
                        compact_lines=compact_lines,
                        emb_tr=emb_tr,
                        emb_te=emb_te,
                        dup_groups_tr=dup_groups_tr,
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
        family="llm_vocab_m5",
        formulation=f"{model_cfg['prompt_template']}_{model_cfg['output_mode']}_{model_cfg.get('preferred_mode', 'bf16_lora')}",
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
            "output_mode": str(model_cfg["output_mode"]),
            "prompt_template": str(model_cfg["prompt_template"]),
            "precision_mode": str(model_cfg.get("preferred_mode", "bf16_lora")),
            "padding_side": "left",
            "max_length": int(model_cfg["max_length"]),
            "lora_r": int(model_cfg["lora_r"]),
            "lora_alpha": int(model_cfg["lora_alpha"]),
            "lr_lora": float(chosen_lr_lora),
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


def train_and_merge_nemotron_seed2(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session13_m5.yaml",
    force_retrain: bool = False,
) -> ModelResult | None:
    """Train optional Seed-1042 of Nemotron-1B and merge 50/50 with Session 12 Seed-42 into `llm_nemotron_rerank_1b_v2_2seed`."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s13 = load_session13_m5_vocab_config(active_cfg, config_path=config_path)
    nem_cfg = dict(s13.get("nemotron_seed2_m5", {}) or {})
    if not nem_cfg or not bool(nem_cfg.get("enabled", False)):
        _LOGGER.info("[nemotron_seed2_m5] Disabled; skipping.")
        return None

    save_dir = Path(s13["models_s13_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    merged_name = str(nem_cfg.get("merged_out_name", "llm_nemotron_rerank_1b_v2_2seed"))
    if not force_retrain and (save_dir / f"{merged_name}.npz").exists() and (save_dir / f"{merged_name}.json").exists():
        res = load_model_result(merged_name, save_dir)
        _LOGGER.info("[%s] Loaded cached 2-seed Nemotron artifact.", merged_name)
        return res

    seed2_name = str(nem_cfg.get("model_name", "llm_nemotron_rerank_1b_v2_seed1042"))
    if not force_retrain and (save_dir / f"{seed2_name}.npz").exists() and (save_dir / f"{seed2_name}.json").exists():
        _LOGGER.info("[%s] Using cached seed-2 Nemotron artifact.", seed2_name)
    else:
        rt_profile = profile if profile is not None else detect_hardware_profile()
        if not rt_profile.use_gpu:
            raise RuntimeError("Training Nemotron Seed-2 requires GPU mode.")

        temp_yaml = Path(s13["artifacts_s13_dir"]) / "_tmp_nemotron_seed2.yaml"
        temp_yaml.parent.mkdir(parents=True, exist_ok=True)
        raw_clone = dict(s13["raw"])
        raw_clone["artifacts_s12_dir"] = str(s13["artifacts_s13_dir"])
        raw_clone["models_s12_dir"] = str(s13["models_s13_dir"])
        raw_clone["llm_qlora_m5"] = {
            "external_llm_models_dir": str(s13["external_llm_models_dir"]),
            "shared": dict(nem_cfg),
            "models": {seed2_name: dict(nem_cfg)},
        }
        temp_yaml.write_text(yaml.safe_dump(raw_clone, sort_keys=False), encoding="utf-8")
        try:
            res_s2 = train_or_load_session12_single_llm(
                model_name=seed2_name,
                cfg=active_cfg,
                profile=rt_profile,
                config_path=temp_yaml,
                force_retrain=force_retrain,
            )
            if res_s2 is None:
                return None
        finally:
            temp_yaml.unlink(missing_ok=True)

    base_dir_raw = Path(str(nem_cfg.get("base_dir", "artifacts/session12_m5/models")))
    base_dir = base_dir_raw if base_dir_raw.is_absolute() else (active_cfg.project_root / base_dir_raw)
    base_name = str(nem_cfg.get("base_name", "llm_nemotron_rerank_1b_v2"))

    train_df, *_ = _load_clean_and_enrichment_data(active_cfg, s13)
    merged = merge_two_seed_encoder_artifacts(
        base_dir=base_dir,
        base_name=base_name,
        seed2_dir=save_dir,
        seed2_name=seed2_name,
        out_dir=save_dir,
        out_name=merged_name,
        family="llm_qlora_m5",
        weight_base=float(nem_cfg.get("weight_base", 0.50)),
        weight_seed2=float(nem_cfg.get("weight_seed2", 0.50)),
        train_df=train_df,
        cfg=active_cfg,
        id_threshold=int(s13["id_threshold"]),
        n_trials=int(s13["n_sim_trials"]),
        seed=int(s13["seed"]),
        target_eval_n=int(s13["target_eval_n"]),
    )
    return merged


def build_wp2_s13_comparison(
    cfg: ProjectConfig | None = None,
    *,
    config_path: str | Path = "configs/session13_m5.yaml",
) -> dict[str, Any]:
    """Compare Session 13 Zero-Shot vs Fine-Tuned Vocab-Logit LLMs against S12 & Method-4 anchors."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s13 = load_session13_m5_vocab_config(active_cfg, config_path=config_path)
    root = active_cfg.project_root
    id_thresh = int(s13["id_threshold"])

    s1_dir = Path(s13["artifacts_dir"])
    p_tr = s1_dir / "train_clean.parquet"
    if p_tr.exists():
        train_df = pd.read_parquet(p_tr)
    else:
        raw_tr, _, _ = load_raw_datasets(active_cfg)
        train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
    train_ge_df = train_df[train_df["id"].to_numpy(dtype=np.int64) >= id_thresh].reset_index(drop=True)
    y_ge = train_ge_df["Label"].to_numpy(dtype=np.int64)
    sv_ge = train_ge_df["sub_venue"].fillna("").astype(str).to_numpy() if "sub_venue" in train_ge_df.columns else None
    vn_ge = train_ge_df["venue"].fillna("").astype(str).to_numpy() if "venue" in train_ge_df.columns else None

    zs_path = Path(s13["artifacts_s13_dir"]) / "zero_shot_gate.json"
    zs_map: dict[str, Any] = (
        dict((json.loads(zs_path.read_text(encoding="utf-8"))).get("models", {}) or {})
        if zs_path.exists()
        else {}
    )

    m4_anchors: list[tuple[str, Path]] = [
        ("ft_ce_pair_persona_bgem3_v6_3seed", root / "artifacts/session11/models"),
        ("ft_bge_large_v5_compact_swa", root / "artifacts/session10/models"),
        ("lgbm_v6_residual_bc_clean", root / "artifacts/session11/models"),
        ("lgbm_v5_ordinal_deepv3", root / "artifacts/session10/models"),
        ("llm_nemotron_rerank_1b_v2", root / "artifacts/session12_m5/models"),
    ]
    anchor_results: dict[str, ModelResult] = {}
    anchor_rows: list[dict[str, Any]] = []
    for a_name, a_dir in m4_anchors:
        if (a_dir / f"{a_name}.npz").exists() and (a_dir / f"{a_name}.json").exists():
            res = load_model_result(a_name, a_dir)
            anchor_results[a_name] = res
            p_w = np.clip(1.0 - res.oof_probs_l1[:, 0], 0.0, 1.0)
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
                    "subvenue_aucs": _compute_canonical_subvenue_aucs(y_ge, p_w, sv_ge, vn_ge),
                }
            )

    models_s13_dir = Path(s13["models_s13_dir"])
    models_s12_dir = Path(s13["models_s12_dir"])
    s13_names = list(
        dict.fromkeys(
            list(s13["models"].keys()) + ["llm_nemotron_rerank_1b_v2_2seed", "llm_nemotron_rerank_1b_v2"]
        )
    )

    s13_rows: list[dict[str, Any]] = []
    spearman_matrix: dict[str, dict[str, Any]] = {}
    for m_name in s13_names:
        src_dir = models_s13_dir if (models_s13_dir / f"{m_name}.npz").exists() else models_s12_dir
        npz_p = src_dir / f"{m_name}.npz"
        json_p = src_dir / f"{m_name}.json"
        status_p = models_s13_dir / f"{m_name}_status.json"
        st_obj: dict[str, Any] = {}
        if status_p.exists():
            try:
                st_obj = json.loads(status_p.read_text(encoding="utf-8"))
            except Exception:
                st_obj = {}

        zs_info = zs_map.get(m_name, {}) or {}
        if npz_p.exists() and json_p.exists():
            res = load_model_result(m_name, src_dir)
            p_w = np.clip(1.0 - res.oof_probs_l1[:, 0], 0.0, 1.0)
            mu_l1 = np.asarray(res.oof_mu_gain_l1, dtype=np.float64)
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
            s13_rows.append(
                {
                    "name": m_name,
                    "family": res.family,
                    "formulation": res.formulation,
                    "status": st_obj.get("status", "COMPLETED"),
                    "active_repo": res.params.get("active_repo", st_obj.get("active_repo", "")),
                    "license": res.params.get("license", ""),
                    "wall_seconds": float(res.wall_seconds),
                    "peak_vram_mb": float(res.params.get("peak_vram_mb", st_obj.get("peak_vram_mb", 0.0))),
                    "zero_shot_auc": zs_info.get("zero_shot_auc"),
                    "zero_shot_spearman": zs_info.get("zero_shot_spearman"),
                    "zero_shot_yesno_auc": zs_info.get("zero_shot_yesno_auc"),
                    "l1_mean_298": float(res.metrics_l1.get("mean_298", 0.0)),
                    "l1_p10_298": float(res.metrics_l1.get("p10_298", 0.0)),
                    "l1_auc": float(res.metrics_l1.get("binary_auc", 0.0)),
                    "l1_spearman": float(res.metrics_l1.get("spearman_rho", 0.0)),
                    "l1_cal_ll": float(res.metrics_l1.get("logloss_cal", 0.0)),
                    "l2_mean_298": float(res.metrics_l2.get("mean_298", 0.0)),
                    "l2_auc": float(res.metrics_l2.get("binary_auc", 0.0)),
                    "subvenue_aucs": _compute_canonical_subvenue_aucs(y_ge, p_w, sv_ge, vn_ge),
                }
            )
        else:
            s13_rows.append(
                {
                    "name": m_name,
                    "status": st_obj.get("status", "NOT_RUN"),
                    "active_repo": st_obj.get("active_repo", s13["models"].get(m_name, {}).get("repo_id", "")),
                    "reason": st_obj.get("reason", ""),
                    "zero_shot_auc": zs_info.get("zero_shot_auc"),
                    "zero_shot_spearman": zs_info.get("zero_shot_spearman"),
                    "fold0_auc": st_obj.get("fold0_auc"),
                }
            )

    s12_abort_info: dict[str, Any] = {}
    s12_q_st = models_s12_dir / "llm_qwen3_reranker_4b_qlora_status.json"
    if s12_q_st.exists():
        s12_abort_info = json.loads(s12_q_st.read_text(encoding="utf-8"))

    payload = {
        "session": "session13_m5_wp2",
        "s12_qwen3_reranker_4b_abort": s12_abort_info,
        "s13_models": s13_rows,
        "m4_anchors": anchor_rows,
        "spearman_vs_m4": spearman_matrix,
    }
    out_path = Path(s13["artifacts_s13_dir"]) / "wp2_llm_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _LOGGER.info("Saved Session 13 WP2 comparison audit to %s", out_path)
    return payload


def train_or_load_session13_all_llms(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session13_m5.yaml",
    model_names: Sequence[str] | None = None,
    force_retrain: bool = False,
    fold0_only: bool = False,
    include_nemotron_seed2: bool = False,
) -> dict[str, ModelResult | None]:
    """Train or load Session 13 CausalLM Vocab-Logit LLMs sequentially."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    s13 = load_session13_m5_vocab_config(active_cfg, config_path=config_path)
    targets = list(model_names) if model_names is not None else list(s13["models"].keys())
    out: dict[str, ModelResult | None] = {}
    for name in targets:
        out[name] = train_or_load_session13_single_vocab_llm(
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

    if include_nemotron_seed2 and not fold0_only:
        out["llm_nemotron_rerank_1b_v2_2seed"] = train_and_merge_nemotron_seed2(
            cfg=active_cfg,
            profile=profile,
            config_path=config_path,
            force_retrain=force_retrain,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Method-5 / Session 13 CausalLM Vocab-Logit Ranker Engine")
    parser.add_argument("--config", type=str, default="configs/session13_m5.yaml")
    parser.add_argument("--model", type=str, default="all", help="Model key or 'all'")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "pc", "laptop"])
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--fold0-only", action="store_true")
    parser.add_argument("--zero-shot-gate", action="store_true", help="Run mandatory pre-training Zero-Shot Gate")
    parser.add_argument("--run-nemotron-seed2", action="store_true", help="Train Seed-1042 of Nemotron-1B & merge 2seed")
    parser.add_argument("--build-comparison", action="store_true", help="Build artifacts/session13_m5/wp2_llm_comparison.json")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    force_cpu = args.profile == "laptop"
    profile = detect_hardware_profile(force_cpu=force_cpu)
    cfg = load_config(args.config)
    s13 = load_session13_m5_vocab_config(cfg, config_path=args.config)

    if args.build_comparison:
        build_wp2_s13_comparison(cfg, config_path=args.config)
        return 0

    if args.zero_shot_gate:
        targets = None if args.model == "all" else [args.model]
        gate = run_zero_shot_gate(cfg=cfg, profile=profile, config_path=args.config, model_names=targets)
        print(json.dumps(gate, indent=2))
        return 0 if gate.get("all_passed", False) else 2

    if args.run_nemotron_seed2:
        train_and_merge_nemotron_seed2(
            cfg=cfg,
            profile=profile,
            config_path=args.config,
            force_retrain=bool(args.force_retrain),
        )
        return 0

    targets = list(s13["models"].keys()) if args.model == "all" else [args.model]
    train_or_load_session13_all_llms(
        cfg=cfg,
        profile=profile,
        config_path=args.config,
        model_names=targets,
        force_retrain=bool(args.force_retrain),
        fold0_only=bool(args.fold0_only),
        include_nemotron_seed2=(args.model == "all"),
    )
    if args.model == "all" and not args.fold0_only:
        build_wp2_s13_comparison(cfg, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Sequential Zero-Leakage Neural Embedding Extractor with GPU Hygiene & CPU Replay.

Supports 6 frozen scholarly/general SOTA embedders (8 total views):
  1. zeroentropy/zembed-1-embedding -> `zembed_4b`
  2. perplexity-ai/pplx-embed-v1-4b -> `pplx_4b`
  3. Qwen/Qwen3-Embedding-4B -> `qwen3_doc` and `qwen3_instr` (single weight load)
  4. J0nasW/sciembed-base -> `sciembed_149m`
  5. allenai/specter2_base + [PRX]/[CLF] adapters -> `specter2_prox`, `specter2_cls`
  6. dmis-lab/UltraBERT-380M -> `ultrabert_380m`

Key design invariants:
- No unsupervised fitting (no PCA/whitening/TF-IDF) across train+test rows. Each row is
  embedded strictly independently as a normalized dense vector and saved keyed by paper `id`.
- Sequential bfloat16 + SDPA execution with length-sorted dynamic batching, OOM retry,
  and strict `del model; gc.collect(); torch.cuda.empty_cache()` between models.
- Clean `--cpu-replay` read-only cache mode that loads `.safetensors` on CPU without torch/GPU.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features._utils import format_paper_text, l2_normalize, safe_str

DEFAULT_MODEL_KEYS: Tuple[str, ...] = (
    "zembed_4b",
    "pplx_4b",
    "qwen3_doc",
    "qwen3_instr",
    "sciembed_149m",
    "specter2_prox",
    "specter2_cls",
    "ultrabert_380m",
)

QWEN3_INSTRUCT_TASK = (
    "Judge research paper relevance and priority for Formal Methods, Knowledge "
    "Representation, Logic, and Automated Reasoning."
)


@dataclass(frozen=True)
class EmbedderSpec:
    """Configuration for a frozen neural embedding view."""

    key: str
    repo_id: str
    pooling: str  # "lasttoken", "mean", "cls"
    max_length: int
    dim: int
    batch_size: int
    trust_remote_code: bool = False
    padding_side: str = "right"
    adapter_repo: Optional[str] = None
    adapter_tag: Optional[str] = None
    text_mode: str = "full"  # "full", "zembed_doc", "qwen3_instr", "title_abs", "specter2"


EMBEDDER_SPECS: Dict[str, EmbedderSpec] = {
    "zembed_4b": EmbedderSpec(
        key="zembed_4b",
        repo_id="zeroentropy/zembed-1-embedding",
        pooling="lasttoken",
        max_length=2048,
        dim=2560,
        batch_size=8,
        trust_remote_code=True,
        padding_side="left",
        text_mode="zembed_doc",
    ),
    "pplx_4b": EmbedderSpec(
        key="pplx_4b",
        repo_id="perplexity-ai/pplx-embed-v1-4b",
        pooling="mean",
        max_length=2048,
        dim=2560,
        batch_size=8,
        trust_remote_code=True,
        padding_side="right",
        text_mode="full",
    ),
    "qwen3_doc": EmbedderSpec(
        key="qwen3_doc",
        repo_id="Qwen/Qwen3-Embedding-4B",
        pooling="lasttoken",
        max_length=2048,
        dim=2560,
        batch_size=8,
        trust_remote_code=False,
        padding_side="left",
        text_mode="full",
    ),
    "qwen3_instr": EmbedderSpec(
        key="qwen3_instr",
        repo_id="Qwen/Qwen3-Embedding-4B",
        pooling="lasttoken",
        max_length=2048,
        dim=2560,
        batch_size=8,
        trust_remote_code=False,
        padding_side="left",
        text_mode="qwen3_instr",
    ),
    "sciembed_149m": EmbedderSpec(
        key="sciembed_149m",
        repo_id="J0nasW/sciembed-base",
        pooling="mean",
        max_length=512,
        dim=768,
        batch_size=32,
        trust_remote_code=False,
        padding_side="right",
        text_mode="title_abs",
    ),
    "specter2_prox": EmbedderSpec(
        key="specter2_prox",
        repo_id="allenai/specter2_base",
        pooling="cls",
        max_length=512,
        dim=768,
        batch_size=32,
        trust_remote_code=False,
        padding_side="right",
        adapter_repo="allenai/specter2",
        adapter_tag="[PRX]",
        text_mode="specter2",
    ),
    "specter2_cls": EmbedderSpec(
        key="specter2_cls",
        repo_id="allenai/specter2_base",
        pooling="cls",
        max_length=512,
        dim=768,
        batch_size=32,
        trust_remote_code=False,
        padding_side="right",
        adapter_repo="allenai/specter2_classification",
        adapter_tag="[CLF]",
        text_mode="specter2",
    ),
    "ultrabert_380m": EmbedderSpec(
        key="ultrabert_380m",
        repo_id="dmis-lab/UltraBERT-380M",
        pooling="mean",
        max_length=2048,
        dim=1024,
        batch_size=16,
        trust_remote_code=False,
        padding_side="right",
        text_mode="full",
    ),
}


def resolve_embeddings_dir(cache_dir: str | Path) -> Path:
    """Normalizes `cache_dir` to `<root>/embeddings` whether root or embeddings dir was given."""
    p = Path(cache_dir)
    if p.name == "embeddings":
        return p
    return p / "embeddings"


def inspect_hf_repo_metadata(repo_id: str) -> Dict[str, Any]:
    """Best-effort HF Hub metadata inspection for pooling mode, max length, and custom code."""
    meta: Dict[str, Any] = {"repo_id": repo_id, "inspected": False}
    try:
        from huggingface_hub import hf_hub_download

        for rel_name in ("config.json", "1_Pooling/config.json", "config_sentence_transformers.json"):
            try:
                fpath = hf_hub_download(repo_id=repo_id, filename=rel_name)
                with open(fpath, "r", encoding="utf-8") as fh:
                    meta[rel_name] = json.load(fh)
            except Exception:
                pass
        meta["inspected"] = True
    except Exception:
        pass
    return meta


def format_texts_for_spec(
    df: pd.DataFrame,
    spec: EmbedderSpec,
    sep_token: str = " [SEP] ",
) -> List[str]:
    """Formats paper DataFrame rows according to a specific embedder's input convention."""
    texts: List[str] = []
    for _, row in df.iterrows():
        title = safe_str(row.get("title", ""))
        abstract = safe_str(row.get("abstract_or_tldr", ""))
        if spec.text_mode == "specter2":
            # Keep title+abstract format matching allenai/specter2 training setup
            if not abstract:
                concepts = safe_str(row.get("concepts", "")).replace("_", " ")
                venue = safe_str(row.get("venue", "")).upper()
                fallback = f"{venue} {concepts}".strip()
                texts.append(f"{title}{sep_token}{fallback}" if fallback else title)
            else:
                texts.append(f"{title}{sep_token}{abstract[:2400]}")
        elif spec.text_mode == "title_abs":
            if abstract:
                texts.append(f"{title}\n\n{abstract[:2400]}")
            else:
                venue = safe_str(row.get("venue", "")).upper()
                concepts = safe_str(row.get("concepts", "")).replace("_", " ")
                extra = " | ".join(x for x in (venue, concepts) if x)
                texts.append(f"{title}\n\n{extra}" if extra else title)
        elif spec.text_mode == "zembed_doc":
            body = format_paper_text(row, include_meta=True)
            # Explicit ChatML wrapper required because ZembedTransformer.tokenize bypasses ST 6.3 preprocess
            texts.append(f"<|im_start|>system\ndocument<|im_end|>\n<|im_start|>user\n{body}<|im_end|>\n")
        elif spec.text_mode == "qwen3_instr":
            body = format_paper_text(row, include_meta=True)
            texts.append(f"Instruct: {QWEN3_INSTRUCT_TASK}\nQuery:{body}")
        else:
            texts.append(format_paper_text(row, include_meta=True))
    return texts


def _release_torch_memory(*objs: Any) -> None:
    """Deletes model/tokenizer references and runs GC + CUDA cache cleanup."""
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _align_cached_rows(
    cached_ids: np.ndarray,
    cached_emb: np.ndarray,
    target_ids: np.ndarray,
    model_key: str,
    split_name: str,
) -> np.ndarray:
    """Aligns cached embedding rows strictly by paper `id` lookup."""
    if len(target_ids) == 0:
        dim = int(cached_emb.shape[1]) if cached_emb.ndim == 2 else 0
        return np.zeros((0, dim), dtype=np.float32)

    id_to_row = {int(pid): idx for idx, pid in enumerate(cached_ids.tolist())}
    if len(cached_ids) == len(target_ids) and np.array_equal(cached_ids.astype(np.int64), target_ids.astype(np.int64)):
        return l2_normalize(cached_emb.astype(np.float32, copy=False))

    indices: List[int] = []
    missing: List[int] = []
    for pid in target_ids.tolist():
        ip = int(pid)
        if ip in id_to_row:
            indices.append(id_to_row[ip])
        else:
            missing.append(ip)
    if missing:
        raise KeyError(
            f"Cached embeddings '{model_key}' ({split_name}) missing {len(missing)} IDs; "
            f"sample missing IDs: {missing[:5]}"
        )
    aligned = cached_emb[np.asarray(indices, dtype=np.int64)]
    return l2_normalize(aligned.astype(np.float32, copy=False))


class NeuralEmbedder:
    """Extracts and caches normalized embeddings sequentially with strict leakage-free guarantees."""

    def __init__(
        self,
        cache_dir: str | Path = "artifacts",
        model_keys: Optional[Sequence[str]] = None,
        device: Optional[str] = None,
        max_seq_length_override: Optional[int] = None,
        batch_size_override: Optional[int] = None,
    ) -> None:
        self.embeddings_dir = resolve_embeddings_dir(cache_dir)
        self.model_keys: List[str] = list(model_keys) if model_keys is not None else list(DEFAULT_MODEL_KEYS)
        for k in self.model_keys:
            if k not in EMBEDDER_SPECS:
                raise ValueError(f"Unknown embedder key '{k}'. Supported: {sorted(EMBEDDER_SPECS)}")
        self.device = device
        self.max_seq_length_override = max_seq_length_override
        self.batch_size_override = batch_size_override

    def cache_paths(self, model_key: str) -> Tuple[Path, Path]:
        """Returns `(safetensors_path, manifest_json_path)` for `model_key`."""
        return (
            self.embeddings_dir / f"{model_key}.safetensors",
            self.embeddings_dir / f"{model_key}.manifest.json",
        )

    def has_valid_cache(
        self,
        model_key: str,
        train_ids: np.ndarray,
        test_ids: np.ndarray,
    ) -> bool:
        """Checks whether `<model_key>.safetensors` exists and covers all requested train/test IDs."""
        sf_path, _ = self.cache_paths(model_key)
        if not sf_path.exists():
            return False
        try:
            tensors = self._read_safetensors(sf_path)
            c_tr_ids = set(np.asarray(tensors["train_ids"], dtype=np.int64).tolist())
            c_te_ids = set(np.asarray(tensors["test_ids"], dtype=np.int64).tolist())
            req_tr = set(np.asarray(train_ids, dtype=np.int64).tolist())
            req_te = set(np.asarray(test_ids, dtype=np.int64).tolist())
            return req_tr.issubset(c_tr_ids) and req_te.issubset(c_te_ids)
        except Exception:
            return False

    def load_cached_model(
        self,
        model_key: str,
        train_ids: np.ndarray,
        test_ids: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Loads and ID-aligns `(train_emb, test_emb)` from `.safetensors` strictly read-only."""
        sf_path, _ = self.cache_paths(model_key)
        if not sf_path.exists():
            raise FileNotFoundError(
                f"Embedding cache missing for '{model_key}' at {sf_path}. "
                "Run GPU extraction first before --cpu-replay."
            )
        tensors = self._read_safetensors(sf_path)
        tr_emb = _align_cached_rows(
            np.asarray(tensors["train_ids"], dtype=np.int64),
            np.asarray(tensors["train_emb"], dtype=np.float32),
            np.asarray(train_ids, dtype=np.int64),
            model_key=model_key,
            split_name="train",
        )
        te_emb = _align_cached_rows(
            np.asarray(tensors["test_ids"], dtype=np.int64),
            np.asarray(tensors["test_emb"], dtype=np.float32),
            np.asarray(test_ids, dtype=np.int64),
            model_key=model_key,
            split_name="test",
        )
        return tr_emb, te_emb

    @staticmethod
    def _read_safetensors(sf_path: Path) -> Dict[str, np.ndarray]:
        """Loads `.safetensors` via numpy when float32/int64, with torch fallback for bf16/fp16."""
        try:
            from safetensors.numpy import load_file as np_load_file

            return np_load_file(str(sf_path))
        except Exception:
            import torch
            from safetensors.torch import load_file as torch_load_file

            raw = torch_load_file(str(sf_path), device="cpu")
            out: Dict[str, np.ndarray] = {}
            for k, v in raw.items():
                if v.dtype in (torch.bfloat16, torch.float16):
                    out[k] = v.float().numpy()
                else:
                    out[k] = v.numpy()
            return out

    @staticmethod
    def _save_safetensors(
        sf_path: Path,
        manifest_path: Path,
        train_emb: np.ndarray,
        test_emb: np.ndarray,
        train_ids: np.ndarray,
        test_ids: np.ndarray,
        manifest: Dict[str, Any],
    ) -> None:
        """Persists normalized float32 embeddings, aligned int64 IDs, and JSON manifest."""
        from safetensors.numpy import save_file

        sf_path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "train_emb": np.ascontiguousarray(train_emb, dtype=np.float32),
            "test_emb": np.ascontiguousarray(test_emb, dtype=np.float32),
            "train_ids": np.ascontiguousarray(train_ids, dtype=np.int64),
            "test_ids": np.ascontiguousarray(test_ids, dtype=np.int64),
        }
        tmp_sf = sf_path.with_suffix(".safetensors.tmp")
        save_file(tensors, str(tmp_sf))
        os.replace(tmp_sf, sf_path)

        tmp_mf = manifest_path.with_suffix(".json.tmp")
        with open(tmp_mf, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        os.replace(tmp_mf, manifest_path)

    def _resolve_device_and_dtype(self):
        """Selects runtime device (`cuda`/`cpu`) and appropriate tensor dtype (`bfloat16` on GPU)."""
        import torch

        if self.device is not None:
            dev = torch.device(self.device)
        else:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if dev.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        return dev, dtype

    @staticmethod
    def _load_hf_backbone(
        repo_id: str,
        dtype: Any,
        trust_remote_code: bool,
        device: Any,
        model_cls: Any = None,
    ) -> Tuple[Any, Any]:
        """Loads tokenizer & backbone model with `dtype` / `sdpa` compatibility fallbacks."""
        from transformers import AutoModel, AutoTokenizer

        cls = model_cls or AutoModel
        tok = None
        for trc in ([trust_remote_code, not trust_remote_code] if not trust_remote_code else [True, False]):
            try:
                tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=trc)
                break
            except Exception:
                continue
        if tok is None:
            tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)

        attn_impl = "sdpa" if device.type == "cuda" else "eager"
        last_err: Optional[Exception] = None
        for trc in ([trust_remote_code] + ([not trust_remote_code] if not trust_remote_code else [])):
            for dtype_kw in ("dtype", "torch_dtype"):
                for attn_kw in ([attn_impl, None] if attn_impl != "eager" else [None]):
                    kwargs: Dict[str, Any] = {dtype_kw: dtype, "trust_remote_code": trc}
                    if attn_kw is not None:
                        kwargs["attn_implementation"] = attn_kw
                    try:
                        model = cls.from_pretrained(repo_id, **kwargs)
                        model = model.to(device)
                        model.eval()
                        return tok, model
                    except Exception as exc:
                        last_err = exc
                        continue
        raise RuntimeError(f"Failed to load HF model '{repo_id}': {last_err}")

    @staticmethod
    def _pool_hidden_states(last_hidden: Any, attention_mask: Any, pooling: str):
        """Pools sequence hidden states using exact `lasttoken`, `mean`, or `cls` semantics."""
        import torch

        h = last_hidden.float()
        if pooling == "cls":
            return h[:, 0, :]
        if pooling == "lasttoken":
            # Support left-padded causal backbones (last col) and right-padded sequences identically.
            mask = attention_mask.to(device=h.device).bool()
            if h.shape[1] > 0 and bool(mask[:, -1].all().item()):
                return h[:, -1, :]
            pos = torch.arange(h.shape[1], device=h.device, dtype=torch.long).unsqueeze(0)
            seq_idx = torch.where(mask, pos, -1).amax(dim=1).clamp(min=0)
            batch_idx = torch.arange(h.shape[0], device=h.device)
            return h[batch_idx, seq_idx]
        # Masked mean pooling
        mask = attention_mask.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
        summed = (h * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denom

    def _encode_texts_batched(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        spec: EmbedderSpec,
        device: Any,
        forward_fn: Optional[Callable[..., Any]] = None,
    ) -> np.ndarray:
        """Encodes `texts` sorted by length descending with dynamic padding and OOM halving."""
        import torch

        n = len(texts)
        if n == 0:
            return np.zeros((0, spec.dim), dtype=np.float32)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
        tokenizer.padding_side = spec.padding_side

        max_len = self.max_seq_length_override or spec.max_length
        batch_size = self.batch_size_override or spec.batch_size

        order = sorted(range(n), key=lambda i: len(texts[i]), reverse=True)
        out: Optional[np.ndarray] = None

        pos = 0
        cur_bs = max(1, int(batch_size))
        while pos < n:
            idx_chunk = order[pos : pos + cur_bs]
            batch_texts = [texts[i] for i in idx_chunk]
            tok_kwargs: Dict[str, Any] = {
                "padding": True,
                "truncation": True,
                "max_length": max_len,
                "return_tensors": "pt",
            }
            if spec.text_mode == "specter2":
                tok_kwargs["return_token_type_ids"] = False

            encoded = tokenizer(batch_texts, **tok_kwargs)
            encoded = {k: v.to(device) for k, v in encoded.items()}

            try:
                with torch.inference_mode():
                    if forward_fn is not None:
                        outputs = forward_fn(model, encoded)
                    else:
                        outputs = model(**encoded)
                    last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
                    pooled = self._pool_hidden_states(last_hidden, encoded["attention_mask"], spec.pooling)
                    vec = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float32)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    del encoded
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise

            if out is None:
                out = np.zeros((n, vec.shape[1]), dtype=np.float32)
            out[idx_chunk] = vec
            pos += len(idx_chunk)

        assert out is not None
        return l2_normalize(out)

    @staticmethod
    def _install_specter2_adapter_hooks(
        bert_model: Any,
        adapter_repo: str,
        adapter_tag: str,
    ) -> List[Tuple[Any, Any]]:
        """Loads SPECTER2 Pfeiffer output adapter into BertOutput forward hooks (bit-exact vs adapters)."""
        import torch
        import torch.nn.functional as F
        from huggingface_hub import hf_hub_download

        bin_path = hf_hub_download(repo_id=adapter_repo, filename="pytorch_adapter.bin")
        sd = torch.load(bin_path, map_location="cpu", weights_only=False)

        saved_forwards: List[Tuple[Any, Any]] = []
        target_dev = next(bert_model.parameters()).device
        target_dtype = next(bert_model.parameters()).dtype

        for layer_idx, layer in enumerate(bert_model.encoder.layer):
            prefix = f"bert.encoder.layer.{layer_idx}.output.adapters.{adapter_tag}."
            wd = sd[prefix + "adapter_down.0.weight"].to(device=target_dev, dtype=target_dtype)
            bd = sd[prefix + "adapter_down.0.bias"].to(device=target_dev, dtype=target_dtype)
            wu = sd[prefix + "adapter_up.weight"].to(device=target_dev, dtype=target_dtype)
            bu = sd[prefix + "adapter_up.bias"].to(device=target_dev, dtype=target_dtype)

            out_mod = layer.output
            saved_forwards.append((out_mod, out_mod.forward))

            def _make_forward(mod: Any, w_down: Any, b_down: Any, w_up: Any, b_up: Any):
                def _adapter_forward(hidden_states: Any, input_tensor: Any) -> Any:
                    h = mod.dropout(mod.dense(hidden_states))
                    r = h
                    normed = mod.LayerNorm(h + input_tensor)
                    down = F.relu(F.linear(normed, w_down, b_down))
                    up = F.linear(down, w_up, b_up)
                    return mod.LayerNorm(up + r + input_tensor)

                return _adapter_forward

            out_mod.forward = _make_forward(out_mod, wd, bd, wu, bu)

        return saved_forwards

    @staticmethod
    def _restore_hooks(saved_forwards: List[Tuple[Any, Any]]) -> None:
        for mod, orig_fn in saved_forwards:
            mod.forward = orig_fn

    def _run_specter2_pair(
        self,
        keys_to_run: List[str],
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        device: Any,
        dtype: Any,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
        """Runs requested SPECTER2 adapter views from a single base model load."""
        results: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
        try:
            from adapters import AutoAdapterModel  # type: ignore

            tok, model = self._load_hf_backbone(
                "allenai/specter2_base",
                dtype=dtype,
                trust_remote_code=False,
                device=device,
                model_cls=AutoAdapterModel,
            )
            sep = tok.sep_token or "[SEP]"
            for key in keys_to_run:
                spec = EMBEDDER_SPECS[key]
                assert spec.adapter_repo is not None
                ad_name = key
                model.load_adapter(spec.adapter_repo, source="hf", load_as=ad_name, set_active=True)
                model.set_active_adapters(ad_name)
                all_texts = format_texts_for_spec(pd.concat([train_df, test_df], ignore_index=True), spec, sep_token=sep)
                all_emb = self._encode_texts_batched(model, tok, all_texts, spec, device=device)
                n_tr = len(train_df)
                results[key] = (
                    all_emb[:n_tr],
                    all_emb[n_tr:],
                    inspect_hf_repo_metadata(spec.adapter_repo),
                )
            _release_torch_memory(model, tok)
            return results
        except ImportError:
            pass

        tok, bert_model = self._load_hf_backbone(
            "allenai/specter2_base",
            dtype=dtype,
            trust_remote_code=False,
            device=device,
        )
        sep = tok.sep_token or " [SEP] "
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        n_tr = len(train_df)
        try:
            for key in keys_to_run:
                spec = EMBEDDER_SPECS[key]
                assert spec.adapter_repo is not None and spec.adapter_tag is not None
                hooks = self._install_specter2_adapter_hooks(bert_model, spec.adapter_repo, spec.adapter_tag)
                try:
                    all_texts = format_texts_for_spec(combined_df, spec, sep_token=sep)
                    all_emb = self._encode_texts_batched(bert_model, tok, all_texts, spec, device=device)
                finally:
                    self._restore_hooks(hooks)
                meta = inspect_hf_repo_metadata(spec.adapter_repo)
                meta["specter2_loader"] = "pure_pytorch_bertoutput_hook"
                results[key] = (all_emb[:n_tr], all_emb[n_tr:], meta)
        finally:
            _release_torch_memory(bert_model, tok)
        return results

    def _run_qwen3_views(
        self,
        keys_to_run: List[str],
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        device: Any,
        dtype: Any,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
        """Runs Qwen3-Embedding-4B document and instruction views from one model load."""
        results: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
        repo_id = "Qwen/Qwen3-Embedding-4B"
        tok, model = self._load_hf_backbone(
            repo_id,
            dtype=dtype,
            trust_remote_code=False,
            device=device,
        )
        meta = inspect_hf_repo_metadata(repo_id)
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        n_tr = len(train_df)
        try:
            for key in keys_to_run:
                spec = EMBEDDER_SPECS[key]
                all_texts = format_texts_for_spec(combined_df, spec)
                all_emb = self._encode_texts_batched(model, tok, all_texts, spec, device=device)
                results[key] = (all_emb[:n_tr], all_emb[n_tr:], meta)
        finally:
            _release_torch_memory(model, tok)
        return results

    def _run_single_model(
        self,
        key: str,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        device: Any,
        dtype: Any,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Runs a single HuggingFace embedding backbone sequentially and cleans up VRAM."""
        spec = EMBEDDER_SPECS[key]
        tok, model = self._load_hf_backbone(
            spec.repo_id,
            dtype=dtype,
            trust_remote_code=spec.trust_remote_code,
            device=device,
        )
        meta = inspect_hf_repo_metadata(spec.repo_id)
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        n_tr = len(train_df)
        try:
            all_texts = format_texts_for_spec(combined_df, spec)
            all_emb = self._encode_texts_batched(model, tok, all_texts, spec, device=device)
            return all_emb[:n_tr], all_emb[n_tr:], meta
        finally:
            _release_torch_memory(model, tok)

    def extract_all(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        cpu_replay: bool = False,
        force_recompute: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Loads cached embeddings or computes missing models sequentially on GPU/CPU.

        Args:
            train_df: Training DataFrame with unique integer `id`.
            test_df: Test DataFrame with unique integer `id`.
            cpu_replay: If True, never initialize HF/GPU models; strictly read `.safetensors` caches.
            force_recompute: If True (and `not cpu_replay`), recompute all requested models.

        Returns:
            `(train_embeddings, test_embeddings)` dicts keyed by `model_key`, each mapped to
            row-aligned float32 L2-normalized `(N, D)` matrices.
        """
        train_ids = pd.to_numeric(train_df["id"], errors="raise").to_numpy(dtype=np.int64)
        test_ids = pd.to_numeric(test_df["id"], errors="raise").to_numpy(dtype=np.int64)

        train_embs: Dict[str, np.ndarray] = {}
        test_embs: Dict[str, np.ndarray] = {}
        missing_keys: List[str] = []

        for key in self.model_keys:
            if not force_recompute and self.has_valid_cache(key, train_ids, test_ids):
                tr_e, te_e = self.load_cached_model(key, train_ids, test_ids)
                train_embs[key] = tr_e
                test_embs[key] = te_e
            else:
                if cpu_replay:
                    sf_path, _ = self.cache_paths(key)
                    raise FileNotFoundError(
                        f"--cpu-replay requested, but valid embedding cache for '{key}' not found at {sf_path}"
                    )
                missing_keys.append(key)

        if not missing_keys:
            return train_embs, test_embs

        device, dtype = self._resolve_device_and_dtype()

        # Group shared-backbone views so weights are loaded once per checkpoint
        qwen_missing = [k for k in missing_keys if k in ("qwen3_doc", "qwen3_instr")]
        specter_missing = [k for k in missing_keys if k in ("specter2_prox", "specter2_cls")]
        handled: set[str] = set()

        for key in missing_keys:
            if key in handled:
                continue

            if key in qwen_missing:
                batch_res = self._run_qwen3_views(qwen_missing, train_df, test_df, device, dtype)
                handled.update(qwen_missing)
            elif key in specter_missing:
                batch_res = self._run_specter2_pair(specter_missing, train_df, test_df, device, dtype)
                handled.update(specter_missing)
            else:
                tr_e, te_e, meta = self._run_single_model(key, train_df, test_df, device, dtype)
                batch_res = {key: (tr_e, te_e, meta)}
                handled.add(key)

            for k_done, (tr_e, te_e, meta) in batch_res.items():
                sf_path, mf_path = self.cache_paths(k_done)
                spec = EMBEDDER_SPECS[k_done]
                fingerprint = hashlib.sha256(
                    f"{k_done}:{spec.repo_id}:{len(train_ids)}:{len(test_ids)}".encode("utf-8")
                ).hexdigest()[:16]
                manifest = {
                    "model_key": k_done,
                    "repo_id": spec.repo_id,
                    "pooling": spec.pooling,
                    "max_length": self.max_seq_length_override or spec.max_length,
                    "dim": int(tr_e.shape[1]),
                    "n_train": int(len(train_ids)),
                    "n_test": int(len(test_ids)),
                    "dtype_saved": "float32",
                    "device": str(device),
                    "compute_dtype": str(dtype),
                    "fingerprint": fingerprint,
                    "hf_metadata": meta,
                }
                self._save_safetensors(sf_path, mf_path, tr_e, te_e, train_ids, test_ids, manifest)
                train_embs[k_done] = l2_normalize(tr_e)
                test_embs[k_done] = l2_normalize(te_e)

        return {k: train_embs[k] for k in self.model_keys}, {k: test_embs[k] for k in self.model_keys}

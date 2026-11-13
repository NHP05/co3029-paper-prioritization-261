"""Zero-Leakage Per-Fold Cross-Encoder Anchor Selection, Pair Deduplication, Scoring & Aggregation.

Design invariants:
- Inside every fold k, Top-5 Positive (Label >= 2) and Top-5 Hard-Negative (Label == 1) anchors
  are selected strictly from Train_Fold_k (non-frontmatter rows only):
  * For Val rows (fold == k): pool = Train_Fold_k (7/8).
  * For Test rows (evaluated independently per fold k): pool = Train_Fold_k (7/8 pool parity!).
  * For Train rows (fold != k, LOO/LGO): pool = Train_Fold_k excluding self ID and group_id twins.
- All `(cand_split, cand_id, anchor_id)` pairs across all folds & splits are deduplicated globally
  before GPU scoring, because a pair score depends only on `(candidate_text, anchor_text)`,
  never on labels or fold assignments.
- Two sequential bf16/SDPA 4B rerankers:
  1. `zeroentropy/zerank-2-reranker`: raw Yes logit (`token_id=9454`) + `sigmoid(logit / 5.0)`
  2. `Qwen/Qwen3-Reranker-4B`: exact ChatML Yes/No log-prob margin (`9693` vs `2152`) + softmax prob
- Persists `artifacts/rerank_pair_cache.parquet` (checkpoint-resumable) and supports strict
  read-only `--cpu-replay` aggregation (`pos_mean, pos_max, neg_mean, neg_max, margin,
  max_margin, sim_weighted_grade`) plus 8-fold Test bagging helper.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features._utils import (
    get_frontmatter_mask,
    get_group_ids,
    l2_normalize,
    safe_str,
    sanitize_matrix,
)

ZERANK_REPO = "zeroentropy/zerank-2-reranker"
QWEN3_RERANK_REPO = "Qwen/Qwen3-Reranker-4B"

ZERANK_TRUE_TOKEN_ID = 9454
QWEN3_TRUE_TOKEN_ID = 9693
QWEN3_FALSE_TOKEN_ID = 2152

QWEN3_RERANK_INSTRUCT = (
    "Given a candidate scholarly paper in Formal Methods, Knowledge Representation, Logic, "
    "or Automated Reasoning, judge whether the reference paper exhibits closely aligned "
    "research significance, technical rigor, and thematic relevance."
)

PAIR_CACHE_COLUMNS = (
    "cand_split",
    "cand_id",
    "anchor_id",
    "zerank2_logit",
    "zerank2_prob",
    "qwen3_margin",
    "qwen3_prob",
)


@dataclass(frozen=True)
class FoldAnchorPlan:
    """Fold-k anchor indices & similarity scores for Train (LGO), Val, and Test."""

    fold: int
    train_pos_idx: np.ndarray  # (n_tr, k_pos) global train indices, -1 if unavailable
    train_pos_sim: np.ndarray  # (n_tr, k_pos)
    train_neg_idx: np.ndarray  # (n_tr, k_neg)
    train_neg_sim: np.ndarray  # (n_tr, k_neg)
    val_pos_idx: np.ndarray    # (n_val, k_pos)
    val_pos_sim: np.ndarray    # (n_val, k_pos)
    val_neg_idx: np.ndarray    # (n_val, k_neg)
    val_neg_sim: np.ndarray    # (n_val, k_neg)
    test_pos_idx: np.ndarray   # (n_te, k_pos)
    test_pos_sim: np.ndarray   # (n_te, k_pos)
    test_neg_idx: np.ndarray   # (n_te, k_neg)
    test_neg_sim: np.ndarray   # (n_te, k_neg)


def resolve_pair_cache_path(cache_dir: str | Path) -> Path:
    """Normalizes `cache_dir` to `<root>/rerank_pair_cache.parquet`."""
    p = Path(cache_dir)
    if p.suffix == ".parquet":
        return p
    return p / "rerank_pair_cache.parquet"


def format_rerank_paper_text(row: Dict[str, Any] | pd.Series, max_abs_chars: int = 1200) -> str:
    """Formats concise candidate/anchor text cleanly within 1024-token budget."""
    title = safe_str(row.get("title", ""))
    venue = safe_str(row.get("venue", "")).upper()
    year = safe_str(row.get("year", ""))
    role = safe_str(row.get("paper_role", ""))
    concepts = safe_str(row.get("concepts", "")).replace("_", " ")
    abstract = safe_str(row.get("abstract_or_tldr", ""))[:max_abs_chars]

    meta = " | ".join(x for x in (venue, year, role) if x)
    lines = [f"[{meta}] {title}" if meta else title]
    if concepts and concepts != "general theory":
        lines.append(f"Topics: {concepts}")
    if abstract:
        lines.append(abstract)
    return "\n".join(lines)


def _select_topk_anchors(
    cand_emb: np.ndarray,
    cand_ids: np.ndarray,
    cand_groups: np.ndarray,
    pool_emb: np.ndarray,
    pool_global_idx: np.ndarray,
    pool_ids: np.ndarray,
    pool_groups: np.ndarray,
    top_k: int,
    exclude_self_group: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Selects top-k anchors by cosine similarity, optionally enforcing strict LOO/LGO exclusion."""
    n_cand = len(cand_emb)
    out_idx = np.full((n_cand, top_k), -1, dtype=np.int64)
    out_sim = np.zeros((n_cand, top_k), dtype=np.float32)

    if n_cand == 0 or len(pool_global_idx) == 0:
        return out_idx, out_sim

    sims = (l2_normalize(cand_emb) @ l2_normalize(pool_emb).T).astype(np.float32)
    if exclude_self_group:
        same_id = cand_ids[:, None] == pool_ids[None, :]
        same_grp = (cand_groups[:, None] == pool_groups[None, :]) & (cand_groups[:, None] >= 0)
        sims = np.where(same_id | same_grp, -np.inf, sims)

    k_eff = min(top_k, sims.shape[1])
    if k_eff == 0:
        return out_idx, out_sim

    part = np.argpartition(-sims, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(n_cand)[:, None]
    part_sims = sims[row_idx, part]
    order = np.argsort(-part_sims, axis=1)
    top_local = part[row_idx, order]
    top_sims = part_sims[row_idx, order]

    valid = np.isfinite(top_sims)
    chosen_global = pool_global_idx[top_local]
    out_idx[:, :k_eff] = np.where(valid, chosen_global, -1)
    out_sim[:, :k_eff] = np.where(valid, top_sims, 0.0).astype(np.float32)
    return out_idx, out_sim


def _release_torch_memory(*objs: Any) -> None:
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def reranker_feature_names() -> List[str]:
    """Returns canonical ordered cross-encoder aggregate feature names."""
    names: List[str] = []
    for prefix in ("ce_z2", "ce_q3", "ce_fused"):
        names.extend([
            f"{prefix}_pos_mean",
            f"{prefix}_pos_max",
            f"{prefix}_neg_mean",
            f"{prefix}_neg_max",
            f"{prefix}_margin",
            f"{prefix}_max_margin",
            f"{prefix}_sim_weighted_grade",
        ])
    for prefix in ("ce_z2_logit", "ce_q3_margin"):
        names.extend([
            f"{prefix}_pos_mean",
            f"{prefix}_pos_max",
            f"{prefix}_neg_mean",
            f"{prefix}_neg_max",
            f"{prefix}_margin",
            f"{prefix}_max_margin",
        ])
    names.extend([
        "ce_anchor_pos_sim_mean",
        "ce_anchor_neg_sim_mean",
        "ce_anchor_sim_margin",
        "ce_model_disagree_pos",
    ])
    return names


class CrossEncoderReranker:
    """Per-fold leak-free anchor selection, global pair scoring, parquet caching, and aggregation."""

    def __init__(
        self,
        cache_dir: str | Path = "artifacts",
        top_pos: int = 5,
        top_neg: int = 5,
        max_length: int = 1024,
        batch_size: int = 16,
        device: Optional[str] = None,
    ) -> None:
        self.pair_cache_path = resolve_pair_cache_path(cache_dir)
        self.top_pos = int(top_pos)
        self.top_neg = int(top_neg)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.device = device
        self.feature_names = reranker_feature_names()

    @staticmethod
    def build_fold_anchor_plans(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        folds_df: pd.DataFrame,
        train_fused_emb: np.ndarray,
        test_fused_emb: np.ndarray,
        top_pos: int = 5,
        top_neg: int = 5,
    ) -> Tuple[Dict[int, FoldAnchorPlan], np.ndarray, np.ndarray]:
        """Constructs strict Train_Fold_k anchor plans for Train (LGO), Val, and Test (7/8 parity)."""
        train_ids = pd.to_numeric(train_df["id"], errors="raise").to_numpy(dtype=np.int64)
        labels = pd.to_numeric(train_df["Label"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        fm_mask = get_frontmatter_mask(train_df)
        group_ids = get_group_ids(train_df, folds_df=folds_df)

        fmap = dict(zip(
            pd.to_numeric(folds_df["id"], errors="raise").astype(np.int64),
            pd.to_numeric(folds_df["fold"], errors="raise").astype(np.int64),
        ))
        fold_arr = np.array([fmap[int(pid)] for pid in train_ids.tolist()], dtype=np.int64)
        unique_folds = sorted(np.unique(fold_arr).tolist())

        tr_emb = l2_normalize(train_fused_emb)
        te_emb = l2_normalize(test_fused_emb)
        te_ids = pd.to_numeric(test_df["id"], errors="raise").to_numpy(dtype=np.int64)
        te_groups = np.full(len(te_ids), -999999, dtype=np.int64)

        plans: Dict[int, FoldAnchorPlan] = {}
        for k in unique_folds:
            tr_idx = np.where(fold_arr != k)[0]
            va_idx = np.where(fold_arr == k)[0]

            valid_tr = tr_idx[~fm_mask[tr_idx]]
            pos_pool = valid_tr[labels[valid_tr] >= 2.0]
            neg_pool = valid_tr[labels[valid_tr] == 1.0]
            if len(neg_pool) == 0:
                neg_pool = valid_tr[labels[valid_tr] < 2.0]

            # Train_Fold_k (strict self + group_id exclusion)
            tr_p_idx, tr_p_sim = _select_topk_anchors(
                tr_emb[tr_idx], train_ids[tr_idx], group_ids[tr_idx],
                tr_emb[pos_pool], pos_pool, train_ids[pos_pool], group_ids[pos_pool],
                top_k=top_pos, exclude_self_group=True,
            )
            tr_n_idx, tr_n_sim = _select_topk_anchors(
                tr_emb[tr_idx], train_ids[tr_idx], group_ids[tr_idx],
                tr_emb[neg_pool], neg_pool, train_ids[neg_pool], group_ids[neg_pool],
                top_k=top_neg, exclude_self_group=True,
            )

            # Val_Fold_k (pool strictly Train_Fold_k)
            va_p_idx, va_p_sim = _select_topk_anchors(
                tr_emb[va_idx], train_ids[va_idx], group_ids[va_idx],
                tr_emb[pos_pool], pos_pool, train_ids[pos_pool], group_ids[pos_pool],
                top_k=top_pos, exclude_self_group=False,
            )
            va_n_idx, va_n_sim = _select_topk_anchors(
                tr_emb[va_idx], train_ids[va_idx], group_ids[va_idx],
                tr_emb[neg_pool], neg_pool, train_ids[neg_pool], group_ids[neg_pool],
                top_k=top_neg, exclude_self_group=False,
            )

            # Test_Fold_k (pool strictly Train_Fold_k -> 7/8 parity with Val)
            te_p_idx, te_p_sim = _select_topk_anchors(
                te_emb, te_ids, te_groups,
                tr_emb[pos_pool], pos_pool, train_ids[pos_pool], group_ids[pos_pool],
                top_k=top_pos, exclude_self_group=False,
            )
            te_n_idx, te_n_sim = _select_topk_anchors(
                te_emb, te_ids, te_groups,
                tr_emb[neg_pool], neg_pool, train_ids[neg_pool], group_ids[neg_pool],
                top_k=top_neg, exclude_self_group=False,
            )

            plans[k] = FoldAnchorPlan(
                fold=int(k),
                train_pos_idx=tr_p_idx,
                train_pos_sim=tr_p_sim,
                train_neg_idx=tr_n_idx,
                train_neg_sim=tr_n_sim,
                val_pos_idx=va_p_idx,
                val_pos_sim=va_p_sim,
                val_neg_idx=va_n_idx,
                val_neg_sim=va_n_sim,
                test_pos_idx=te_p_idx,
                test_pos_sim=te_p_sim,
                test_neg_idx=te_n_idx,
                test_neg_sim=te_n_sim,
            )
        return plans, fold_arr, labels

    @staticmethod
    def deduplicate_pairs(
        plans: Dict[int, FoldAnchorPlan],
        fold_arr: np.ndarray,
        train_ids: np.ndarray,
        test_ids: np.ndarray,
    ) -> List[Tuple[str, int, int]]:
        """Collects unique `(cand_split, cand_id, anchor_id)` pairs across all 8 folds."""
        seen: set[Tuple[str, int, int]] = set()
        ordered: List[Tuple[str, int, int]] = []

        def _add(split: str, c_ids: np.ndarray, anchor_mat: np.ndarray) -> None:
            for i in range(len(c_ids)):
                cid = int(c_ids[i])
                for a_global in anchor_mat[i].tolist():
                    if a_global < 0:
                        continue
                    aid = int(train_ids[a_global])
                    key = (split, cid, aid)
                    if key not in seen:
                        seen.add(key)
                        ordered.append(key)

        for k in sorted(plans):
            plan = plans[k]
            tr_idx = np.where(fold_arr != k)[0]
            va_idx = np.where(fold_arr == k)[0]
            _add("train", train_ids[tr_idx], plan.train_pos_idx)
            _add("train", train_ids[tr_idx], plan.train_neg_idx)
            _add("train", train_ids[va_idx], plan.val_pos_idx)
            _add("train", train_ids[va_idx], plan.val_neg_idx)
            _add("test", test_ids, plan.test_pos_idx)
            _add("test", test_ids, plan.test_neg_idx)

        return ordered

    def _resolve_device_and_dtype(self):
        import torch

        dev = torch.device(self.device) if self.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        return dev, dtype

    @staticmethod
    def _load_causal_reranker(repo_id: str, dtype: Any, device: Any) -> Tuple[Any, Any]:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(repo_id, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token or tok.unk_token
        tok.padding_side = "left"

        attn_impl = "sdpa" if device.type == "cuda" else "eager"
        last_err: Optional[Exception] = None
        for dtype_kw in ("dtype", "torch_dtype"):
            for attn_kw in ([attn_impl, None] if attn_impl != "eager" else [None]):
                kwargs: Dict[str, Any] = {dtype_kw: dtype}
                if attn_kw is not None:
                    kwargs["attn_implementation"] = attn_kw
                try:
                    model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs)
                    model = model.to(device)
                    model.eval()
                    return tok, model
                except Exception as exc:
                    last_err = exc
                    continue
        raise RuntimeError(f"Failed to load reranker '{repo_id}': {last_err}")

    def _score_causal_batches(
        self,
        model: Any,
        tokenizer: Any,
        prompts: Sequence[str],
        true_id: int,
        false_id: Optional[int],
        device: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Scores left-padded prompts using exact last-token vocab logits with length sorting."""
        import torch

        n = len(prompts)
        true_logits = np.zeros(n, dtype=np.float32)
        false_logits = np.zeros(n, dtype=np.float32)
        if n == 0:
            return true_logits, false_logits

        order = sorted(range(n), key=lambda i: len(prompts[i]), reverse=True)
        pos = 0
        cur_bs = max(1, int(self.batch_size))

        while pos < n:
            idx_chunk = order[pos : pos + cur_bs]
            batch_prompts = [prompts[i] for i in idx_chunk]
            encoded = tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}

            try:
                with torch.inference_mode():
                    try:
                        out = model(**encoded, logits_to_keep=1, use_cache=False)
                    except TypeError:
                        out = model(**encoded, use_cache=False)
                    last_logits = out.logits[:, -1, :].float()
                    t_vec = last_logits[:, true_id].cpu().numpy().astype(np.float32)
                    if false_id is not None:
                        f_vec = last_logits[:, false_id].cpu().numpy().astype(np.float32)
                    else:
                        f_vec = np.zeros_like(t_vec, dtype=np.float32)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    del encoded
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    continue
                raise

            true_logits[idx_chunk] = t_vec
            false_logits[idx_chunk] = f_vec
            pos += len(idx_chunk)

        return true_logits, false_logits

    @staticmethod
    def _build_zerank_prompts(tokenizer: Any, pairs: Sequence[Tuple[str, str]]) -> List[str]:
        prompts: List[str] = []
        for q_txt, d_txt in pairs:
            msgs = [{"role": "query", "content": q_txt}, {"role": "document", "content": d_txt}]
            try:
                prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            except Exception:
                prompts.append(
                    f"<|im_start|>system\n{q_txt}<|im_end|>\n"
                    f"<|im_start|>user\n{d_txt}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
        return prompts

    @staticmethod
    def _build_qwen3_prompts(tokenizer: Any, pairs: Sequence[Tuple[str, str]]) -> List[str]:
        prompts: List[str] = []
        for q_txt, d_txt in pairs:
            msgs = [
                {"role": "system", "content": QWEN3_RERANK_INSTRUCT},
                {"role": "query", "content": q_txt},
                {"role": "document", "content": d_txt},
            ]
            try:
                prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            except Exception:
                prompts.append(
                    "<|im_start|>system\n"
                    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
                    "<|im_start|>user\n"
                    f"<Instruct>: {QWEN3_RERANK_INSTRUCT}\n"
                    f"<Query>: {q_txt}\n"
                    f"<Document>: {d_txt}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
        return prompts

    def _score_pairs_gpu(
        self,
        pair_keys: Sequence[Tuple[str, int, int]],
        train_texts: Dict[int, str],
        test_texts: Dict[int, str],
    ) -> pd.DataFrame:
        """Scores deduplicated pairs sequentially with zerank-2 and Qwen3-Reranker-4B."""
        device, dtype = self._resolve_device_and_dtype()

        text_pairs: List[Tuple[str, str]] = []
        for split, cid, aid in pair_keys:
            cand_txt = train_texts[cid] if split == "train" else test_texts[cid]
            anc_txt = train_texts[aid]
            text_pairs.append((cand_txt, anc_txt))

        # 1. zeroentropy/zerank-2-reranker
        z_tok, z_model = self._load_causal_reranker(ZERANK_REPO, dtype=dtype, device=device)
        try:
            z_prompts = self._build_zerank_prompts(z_tok, text_pairs)
            z_raw, _ = self._score_causal_batches(
                z_model,
                z_tok,
                z_prompts,
                true_id=ZERANK_TRUE_TOKEN_ID,
                false_id=None,
                device=device,
            )
            # Matches zeroentropy/zerank-2 scaling: sigmoid(logit / 5.0)
            z_prob = (1.0 / (1.0 + np.exp(-np.clip(z_raw / 5.0, -30.0, 30.0)))).astype(np.float32)
        finally:
            _release_torch_memory(z_model, z_tok)

        # 2. Qwen/Qwen3-Reranker-4B
        q_tok, q_model = self._load_causal_reranker(QWEN3_RERANK_REPO, dtype=dtype, device=device)
        try:
            yes_id = q_tok.convert_tokens_to_ids("yes")
            no_id = q_tok.convert_tokens_to_ids("no")
            if not isinstance(yes_id, int) or yes_id < 0:
                yes_id = QWEN3_TRUE_TOKEN_ID
            if not isinstance(no_id, int) or no_id < 0:
                no_id = QWEN3_FALSE_TOKEN_ID
            q_prompts = self._build_qwen3_prompts(q_tok, text_pairs)
            q_yes, q_no = self._score_causal_batches(
                q_model,
                q_tok,
                q_prompts,
                true_id=yes_id,
                false_id=no_id,
                device=device,
            )
            # Exact log-prob margin & 2-class softmax probability P(yes | yes, no)
            q_margin = (q_yes - q_no).astype(np.float32)
            q_prob = (1.0 / (1.0 + np.exp(-np.clip(q_margin, -30.0, 30.0)))).astype(np.float32)
        finally:
            _release_torch_memory(q_model, q_tok)

        return pd.DataFrame({
            "cand_split": [k[0] for k in pair_keys],
            "cand_id": np.array([k[1] for k in pair_keys], dtype=np.int64),
            "anchor_id": np.array([k[2] for k in pair_keys], dtype=np.int64),
            "zerank2_logit": z_raw.astype(np.float32),
            "zerank2_prob": z_prob.astype(np.float32),
            "qwen3_margin": q_margin.astype(np.float32),
            "qwen3_prob": q_prob.astype(np.float32),
        })

    def ensure_pair_scores(
        self,
        plans: Dict[int, FoldAnchorPlan],
        fold_arr: np.ndarray,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        cpu_replay: bool = False,
        force_recompute: bool = False,
    ) -> Dict[Tuple[str, int, int], Tuple[float, float, float, float]]:
        """Loads cached pair scores or computes uncached pairs sequentially on GPU."""
        train_ids = pd.to_numeric(train_df["id"], errors="raise").to_numpy(dtype=np.int64)
        test_ids = pd.to_numeric(test_df["id"], errors="raise").to_numpy(dtype=np.int64)
        required_pairs = self.deduplicate_pairs(plans, fold_arr, train_ids, test_ids)

        pair_map: Dict[Tuple[str, int, int], Tuple[float, float, float, float]] = {}
        existing_df = pd.DataFrame(columns=list(PAIR_CACHE_COLUMNS))

        if not force_recompute and self.pair_cache_path.exists():
            existing_df = pd.read_parquet(self.pair_cache_path)
            for row in existing_df.itertuples(index=False):
                k = (str(row.cand_split), int(row.cand_id), int(row.anchor_id))
                pair_map[k] = (
                    float(row.zerank2_logit),
                    float(row.zerank2_prob),
                    float(row.qwen3_margin),
                    float(row.qwen3_prob),
                )

        missing_pairs = [k for k in required_pairs if k not in pair_map]
        if missing_pairs:
            if cpu_replay:
                raise FileNotFoundError(
                    f"--cpu-replay requested, but {len(missing_pairs)} required rerank pairs are "
                    f"missing from {self.pair_cache_path} (sample: {missing_pairs[:3]}). "
                    "Run GPU reranking first."
                )

            train_texts = {
                int(r["id"]): format_rerank_paper_text(r)
                for _, r in train_df.iterrows()
            }
            test_texts = {
                int(r["id"]): format_rerank_paper_text(r)
                for _, r in test_df.iterrows()
            }
            new_df = self._score_pairs_gpu(missing_pairs, train_texts, test_texts)
            for row in new_df.itertuples(index=False):
                k = (str(row.cand_split), int(row.cand_id), int(row.anchor_id))
                pair_map[k] = (
                    float(row.zerank2_logit),
                    float(row.zerank2_prob),
                    float(row.qwen3_margin),
                    float(row.qwen3_prob),
                )

            if len(existing_df) > 0:
                merged = pd.concat([existing_df[list(PAIR_CACHE_COLUMNS)], new_df], ignore_index=True)
                merged = merged.drop_duplicates(subset=["cand_split", "cand_id", "anchor_id"], keep="last")
            else:
                merged = new_df

            self.pair_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_pq = self.pair_cache_path.with_suffix(".parquet.tmp")
            merged.to_parquet(tmp_pq, index=False)
            os.replace(tmp_pq, self.pair_cache_path)

        return pair_map

    @staticmethod
    def _aggregate_subset(
        cand_split: str,
        cand_ids: np.ndarray,
        pos_idx: np.ndarray,
        pos_sim: np.ndarray,
        neg_idx: np.ndarray,
        neg_sim: np.ndarray,
        train_ids: np.ndarray,
        train_labels: np.ndarray,
        pair_map: Dict[Tuple[str, int, int], Tuple[float, float, float, float]],
        prior_grade: float,
    ) -> np.ndarray:
        """Aggregates per-candidate anchor scores into bounded/margin/grade feature matrix."""
        n = len(cand_ids)
        n_feats = len(reranker_feature_names())
        out = np.zeros((n, n_feats), dtype=np.float32)
        if n == 0:
            return out

        for i in range(n):
            cid = int(cand_ids[i])

            p_z2_l: List[float] = []
            p_z2_p: List[float] = []
            p_q3_m: List[float] = []
            p_q3_p: List[float] = []
            p_fus_p: List[float] = []
            p_sims: List[float] = []
            p_lbls: List[float] = []

            for j in range(pos_idx.shape[1]):
                g_idx = int(pos_idx[i, j])
                if g_idx < 0:
                    continue
                aid = int(train_ids[g_idx])
                z2_l, z2_p, q3_m, q3_p = pair_map[(cand_split, cid, aid)]
                p_z2_l.append(z2_l)
                p_z2_p.append(z2_p)
                p_q3_m.append(q3_m)
                p_q3_p.append(q3_p)
                p_fus_p.append(0.5 * (z2_p + q3_p))
                p_sims.append(max(0.0, float(pos_sim[i, j])))
                p_lbls.append(float(train_labels[g_idx]))

            n_z2_l: List[float] = []
            n_z2_p: List[float] = []
            n_q3_m: List[float] = []
            n_q3_p: List[float] = []
            n_fus_p: List[float] = []
            n_sims: List[float] = []
            n_lbls: List[float] = []

            for j in range(neg_idx.shape[1]):
                g_idx = int(neg_idx[i, j])
                if g_idx < 0:
                    continue
                aid = int(train_ids[g_idx])
                z2_l, z2_p, q3_m, q3_p = pair_map[(cand_split, cid, aid)]
                n_z2_l.append(z2_l)
                n_z2_p.append(z2_p)
                n_q3_m.append(q3_m)
                n_q3_p.append(q3_p)
                n_fus_p.append(0.5 * (z2_p + q3_p))
                n_sims.append(max(0.0, float(neg_sim[i, j])))
                n_lbls.append(float(train_labels[g_idx]))

            def _prob_block(p_vals: List[float], n_vals: List[float]) -> List[float]:
                pm = float(np.mean(p_vals)) if p_vals else 0.5
                px = float(np.max(p_vals)) if p_vals else 0.5
                nm = float(np.mean(n_vals)) if n_vals else 0.5
                nx = float(np.max(n_vals)) if n_vals else 0.5

                all_lbls = p_lbls + n_lbls
                all_w = [
                    max(1e-4, sc) * max(1e-4, sm)
                    for sc, sm in zip(p_vals + n_vals, p_sims + n_sims)
                ]
                w_sum = float(np.sum(all_w))
                if all_lbls and w_sum > 1e-8:
                    sw_grade = float(np.dot(all_lbls, all_w) / w_sum)
                else:
                    sw_grade = prior_grade
                return [pm, px, nm, nx, pm - nm, px - nx, sw_grade]

            def _logit_block(p_vals: List[float], n_vals: List[float]) -> List[float]:
                pm = float(np.mean(p_vals)) if p_vals else 0.0
                px = float(np.max(p_vals)) if p_vals else 0.0
                nm = float(np.mean(n_vals)) if n_vals else 0.0
                nx = float(np.max(n_vals)) if n_vals else 0.0
                return [pm, px, nm, nx, pm - nm, px - nx]

            vec: List[float] = []
            vec.extend(_prob_block(p_z2_p, n_z2_p))
            vec.extend(_prob_block(p_q3_p, n_q3_p))
            vec.extend(_prob_block(p_fus_p, n_fus_p))
            vec.extend(_logit_block(p_z2_l, n_z2_l))
            vec.extend(_logit_block(p_q3_m, n_q3_m))

            pos_sim_mean = float(np.mean(p_sims)) if p_sims else 0.0
            neg_sim_mean = float(np.mean(n_sims)) if n_sims else 0.0
            disagree = abs((float(np.mean(p_z2_p)) if p_z2_p else 0.5) - (float(np.mean(p_q3_p)) if p_q3_p else 0.5))
            vec.extend([pos_sim_mean, neg_sim_mean, pos_sim_mean - neg_sim_mean, disagree])
            out[i] = vec

        return sanitize_matrix(out)

    @staticmethod
    def bag_test_aggregates(test_aggregates_per_fold: Dict[int, np.ndarray]) -> np.ndarray:
        """Averages fold-k test reranker aggregates across all folds cleanly."""
        if not test_aggregates_per_fold:
            return np.zeros((0, len(reranker_feature_names())), dtype=np.float32)
        mats = [test_aggregates_per_fold[k] for k in sorted(test_aggregates_per_fold)]
        return sanitize_matrix(np.mean(np.stack(mats, axis=0), axis=0))

    def compute_all_folds(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        folds_df: pd.DataFrame,
        train_fused_emb: np.ndarray,
        test_fused_emb: np.ndarray,
        cpu_replay: bool = False,
        force_recompute: bool = False,
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Computes `(X_train_fold, X_val_fold, X_test_fold_k)` reranker matrices per fold `k`."""
        plans, fold_arr, labels = self.build_fold_anchor_plans(
            train_df=train_df,
            test_df=test_df,
            folds_df=folds_df,
            train_fused_emb=train_fused_emb,
            test_fused_emb=test_fused_emb,
            top_pos=self.top_pos,
            top_neg=self.top_neg,
        )
        pair_map = self.ensure_pair_scores(
            plans=plans,
            fold_arr=fold_arr,
            train_df=train_df,
            test_df=test_df,
            cpu_replay=cpu_replay,
            force_recompute=force_recompute,
        )

        train_ids = pd.to_numeric(train_df["id"], errors="raise").to_numpy(dtype=np.int64)
        test_ids = pd.to_numeric(test_df["id"], errors="raise").to_numpy(dtype=np.int64)
        fm_mask = get_frontmatter_mask(train_df)

        fold_mats: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for k in sorted(plans):
            plan = plans[k]
            tr_idx = np.where(fold_arr != k)[0]
            va_idx = np.where(fold_arr == k)[0]
            valid_tr = tr_idx[~fm_mask[tr_idx]]
            prior_grade = float(np.mean(labels[valid_tr])) if len(valid_tr) > 0 else 2.0

            x_tr = self._aggregate_subset(
                "train",
                train_ids[tr_idx],
                plan.train_pos_idx,
                plan.train_pos_sim,
                plan.train_neg_idx,
                plan.train_neg_sim,
                train_ids,
                labels,
                pair_map,
                prior_grade,
            )
            x_va = self._aggregate_subset(
                "train",
                train_ids[va_idx],
                plan.val_pos_idx,
                plan.val_pos_sim,
                plan.val_neg_idx,
                plan.val_neg_sim,
                train_ids,
                labels,
                pair_map,
                prior_grade,
            )
            x_te = self._aggregate_subset(
                "test",
                test_ids,
                plan.test_pos_idx,
                plan.test_pos_sim,
                plan.test_neg_idx,
                plan.test_neg_sim,
                train_ids,
                labels,
                pair_map,
                prior_grade,
            )
            fold_mats[k] = (x_tr, x_va, x_te)

        return fold_mats

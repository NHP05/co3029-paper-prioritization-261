"""Family 3: End-to-end fine-tuned local scientific encoder (SciBERT + CORAL + aux gain)."""

from __future__ import annotations

import copy
import gc
import json
import logging
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from src.features.doi_forensics import build_doi_forensic_features
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_model_result,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
)
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def _load_s4_paths(cfg: ProjectConfig | None = None) -> dict[str, Any]:
    """Load Session 4 YAML paths with fallback to Session 3 defaults."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    yaml_path = root / "configs" / "session4.yaml"
    if not yaml_path.exists():
        yaml_path = root / "configs" / "session3.yaml"

    raw: dict[str, Any] = {}
    if yaml_path.exists():
        with yaml_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if isinstance(loaded, dict):
            raw = loaded

    paths_cfg = dict(raw.get("paths", {}) or {})

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    models_cfg = dict(raw.get("models", {}) or {})
    ft_cfg = dict(models_cfg.get("finetuned_encoder", {}) or {})

    return {
        "raw": raw,
        "models_s4_dir": _res("models_s4_dir", "artifacts/session4/models"),
        "external_enrichment_path": _res(
            "external_enrichment_path", "data/external/scholarly_enrichment.parquet"
        ),
        "w_lt713": float(raw.get("w_lt713", (raw.get("cv", {}) or {}).get("w_lt713", 0.75))),
        "dup_weight": float(raw.get("dup_weight", (raw.get("cv", {}) or {}).get("dup_weight", 0.5))),
        "inner_val_frac": float(
            raw.get("inner_val_frac", (raw.get("cv", {}) or {}).get("inner_val_frac", 0.15))
        ),
        "ft_cfg": ft_cfg,
    }


def _resolve_datasets(
    cfg: ProjectConfig,
    train_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    doi_train_df: pd.DataFrame | None,
    doi_test_df: pd.DataFrame | None,
    enrichment_df: pd.DataFrame | None,
    enrichment_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cleaned train/test, DOI forensics, and scholarly enrichment DataFrames."""
    s1_dir = Path(getattr(cfg, "artifacts_dir", cfg.project_root / "artifacts" / "session1"))
    id_thresh = int(getattr(cfg, "id_threshold", 713))

    if train_df is None:
        p = s1_dir / "train_clean.parquet"
        if p.exists():
            train_df = pd.read_parquet(p)
        else:
            raw_tr, _, _ = load_raw_datasets(cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)

    if test_df is None:
        p = s1_dir / "test_clean.parquet"
        if p.exists():
            test_df = pd.read_parquet(p)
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
            dtr, dte = build_doi_forensic_features(train_df, test_df, cfg)
            doi_train_df = dtr if doi_train_df is None else doi_train_df
            doi_test_df = dte if doi_test_df is None else doi_test_df

    if enrichment_df is None:
        if not enrichment_path.exists():
            raise FileNotFoundError(f"Scholarly enrichment parquet not found at {enrichment_path}")
        enrichment_df = pd.read_parquet(enrichment_path)

    return train_df, test_df, doi_train_df, doi_test_df, enrichment_df


def _parse_top_topics(raw_json: Any, k: int = 5) -> str:
    """Parse JSON topic list and format up to top-k topics."""
    if raw_json is None or (isinstance(raw_json, float) and np.isnan(raw_json)):
        return "none"
    s = str(raw_json).strip()
    if not s:
        return "none"
    try:
        items = json.loads(s)
        if isinstance(items, list):
            cleaned = [str(x).strip() for x in items if str(x).strip()][:k]
            return ", ".join(cleaned) if cleaned else "none"
    except Exception:
        pass
    return "none"


def build_structured_paper_texts(
    df: pd.DataFrame,
    doi_df: pd.DataFrame,
    enr_df: pd.DataFrame,
) -> list[str]:
    """Build deterministic structured text representations for SciBERT fine-tuning."""
    titles = (
        df["clean_title"].fillna("").astype(str).str.strip().tolist()
        if "clean_title" in df.columns
        else df["title"].fillna("").astype(str).str.strip().tolist()
    )
    venues = df["venue"].fillna("unknown").astype(str).str.strip().tolist()
    years = df["year"].fillna(0).astype(int).tolist()
    sub_venues = (
        doi_df["sub_venue"].fillna("unknown").astype(str).str.strip().tolist()
        if "sub_venue" in doi_df.columns
        else ["unknown"] * len(df)
    )
    abstracts = enr_df["abstract"].fillna("").astype(str).str.strip().tolist()
    tldrs = enr_df["tldr"].fillna("").astype(str).str.strip().tolist()
    topics_raw = (
        enr_df["topics_json"].tolist() if "topics_json" in enr_df.columns else ["[]"] * len(df)
    )

    texts: list[str] = []
    for venue, year, sv, top_raw, title, abs_s, tldr_s in zip(
        venues, years, sub_venues, topics_raw, titles, abstracts, tldrs
    ):
        v_str = venue if venue else "unknown"
        sv_str = sv if sv else "unknown"
        top5 = _parse_top_topics(top_raw, k=5)
        abs_or_tldr = abs_s if abs_s else tldr_s
        texts.append(
            f"[VENUE] {v_str} ({year}) | [SUBVENUE] {sv_str} | [TOPICS] {top5} | "
            f"[TITLE] {title} | [ABSTRACT] {abs_or_tldr}"
        )
    return texts


class SciBertCoralModel(nn.Module):
    """SciBERT with layers 0..7 frozen, layers 8..11 unfrozen, CORAL + aux gain heads."""

    def __init__(self, backbone_id: str = "allenai/scibert_scivocab_uncased", dropout: float = 0.25) -> None:
        super().__init__()
        from transformers import AutoModel

        try:
            self.encoder = AutoModel.from_pretrained(backbone_id, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(backbone_id)

        # Freeze embeddings, layers 0..7, and unused pooler
        if hasattr(self.encoder, "embeddings"):
            for p in self.encoder.embeddings.parameters():
                p.requires_grad = False
        if hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
            for p in self.encoder.pooler.parameters():
                p.requires_grad = False
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            for idx, layer in enumerate(self.encoder.encoder.layer):
                trainable = idx >= 8
                for p in layer.parameters():
                    p.requires_grad = trainable

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(float(dropout))
        self.coral_head = nn.Linear(hidden_size, 1, bias=False)
        self.coral_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.gain_head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        summed = (hidden.float() * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts

        h = self.dropout(pooled)
        coral_logits = self.coral_head(h) + self.coral_bias.unsqueeze(0)
        aux_gain = torch.sigmoid(self.gain_head(h).squeeze(-1))
        return coral_logits, aux_gain


def _predict_scibert_fold(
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
    backbone_id: str,
    id_threshold: int,
    inner_val_frac: float,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    aux_mse_weight: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fine-tune SciBERT CORAL + aux gain head on one fold and return (val_probs, test_probs)."""
    from transformers import get_cosine_schedule_with_warmup

    set_global_determinism(seed, use_gpu=profile.use_gpu)
    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")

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

    thresholds = np.array([1, 2, 3, 4], dtype=np.int64)[None, :]
    y_sub_tr = y_all[sub_tr_global]
    y_sub_va = y_all[sub_va_global]

    Y_bin_tr = (y_sub_tr[:, None] > thresholds).astype(np.float32)
    g_tr = ((y_sub_tr.astype(np.float32) - 1.0) / 4.0).astype(np.float32)
    Y_bin_va = (y_sub_va[:, None] > thresholds).astype(np.float32)
    g_va = ((y_sub_va.astype(np.float32) - 1.0) / 4.0).astype(np.float32)

    ds_tr = TensorDataset(
        input_ids_tr[sub_tr_global],
        attn_tr[sub_tr_global],
        torch.from_numpy(Y_bin_tr),
        torch.from_numpy(g_tr),
        torch.from_numpy(np.asarray(sub_tr_w, dtype=np.float32)),
    )
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader_tr = DataLoader(
        ds_tr,
        batch_size=min(int(batch_size), max(1, len(ds_tr))),
        shuffle=True,
        generator=gen,
        drop_last=False,
    )

    model = SciBertCoralModel(backbone_id=backbone_id, dropout=dropout).to(device)

    # Initialize CORAL threshold biases from empirical weighted log-odds
    w_emp = np.where(np.asarray(sub_tr_w, dtype=np.float64) > 0.0, sub_tr_w, 0.0)
    if np.sum(w_emp) <= 0.0:
        w_emp = np.ones(len(Y_bin_tr), dtype=np.float64)
    p_emp = np.clip(np.average(Y_bin_tr, axis=0, weights=w_emp), 0.02, 0.98)
    init_bias = np.log(p_emp / (1.0 - p_emp)).astype(np.float32)
    with torch.no_grad():
        model.coral_bias.copy_(torch.from_numpy(init_bias).to(device))

    bb_decay, bb_no_decay, hd_decay, hd_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = ("bias" in name) or ("LayerNorm" in name) or (param.ndim < 2)
        if name.startswith("encoder."):
            (bb_no_decay if is_no_decay else bb_decay).append(param)
        else:
            (hd_no_decay if is_no_decay else hd_decay).append(param)

    param_groups = [
        {"params": bb_decay, "lr": float(backbone_lr), "weight_decay": float(weight_decay)},
        {"params": bb_no_decay, "lr": float(backbone_lr), "weight_decay": 0.0},
        {"params": hd_decay, "lr": float(head_lr), "weight_decay": float(weight_decay)},
        {"params": hd_no_decay, "lr": float(head_lr), "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    optimizer = torch.optim.AdamW(param_groups)

    total_steps = max(1, len(loader_tr) * int(max_epochs))
    warmup_steps = max(1, int(round(0.10 * total_steps)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    def _eval_loader(ids_t: torch.Tensor, mask_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        eval_ds = TensorDataset(ids_t, mask_t)
        eval_loader = DataLoader(eval_ds, batch_size=max(32, int(batch_size) * 2), shuffle=False)
        logits_chunks: list[np.ndarray] = []
        gain_chunks: list[np.ndarray] = []
        model.eval()
        with torch.inference_mode():
            for b_ids, b_mask in eval_loader:
                b_ids = b_ids.to(device)
                b_mask = b_mask.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    c_logits, a_gain = model(b_ids, b_mask)
                logits_chunks.append(c_logits.float().cpu().numpy())
                gain_chunks.append(a_gain.float().cpu().numpy())
        return np.vstack(logits_chunks), np.concatenate(gain_chunks)

    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for _epoch in range(int(max_epochs)):
        model.train()
        for b_ids, b_mask, b_yb, b_gb, b_wb in loader_tr:
            b_ids = b_ids.to(device)
            b_mask = b_mask.to(device)
            b_yb = b_yb.to(device)
            b_gb = b_gb.to(device)
            b_wb = b_wb.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                c_logits, a_gain = model(b_ids, b_mask)
                per_row_bce = bce_none(c_logits.float(), b_yb).mean(dim=1)
                per_row_mse = (a_gain.float() - b_gb) ** 2
                w_sum = torch.clamp(b_wb.sum(), min=1e-8)
                loss = ((per_row_bce + float(aux_mse_weight) * per_row_mse) * b_wb).sum() / w_sum

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

        if len(sub_va_global) > 0:
            va_logits, va_gain = _eval_loader(
                input_ids_tr[sub_va_global], attn_tr[sub_va_global]
            )
            va_logits_t = torch.from_numpy(va_logits)
            va_yb_t = torch.from_numpy(Y_bin_va)
            va_bce = float(bce_none(va_logits_t, va_yb_t).mean().item())
            va_mse = float(np.mean((va_gain - g_va) ** 2))
            val_loss = va_bce + float(aux_mse_weight) * va_mse
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= int(patience):
                    break
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    va_logits, _ = _eval_loader(input_ids_tr[va_idx], attn_tr[va_idx])
    te_logits, _ = _eval_loader(input_ids_te, attn_te)

    p_gt_va = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -30.0, 30.0)))
    p_gt_te = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30.0, 30.0)))

    del model, optimizer, scheduler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return ordinal_gt_to_probs(p_gt_va), ordinal_gt_to_probs(p_gt_te)


def run_session4_finetuned_encoder(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    force_rebuild: bool = False,
) -> ModelResult:
    """Train or offline-load Family 3 (`ft_scibert_coral`) across Layer 1 (Repeat 0 x 2 seeds) and Layer 2."""
    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()
    s4 = _load_s4_paths(eff_cfg)
    save_dir = Path(out_dir) if out_dir is not None else s4["models_s4_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    model_name = "ft_scibert_coral"
    if (
        (not active_profile.use_gpu)
        and (not force_rebuild)
        and (save_dir / f"{model_name}.json").exists()
        and (save_dir / f"{model_name}.npz").exists()
    ):
        _LOGGER.info("Offline CPU profile: loading cached %s from %s", model_name, save_dir)
        return load_model_result(model_name, save_dir)

    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.features.scientific_embeddings import _align_enrichment_split
    from transformers import AutoTokenizer

    seed = int(getattr(eff_cfg, "seed", 42))
    id_thresh = int(getattr(eff_cfg, "id_threshold", 713))
    n_trials = int(getattr(eff_cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(eff_cfg, "target_eval_n", 298))
    w_lt713 = float(s4["w_lt713"])
    dup_weight = float(s4["dup_weight"])
    inner_val_frac = float(s4["inner_val_frac"])

    backbone_id = "allenai/scibert_scivocab_uncased"
    max_length = 320
    backbone_lr = 2e-5
    head_lr = 3e-4
    weight_decay = 0.05
    dropout = 0.25
    batch_size = 32
    max_epochs = 6
    patience = 2
    aux_mse_weight = 0.35
    l1_seeds = (seed, seed + 1000)

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    tr_df, te_df, d_tr, d_te, enr_df = _resolve_datasets(
        eff_cfg,
        train_df,
        test_df,
        doi_train_df,
        doi_test_df,
        enrichment_df,
        s4["external_enrichment_path"],
    )
    enr_tr, enr_te = _align_enrichment_split(tr_df, te_df, enr_df)
    texts_tr = build_structured_paper_texts(tr_df, d_tr, enr_tr)
    texts_te = build_structured_paper_texts(te_df, d_te, enr_te)

    try:
        tokenizer = AutoTokenizer.from_pretrained(backbone_id, local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(backbone_id)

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

    y_all = tr_df["Label"].to_numpy(dtype=np.int64)
    ids_all = tr_df["id"].to_numpy(dtype=np.int64)

    splits_l1_rep0 = [sp for sp in cache_l1["splits"] if int(getattr(sp, "repeat_idx", 0)) == 0]
    splits_l2 = list(cache_l2["splits"])

    l1_va_idx: list[np.ndarray] = []
    l1_va_probs: list[np.ndarray] = []
    l1_te_probs: list[np.ndarray] = []
    l2_va_idx: list[np.ndarray] = []
    l2_va_probs: list[np.ndarray] = []

    with resource_monitor(f"family3:{model_name}", logger=_LOGGER) as st:
        for fold_k, sp in enumerate(splits_l1_rep0):
            va_seed_probs: list[np.ndarray] = []
            te_seed_probs: list[np.ndarray] = []
            for s_idx, run_seed in enumerate(l1_seeds):
                t_f = time.perf_counter()
                va_p, te_p = _predict_scibert_fold(
                    input_ids_tr,
                    attn_tr,
                    input_ids_te,
                    attn_te,
                    tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                    va_idx=np.asarray(sp.val_idx, dtype=np.int64),
                    w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                    y_all=y_all,
                    ids_all=ids_all,
                    profile=active_profile,
                    backbone_id=backbone_id,
                    id_threshold=id_thresh,
                    inner_val_frac=inner_val_frac,
                    backbone_lr=backbone_lr,
                    head_lr=head_lr,
                    weight_decay=weight_decay,
                    dropout=dropout,
                    batch_size=batch_size,
                    max_epochs=max_epochs,
                    patience=patience,
                    aux_mse_weight=aux_mse_weight,
                    seed=int(run_seed) + fold_k * 10 + s_idx,
                )
                _LOGGER.info(
                    "[%s] L1 rep0 fold=%d seed=%d finished in %.2fs",
                    model_name,
                    fold_k,
                    run_seed,
                    time.perf_counter() - t_f,
                )
                va_seed_probs.append(va_p)
                te_seed_probs.append(te_p)

            va_avg = np.mean(np.stack(va_seed_probs, axis=0), axis=0)
            va_avg = np.clip(va_avg, 1e-6, None)
            va_avg /= np.sum(va_avg, axis=1, keepdims=True)
            te_avg = np.mean(np.stack(te_seed_probs, axis=0), axis=0)
            te_avg = np.clip(te_avg, 1e-6, None)
            te_avg /= np.sum(te_avg, axis=1, keepdims=True)

            l1_va_idx.append(np.asarray(sp.val_idx, dtype=np.int64))
            l1_va_probs.append(va_avg)
            l1_te_probs.append(te_avg)

        for fold_k, sp in enumerate(splits_l2):
            t_f = time.perf_counter()
            va_p, _ = _predict_scibert_fold(
                input_ids_tr,
                attn_tr,
                input_ids_te,
                attn_te,
                tr_idx=np.asarray(sp.train_idx, dtype=np.int64),
                va_idx=np.asarray(sp.val_idx, dtype=np.int64),
                w_tr=np.asarray(sp.train_weights, dtype=np.float32),
                y_all=y_all,
                ids_all=ids_all,
                profile=active_profile,
                backbone_id=backbone_id,
                id_threshold=id_thresh,
                inner_val_frac=inner_val_frac,
                backbone_lr=backbone_lr,
                head_lr=head_lr,
                weight_decay=weight_decay,
                dropout=dropout,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
                aux_mse_weight=aux_mse_weight,
                seed=seed + 500 + fold_k * 10,
            )
            _LOGGER.info(
                "[%s] L2 fold=%d seed=%d finished in %.2fs",
                model_name,
                fold_k,
                seed,
                time.perf_counter() - t_f,
            )
            l2_va_idx.append(np.asarray(sp.val_idx, dtype=np.int64))
            l2_va_probs.append(va_p)

    return save_all_oof_test_eval_helper(
        name=model_name,
        family="finetuned_encoder",
        formulation="scibert_layer8_11_coral_aux_gain",
        train_df=tr_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "backbone": backbone_id,
            "unfrozen_layers": "encoder.layer.8..11",
            "pooling": "masked_mean",
            "max_length": max_length,
            "dropout": dropout,
            "backbone_lr": backbone_lr,
            "head_lr": head_lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "aux_mse_weight": aux_mse_weight,
            "l1_folds": len(splits_l1_rep0),
            "l1_seeds": list(l1_seeds),
            "l2_folds": len(splits_l2),
            "device": active_profile.device,
            "dtype": "bfloat16" if active_profile.use_gpu else "float32",
        },
        out_dir=save_dir,
    )


def run_session5_all_finetuned_encoders(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path | None = None,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    models_to_run: Sequence[str] | None = None,
    force_rebuild: bool = False,
    skip_existing_on_gpu: bool = True,
) -> list[ModelResult]:
    """Train or offline-load all Session 5 Full-LLRD multi-task encoders from configs/session5.yaml."""
    from src.models.deberta_encoders import (
        load_session5_encoder_config,
        train_or_load_session5_single_encoder,
    )

    eff_cfg = cfg or load_config(config_path or "configs/session5.yaml")
    active_profile = profile or detect_hardware_profile()
    s5_cfg = load_session5_encoder_config(cfg=eff_cfg, config_path=config_path)

    save_dir = Path(out_dir) if out_dir is not None else Path(s5_cfg["models_s5_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    model_specs = dict(s5_cfg["models"])
    selected_names = (
        [str(m) for m in models_to_run] if models_to_run is not None else list(model_specs.keys())
    )
    unknown = [m for m in selected_names if m not in model_specs]
    if unknown:
        raise KeyError(f"Unknown Session 5 encoder model(s): {unknown}. Available: {list(model_specs)}")

    def _has_cache(name: str) -> bool:
        return (save_dir / f"{name}.json").exists() and (save_dir / f"{name}.npz").exists()

    if (not force_rebuild) and (not active_profile.use_gpu) and all(_has_cache(m) for m in selected_names):
        _LOGGER.info(
            "Offline CPU profile: loading %d cached Session 5 encoders from %s",
            len(selected_names),
            save_dir,
        )
        return [load_model_result(name, save_dir) for name in selected_names]

    w_lt713 = float(s5_cfg["w_lt713"])
    dup_weight = float(s5_cfg["dup_weight"])

    from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
    from src.features.scientific_embeddings import _align_enrichment_split

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    tr_df, te_df, d_tr, d_te, enr_df = _resolve_datasets(
        eff_cfg,
        train_df,
        test_df,
        doi_train_df,
        doi_test_df,
        enrichment_df,
        Path(s5_cfg["external_enrichment_path"]),
    )
    enr_tr, enr_te = _align_enrichment_split(tr_df, te_df, enr_df)

    results: list[ModelResult] = []
    for name in selected_names:
        if (not force_rebuild) and ((not active_profile.use_gpu) or skip_existing_on_gpu) and _has_cache(name):
            _LOGGER.info("Loading cached Session 5 encoder %s from %s", name, save_dir)
            results.append(load_model_result(name, save_dir))
            continue

        res = train_or_load_session5_single_encoder(
            model_name=name,
            model_cfg=model_specs[name],
            s5_cfg=s5_cfg,
            cfg=eff_cfg,
            profile=active_profile,
            cache_l1=cache_l1,
            cache_l2=cache_l2,
            train_df=tr_df,
            test_df=te_df,
            doi_train_df=d_tr,
            doi_test_df=d_te,
            enr_tr=enr_tr,
            enr_te=enr_te,
            out_dir=save_dir,
            force_rebuild=force_rebuild,
        )
        results.append(res)
    return results


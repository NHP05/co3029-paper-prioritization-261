"""Session 6 WP2: Differentiable 298-Batch Harmonic-DCG Multi-View Residual Network (`harmonic_dcg_net_v3`)."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler

from src.features.doi_forensics import build_doi_forensic_features
from src.features.scientific_embeddings import _l2_normalize_rows
from src.features.stage2_stack_features import (
    build_or_load_stage2_cache,
    load_session6_settings,
)
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_model_result,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
)
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
_CAT_EMBED_COLS: tuple[str, ...] = ("venue_cat", "sub_venue_cat", "doi_prefix_cat", "auth_miss_cat")


def compute_differentiable_harmonic_dcg_loss(
    ce_logits: torch.Tensor,
    ord_logits: torch.Tensor,
    s_rank: torch.Tensor,
    s_worth: torch.Tensor,
    y: torch.Tensor,
    tau: torch.Tensor,
    *,
    beta: float = 0.25,
    tau_s: float = 0.15,
    w_ce_ord: float = 0.45,
    w_bce_worth: float = 0.25,
    w_harmonic_dcg: float = 0.30,
    sample_weights: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the differentiable 298-batch Harmonic-DCG surrogate composite loss.

    Formula:
        L = w_ce_ord * L_{CE+Ord}
          + w_bce_worth * L_{BCE(y>1)}
          + w_harmonic_dcg * (1 - HarmonicDCG_298(z_tilde, s_rank))
    where:
        z_tilde_i = sigmoid((s_worth_i - tau) / beta)
        r_tilde_i = 1 + sum_{j != i} z_tilde_j * sigmoid((s_rank_j - s_rank_i) / tau_s)
        w_tilde_i = 1 / log2(r_tilde_i + 1)
        Q_tilde   = sum_i (z_tilde_i * w_tilde_i * g_i) / (sum_i z_tilde_i * w_tilde_i + eps)
        R_tilde   = sum_i (z_tilde_i * I(y_i > 1)) / (sum_i I(y_i > 1) + eps)
        HarmonicDCG_298 = 2 * Q_tilde * R_tilde / (Q_tilde + R_tilde + eps)
    """
    if ce_logits.ndim != 2 or ce_logits.shape[1] != 5:
        raise ValueError(f"Expected ce_logits shape (B, 5), got {tuple(ce_logits.shape)}.")
    if ord_logits.ndim != 2 or ord_logits.shape[1] != 4:
        raise ValueError(f"Expected ord_logits shape (B, 4), got {tuple(ord_logits.shape)}.")

    bsz = ce_logits.shape[0]
    s_rank_1d = s_rank.reshape(-1)
    s_worth_1d = s_worth.reshape(-1)
    y_1d = y.reshape(-1).long()

    y_cls = (y_1d - 1).clamp(0, 4)
    g = (y_1d.to(ce_logits.dtype) - 1.0) / 4.0
    worth_target = (y_1d > 1).to(ce_logits.dtype)

    thresholds = torch.tensor([1.0, 2.0, 3.0, 4.0], device=y.device, dtype=ord_logits.dtype).unsqueeze(0)
    ord_targets = (y_1d.to(ord_logits.dtype).unsqueeze(1) > thresholds).to(ord_logits.dtype)

    ce_per_item = F.cross_entropy(ce_logits, y_cls, reduction="none")
    ord_per_item = F.binary_cross_entropy_with_logits(ord_logits, ord_targets, reduction="none").mean(dim=1)
    ce_ord_per_item = 0.5 * ce_per_item + 0.5 * ord_per_item
    bce_worth_per_item = F.binary_cross_entropy_with_logits(s_worth_1d, worth_target, reduction="none")

    if sample_weights is not None:
        sw = sample_weights.reshape(-1).to(ce_logits.dtype).clamp(min=0.0)
        sw_sum = sw.sum().clamp(min=eps)
        sw_norm = sw / sw_sum
        loss_ce_ord = (ce_ord_per_item * sw_norm).sum()
        loss_bce_worth = (bce_worth_per_item * sw_norm).sum()
    else:
        loss_ce_ord = ce_ord_per_item.mean()
        loss_bce_worth = bce_worth_per_item.mean()

    beta_eff = max(float(beta), 1e-4)
    tau_s_eff = max(float(tau_s), 1e-4)

    z_tilde = torch.sigmoid(((s_worth_1d - tau) / beta_eff).clamp(-40.0, 40.0))

    # Pairwise soft rank: r_tilde_i = 1 + sum_{j != i} z_tilde_j * sigmoid((s_rank_j - s_rank_i) / tau_s)
    s_diff = ((s_rank_1d.unsqueeze(0) - s_rank_1d.unsqueeze(1)) / tau_s_eff).clamp(-40.0, 40.0)
    off_diag = 1.0 - torch.eye(bsz, device=s_rank_1d.device, dtype=s_rank_1d.dtype)
    pairwise_prob = torch.sigmoid(s_diff) * off_diag
    r_tilde = 1.0 + torch.matmul(pairwise_prob, z_tilde)

    w_tilde = 1.0 / torch.log2(r_tilde.clamp(min=1.0) + 1.0)
    zw = z_tilde * w_tilde
    q_tilde = (zw * g).sum() / (zw.sum() + eps)
    r_tilde_rec = (z_tilde * worth_target).sum() / (worth_target.sum() + eps)

    harmonic_dcg = ((2.0 * q_tilde * r_tilde_rec) / (q_tilde + r_tilde_rec + eps)).clamp(0.0, 1.0)
    loss_harmonic_dcg = 1.0 - harmonic_dcg

    total_loss = (
        float(w_ce_ord) * loss_ce_ord
        + float(w_bce_worth) * loss_bce_worth
        + float(w_harmonic_dcg) * loss_harmonic_dcg
    )
    info = {
        "harmonic_dcg": harmonic_dcg,
        "q_tilde": q_tilde,
        "r_tilde": r_tilde_rec,
        "loss_ce_ord": loss_ce_ord,
        "loss_bce_worth": loss_bce_worth,
        "loss_harmonic_dcg": loss_harmonic_dcg,
    }
    return total_loss, info


class _ResidualMLPBlock(nn.Module):
    """Pre-norm residual block with SiLU and Dropout."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class HarmonicDCGNet(nn.Module):
    """Anti-overfit Gated 4-View Residual Network trained with 298-Batch Harmonic-DCG Loss."""

    def __init__(
        self,
        d_view1: int,
        d_view2: int,
        d_view3: int,
        cat_vocab_sizes: Sequence[int],
        *,
        hidden_dim: int = 64,
        dropout: float = 0.40,
        cat_emb_dim: int = 8,
        tau_init: float = 0.0,
    ) -> None:
        super().__init__()
        h = int(hidden_dim)
        do = float(dropout)

        def _make_proj(in_d: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_d, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Dropout(do),
            )

        self.proj_v1 = _make_proj(d_view1)
        self.proj_v2 = _make_proj(d_view2)
        self.proj_v3 = _make_proj(d_view3)

        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(max(2, int(vs)), int(cat_emb_dim)) for vs in cat_vocab_sizes]
        )
        self.proj_v4 = _make_proj(len(cat_vocab_sizes) * int(cat_emb_dim))

        # Per-view scalar sigmoid gates
        self.gate_v1 = nn.Linear(h, 1)
        self.gate_v2 = nn.Linear(h, 1)
        self.gate_v3 = nn.Linear(h, 1)
        self.gate_v4 = nn.Linear(h, 1)

        self.fuse_proj = nn.Sequential(
            nn.Linear(4 * h, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(do),
        )
        self.res_block = _ResidualMLPBlock(h, dropout=do)

        self.ce_head = nn.Linear(h, 5)
        self.ord_head = nn.Linear(h, 4)
        self.rank_head = nn.Linear(h, 1)
        self.worth_head = nn.Linear(h, 1)
        self.tau = nn.Parameter(torch.tensor(float(tau_init), dtype=torch.float32))

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        x_cat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h1 = self.proj_v1(x1)
        h2 = self.proj_v2(x2)
        h3 = self.proj_v3(x3)

        emb_parts = [emb(x_cat[:, idx]) for idx, emb in enumerate(self.cat_embeddings)]
        h4 = self.proj_v4(torch.cat(emb_parts, dim=1))

        g1 = torch.sigmoid(self.gate_v1(h1))
        g2 = torch.sigmoid(self.gate_v2(h2))
        g3 = torch.sigmoid(self.gate_v3(h3))
        g4 = torch.sigmoid(self.gate_v4(h4))

        fused = self.fuse_proj(torch.cat([g1 * h1, g2 * h2, g3 * h3, g4 * h4], dim=1))
        h = self.res_block(fused)

        ce_logits = self.ce_head(h)
        ord_logits = self.ord_head(h)
        s_rank = self.rank_head(h).squeeze(-1)
        s_worth = self.worth_head(h).squeeze(-1)
        return ce_logits, ord_logits, s_rank, s_worth


def _load_dual_view_npz_caches(
    s6: dict[str, Any],
    train_ids: np.ndarray,
    test_ids: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Load the 6 Session 5 Dual-View embedding caches strictly without HF/GPU dependency."""
    raw_cfg = s6.get("raw", {}) or {}
    root = Path(s6["project_root"])
    emb_rel = raw_cfg.get("embeddings_s5_dir", (raw_cfg.get("paths", {}) or {}).get("embeddings_s5_dir", "artifacts/session5/embeddings"))
    emb_dir = Path(str(emb_rel))
    if not emb_dir.is_absolute():
        emb_dir = root / emb_dir

    dv_cfg = dict(s6.get("dual_view_embeddings", {}) or {})
    encoders = list((dv_cfg.get("encoders") or {"specter2": "", "bge_large": "", "e5_large_v2": ""}).keys())
    views = list(dv_cfg.get("views") or ["view_t", "view_f"])

    loaded: list[tuple[str, np.ndarray, np.ndarray]] = []
    for enc_name in encoders:
        for view in views:
            key = f"{enc_name}__{view}"
            npz_path = emb_dir / f"{key}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing Session 5 dual-view embedding cache: {npz_path}")
            with np.load(npz_path, allow_pickle=False) as zf:
                tr_ids_f = zf["train_ids"].astype(np.int64)
                te_ids_f = zf["test_ids"].astype(np.int64)
                if not np.array_equal(tr_ids_f, train_ids) or not np.array_equal(te_ids_f, test_ids):
                    raise ValueError(f"ID alignment mismatch in {npz_path}")
                x_tr = _l2_normalize_rows(zf["X_train"].astype(np.float32))
                x_te = _l2_normalize_rows(zf["X_test"].astype(np.float32))
            loaded.append((key, x_tr, x_te))
    return loaded


def _build_cat_arrays(
    cfg: ProjectConfig,
    s6: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Prepare raw string arrays for the 4 categorical embedding inputs."""
    s1_dir = Path(s6["artifacts_dir"])
    p_dtr = s1_dir / "doi_forensics_train.parquet"
    p_dte = s1_dir / "doi_forensics_test.parquet"
    if p_dtr.exists() and p_dte.exists():
        doi_tr = pd.read_parquet(p_dtr)
        doi_te = pd.read_parquet(p_dte)
    else:
        doi_tr, doi_te = build_doi_forensic_features(train_df, test_df, cfg)

    def _extract(df: pd.DataFrame, doi_df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            "venue_cat": df["venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object),
            "sub_venue_cat": doi_df["sub_venue"].fillna("unknown").astype(str).str.strip().str.lower().to_numpy(dtype=object),
            "doi_prefix_cat": doi_df["doi_prefix"].fillna("other").astype(str).str.strip().str.lower().to_numpy(dtype=object),
            "auth_miss_cat": df["is_author_missing"].fillna(0).astype(int).astype(str).to_numpy(dtype=object),
        }

    return _extract(train_df, doi_tr), _extract(test_df, doi_te)


def _encode_fold_cats(
    cat_tr: dict[str, np.ndarray],
    cat_te: dict[str, np.ndarray] | None,
    sub_tr_global: np.ndarray,
    sub_va_global: np.ndarray,
    outer_va_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, list[int]]:
    """Build fold-internal integer categorical encodings (0=<UNK>) fit strictly on sub_tr_global."""
    n_cols = len(_CAT_EMBED_COLS)
    x_sub_tr = np.zeros((len(sub_tr_global), n_cols), dtype=np.int64)
    x_sub_va = np.zeros((len(sub_va_global), n_cols), dtype=np.int64)
    x_outer_va = np.zeros((len(outer_va_global), n_cols), dtype=np.int64)
    n_te = len(next(iter(cat_te.values()))) if cat_te is not None else 0
    x_te = np.zeros((n_te, n_cols), dtype=np.int64) if cat_te is not None else None
    vocab_sizes: list[int] = []

    for col_i, col_name in enumerate(_CAT_EMBED_COLS):
        vals_tr = cat_tr[col_name]
        vocab: dict[str, int] = {}
        for v in vals_tr[sub_tr_global].tolist():
            s = str(v)
            if s not in vocab:
                vocab[s] = len(vocab) + 1  # 0 reserved for unseen
        vocab_sizes.append(len(vocab) + 1)

        x_sub_tr[:, col_i] = [vocab.get(str(v), 0) for v in vals_tr[sub_tr_global].tolist()]
        x_sub_va[:, col_i] = [vocab.get(str(v), 0) for v in vals_tr[sub_va_global].tolist()]
        x_outer_va[:, col_i] = [vocab.get(str(v), 0) for v in vals_tr[outer_va_global].tolist()]
        if cat_te is not None and x_te is not None:
            x_te[:, col_i] = [vocab.get(str(v), 0) for v in cat_te[col_name].tolist()]

    return x_sub_tr, x_sub_va, x_outer_va, x_te, vocab_sizes


def _fit_scale_view(
    x_sub_tr: np.ndarray,
    x_sub_va: np.ndarray,
    x_outer_va: np.ndarray,
    x_te: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Standardize one view strictly using sub_tr statistics and clip extreme z-scores."""
    clean_tr = np.nan_to_num(x_sub_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    scaler = StandardScaler()
    s_tr = np.clip(scaler.fit_transform(clean_tr), -8.0, 8.0).astype(np.float32)
    s_va = np.clip(
        scaler.transform(np.nan_to_num(x_sub_va, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)),
        -8.0,
        8.0,
    ).astype(np.float32)
    s_outer_va = np.clip(
        scaler.transform(np.nan_to_num(x_outer_va, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)),
        -8.0,
        8.0,
    ).astype(np.float32)
    s_te = (
        np.clip(
            scaler.transform(np.nan_to_num(x_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)),
            -8.0,
            8.0,
        ).astype(np.float32)
        if x_te is not None
        else None
    )
    return s_tr, s_va, s_outer_va, s_te


def _train_single_seed_fold(
    v1_tr: np.ndarray,
    v2_tr: np.ndarray,
    v3_tr: np.ndarray,
    cat_sub_tr: np.ndarray,
    y_sub_tr: np.ndarray,
    w_sub_tr: np.ndarray,
    v1_va: np.ndarray,
    v2_va: np.ndarray,
    v3_va: np.ndarray,
    cat_sub_va: np.ndarray,
    y_sub_va: np.ndarray,
    v1_outer_va: np.ndarray,
    v2_outer_va: np.ndarray,
    v3_outer_va: np.ndarray,
    cat_outer_va: np.ndarray,
    v1_te: np.ndarray | None,
    v2_te: np.ndarray | None,
    v3_te: np.ndarray | None,
    cat_te: np.ndarray | None,
    vocab_sizes: list[int],
    hp: dict[str, Any],
    device: torch.device,
    use_cuda: bool,
    seed: int,
) -> dict[str, np.ndarray | None]:
    """Train one seed of HarmonicDCGNet on a single fold with early stopping."""
    set_global_determinism(seed, use_gpu=use_cuda)

    model = HarmonicDCGNet(
        d_view1=v1_tr.shape[1],
        d_view2=v2_tr.shape[1],
        d_view3=v3_tr.shape[1],
        cat_vocab_sizes=vocab_sizes,
        hidden_dim=int(hp["hidden_dim"]),
        dropout=float(hp["dropout"]),
        tau_init=float(hp["tau_init"]),
    ).to(device)

    decay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and "bias" not in n and "LayerNorm" not in n and "tau" not in n and p.ndim >= 2
    ]
    no_decay_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not ("bias" not in n and "LayerNorm" not in n and "tau" not in n and p.ndim >= 2)
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(hp["weight_decay"])},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(hp["lr"]),
    )

    t_v1_tr = torch.from_numpy(v1_tr).to(device)
    t_v2_tr = torch.from_numpy(v2_tr).to(device)
    t_v3_tr = torch.from_numpy(v3_tr).to(device)
    t_cat_tr = torch.from_numpy(cat_sub_tr).to(device)
    t_y_tr = torch.from_numpy(y_sub_tr).to(device)
    t_w_tr = torch.from_numpy(w_sub_tr).to(device)

    t_v1_va = torch.from_numpy(v1_va).to(device)
    t_v2_va = torch.from_numpy(v2_va).to(device)
    t_v3_va = torch.from_numpy(v3_va).to(device)
    t_cat_va = torch.from_numpy(cat_sub_va).to(device)
    t_y_va = torch.from_numpy(y_sub_va).to(device)

    t_v1_ova = torch.from_numpy(v1_outer_va).to(device)
    t_v2_ova = torch.from_numpy(v2_outer_va).to(device)
    t_v3_ova = torch.from_numpy(v3_outer_va).to(device)
    t_cat_ova = torch.from_numpy(cat_outer_va).to(device)

    has_te = v1_te is not None and v2_te is not None and v3_te is not None and cat_te is not None
    if has_te:
        t_v1_te = torch.from_numpy(v1_te).to(device)
        t_v2_te = torch.from_numpy(v2_te).to(device)
        t_v3_te = torch.from_numpy(v3_te).to(device)
        t_cat_te = torch.from_numpy(cat_te).to(device)

    n_sub = len(y_sub_tr)
    batch_size = min(int(hp["batch_size"]), max(2, n_sub))
    epochs = int(hp["epochs"])
    patience = int(hp["patience"])
    grad_clip = float(hp["grad_clip"])

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_sub, generator=gen).to(device)
        for start in range(0, n_sub, batch_size):
            b_idx = perm[start : start + batch_size]
            if len(b_idx) < 4 and start > 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            ce_l, ord_l, s_r, s_w = model(t_v1_tr[b_idx], t_v2_tr[b_idx], t_v3_tr[b_idx], t_cat_tr[b_idx])
            loss, _ = compute_differentiable_harmonic_dcg_loss(
                ce_l,
                ord_l,
                s_r,
                s_w,
                t_y_tr[b_idx],
                model.tau,
                beta=float(hp["beta"]),
                tau_s=float(hp["tau_s"]),
                w_ce_ord=float(hp["w_ce_ord"]),
                w_bce_worth=float(hp["w_bce_worth"]),
                w_harmonic_dcg=float(hp["w_harmonic_dcg"]),
                sample_weights=t_w_tr[b_idx],
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        if len(y_sub_va) >= 4:
            model.eval()
            with torch.no_grad():
                v_ce, v_ord, v_sr, v_sw = model(t_v1_va, t_v2_va, t_v3_va, t_cat_va)
                v_loss, _ = compute_differentiable_harmonic_dcg_loss(
                    v_ce,
                    v_ord,
                    v_sr,
                    v_sw,
                    t_y_va,
                    model.tau,
                    beta=float(hp["beta"]),
                    tau_s=float(hp["tau_s"]),
                    w_ce_ord=float(hp["w_ce_ord"]),
                    w_bce_worth=float(hp["w_bce_worth"]),
                    w_harmonic_dcg=float(hp["w_harmonic_dcg"]),
                    sample_weights=None,
                )
                val_metric = float(v_loss.item())
            if np.isfinite(val_metric) and val_metric < best_val_loss - 1e-6:
                best_val_loss = val_metric
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    def _infer(
        x1_t: torch.Tensor, x2_t: torch.Tensor, x3_t: torch.Tensor, xc_t: torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with torch.no_grad():
            ce_l, ord_l, sr, sw = model(x1_t, x2_t, x3_t, xc_t)
            p_ce = torch.softmax(ce_l, dim=-1).cpu().numpy().astype(np.float64)
            p_gt = torch.sigmoid(ord_l).cpu().numpy().astype(np.float64)
            p_ord = ordinal_gt_to_probs(p_gt)
            probs = 0.5 * p_ce + 0.5 * p_ord
            probs = np.clip(probs, 1e-6, None)
            probs /= np.sum(probs, axis=1, keepdims=True)
            pw = np.clip(
                0.5 * torch.sigmoid(sw).cpu().numpy().astype(np.float64) + 0.5 * (1.0 - probs[:, 0]),
                1e-6,
                1.0 - 1e-6,
            )
            sr_np = sr.cpu().numpy().astype(np.float64)
        return probs, pw, sr_np

    sub_va_p, sub_va_pw, sub_va_sr = _infer(t_v1_va, t_v2_va, t_v3_va, t_cat_va)
    ova_p, ova_pw, ova_sr = _infer(t_v1_ova, t_v2_ova, t_v3_ova, t_cat_ova)
    if has_te:
        te_p, te_pw, te_sr = _infer(t_v1_te, t_v2_te, t_v3_te, t_cat_te)
    else:
        te_p, te_pw, te_sr = None, None, None

    return {
        "sub_va_p": sub_va_p,
        "sub_va_pw": sub_va_pw,
        "sub_va_sr": sub_va_sr,
        "ova_p": ova_p,
        "ova_pw": ova_pw,
        "ova_sr": ova_sr,
        "te_p": te_p,
        "te_pw": te_pw,
        "te_sr": te_sr,
    }


def run_session6_harmonic_dcg_net(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session6.yaml",
    force_rebuild: bool = False,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train or offline-load `harmonic_dcg_net_v3` using exact Repeat-0 L1 / L2 Stage-2 folds."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s6 = load_session6_settings(active_cfg, config_path=config_path)

    model_name = "harmonic_dcg_net_v3"
    save_dir = Path(out_dir) if out_dir is not None else Path(s6["models_s6_dir"])

    if (not force_rebuild) and (not active_profile.use_gpu):
        if (save_dir / f"{model_name}.json").exists() and (save_dir / f"{model_name}.npz").exists():
            _LOGGER.info("Offline CPU profile: loading cached %s from %s", model_name, save_dir)
            return load_model_result(model_name, save_dir)

    raw_hp = dict(s6.get("models_s6", {}).get("harmonic_dcg_net", {}) or {})
    lw = dict(raw_hp.get("loss_weights", {}) or {})
    hp = {
        "hidden_dim": int(raw_hp.get("hidden_dim", 64)),
        "dropout": float(raw_hp.get("dropout", 0.40)),
        "lr": float(raw_hp.get("lr", 1.5e-3)),
        "weight_decay": float(raw_hp.get("weight_decay", 0.03)),
        "epochs": int(raw_hp.get("epochs", 45)),
        "patience": int(raw_hp.get("patience", 8)),
        "batch_size": int(raw_hp.get("batch_size", 298)),
        "seeds": [int(s) for s in raw_hp.get("seeds", [42, 1042, 2042, 3042, 4042])],
        "w_ce_ord": float(lw.get("ce_ord", 0.45)),
        "w_bce_worth": float(lw.get("bce_worth", 0.25)),
        "w_harmonic_dcg": float(lw.get("harmonic_dcg", 0.30)),
        "tau_init": float(raw_hp.get("tau_init", 0.0)),
        "beta": float(raw_hp.get("beta", 0.25)),
        "tau_s": float(raw_hp.get("tau_s", 0.15)),
        "grad_clip": float(raw_hp.get("grad_clip", 1.0)),
        "dual_view_pca_per_view": int(raw_hp.get("dual_view_pca_per_view", 24)),
    }

    eff_seed = int(s6.get("seed", 42))
    id_thresh = int(s6.get("id_threshold", 713))
    inner_val_frac = float(s6.get("inner_val_frac", 0.15))

    use_cuda = bool(active_profile.use_gpu and active_profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    set_global_determinism(eff_seed, use_gpu=use_cuda)

    with resource_monitor(f"session6:{model_name}", logger=_LOGGER) as st:
        stage2_l1 = build_or_load_stage2_cache(
            cfg=active_cfg, profile=active_profile, layer="layer1", config_path=config_path, force_rebuild=False
        )
        stage2_l2 = build_or_load_stage2_cache(
            cfg=active_cfg, profile=active_profile, layer="layer2", config_path=config_path, force_rebuild=False
        )

        s1_dir = Path(s6["artifacts_dir"])
        p_tr = s1_dir / "train_clean.parquet"
        p_te = s1_dir / "test_clean.parquet"
        if p_tr.exists() and p_te.exists():
            train_df = pd.read_parquet(p_tr)
            test_df = pd.read_parquet(p_te)
        else:
            raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

        train_ids = train_df["id"].to_numpy(dtype=np.int64)
        test_ids = test_df["id"].to_numpy(dtype=np.int64)
        y_all = train_df["Label"].to_numpy(dtype=np.int64)
        ids_all = train_ids

        dv_caches = _load_dual_view_npz_caches(s6, train_ids=train_ids, test_ids=test_ids)
        cat_tr, cat_te = _build_cat_arrays(active_cfg, s6, train_df, test_df)

        fnames = list(stage2_l1["feature_names"])
        idx_a = np.array([fnames.index(c) for c in stage2_l1["block_a_cols"]], dtype=np.int64)
        idx_b = np.array([fnames.index(c) for c in stage2_l1["block_b_cols"]], dtype=np.int64)
        idx_c = np.array([fnames.index(c) for c in stage2_l1["block_c_cols"]], dtype=np.int64)
        pca_dim = int(hp["dual_view_pca_per_view"])

        def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
            out: dict[str, list[np.ndarray]] = {
                "va_p": [],
                "va_pw": [],
                "va_mu": [],
                "te_p": [],
                "te_pw": [],
                "te_mu": [],
            }
            for k, fold in enumerate(cache["folds"]):
                tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
                va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
                tr_w = np.asarray(fold["train_weights"], dtype=np.float32)

                sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                    train_idx=tr_idx,
                    train_weights=tr_w,
                    y_all=y_all,
                    ids_all=ids_all,
                    id_threshold=id_thresh,
                    val_frac=inner_val_frac,
                    seed=eff_seed + seed_off + k,
                )
                sub_tr_global = tr_idx[sub_tr_pos]
                sub_va_global = tr_idx[sub_va_pos]

                x_tr_f = fold["X_tr"]
                x_va_f = fold["X_va"]
                x_te_f = fold["X_te"] if is_l1 else None

                # View 1: Stage-1 Encoder signals (Block A)
                v1_tr_raw = x_tr_f[sub_tr_pos][:, idx_a]
                v1_va_raw = x_tr_f[sub_va_pos][:, idx_a]
                v1_ova_raw = x_va_f[:, idx_a]
                v1_te_raw = x_te_f[:, idx_a] if x_te_f is not None else None
                v1_tr, v1_va, v1_ova, v1_te = _fit_scale_view(v1_tr_raw, v1_va_raw, v1_ova_raw, v1_te_raw)

                # View 2: Block B prototypes + fold-local PCA (fit strictly on sub_tr_global)
                pca_tr_parts: list[np.ndarray] = [x_tr_f[sub_tr_pos][:, idx_b]]
                pca_va_parts: list[np.ndarray] = [x_tr_f[sub_va_pos][:, idx_b]]
                pca_ova_parts: list[np.ndarray] = [x_va_f[:, idx_b]]
                pca_te_parts: list[np.ndarray] = [x_te_f[:, idx_b]] if x_te_f is not None else []

                for view_i, (_vname, emb_tr_all, emb_te_all) in enumerate(dv_caches):
                    emb_sub_tr = emb_tr_all[sub_tr_global]
                    k_comp = min(pca_dim, emb_sub_tr.shape[0], emb_sub_tr.shape[1])
                    pca = PCA(
                        n_components=k_comp,
                        svd_solver="randomized",
                        random_state=eff_seed + seed_off + k * 13 + view_i,
                    )
                    pca_tr_parts.append(pca.fit_transform(emb_sub_tr).astype(np.float32))
                    pca_va_parts.append(pca.transform(emb_tr_all[sub_va_global]).astype(np.float32))
                    pca_ova_parts.append(pca.transform(emb_tr_all[va_idx]).astype(np.float32))
                    if is_l1:
                        pca_te_parts.append(pca.transform(emb_te_all).astype(np.float32))

                v2_tr, v2_va, v2_ova, v2_te = _fit_scale_view(
                    np.hstack(pca_tr_parts),
                    np.hstack(pca_va_parts),
                    np.hstack(pca_ova_parts),
                    np.hstack(pca_te_parts) if is_l1 else None,
                )

                # View 3: Structured Graph + Citation Percentiles + Block + CARs (Block C)
                v3_tr, v3_va, v3_ova, v3_te = _fit_scale_view(
                    x_tr_f[sub_tr_pos][:, idx_c],
                    x_tr_f[sub_va_pos][:, idx_c],
                    x_va_f[:, idx_c],
                    x_te_f[:, idx_c] if x_te_f is not None else None,
                )

                # View 4: Categorical embeddings (vocab fit strictly on sub_tr_global)
                cat_sub_tr, cat_sub_va, cat_outer_va, cat_te_arr, vocab_sizes = _encode_fold_cats(
                    cat_tr=cat_tr,
                    cat_te=cat_te if is_l1 else None,
                    sub_tr_global=sub_tr_global,
                    sub_va_global=sub_va_global,
                    outer_va_global=va_idx,
                )

                y_sub_tr = y_all[sub_tr_global]
                y_sub_va = y_all[sub_va_global]

                seed_preds: list[dict[str, np.ndarray | None]] = []
                for s_idx, seed_val in enumerate(hp["seeds"]):
                    res_s = _train_single_seed_fold(
                        v1_tr=v1_tr,
                        v2_tr=v2_tr,
                        v3_tr=v3_tr,
                        cat_sub_tr=cat_sub_tr,
                        y_sub_tr=y_sub_tr,
                        w_sub_tr=sub_tr_w,
                        v1_va=v1_va,
                        v2_va=v2_va,
                        v3_va=v3_va,
                        cat_sub_va=cat_sub_va,
                        y_sub_va=y_sub_va,
                        v1_outer_va=v1_ova,
                        v2_outer_va=v2_ova,
                        v3_outer_va=v3_ova,
                        cat_outer_va=cat_outer_va,
                        v1_te=v1_te,
                        v2_te=v2_te,
                        v3_te=v3_te,
                        cat_te=cat_te_arr,
                        vocab_sizes=vocab_sizes,
                        hp=hp,
                        device=device,
                        use_cuda=use_cuda,
                        seed=int(seed_val) + seed_off + k * 7 + s_idx,
                    )
                    seed_preds.append(res_s)

                ova_probs = np.mean(np.stack([p["ova_p"] for p in seed_preds], axis=0), axis=0)
                ova_probs = np.clip(ova_probs, 1e-6, None)
                ova_probs /= np.sum(ova_probs, axis=1, keepdims=True)
                ova_pw = np.clip(np.mean(np.stack([p["ova_pw"] for p in seed_preds], axis=0), axis=0), 1e-6, 1.0 - 1e-6)

                sub_va_sr = np.mean(np.stack([p["sub_va_sr"] for p in seed_preds], axis=0), axis=0)
                ova_sr = np.mean(np.stack([p["ova_sr"] for p in seed_preds], axis=0), axis=0)

                if len(y_sub_va) >= 10 and float(np.std(sub_va_sr)) > 1e-9:
                    g_sub_va = (y_sub_va.astype(np.float64) - 1.0) / 4.0
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    iso.fit(sub_va_sr, g_sub_va)
                    ova_mu = np.clip(0.5 * iso.predict(ova_sr) + 0.5 * (ova_probs @ _GAINS), 0.0, 1.0)
                else:
                    iso = None
                    ova_mu = np.clip(ova_probs @ _GAINS, 0.0, 1.0)

                out["va_p"].append(ova_probs)
                out["va_pw"].append(ova_pw)
                out["va_mu"].append(ova_mu)

                if is_l1:
                    te_probs = np.mean(np.stack([p["te_p"] for p in seed_preds], axis=0), axis=0)
                    te_probs = np.clip(te_probs, 1e-6, None)
                    te_probs /= np.sum(te_probs, axis=1, keepdims=True)
                    te_pw = np.clip(
                        np.mean(np.stack([p["te_pw"] for p in seed_preds], axis=0), axis=0),
                        1e-6,
                        1.0 - 1e-6,
                    )
                    te_sr = np.mean(np.stack([p["te_sr"] for p in seed_preds], axis=0), axis=0)
                    if iso is not None:
                        te_mu = np.clip(0.5 * iso.predict(te_sr) + 0.5 * (te_probs @ _GAINS), 0.0, 1.0)
                    else:
                        te_mu = np.clip(te_probs @ _GAINS, 0.0, 1.0)
                    out["te_p"].append(te_probs)
                    out["te_pw"].append(te_pw)
                    out["te_mu"].append(te_mu)
            return out

        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    n_trials = int(s6.get("n_sim_trials", 1000))
    target_eval_n = int(s6.get("target_eval_n", 298))
    return save_all_oof_test_eval_helper(
        name=model_name,
        family="neural_stage2_v3",
        formulation="gated_4view_resmlp_298batch_harmonic_dcg",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va_p"],
        l1_test_probs=res_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va_p"],
        l1_val_p_worth=res_l1["va_pw"],
        l1_val_mu_gain=res_l1["va_mu"],
        l1_test_p_worth=res_l1["te_pw"],
        l1_test_mu_gain=res_l1["te_mu"],
        l2_val_p_worth=res_l2["va_pw"],
        l2_val_mu_gain=res_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "hidden_dim": hp["hidden_dim"],
            "dropout": hp["dropout"],
            "lr": hp["lr"],
            "weight_decay": hp["weight_decay"],
            "epochs": hp["epochs"],
            "patience": hp["patience"],
            "batch_size": hp["batch_size"],
            "seeds": hp["seeds"],
            "loss_weights": {
                "ce_ord": hp["w_ce_ord"],
                "bce_worth": hp["w_bce_worth"],
                "harmonic_dcg": hp["w_harmonic_dcg"],
            },
            "beta": hp["beta"],
            "tau_s": hp["tau_s"],
            "dual_view_pca_per_view": hp["dual_view_pca_per_view"],
            "device": str(device),
            "dtype": "float32",
            "n_views": 4,
            "view_1_dim": len(idx_a),
            "view_2_dim": len(idx_b) + 6 * pca_dim,
            "view_3_dim": len(idx_c),
            "view_4_cats": list(_CAT_EMBED_COLS),
        },
        out_dir=save_dir,
    )


def _build_v4_cat_arrays_from_cache(
    cache: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build the 4 categorical embedding input arrays from Stage-2 v4 cache + auth_miss_cat."""
    cat_names = [str(c) for c in cache["cat_feature_names"]]
    cat_tr_arr = np.asarray(cache["cat_tr"], dtype=str)
    cat_te_arr = np.asarray(cache["cat_te"], dtype=str)

    def _pack(arr: np.ndarray, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for col in ("venue_cat", "sub_venue_cat", "doi_prefix_cat"):
            idx = cat_names.index(col)
            out[col] = np.asarray(
                [str(v).strip().lower() for v in arr[:, idx].tolist()], dtype=object
            )
        out["auth_miss_cat"] = (
            df["is_author_missing"].fillna(0).astype(int).astype(str).to_numpy(dtype=object)
        )
        return out

    return _pack(cat_tr_arr, train_df), _pack(cat_te_arr, test_df)


def run_session8_harmonic_dcg_net_v4(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    force_rebuild: bool = False,
    config_path: str | Path = "configs/session8.yaml",
    out_dir: Path | None = None,
) -> ModelResult:
    """Train or offline-load `harmonic_dcg_net_v4` on Stage-2 v4 Full-2494 + Dual-View PCA + Cats."""
    from src.features.stage2_full2494_bridge import (
        build_or_load_stage2_full2494_cache,
        get_stage2_v4_fold_data,
        load_session8_settings,
    )

    active_cfg = cfg if cfg is not None else load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s8 = load_session8_settings(active_cfg, config_path=config_path)

    model_name = "harmonic_dcg_net_v4"
    save_dir = Path(out_dir) if out_dir is not None else Path(s8["models_s8_dir"])

    if (not force_rebuild) and (not active_profile.use_gpu):
        if (save_dir / f"{model_name}.json").exists() and (save_dir / f"{model_name}.npz").exists():
            _LOGGER.info("Offline CPU profile: loading cached %s from %s", model_name, save_dir)
            return load_model_result(model_name, save_dir)

    raw_hp = dict(s8.get("models_s8", {}).get("harmonic_dcg_net_v4", {}) or {})
    lw = dict(raw_hp.get("loss_weights", {}) or {})
    hp = {
        "hidden_dim": int(raw_hp.get("hidden_dim", 64)),
        "dropout": float(raw_hp.get("dropout", 0.40)),
        "lr": float(raw_hp.get("lr", 1.5e-3)),
        "weight_decay": float(raw_hp.get("weight_decay", 0.03)),
        "epochs": int(raw_hp.get("epochs", 50)),
        "patience": int(raw_hp.get("patience", 9)),
        "batch_size": int(raw_hp.get("batch_size", 298)),
        "seeds": [int(s) for s in raw_hp.get("seeds", [42, 1042, 2042, 3042, 4042])],
        "w_ce_ord": float(lw.get("ce_ord", 0.45)),
        "w_bce_worth": float(lw.get("bce_worth", 0.25)),
        "w_harmonic_dcg": float(lw.get("harmonic_dcg", 0.30)),
        "tau_init": float(raw_hp.get("tau_init", 0.0)),
        "beta": float(raw_hp.get("beta", 0.25)),
        "tau_s": float(raw_hp.get("tau_s", 0.15)),
        "grad_clip": float(raw_hp.get("grad_clip", 1.0)),
        "dual_view_pca_per_view": int(raw_hp.get("dual_view_pca_per_view", 24)),
    }

    eff_seed = int(s8.get("seed", 42))
    id_thresh = int(s8.get("id_threshold", 713))
    inner_val_frac = float(s8.get("inner_val_frac", 0.15))

    use_cuda = bool(active_profile.use_gpu and active_profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    set_global_determinism(eff_seed, use_gpu=use_cuda)

    with resource_monitor(f"session8:{model_name}", logger=_LOGGER) as st:
        stage2_l1 = build_or_load_stage2_full2494_cache(
            cfg=active_cfg,
            profile=active_profile,
            layer="layer1",
            config_path=config_path,
            force_rebuild=False,
        )
        stage2_l2 = build_or_load_stage2_full2494_cache(
            cfg=active_cfg,
            profile=active_profile,
            layer="layer2",
            config_path=config_path,
            force_rebuild=False,
        )

        s1_dir = Path(s8["artifacts_dir"])
        p_tr = s1_dir / "train_clean.parquet"
        p_te = s1_dir / "test_clean.parquet"
        if p_tr.exists() and p_te.exists():
            train_df = pd.read_parquet(p_tr)
            test_df = pd.read_parquet(p_te)
        else:
            raw_tr, raw_te, _ = load_raw_datasets(active_cfg)
            train_df = clean_dataframe(raw_tr, is_train=True, id_threshold=id_thresh)
            test_df = clean_dataframe(raw_te, is_train=False, id_threshold=id_thresh)

        train_ids = train_df["id"].to_numpy(dtype=np.int64)
        test_ids = test_df["id"].to_numpy(dtype=np.int64)
        y_all = train_df["Label"].to_numpy(dtype=np.int64)
        ids_all = train_ids

        dv_caches = _load_dual_view_npz_caches(s8, train_ids=train_ids, test_ids=test_ids)
        cat_tr, cat_te = _build_v4_cat_arrays_from_cache(stage2_l1, train_df, test_df)

        fnames = list(stage2_l1["feature_names"])
        idx_a = np.array([fnames.index(c) for c in stage2_l1["block_a_cols"]], dtype=np.int64)
        idx_b = np.array([fnames.index(c) for c in stage2_l1["block_b_cols"]], dtype=np.int64)
        idx_c = np.array([fnames.index(c) for c in stage2_l1["block_c_cols"]], dtype=np.int64)
        pca_dim = int(hp["dual_view_pca_per_view"])

        def _run_layer(cache: dict[str, Any], is_l1: bool, seed_off: int) -> dict[str, list[np.ndarray]]:
            out: dict[str, list[np.ndarray]] = {
                "va_p": [],
                "va_pw": [],
                "va_mu": [],
                "te_p": [],
                "te_pw": [],
                "te_mu": [],
            }
            for k in range(int(cache["n_folds"])):
                fd = get_stage2_v4_fold_data(cache, k, view="full")
                tr_idx = np.asarray(fd["train_idx"], dtype=np.int64)
                va_idx = np.asarray(fd["val_idx"], dtype=np.int64)
                tr_w = np.asarray(fd["train_weights"], dtype=np.float32)

                sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                    train_idx=tr_idx,
                    train_weights=tr_w,
                    y_all=y_all,
                    ids_all=ids_all,
                    id_threshold=id_thresh,
                    val_frac=inner_val_frac,
                    seed=eff_seed + seed_off + k,
                )
                sub_tr_global = tr_idx[sub_tr_pos]
                sub_va_global = tr_idx[sub_va_pos]

                x_tr_f = fd["X_tr"]
                x_va_f = fd["X_va"]
                x_te_f = fd["X_te"] if is_l1 else None

                # View 1: Stage-1 Encoder signals (Block A)
                v1_tr, v1_va, v1_ova, v1_te = _fit_scale_view(
                    x_tr_f[sub_tr_pos][:, idx_a],
                    x_tr_f[sub_va_pos][:, idx_a],
                    x_va_f[:, idx_a],
                    x_te_f[:, idx_a] if x_te_f is not None else None,
                )

                # View 2: Block B + fold-local dual-view PCA (fit strictly on sub_tr_global inside train_idx)
                pca_tr_parts: list[np.ndarray] = [x_tr_f[sub_tr_pos][:, idx_b]]
                pca_va_parts: list[np.ndarray] = [x_tr_f[sub_va_pos][:, idx_b]]
                pca_ova_parts: list[np.ndarray] = [x_va_f[:, idx_b]]
                pca_te_parts: list[np.ndarray] = [x_te_f[:, idx_b]] if x_te_f is not None else []

                for view_i, (_vname, emb_tr_all, emb_te_all) in enumerate(dv_caches):
                    emb_sub_tr = emb_tr_all[sub_tr_global]
                    k_comp = min(pca_dim, emb_sub_tr.shape[0], emb_sub_tr.shape[1])
                    pca = PCA(
                        n_components=k_comp,
                        svd_solver="randomized",
                        random_state=eff_seed + seed_off + k * 13 + view_i,
                    )
                    pca_tr_parts.append(pca.fit_transform(emb_sub_tr).astype(np.float32))
                    pca_va_parts.append(pca.transform(emb_tr_all[sub_va_global]).astype(np.float32))
                    pca_ova_parts.append(pca.transform(emb_tr_all[va_idx]).astype(np.float32))
                    if is_l1:
                        pca_te_parts.append(pca.transform(emb_te_all).astype(np.float32))

                v2_tr, v2_va, v2_ova, v2_te = _fit_scale_view(
                    np.hstack(pca_tr_parts),
                    np.hstack(pca_va_parts),
                    np.hstack(pca_ova_parts),
                    np.hstack(pca_te_parts) if is_l1 else None,
                )

                # View 3: Structured Graph + Citation Percentiles + Block + CARs (Block C)
                v3_tr, v3_va, v3_ova, v3_te = _fit_scale_view(
                    x_tr_f[sub_tr_pos][:, idx_c],
                    x_tr_f[sub_va_pos][:, idx_c],
                    x_va_f[:, idx_c],
                    x_te_f[:, idx_c] if x_te_f is not None else None,
                )

                # View 4: Categorical embeddings (vocab fit strictly on sub_tr_global)
                cat_sub_tr, cat_sub_va, cat_outer_va, cat_te_arr, vocab_sizes = _encode_fold_cats(
                    cat_tr=cat_tr,
                    cat_te=cat_te if is_l1 else None,
                    sub_tr_global=sub_tr_global,
                    sub_va_global=sub_va_global,
                    outer_va_global=va_idx,
                )

                y_sub_tr = y_all[sub_tr_global]
                y_sub_va = y_all[sub_va_global]

                seed_preds: list[dict[str, np.ndarray | None]] = []
                for s_idx, seed_val in enumerate(hp["seeds"]):
                    res_s = _train_single_seed_fold(
                        v1_tr=v1_tr,
                        v2_tr=v2_tr,
                        v3_tr=v3_tr,
                        cat_sub_tr=cat_sub_tr,
                        y_sub_tr=y_sub_tr,
                        w_sub_tr=sub_tr_w,
                        v1_va=v1_va,
                        v2_va=v2_va,
                        v3_va=v3_va,
                        cat_sub_va=cat_sub_va,
                        y_sub_va=y_sub_va,
                        v1_outer_va=v1_ova,
                        v2_outer_va=v2_ova,
                        v3_outer_va=v3_ova,
                        cat_outer_va=cat_outer_va,
                        v1_te=v1_te,
                        v2_te=v2_te,
                        v3_te=v3_te,
                        cat_te=cat_te_arr,
                        vocab_sizes=vocab_sizes,
                        hp=hp,
                        device=device,
                        use_cuda=use_cuda,
                        seed=int(seed_val) + seed_off + k * 7 + s_idx,
                    )
                    seed_preds.append(res_s)

                ova_probs = np.mean(np.stack([p["ova_p"] for p in seed_preds], axis=0), axis=0)
                ova_probs = np.clip(ova_probs, 1e-6, None)
                ova_probs /= np.sum(ova_probs, axis=1, keepdims=True)
                ova_pw = np.clip(
                    np.mean(np.stack([p["ova_pw"] for p in seed_preds], axis=0), axis=0),
                    1e-6,
                    1.0 - 1e-6,
                )

                sub_va_sr = np.mean(np.stack([p["sub_va_sr"] for p in seed_preds], axis=0), axis=0)
                ova_sr = np.mean(np.stack([p["ova_sr"] for p in seed_preds], axis=0), axis=0)

                if len(y_sub_va) >= 10 and float(np.std(sub_va_sr)) > 1e-9:
                    g_sub_va = (y_sub_va.astype(np.float64) - 1.0) / 4.0
                    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    iso.fit(sub_va_sr, g_sub_va)
                    ova_mu = np.clip(0.5 * iso.predict(ova_sr) + 0.5 * (ova_probs @ _GAINS), 0.0, 1.0)
                else:
                    iso = None
                    ova_mu = np.clip(ova_probs @ _GAINS, 0.0, 1.0)

                out["va_p"].append(ova_probs)
                out["va_pw"].append(ova_pw)
                out["va_mu"].append(ova_mu)

                if is_l1:
                    te_probs = np.mean(np.stack([p["te_p"] for p in seed_preds], axis=0), axis=0)
                    te_probs = np.clip(te_probs, 1e-6, None)
                    te_probs /= np.sum(te_probs, axis=1, keepdims=True)
                    te_pw = np.clip(
                        np.mean(np.stack([p["te_pw"] for p in seed_preds], axis=0), axis=0),
                        1e-6,
                        1.0 - 1e-6,
                    )
                    te_sr = np.mean(np.stack([p["te_sr"] for p in seed_preds], axis=0), axis=0)
                    if iso is not None:
                        te_mu = np.clip(0.5 * iso.predict(te_sr) + 0.5 * (te_probs @ _GAINS), 0.0, 1.0)
                    else:
                        te_mu = np.clip(te_probs @ _GAINS, 0.0, 1.0)
                    out["te_p"].append(te_probs)
                    out["te_pw"].append(te_pw)
                    out["te_mu"].append(te_mu)
            return out

        res_l1 = _run_layer(stage2_l1, is_l1=True, seed_off=0)
        res_l2 = _run_layer(stage2_l2, is_l1=False, seed_off=1000)

    n_trials = int(s8.get("n_sim_trials", 1000))
    target_eval_n = int(s8.get("target_eval_n", 298))
    return save_all_oof_test_eval_helper(
        name=model_name,
        family="neural_stage2_v4",
        formulation="gated_4view_resmlp_298batch_harmonic_dcg_full2494",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=[f["val_idx"] for f in stage2_l1["folds"]],
        l1_val_probs=res_l1["va_p"],
        l1_test_probs=res_l1["te_p"],
        l2_val_idx=[f["val_idx"] for f in stage2_l2["folds"]],
        l2_val_probs=res_l2["va_p"],
        l1_val_p_worth=res_l1["va_pw"],
        l1_val_mu_gain=res_l1["va_mu"],
        l1_test_p_worth=res_l1["te_pw"],
        l1_test_mu_gain=res_l1["te_mu"],
        l2_val_p_worth=res_l2["va_pw"],
        l2_val_mu_gain=res_l2["va_mu"],
        use_overrides=True,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "hidden_dim": hp["hidden_dim"],
            "dropout": hp["dropout"],
            "lr": hp["lr"],
            "weight_decay": hp["weight_decay"],
            "epochs": hp["epochs"],
            "patience": hp["patience"],
            "batch_size": hp["batch_size"],
            "seeds": hp["seeds"],
            "loss_weights": {
                "ce_ord": hp["w_ce_ord"],
                "bce_worth": hp["w_bce_worth"],
                "harmonic_dcg": hp["w_harmonic_dcg"],
            },
            "beta": hp["beta"],
            "tau_s": hp["tau_s"],
            "dual_view_pca_per_view": hp["dual_view_pca_per_view"],
            "device": str(device),
            "dtype": "float32",
            "n_views": 4,
            "view_1_dim": len(idx_a),
            "view_2_dim": len(idx_b) + 6 * pca_dim,
            "view_3_dim": len(idx_c),
            "view_4_cats": list(_CAT_EMBED_COLS),
            "view": "S2-v4-Full2494",
        },
        out_dir=save_dir,
    )

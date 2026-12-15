"""Session 16 WP2: Pure Data Mining v9 Model Suite (0 LLM Training, 3-Layer CV: L1, L2_legacy, L2_true).

Trains 7 diverse Data Mining v9 models on ``dm_v9_features_{l1,l2_legacy,l2_true}.npz`` (w_lt713=0.50):
1. ``lgbm_v9_dm_hurdle_sep`` (3-seed Pure Tabular Hurdle LightGBM)
2. ``lgbm_v9_dm_ordinal`` (3-seed Pure Tabular 4-Threshold Ordinal LightGBM)
3. ``catboost_v9_dm_multiclass_labs`` (MultiClass CatBoost with 8 cat incl. first/last_inst, country + 3 text)
4. ``xgb_v9_dm_ordinal_labs`` (3-seed 4-Threshold Ordinal XGBoost hist)
5. ``resnet_tabular_v9_hdg_loss`` (5-seed PyTorch Gated Tabular ResNet + SWA-Lite + Direct Differentiable HarmonicDCG@298)
6. ``lgbm_v9_residual_nonllm_only`` (Stage-2 Residual LightGBM on 100% Non-LLM consensus)
7. ``lgbm_v9_residual_v9_plus_s13llm`` (Stage-2 Residual LightGBM on Non-LLM v9 + S13 Top-2 LLM ONLY)
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from catboost import CatBoostClassifier, Pool
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.preprocessing import QuantileTransformer, StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.features.dm_v9_institutions_and_reftitles import (
    build_or_load_dm_v9_caches,
    load_session16_dm_settings,
)
from src.models.base import load_model_result, ordinal_gt_to_probs
from src.models.dm_v8_pure_nonllm_models import (
    _apply_w_lt713_mask,
    _assemble_cb_df,
    _eval_and_build_result,
    _load_consensus_probs,
    _normalize_probs,
    _probs_to_cum_logit,
    _stratified_inner_split,
    _train_lgbm_hurdle_on_cache,
    _train_lgbm_ordinal_on_cache,
    _train_xgb_ordinal_on_cache,
)
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)

_LOGGER = logging.getLogger(__name__)
_GAINS = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)


def _train_multi_seed_avg(
    train_fn: Any,
    seeds: Sequence[int],
    *args: Any,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    oof_acc = None
    te_acc = None
    for sd in seeds:
        o, t = train_fn(*args, seed=int(sd), **kwargs)
        oof_acc = o.copy() if oof_acc is None else (oof_acc + o)
        te_acc = t.copy() if te_acc is None else (te_acc + t)
    n = float(len(seeds))
    return _normalize_probs(oof_acc / n), _normalize_probs(te_acc / n)


def _train_catboost_multiclass_labs_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seed: int,
    n_jobs: int,
    max_folds: int = 10,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 5-class CatBoost MultiClass with 8 categorical (incl. institutions/country) + 3 text features."""
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds))
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    cat_tr_all = cache_npz["cat_tr"]
    cat_te_all = cache_npz["cat_te"]
    # Use clean_title, cited_titles_top_text (trimmed to 360 chars for speed), paper_keywords
    text_tr_raw = cache_npz["text_tr"][:, :3]
    text_te_raw = cache_npz["text_te"][:, :3]
    text_tr_all = np.empty_like(text_tr_raw, dtype=object)
    text_te_all = np.empty_like(text_te_raw, dtype=object)
    for r in range(text_tr_raw.shape[0]):
        text_tr_all[r, 0] = str(text_tr_raw[r, 0] or "")[:200]
        text_tr_all[r, 1] = str(text_tr_raw[r, 1] or "")[:360]
        text_tr_all[r, 2] = str(text_tr_raw[r, 2] or "")[:200]
    for r in range(text_te_raw.shape[0]):
        text_te_all[r, 0] = str(text_te_raw[r, 0] or "")[:200]
        text_te_all[r, 1] = str(text_te_raw[r, 1] or "")[:360]
        text_te_all[r, 2] = str(text_te_raw[r, 2] or "")[:200]

    num_cols = [f"f_{i}" for i in range(cache_npz["X_tr_0"].shape[1])]
    cat_cols = [str(x) for x in cache_npz["cat_feature_names"]]
    text_cols = [str(x) for x in cache_npz["text_feature_names"]][:3]
    n_te = len(cat_te_all)

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        y_tr = y_all[tr_eff_idx] - 1  # 0..4 for MultiClass

        df_tr = _assemble_cb_df(X_tr_raw[keep_m], cat_tr_all[tr_eff_idx], text_tr_all[tr_eff_idx], num_cols, cat_cols, text_cols)
        df_va = _assemble_cb_df(X_va, cat_tr_all[va_idx], text_tr_all[va_idx], num_cols, cat_cols, text_cols)
        df_te = _assemble_cb_df(X_te, cat_te_all, text_te_all, num_cols, cat_cols, text_cols)

        in_tr, in_va = _stratified_inner_split(y_tr + 1, val_frac=0.15, seed=seed + 37 * fi)
        p_tr = Pool(df_tr.iloc[in_tr], label=y_tr[in_tr], weight=w_tr[in_tr], cat_features=cat_cols, text_features=text_cols)
        p_iv = Pool(df_tr.iloc[in_va], label=y_tr[in_va], weight=w_tr[in_va], cat_features=cat_cols, text_features=text_cols)
        pool_va = Pool(df_va, cat_features=cat_cols, text_features=text_cols)
        pool_te = Pool(df_te, cat_features=cat_cols, text_features=text_cols)

        cb_kw = dict(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=int(params_cfg.get("iterations", 1100)),
            learning_rate=float(params_cfg.get("learning_rate", 0.045)),
            depth=int(params_cfg.get("depth", 5)),
            l2_leaf_reg=float(params_cfg.get("l2_leaf_reg", 12.0)),
            random_seed=seed + 500 * fi,
            verbose=False,
            allow_writing_files=False,
        )
        es_r = int(params_cfg.get("early_stopping_rounds", 75))
        try:
            clf = CatBoostClassifier(task_type=("GPU" if use_gpu else "CPU"), thread_count=int(n_jobs), **cb_kw)
            clf.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es_r, verbose=False)
        except Exception:
            clf = CatBoostClassifier(task_type="CPU", thread_count=int(n_jobs), **cb_kw)
            clf.fit(p_tr, eval_set=p_iv, early_stopping_rounds=es_r, verbose=False)

        pr_va = _normalize_probs(np.asarray(clf.predict_proba(pool_va), dtype=np.float64))
        pr_te = _normalize_probs(np.asarray(clf.predict_proba(pool_te), dtype=np.float64))
        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += pr_va
        oof_cnt[va_ge] += 1.0
        te_sum += pr_te / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


# ---------------------------------------------------------------------------
# PyTorch Gated Tabular ResNet with Direct Differentiable HarmonicDCG@298 Loss
# ---------------------------------------------------------------------------

class _GatedResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.30) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, g = self.fc1(h).chunk(2, dim=-1)
        h = u * torch.sigmoid(g)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class GatedTabularResNet(nn.Module):
    """Non-tree deep tabular ResNet outputting both 5-class softmax logits and 4 ordinal logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, n_blocks: int = 3, dropout: float = 0.30) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.ModuleList([_GatedResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.head_norm = nn.LayerNorm(hidden_dim)
        self.head_cls = nn.Linear(hidden_dim, 5)
        self.head_ord = nn.Linear(hidden_dim, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.head_norm(h)
        return self.head_cls(h), self.head_ord(h)


def differentiable_harmonic_dcg298_loss(
    logits_5: torch.Tensor,
    y_1to5: torch.Tensor,
    *,
    tau_rank: float = 0.08,
    tau_keep: float = 0.06,
    keep_thresh: float = 0.42,
) -> torch.Tensor:
    """Smooth differentiable surrogate of HarmonicDCG@298 on a venue-stratified mini-batch."""
    probs = F.softmax(logits_5, dim=-1)
    gains_vec = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0], device=logits_5.device, dtype=logits_5.dtype)
    mu = probs @ gains_vec
    p_worth = 1.0 - probs[:, 0]

    # Pairwise soft rank: r_i = 1 + sum_{j != i} sigmoid((mu_j - mu_i) / tau_rank)
    diff = (mu.unsqueeze(0) - mu.unsqueeze(1)) / tau_rank
    eye = torch.eye(len(mu), device=logits_5.device, dtype=logits_5.dtype)
    soft_rank = 1.0 + (torch.sigmoid(diff) * (1.0 - eye)).sum(dim=1)
    dcg_w = 1.0 / torch.log2(soft_rank + 1.0)

    # Smooth keep probability & exact target gains / worth mask
    keep_gate = torch.sigmoid((p_worth - keep_thresh) / tau_keep)
    y_gain = (y_1to5.to(logits_5.dtype) - 1.0) / 4.0
    y_worth = (y_1to5 > 1).to(logits_5.dtype)

    q_num = torch.sum(keep_gate * dcg_w * y_gain)
    q_den = torch.sum(keep_gate * dcg_w) + 1e-6
    Q = q_num / q_den

    r_num = torch.sum(keep_gate * y_worth)
    r_den = torch.sum(y_worth) + 1e-6
    R = r_num / r_den

    hdg = (2.0 * Q * R) / (Q + R + 1e-6)
    return 1.0 - hdg


def _make_venue_stratified_batches(venues: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Build venue-stratified ~298 mini-batches mirroring Kaggle's 298 evaluation split."""
    n = len(venues)
    n_batches = max(1, int(round(n / max(64, batch_size))))
    buckets: list[list[int]] = [[] for _ in range(n_batches)]
    v_str = np.array([str(v).strip().lower() for v in venues], dtype=object)
    offset = 0
    for vt in sorted(set(v_str.tolist())):
        idxs = np.flatnonzero(v_str == vt)
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            buckets[(pos + offset) % n_batches].append(int(idx))
        offset += 1
    out = []
    for b in buckets:
        if len(b) >= 32:
            arr = np.asarray(b, dtype=np.int64)
            rng.shuffle(arr)
            out.append(arr)
    return out


def _fit_rankgauss_in_fold(
    X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median impute + RankGauss QuantileTransformer + StandardScaler strictly fit on X_tr."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)

    def _imp(A: np.ndarray) -> np.ndarray:
        B = np.where(np.isfinite(A), A, med[None, :])
        return B.astype(np.float32)

    A_tr, A_va, A_te = _imp(X_tr), _imp(X_va), _imp(X_te)
    n_q = min(256, max(16, len(A_tr) // 4))
    qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", subsample=10000, random_state=seed)
    sc = StandardScaler()
    Z_tr = np.clip(sc.fit_transform(qt.fit_transform(A_tr)), -5.0, 5.0).astype(np.float32)
    Z_va = np.clip(sc.transform(qt.transform(A_va)), -5.0, 5.0).astype(np.float32)
    Z_te = np.clip(sc.transform(qt.transform(A_te)), -5.0, 5.0).astype(np.float32)
    return Z_tr, Z_va, Z_te


def _train_resnet_tabular_on_cache(
    cache_npz: Any,
    *,
    w_lt713: float,
    id_thresh: int,
    params_cfg: dict[str, Any],
    seeds: Sequence[int],
    max_folds: int = 10,
    use_gpu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Train 5-seed PyTorch Gated Tabular ResNet with SWA-Lite & Direct HarmonicDCG@298 loss."""
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    n_folds_all = int(np.asarray(cache_npz["n_folds"]).ravel()[0])
    n_folds = min(n_folds_all, int(max_folds))
    ids_all = cache_npz["ids_all"].astype(np.int64)
    y_all = cache_npz["y_all"].astype(np.int64)
    g2ge = cache_npz["global_to_ge"].astype(np.int64)
    n_ge = int(np.sum(g2ge >= 0))
    cat_cols = [str(x) for x in cache_npz["cat_feature_names"]]
    v_idx = cat_cols.index("venue") if "venue" in cat_cols else 0
    venues_tr_all = cache_npz["cat_tr"][:, v_idx]
    n_te = int(cache_npz["X_te_0"].shape[0])

    h_dim = int(params_cfg.get("hidden_dim", 256))
    n_blk = int(params_cfg.get("n_blocks", 3))
    drop = float(params_cfg.get("dropout", 0.30))
    wd = float(params_cfg.get("weight_decay", 0.02))
    lr = float(params_cfg.get("lr", 0.0012))
    epochs = int(params_cfg.get("epochs", 42))
    swa_start = int(params_cfg.get("swa_start_epoch", 28))
    bsz = int(params_cfg.get("batch_size", 298))
    w_ce = float(params_cfg.get("w_ce", 0.40))
    w_ord = float(params_cfg.get("w_ord_bce", 0.25))
    w_hdg = float(params_cfg.get("w_hdg", 0.35))

    oof_sum = np.zeros((n_ge, 5), dtype=np.float64)
    oof_cnt = np.zeros(n_ge, dtype=np.float64)
    te_sum = np.zeros((n_te, 5), dtype=np.float64)

    for fi in range(n_folds):
        tr_idx = cache_npz[f"train_idx_{fi}"].astype(np.int64)
        va_idx = cache_npz[f"val_idx_{fi}"].astype(np.int64)
        X_tr_raw = cache_npz[f"X_tr_{fi}"].astype(np.float32)
        X_va_raw = cache_npz[f"X_va_{fi}"].astype(np.float32)
        X_te_raw = cache_npz[f"X_te_{fi}"].astype(np.float32)

        keep_m, w_tr = _apply_w_lt713_mask(tr_idx, ids_all, id_thresh, w_lt713)
        tr_eff_idx = tr_idx[keep_m]
        y_tr_np = y_all[tr_eff_idx]
        v_tr_np = venues_tr_all[tr_eff_idx]

        Z_tr, Z_va, Z_te = _fit_rankgauss_in_fold(X_tr_raw[keep_m], X_va_raw, X_te_raw, seed=42 + fi)
        in_tr, in_va = _stratified_inner_split(y_tr_np, val_frac=0.14, seed=42 + 29 * fi)

        t_X_tr = torch.from_numpy(Z_tr[in_tr]).to(device)
        t_y_tr = torch.from_numpy(y_tr_np[in_tr]).to(device)
        t_w_tr = torch.from_numpy(w_tr[in_tr].astype(np.float32)).to(device)
        t_X_iv = torch.from_numpy(Z_tr[in_va]).to(device)
        t_y_iv = torch.from_numpy(y_tr_np[in_va]).to(device)
        t_X_va = torch.from_numpy(Z_va).to(device)
        t_X_te = torch.from_numpy(Z_te).to(device)

        fold_va_probs = np.zeros((len(va_idx), 5), dtype=np.float64)
        fold_te_probs = np.zeros((n_te, 5), dtype=np.float64)

        for sd in seeds:
            torch.manual_seed(int(sd) + 100 * fi)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(sd) + 100 * fi)
            rng = np.random.default_rng(int(sd) + 100 * fi)

            model = GatedTabularResNet(Z_tr.shape[1], hidden_dim=h_dim, n_blocks=n_blk, dropout=drop).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

            swa_state: dict[str, torch.Tensor] | None = None
            swa_n = 0
            best_iv_loss = float("inf")
            best_state: dict[str, torch.Tensor] | None = None

            for ep in range(epochs):
                model.train()
                batches = _make_venue_stratified_batches(v_tr_np[in_tr], bsz, rng)
                for b_idx in batches:
                    bt = torch.from_numpy(b_idx).to(device)
                    xb = t_X_tr[bt]
                    yb = t_y_tr[bt]
                    wb = t_w_tr[bt]
                    opt.zero_grad(set_to_none=True)
                    log5, log4 = model(xb)
                    ce_vec = F.cross_entropy(log5, yb - 1, reduction="none")
                    loss_ce = torch.sum(ce_vec * wb) / torch.clamp(torch.sum(wb), min=1e-6)
                    y_ord = torch.stack([(yb > th).to(xb.dtype) for th in (1, 2, 3, 4)], dim=1)
                    bce_vec = F.binary_cross_entropy_with_logits(log4, y_ord, reduction="none").mean(dim=1)
                    loss_ord = torch.sum(bce_vec * wb) / torch.clamp(torch.sum(wb), min=1e-6)
                    loss_hdg = differentiable_harmonic_dcg298_loss(log5, yb)
                    loss = w_ce * loss_ce + w_ord * loss_ord + w_hdg * loss_hdg
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                # Inner-val monitor + SWA-Lite accumulation
                model.eval()
                with torch.no_grad():
                    lv5, lv4 = model(t_X_iv)
                    iv_ce = float(F.cross_entropy(lv5, t_y_iv - 1).item())
                if iv_ce < best_iv_loss:
                    best_iv_loss = iv_ce
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if ep >= swa_start:
                    if swa_state is None:
                        swa_state = {k: v.detach().cpu().clone().float() for k, v in model.state_dict().items()}
                    else:
                        for k, v in model.state_dict().items():
                            swa_state[k] += v.detach().cpu().float()
                    swa_n += 1

            # Compare SWA-Lite vs best checkpoint strictly on inner_val
            chosen_state = best_state
            if swa_state is not None and swa_n >= 2:
                avg_state = {k: (v / float(swa_n)) for k, v in swa_state.items()}
                model.load_state_dict(avg_state)
                model.eval()
                with torch.no_grad():
                    lv5_s, _ = model(t_X_iv)
                    swa_ce = float(F.cross_entropy(lv5_s, t_y_iv - 1).item())
                if swa_ce <= best_iv_loss + 0.015:
                    chosen_state = avg_state

            if chosen_state is not None:
                model.load_state_dict(chosen_state)
            model.eval()
            with torch.no_grad():
                v5, v4 = model(t_X_va)
                t5, t4 = model(t_X_te)
                pv_cls = F.softmax(v5, dim=-1).cpu().numpy()
                pt_cls = F.softmax(t5, dim=-1).cpu().numpy()
                pv_ord = ordinal_gt_to_probs(torch.sigmoid(v4).cpu().numpy())
                pt_ord = ordinal_gt_to_probs(torch.sigmoid(t4).cpu().numpy())
                fold_va_probs += (0.55 * pv_cls + 0.45 * pv_ord) / float(len(seeds))
                fold_te_probs += (0.55 * pt_cls + 0.45 * pt_ord) / float(len(seeds))

        va_ge = g2ge[va_idx]
        oof_sum[va_ge] += _normalize_probs(fold_va_probs)
        oof_cnt[va_ge] += 1.0
        te_sum += _normalize_probs(fold_te_probs) / float(n_folds)

    return _normalize_probs(oof_sum / np.maximum(oof_cnt[:, None], 1.0)), _normalize_probs(te_sum)


def train_all_session16_dm_v9_models(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    config_path: str | Path = "configs/session16_dm.yaml",
    *,
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Train all 7 Session 16 DM v9 models across L1, L2_legacy, and L2_true_author_group."""
    active_cfg = cfg if cfg is not None else load_config(config_path)
    eff_prof = profile if profile is not None else detect_hardware_profile()
    s16 = load_session16_dm_settings(active_cfg, config_path=config_path)
    seed = int(s16["seed"])
    id_thresh = int(s16["id_threshold"])
    set_global_determinism(seed, use_gpu=eff_prof.use_gpu)

    build_or_load_dm_v9_caches(active_cfg, config_path=config_path, force_rebuild=False)

    s1_dir = Path(s16["artifacts_dir"])
    s16_dir = Path(s16["artifacts_s16_dir"])
    models_dir = Path(s16["models_s16_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    summary_p = s16_dir / "wp2_dm_v9_models_summary.json"

    train_df = pd.read_parquet(s1_dir / "train_clean.parquet")
    doi_p = s1_dir / "doi_forensics_train.parquet"
    doi_train_df = pd.read_parquet(doi_p) if doi_p.exists() else None
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= id_thresh
    ids_ge = train_df.loc[ge_mask, "id"].to_numpy(dtype=np.int64)
    y_ge = train_df.loc[ge_mask, "Label"].to_numpy(dtype=np.int64)
    venues_ge = train_df.loc[ge_mask, "venue"].fillna("unknown").astype(str).to_numpy()
    sub_venues_ge = (
        doi_train_df.loc[ge_mask, "sub_venue"].fillna("unknown").astype(str).to_numpy()
        if doi_train_df is not None and "sub_venue" in doi_train_df.columns
        else None
    )
    fzm_ge = (
        (train_df.loc[ge_mask, "is_non_paper_header"].to_numpy() == 1)
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ids_ge), dtype=bool)
    )

    l1_npz = np.load(s16_dir / "dm_v9_features_l1.npz", allow_pickle=True)
    l2_leg_npz = np.load(s16_dir / "dm_v9_features_l2_legacy.npz", allow_pickle=True)
    l2_true_npz = np.load(s16_dir / "dm_v9_features_l2_true.npz", allow_pickle=True)

    m_cfg = dict(s16["dm_v9_models"])
    w_lt713 = float(m_cfg.get("w_lt713", 0.50))
    seeds_3 = [int(x) for x in m_cfg.get("seeds_3", [42, 1042, 2042])]
    seeds_5 = [int(x) for x in m_cfg.get("seeds_5", [42, 1042, 2042, 3042, 4042])]
    n_jobs = int(eff_prof.n_jobs)

    common_eval_kw = dict(
        ids_ge=ids_ge,
        y_ge=y_ge,
        fzm_ge=fzm_ge,
        venues_ge=venues_ge,
        sub_venues_ge=sub_venues_ge,
        seed=seed,
        models_dir=models_dir,
    )
    model_rows: list[dict[str, Any]] = []

    def _maybe_load(nm: str) -> dict[str, Any] | None:
        if (not force_retrain) and (models_dir / f"{nm}.npz").exists() and (models_dir / f"{nm}_l2_true.npz").exists():
            res = load_model_result(nm, models_dir)
            m1, m2 = res.metrics_l1, res.metrics_l2
            return {
                "name": nm,
                "family": res.family,
                "formulation": res.formulation,
                "l1_mean_298": round(float(m1.get("mean_298", 0.0)), 5),
                "l1_p10_298": round(float(m1.get("p10_298", 0.0)), 5),
                "l1_auc": round(float(m1.get("binary_auc", 0.0)), 5),
                "l1_cal_ll": round(float(m1.get("logloss_cal", 0.0)), 5),
                "l2_legacy_mean_298": round(float(m2.get("mean_298", 0.0)), 5),
                "l2_legacy_auc": round(float(m2.get("binary_auc", 0.0)), 5),
                "l2_true_mean_298": round(float(m2.get("l2_true_mean_298", 0.0)), 5),
                "l2_true_auc": round(float(m2.get("l2_true_binary_auc", 0.0)), 5),
                "l2_true_cal_ll": round(float(m2.get("l2_true_logloss_cal", 0.0)), 5),
                "subvenue_aucs": m1.get("subvenue_aucs", {}),
                "wall_seconds": round(float(res.wall_seconds), 2),
            }
        return None

    # 1. lgbm_v9_dm_hurdle_sep (3 seeds)
    nm = "lgbm_v9_dm_hurdle_sep"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_multi_seed_avg(_train_lgbm_hurdle_on_cache, seeds_3, l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs)
        o2, _ = _train_multi_seed_avg(_train_lgbm_hurdle_on_cache, seeds_3, l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs)
        o2t, _ = _train_multi_seed_avg(_train_lgbm_hurdle_on_cache, seeds_3, l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_hurdle"], n_jobs=n_jobs)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_lgbm_hurdle_v9", formulation="hurdle_3seed_dm_v9",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": w_lt713, "seeds": seeds_3, **m_cfg["lgbm_hurdle"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # 2. lgbm_v9_dm_ordinal (3 seeds)
    nm = "lgbm_v9_dm_ordinal"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_multi_seed_avg(_train_lgbm_ordinal_on_cache, seeds_3, l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_ordinal"], n_jobs=n_jobs)
        o2, _ = _train_multi_seed_avg(_train_lgbm_ordinal_on_cache, seeds_3, l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_ordinal"], n_jobs=n_jobs)
        o2t, _ = _train_multi_seed_avg(_train_lgbm_ordinal_on_cache, seeds_3, l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["lgbm_ordinal"], n_jobs=n_jobs)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_lgbm_dm_v9", formulation="ordinal_4thresh_3seed_dm_v9",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": w_lt713, "seeds": seeds_3, **m_cfg["lgbm_ordinal"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # 3. catboost_v9_dm_multiclass_labs
    nm = "catboost_v9_dm_multiclass_labs"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        cb_max_l1 = int(m_cfg["catboost_multiclass"].get("max_l1_folds", 10))
        o1, te = _train_catboost_multiclass_labs_on_cache(l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["catboost_multiclass"], seed=seed, n_jobs=n_jobs, max_folds=cb_max_l1, use_gpu=eff_prof.use_gpu)
        o2, _ = _train_catboost_multiclass_labs_on_cache(l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["catboost_multiclass"], seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu)
        o2t, _ = _train_catboost_multiclass_labs_on_cache(l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["catboost_multiclass"], seed=seed, n_jobs=n_jobs, max_folds=5, use_gpu=eff_prof.use_gpu)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_catboost_dm_v9", formulation="multiclass_8cat_3text_labs",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": w_lt713, **m_cfg["catboost_multiclass"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # 4. xgb_v9_dm_ordinal_labs (3 seeds)
    nm = "xgb_v9_dm_ordinal_labs"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        o1, te = _train_multi_seed_avg(_train_xgb_ordinal_on_cache, seeds_3, l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["xgb_ordinal"], n_jobs=n_jobs, use_gpu=eff_prof.use_gpu)
        o2, _ = _train_multi_seed_avg(_train_xgb_ordinal_on_cache, seeds_3, l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["xgb_ordinal"], n_jobs=n_jobs, use_gpu=eff_prof.use_gpu)
        o2t, _ = _train_multi_seed_avg(_train_xgb_ordinal_on_cache, seeds_3, l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["xgb_ordinal"], n_jobs=n_jobs, use_gpu=eff_prof.use_gpu)
        _, row = _eval_and_build_result(
            name=nm, family="gbdt_xgb_dm_v9", formulation="ordinal_4thresh_3seed_labs",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": w_lt713, "seeds": seeds_3, **m_cfg["xgb_ordinal"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # 5. resnet_tabular_v9_hdg_loss (5 seeds PyTorch Gated ResNet + SWA-Lite + Direct HDG@298)
    nm = "resnet_tabular_v9_hdg_loss"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        rn_max_l1 = int(m_cfg["resnet_tabular"].get("max_l1_folds", 10))
        o1, te = _train_resnet_tabular_on_cache(l1_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["resnet_tabular"], seeds=seeds_5, max_folds=rn_max_l1, use_gpu=eff_prof.use_gpu)
        o2, _ = _train_resnet_tabular_on_cache(l2_leg_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["resnet_tabular"], seeds=seeds_5, max_folds=5, use_gpu=eff_prof.use_gpu)
        o2t, _ = _train_resnet_tabular_on_cache(l2_true_npz, w_lt713=w_lt713, id_thresh=id_thresh, params_cfg=m_cfg["resnet_tabular"], seeds=seeds_5, max_folds=5, use_gpu=eff_prof.use_gpu)
        _, row = _eval_and_build_result(
            name=nm, family="neural_resnet_dm_v9", formulation="gated_resnet_5seed_swa_direct_hdg298",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"w_lt713": w_lt713, "seeds": seeds_5, **m_cfg["resnet_tabular"]}, **common_eval_kw,
        )
        model_rows.append(row)

    # 6. lgbm_v9_residual_nonllm_only (100% 0 LLM)
    nm = "lgbm_v9_residual_nonllm_only"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_names = list(m_cfg["residual_nonllm_consensus_models"])
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(c_names, s16["model_search_dirs"], models_dir)
        res_params = {**m_cfg["lgbm_ordinal"], "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 35, "reg_lambda": 20.0}
        o1, te = _train_lgbm_ordinal_on_cache(
            l1_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 13, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l1), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2, _ = _train_lgbm_ordinal_on_cache(
            l2_leg_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 13, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2t, _ = _train_lgbm_ordinal_on_cache(
            l2_true_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 13, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2t), init_score_te=_probs_to_cum_logit(c_te),
        )
        _, row = _eval_and_build_result(
            name=nm, family="stage2_v9_residual_nonllm", formulation="residual_ordinal_0llm_v9",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"consensus": c_names, **res_params}, **common_eval_kw,
        )
        model_rows.append(row)

    # 7. lgbm_v9_residual_v9_plus_s13llm (Non-LLM v9 + S13 Top-2 LLM ONLY — NO 8B / Gemma-4!)
    nm = "lgbm_v9_residual_v9_plus_s13llm"
    cached = _maybe_load(nm)
    if cached:
        model_rows.append(cached)
    else:
        t0 = time.perf_counter()
        c_names = list(m_cfg["residual_s13llm_consensus_models"])
        c_l1, c_te, c_l2, c_l2t = _load_consensus_probs(c_names, s16["model_search_dirs"], models_dir)
        res_params = {**m_cfg["lgbm_ordinal"], "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 35, "reg_lambda": 20.0}
        o1, te = _train_lgbm_ordinal_on_cache(
            l1_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 17, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l1), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2, _ = _train_lgbm_ordinal_on_cache(
            l2_leg_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 17, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2), init_score_te=_probs_to_cum_logit(c_te),
        )
        o2t, _ = _train_lgbm_ordinal_on_cache(
            l2_true_npz, w_lt713=0.0, id_thresh=id_thresh, params_cfg=res_params, seed=seed + 17, n_jobs=n_jobs,
            init_score_ge=_probs_to_cum_logit(c_l2t), init_score_te=_probs_to_cum_logit(c_te),
        )
        _, row = _eval_and_build_result(
            name=nm, family="stage2_v9_residual_s13llm", formulation="residual_ordinal_s13top2llm_only_v9",
            oof_l1=o1, test_l1=te, oof_l2_leg=o2, oof_l2_true=o2t,
            wall_s=time.perf_counter() - t0, params={"consensus": c_names, **res_params}, **common_eval_kw,
        )
        model_rows.append(row)

    payload = {
        "session": "session16_dm_v9",
        "w_lt713": w_lt713,
        "models": model_rows,
    }
    summary_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Session 16 WP2 Pure Data Mining v9 Models (0 LLM training).")
    parser.add_argument("--config", type=str, default="configs/session16_dm.yaml")
    parser.add_argument("--profile", type=str, default="auto", choices=["auto", "laptop", "pc"])
    parser.add_argument("--force-retrain", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    cfg = load_config(args.config)
    prof = detect_hardware_profile(force_cpu=(args.profile == "laptop"))
    out = train_all_session16_dm_v9_models(cfg=cfg, profile=prof, config_path=args.config, force_retrain=args.force_retrain)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

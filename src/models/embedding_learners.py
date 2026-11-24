"""Family 2: Exclusive raw semantic embedding learners (LogReg+Ridge, Platt RBF-SVM, Residual CORAL-MLP)."""

from __future__ import annotations

import copy
import gc
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.features.doi_forensics import build_doi_forensic_features
from src.features.nested_oof_cache import build_or_load_session3_nested_oof_cache
from src.features.scientific_embeddings import _l2_normalize_rows, extract_and_cache_embeddings
from src.models.base import (
    ModelResult,
    evaluate_model_predictions,
    inner_train_val_split,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
)
from src.models.finetuned_encoder import _load_s4_paths
from src.utils.config import ProjectConfig, load_config
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def _resolve_embedding_context(
    cfg: ProjectConfig,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Load raw embeddings, cit_svd_0..31, and categorical metadata without any GBDT/OOF cols."""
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

    embeddings, _ = extract_and_cache_embeddings(
        train_df=train_df,
        test_df=test_df,
        cfg=cfg,
        profile=profile,
        force_rebuild=False,
    )

    sp_tr = _l2_normalize_rows(embeddings["specter2"]["tr"])
    sp_te = _l2_normalize_rows(embeddings["specter2"]["te"])
    bge_tr = _l2_normalize_rows(embeddings["bge_large"]["tr"])
    bge_te = _l2_normalize_rows(embeddings["bge_large"]["te"])
    sci_tr = _l2_normalize_rows(embeddings["scibert"]["tr"])
    sci_te = _l2_normalize_rows(embeddings["scibert"]["te"])

    unlabeled_cols = list(cache_l1["unlabeled_cols"])
    cit_indices = [
        unlabeled_cols.index(f"cit_svd_{j}")
        for j in range(32)
        if f"cit_svd_{j}" in unlabeled_cols
    ]
    if len(cit_indices) != 32:
        raise ValueError(
            f"Expected 32 cit_svd_0..31 columns in cache['unlabeled_cols'], found {len(cit_indices)}."
        )

    cit_tr = _l2_normalize_rows(cache_l1["X_unlabeled_tr"][:, cit_indices]) * np.float32(0.35)
    cit_te = _l2_normalize_rows(cache_l1["X_unlabeled_te"][:, cit_indices]) * np.float32(0.35)

    cat_tr_df = pd.DataFrame(
        {
            "venue": train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower(),
            "sub_venue": doi_train_df["sub_venue"].fillna("unknown").astype(str).str.strip(),
            "doi_prefix": doi_train_df["doi_prefix"].fillna("other").astype(str).str.strip(),
            "auth_miss": train_df["is_author_missing"].fillna(0).astype(int).astype(str),
        }
    )
    cat_te_df = pd.DataFrame(
        {
            "venue": test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower(),
            "sub_venue": doi_test_df["sub_venue"].fillna("unknown").astype(str).str.strip(),
            "doi_prefix": doi_test_df["doi_prefix"].fillna("other").astype(str).str.strip(),
            "auth_miss": test_df["is_author_missing"].fillna(0).astype(int).astype(str),
        }
    )

    return {
        "train_df": train_df,
        "test_df": test_df,
        "sp_tr": sp_tr,
        "sp_te": sp_te,
        "bge_tr": bge_tr,
        "bge_te": bge_te,
        "sci_tr": sci_tr,
        "sci_te": sci_te,
        "cit_tr": cit_tr,
        "cit_te": cit_te,
        "cat_tr_df": cat_tr_df,
        "cat_te_df": cat_te_df,
        "y_all": train_df["Label"].to_numpy(dtype=np.int64),
        "ids_all": train_df["id"].to_numpy(dtype=np.int64),
    }


def _build_fold_embedding_matrices(
    ctx: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    include_test: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Construct leak-free fold matrices with tr_idx-centered SPECTER2 + OHE."""
    sp_tr_raw = ctx["sp_tr"]
    mu_sp = np.mean(sp_tr_raw[tr_idx], axis=0, keepdims=True).astype(np.float32)

    sp_tr_f = _l2_normalize_rows(sp_tr_raw[tr_idx] - mu_sp)
    sp_va_f = _l2_normalize_rows(sp_tr_raw[va_idx] - mu_sp)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    cat_tr_df = ctx["cat_tr_df"]
    ohe_tr = _l2_normalize_rows(ohe.fit_transform(cat_tr_df.iloc[tr_idx])) * np.float32(0.50)
    ohe_va = _l2_normalize_rows(ohe.transform(cat_tr_df.iloc[va_idx])) * np.float32(0.50)

    X_tr = np.hstack(
        [
            sp_tr_f,
            ctx["bge_tr"][tr_idx],
            ctx["sci_tr"][tr_idx],
            ctx["cit_tr"][tr_idx],
            ohe_tr,
        ]
    ).astype(np.float32)
    X_va = np.hstack(
        [
            sp_va_f,
            ctx["bge_tr"][va_idx],
            ctx["sci_tr"][va_idx],
            ctx["cit_tr"][va_idx],
            ohe_va,
        ]
    ).astype(np.float32)

    if not include_test:
        return X_tr, X_va, None

    sp_te_f = _l2_normalize_rows(ctx["sp_te"] - mu_sp)
    ohe_te = _l2_normalize_rows(ohe.transform(ctx["cat_te_df"])) * np.float32(0.50)
    X_te = np.hstack(
        [
            sp_te_f,
            ctx["bge_te"],
            ctx["sci_te"],
            ctx["cit_te"],
            ohe_te,
        ]
    ).astype(np.float32)
    return X_tr, X_va, X_te


def _fit_predict_emb_logreg_ridge_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray | None,
    *,
    C: float,
    ridge_alphas: tuple[float, ...],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Fit 4-threshold LogReg + multi-alpha Ridge averaged mu_gain."""
    p_gt_va = np.empty((X_va.shape[0], 4), dtype=np.float64)
    p_gt_te = np.empty((X_te.shape[0], 4), dtype=np.float64) if X_te is not None else None

    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin = (y_tr > th).astype(np.int64)
        if np.unique(y_bin).size < 2:
            const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
            p_gt_va[:, col_idx] = const
            if p_gt_te is not None:
                p_gt_te[:, col_idx] = const
            continue
        clf = LogisticRegression(
            C=float(C),
            max_iter=1000,
            random_state=int(seed) + th,
            solver="lbfgs",
        )
        clf.fit(X_tr, y_bin, sample_weight=w_tr)
        p_gt_va[:, col_idx] = clf.predict_proba(X_va)[:, 1]
        if p_gt_te is not None and X_te is not None:
            p_gt_te[:, col_idx] = clf.predict_proba(X_te)[:, 1]

    va_probs = ordinal_gt_to_probs(p_gt_va)
    va_pw = np.clip(p_gt_va[:, 0], 0.0, 1.0)

    g_tr = ((y_tr.astype(np.float64) - 1.0) / 4.0).astype(np.float64)
    va_mu_preds: list[np.ndarray] = []
    te_mu_preds: list[np.ndarray] = []
    for alpha in ridge_alphas:
        reg = Ridge(alpha=float(alpha), random_state=int(seed))
        reg.fit(X_tr, g_tr, sample_weight=w_tr)
        va_mu_preds.append(reg.predict(X_va).astype(np.float64))
        if X_te is not None:
            te_mu_preds.append(reg.predict(X_te).astype(np.float64))

    va_mu = np.clip(np.mean(np.stack(va_mu_preds, axis=0), axis=0), 0.0, 1.0)

    if p_gt_te is not None and X_te is not None:
        te_probs = ordinal_gt_to_probs(p_gt_te)
        te_pw = np.clip(p_gt_te[:, 0], 0.0, 1.0)
        te_mu = np.clip(np.mean(np.stack(te_mu_preds, axis=0), axis=0), 0.0, 1.0)
    else:
        te_probs, te_pw, te_mu = None, None, None

    return va_probs, va_pw, va_mu, te_probs, te_pw, te_mu


def _fit_predict_emb_rbf_svm_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sub_tr_pos: np.ndarray,
    sub_va_pos: np.ndarray,
    sub_tr_weights: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray | None,
    *,
    C: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fit 4-threshold RBF SVC on sub_tr with fold-internal Platt LogisticRegression on sub_va."""
    X_sub_tr = X_tr[sub_tr_pos]
    y_sub_tr = y_tr[sub_tr_pos]
    X_sub_va = X_tr[sub_va_pos]
    y_sub_va = y_tr[sub_va_pos]

    p_gt_va = np.empty((X_va.shape[0], 4), dtype=np.float64)
    p_gt_te = np.empty((X_te.shape[0], 4), dtype=np.float64) if X_te is not None else None

    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin_tr = (y_sub_tr > th).astype(np.int64)
        y_bin_va = (y_sub_va > th).astype(np.int64)
        if np.unique(y_bin_tr).size < 2:
            const = float(np.average(y_bin_tr.astype(np.float64), weights=sub_tr_weights))
            p_gt_va[:, col_idx] = const
            if p_gt_te is not None:
                p_gt_te[:, col_idx] = const
            continue

        svc = SVC(
            kernel="rbf",
            C=float(C),
            gamma="scale",
            probability=False,
            random_state=int(seed) + th,
        )
        svc.fit(X_sub_tr, y_bin_tr, sample_weight=sub_tr_weights)

        dec_va = svc.decision_function(X_va).reshape(-1, 1)
        dec_te = svc.decision_function(X_te).reshape(-1, 1) if X_te is not None else None

        if len(X_sub_va) >= 10 and np.unique(y_bin_va).size >= 2:
            dec_sub_va = svc.decision_function(X_sub_va).reshape(-1, 1)
            platt = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500, random_state=int(seed) + th)
            platt.fit(dec_sub_va, y_bin_va)
            p_gt_va[:, col_idx] = platt.predict_proba(dec_va)[:, 1]
            if p_gt_te is not None and dec_te is not None:
                p_gt_te[:, col_idx] = platt.predict_proba(dec_te)[:, 1]
        else:
            p_gt_va[:, col_idx] = 1.0 / (1.0 + np.exp(-np.clip(dec_va[:, 0], -20.0, 20.0)))
            if p_gt_te is not None and dec_te is not None:
                p_gt_te[:, col_idx] = 1.0 / (1.0 + np.exp(-np.clip(dec_te[:, 0], -20.0, 20.0)))

    va_probs = ordinal_gt_to_probs(p_gt_va)
    te_probs = ordinal_gt_to_probs(p_gt_te) if p_gt_te is not None else None
    return va_probs, te_probs


class _ResidualBlock(nn.Module):
    """Residual block with LayerNorm, SiLU, and Dropout."""

    def __init__(self, dim: int, dropout: float = 0.45) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class EmbResidualCoralMLP(nn.Module):
    """Residual CORAL-MLP (in_dim -> 192 -> ResBlock(192) -> 64 -> CORAL + 0.30*MSE gain)."""

    def __init__(self, in_dim: int, dropout: float = 0.45) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
        )
        self.res = _ResidualBlock(192, dropout=float(dropout))
        self.proj = nn.Sequential(
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.30),
        )
        self.coral_head = nn.Linear(64, 1, bias=False)
        self.coral_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        self.gain_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(self.res(self.stem(x)))
        coral_logits = self.coral_head(h) + self.coral_bias.unsqueeze(0)
        aux_gain = torch.sigmoid(self.gain_head(h).squeeze(-1))
        return coral_logits, aux_gain


def _fit_predict_emb_coral_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sub_tr_pos: np.ndarray,
    sub_va_pos: np.ndarray,
    sub_tr_weights: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray | None,
    profile: RuntimeProfile,
    *,
    lr: float = 8e-4,
    weight_decay: float = 0.04,
    batch_size: int = 64,
    max_epochs: int = 65,
    patience: int = 12,
    aux_mse_weight: float = 0.30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Train EmbResidualCoralMLP with inner_val early stopping on CUDA/CPU."""
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    use_cuda = bool(profile.use_gpu and profile.device == "cuda" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")

    X_sub_tr = X_tr[sub_tr_pos]
    y_sub_tr = y_tr[sub_tr_pos]
    X_sub_va = X_tr[sub_va_pos]
    y_sub_va = y_tr[sub_va_pos]

    thresholds = np.array([1, 2, 3, 4], dtype=np.int64)[None, :]
    Y_bin_tr = (y_sub_tr[:, None] > thresholds).astype(np.float32)
    g_tr = ((y_sub_tr.astype(np.float32) - 1.0) / 4.0).astype(np.float32)
    Y_bin_va = (y_sub_va[:, None] > thresholds).astype(np.float32)
    g_va = ((y_sub_va.astype(np.float32) - 1.0) / 4.0).astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(X_sub_tr),
        torch.from_numpy(Y_bin_tr),
        torch.from_numpy(g_tr),
        torch.from_numpy(np.asarray(sub_tr_weights, dtype=np.float32)),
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

    X_sub_va_t = torch.from_numpy(X_sub_va).to(device)
    Y_bin_va_t = torch.from_numpy(Y_bin_va).to(device)
    g_va_t = torch.from_numpy(g_va).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    X_te_t = torch.from_numpy(X_te).to(device) if X_te is not None else None

    model = EmbResidualCoralMLP(in_dim=X_tr.shape[1], dropout=0.45).to(device)

    w_emp = np.where(np.asarray(sub_tr_weights, dtype=np.float64) > 0.0, sub_tr_weights, 0.0)
    if np.sum(w_emp) <= 0.0:
        w_emp = np.ones(len(Y_bin_tr), dtype=np.float64)
    p_emp = np.clip(np.average(Y_bin_tr, axis=0, weights=w_emp), 0.02, 0.98)
    init_bias = np.log(p_emp / (1.0 - p_emp)).astype(np.float32)
    with torch.no_grad():
        model.coral_bias.copy_(torch.from_numpy(init_bias).to(device))

    decay_params = [
        p
        for n, p in model.named_parameters()
        if "bias" not in n and "LayerNorm" not in n and p.ndim >= 2
    ]
    no_decay_params = [
        p
        for n, p in model.named_parameters()
        if not ("bias" not in n and "LayerNorm" not in n and p.ndim >= 2)
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(lr),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(max_epochs))
    )
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for _epoch in range(int(max_epochs)):
        model.train()
        for xb, yb, gb, wb in loader_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            gb = gb.to(device)
            wb = wb.to(device)

            optimizer.zero_grad(set_to_none=True)
            c_logits, a_gain = model(xb)
            per_row_bce = bce_none(c_logits, yb).mean(dim=1)
            per_row_mse = (a_gain - gb) ** 2
            w_sum = torch.clamp(wb.sum(), min=1e-8)
            loss = ((per_row_bce + float(aux_mse_weight) * per_row_mse) * wb).sum() / w_sum
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        if len(X_sub_va) > 0:
            model.eval()
            with torch.no_grad():
                v_logits, v_gain = model(X_sub_va_t)
                v_bce = float(bce_none(v_logits, Y_bin_va_t).mean().item())
                v_mse = float(((v_gain - g_va_t) ** 2).mean().item())
                val_loss = v_bce + float(aux_mse_weight) * v_mse
            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= int(patience):
                    break
        else:
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits, _ = model(X_va_t)
        p_gt_va = torch.sigmoid(va_logits).cpu().numpy()
        p_gt_te = torch.sigmoid(model(X_te_t)[0]).cpu().numpy() if X_te_t is not None else None

    del model, optimizer, scheduler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    va_probs = ordinal_gt_to_probs(p_gt_va)
    te_probs = ordinal_gt_to_probs(p_gt_te) if p_gt_te is not None else None
    return va_probs, te_probs


def run_emb_coral_mlp(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    ctx: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train and persist `emb_coral_mlp` across all 25 L1 + 5 L2 folds."""
    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()
    s4 = _load_s4_paths(eff_cfg)
    save_dir = Path(out_dir) if out_dir is not None else s4["models_s4_dir"]

    seed = int(getattr(eff_cfg, "seed", 42))
    id_thresh = int(getattr(eff_cfg, "id_threshold", 713))
    n_trials = int(getattr(eff_cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(eff_cfg, "target_eval_n", 298))
    w_lt713 = float(s4["w_lt713"])
    dup_weight = float(s4["dup_weight"])
    inner_val_frac = float(s4["inner_val_frac"])

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )
    if ctx is None:
        ctx = _resolve_embedding_context(eff_cfg, active_profile, cache_l1)

    y_all = ctx["y_all"]
    ids_all = ctx["ids_all"]
    splits_l1 = list(cache_l1["splits"])
    splits_l2 = list(cache_l2["splits"])

    l1_va_idx, l1_va_p, l1_te_p = [], [], []
    l2_va_idx, l2_va_p = [], []
    in_dim = 0

    with resource_monitor("family2:emb_coral_mlp", logger=_LOGGER) as st:
        for fold_k, sp in enumerate(splits_l1):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float32)
            X_tr, X_va, X_te = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=True)
            in_dim = X_tr.shape[1]
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, w_tr, y_all, ids_all, id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + fold_k
            )
            va_p, te_p = _fit_predict_emb_coral_mlp_fold(
                X_tr, y_all[tr_idx], sub_tr_pos, sub_va_pos, sub_tr_w, X_va, X_te, active_profile,
                lr=8e-4, weight_decay=0.04, batch_size=64, max_epochs=65, patience=12, aux_mse_weight=0.30,
                seed=seed + fold_k * 10,
            )
            l1_va_idx.append(va_idx)
            l1_va_p.append(va_p)
            l1_te_p.append(te_p)

        for fold_k, sp in enumerate(splits_l2):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float32)
            X_tr, X_va, _ = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=False)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, w_tr, y_all, ids_all, id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + 500 + fold_k
            )
            va_p, _ = _fit_predict_emb_coral_mlp_fold(
                X_tr, y_all[tr_idx], sub_tr_pos, sub_va_pos, sub_tr_w, X_va, None, active_profile,
                lr=8e-4, weight_decay=0.04, batch_size=64, max_epochs=65, patience=12, aux_mse_weight=0.30,
                seed=seed + 500 + fold_k * 10,
            )
            l2_va_idx.append(va_idx)
            l2_va_p.append(va_p)

    return save_all_oof_test_eval_helper(
        name="emb_coral_mlp",
        family="embedding_learners",
        formulation="residual_coral_mlp_raw_semantic",
        train_df=ctx["train_df"],
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "in_dim": int(in_dim),
            "arch": "192->ResBlock(192,do=0.45)->64->CORAL+0.30*MSE",
            "lr": 8e-4,
            "weight_decay": 0.04,
            "batch_size": 64,
            "max_epochs": 65,
            "patience": 12,
            "device": active_profile.device,
        },
        out_dir=save_dir,
    )


def run_emb_ordinal_logreg_ridge(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    ctx: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Tune LogReg C on repeat-0 and train `emb_ordinal_logreg_ridge` across all 25 L1 + 5 L2 folds."""
    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()
    s4 = _load_s4_paths(eff_cfg)
    save_dir = Path(out_dir) if out_dir is not None else s4["models_s4_dir"]

    seed = int(getattr(eff_cfg, "seed", 42))
    id_thresh = int(getattr(eff_cfg, "id_threshold", 713))
    n_trials = int(getattr(eff_cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(eff_cfg, "target_eval_n", 298))
    w_lt713 = float(s4["w_lt713"])
    dup_weight = float(s4["dup_weight"])

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )
    if ctx is None:
        ctx = _resolve_embedding_context(eff_cfg, active_profile, cache_l1)

    train_df = ctx["train_df"]
    y_all = ctx["y_all"]
    ids_all = ctx["ids_all"]
    ge713_mask = ids_all >= id_thresh
    ge_indices = np.flatnonzero(ge713_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    ids_ge = ids_all[ge_indices]
    y_ge = y_all[ge_indices]
    fzm_ge = (
        train_df["is_non_paper_header"].to_numpy()[ge_indices] == 1
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ge_indices), dtype=bool)
    )

    splits_l1 = list(cache_l1["splits"])
    splits_l2 = list(cache_l2["splits"])
    rep0_splits = [sp for sp in splits_l1 if int(getattr(sp, "repeat_idx", 0)) == 0]
    ridge_alphas = (1.5, 4.0, 10.0)
    c_grid = (1.0, 2.0, 4.0)

    best_C = c_grid[0]
    best_key = (-1.0, float("inf"))

    with resource_monitor("family2:emb_ordinal_logreg_ridge", logger=_LOGGER) as st:
        rep0_mats = []
        for sp in rep0_splits:
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float64)
            X_tr, X_va, _ = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=False)
            rep0_mats.append((tr_idx, va_idx, w_tr, X_tr, X_va))

        for cand_C in c_grid:
            oof_p = np.zeros((len(ge_indices), 5), dtype=np.float64)
            oof_pw = np.zeros(len(ge_indices), dtype=np.float64)
            oof_mu = np.zeros(len(ge_indices), dtype=np.float64)
            oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)

            for fold_k, (tr_idx, va_idx, w_tr, X_tr, X_va) in enumerate(rep0_mats):
                va_probs, va_pw, va_mu, _, _, _ = _fit_predict_emb_logreg_ridge_fold(
                    X_tr, y_all[tr_idx], w_tr, X_va, None, C=cand_C, ridge_alphas=ridge_alphas, seed=seed + fold_k
                )
                for loc_i, g_i in enumerate(va_idx):
                    p_ge = pos_in_ge.get(int(g_i))
                    if p_ge is not None:
                        oof_p[p_ge] += va_probs[loc_i]
                        oof_pw[p_ge] += va_pw[loc_i]
                        oof_mu[p_ge] += va_mu[loc_i]
                        oof_cnt[p_ge] += 1

            oof_cnt_safe = np.maximum(oof_cnt, 1)
            oof_p /= oof_cnt_safe[:, None]
            oof_pw /= oof_cnt_safe
            oof_mu /= oof_cnt_safe
            stats = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=oof_p,
                p_worth=oof_pw,
                mu_gain=oof_mu,
                n_trials=min(200, n_trials),
                seed=seed,
                use_overrides=True,
                target_eval_n=target_eval_n,
            )
            cand_key = (float(stats["mean_298"]), -float(stats["logloss_cal"]))
            if cand_key > best_key:
                best_key = cand_key
                best_C = float(cand_C)

        _LOGGER.info("emb_ordinal_logreg_ridge tuned C=%.2f on repeat-0 (mean_298=%.4f)", best_C, best_key[0])

        l1_va_idx, l1_va_p, l1_va_pw, l1_va_mu = [], [], [], []
        l1_te_p, l1_te_pw, l1_te_mu = [], [], []
        l2_va_idx, l2_va_p, l2_va_pw, l2_va_mu = [], [], [], []
        in_dim = 0

        for fold_k, sp in enumerate(splits_l1):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float64)
            X_tr, X_va, X_te = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=True)
            in_dim = X_tr.shape[1]
            va_probs, va_pw, va_mu, te_probs, te_pw, te_mu = _fit_predict_emb_logreg_ridge_fold(
                X_tr, y_all[tr_idx], w_tr, X_va, X_te, C=best_C, ridge_alphas=ridge_alphas, seed=seed + fold_k
            )
            l1_va_idx.append(va_idx)
            l1_va_p.append(va_probs)
            l1_va_pw.append(va_pw)
            l1_va_mu.append(va_mu)
            l1_te_p.append(te_probs)
            l1_te_pw.append(te_pw)
            l1_te_mu.append(te_mu)

        for fold_k, sp in enumerate(splits_l2):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float64)
            X_tr, X_va, _ = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=False)
            va_probs, va_pw, va_mu, _, _, _ = _fit_predict_emb_logreg_ridge_fold(
                X_tr, y_all[tr_idx], w_tr, X_va, None, C=best_C, ridge_alphas=ridge_alphas, seed=seed + 500 + fold_k
            )
            l2_va_idx.append(va_idx)
            l2_va_p.append(va_probs)
            l2_va_pw.append(va_pw)
            l2_va_mu.append(va_mu)

    return save_all_oof_test_eval_helper(
        name="emb_ordinal_logreg_ridge",
        family="embedding_learners",
        formulation="ordinal_4thresh_logreg_plus_multialpha_ridge",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_p,
        l1_val_p_worth=l1_va_pw,
        l1_val_mu_gain=l1_va_mu,
        l1_test_p_worth=l1_te_pw,
        l1_test_mu_gain=l1_te_mu,
        l2_val_p_worth=l2_va_pw,
        l2_val_mu_gain=l2_va_mu,
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "in_dim": int(in_dim),
            "logreg_C": float(best_C),
            "logreg_C_grid": list(c_grid),
            "ridge_alphas": list(ridge_alphas),
        },
        out_dir=save_dir,
    )


def run_emb_rbf_svm_ordinal(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    ctx: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Tune RBF-SVC C on repeat-0 and train `emb_rbf_svm_ordinal` with fold-internal Platt scaling."""
    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()
    s4 = _load_s4_paths(eff_cfg)
    save_dir = Path(out_dir) if out_dir is not None else s4["models_s4_dir"]

    seed = int(getattr(eff_cfg, "seed", 42))
    id_thresh = int(getattr(eff_cfg, "id_threshold", 713))
    n_trials = int(getattr(eff_cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(eff_cfg, "target_eval_n", 298))
    w_lt713 = float(s4["w_lt713"])
    dup_weight = float(s4["dup_weight"])
    inner_val_frac = float(s4["inner_val_frac"])

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )
    if ctx is None:
        ctx = _resolve_embedding_context(eff_cfg, active_profile, cache_l1)

    train_df = ctx["train_df"]
    y_all = ctx["y_all"]
    ids_all = ctx["ids_all"]
    ge713_mask = ids_all >= id_thresh
    ge_indices = np.flatnonzero(ge713_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    ids_ge = ids_all[ge_indices]
    y_ge = y_all[ge_indices]
    fzm_ge = (
        train_df["is_non_paper_header"].to_numpy()[ge_indices] == 1
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ge_indices), dtype=bool)
    )

    splits_l1 = list(cache_l1["splits"])
    splits_l2 = list(cache_l2["splits"])
    rep0_splits = [sp for sp in splits_l1 if int(getattr(sp, "repeat_idx", 0)) == 0]
    c_grid = (1.5, 2.5)

    best_C = c_grid[0]
    best_key = (-1.0, float("inf"))

    with resource_monitor("family2:emb_rbf_svm_ordinal", logger=_LOGGER) as st:
        rep0_data = []
        for fold_k, sp in enumerate(rep0_splits):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float32)
            X_tr, X_va, _ = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=False)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, w_tr, y_all, ids_all, id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + fold_k
            )
            rep0_data.append((tr_idx, va_idx, sub_tr_pos, sub_va_pos, sub_tr_w, X_tr, X_va))

        for cand_C in c_grid:
            oof_p = np.zeros((len(ge_indices), 5), dtype=np.float64)
            oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)
            for fold_k, (tr_idx, va_idx, sub_tr_pos, sub_va_pos, sub_tr_w, X_tr, X_va) in enumerate(rep0_data):
                va_probs, _ = _fit_predict_emb_rbf_svm_fold(
                    X_tr, y_all[tr_idx], sub_tr_pos, sub_va_pos, sub_tr_w, X_va, None,
                    C=cand_C, seed=seed + fold_k * 10,
                )
                for loc_i, g_i in enumerate(va_idx):
                    p_ge = pos_in_ge.get(int(g_i))
                    if p_ge is not None:
                        oof_p[p_ge] += va_probs[loc_i]
                        oof_cnt[p_ge] += 1
            oof_p /= np.maximum(oof_cnt, 1)[:, None]
            stats = evaluate_model_predictions(
                ids_ge=ids_ge,
                y_ge=y_ge,
                force_zero_ge=fzm_ge,
                probs=oof_p,
                n_trials=min(200, n_trials),
                seed=seed,
                use_overrides=False,
                target_eval_n=target_eval_n,
            )
            cand_key = (float(stats["mean_298"]), -float(stats["logloss_cal"]))
            if cand_key > best_key:
                best_key = cand_key
                best_C = float(cand_C)

        _LOGGER.info("emb_rbf_svm_ordinal tuned C=%.2f on repeat-0 (mean_298=%.4f)", best_C, best_key[0])

        l1_va_idx, l1_va_p, l1_te_p = [], [], []
        l2_va_idx, l2_va_p = [], []
        in_dim = 0

        for fold_k, sp in enumerate(splits_l1):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float32)
            X_tr, X_va, X_te = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=True)
            in_dim = X_tr.shape[1]
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, w_tr, y_all, ids_all, id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + fold_k
            )
            va_probs, te_probs = _fit_predict_emb_rbf_svm_fold(
                X_tr, y_all[tr_idx], sub_tr_pos, sub_va_pos, sub_tr_w, X_va, X_te,
                C=best_C, seed=seed + fold_k * 10,
            )
            l1_va_idx.append(va_idx)
            l1_va_p.append(va_probs)
            l1_te_p.append(te_probs)

        for fold_k, sp in enumerate(splits_l2):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float32)
            X_tr, X_va, _ = _build_fold_embedding_matrices(ctx, tr_idx, va_idx, include_test=False)
            sub_tr_pos, sub_va_pos, sub_tr_w = inner_train_val_split(
                tr_idx, w_tr, y_all, ids_all, id_threshold=id_thresh, val_frac=inner_val_frac, seed=seed + 500 + fold_k
            )
            va_probs, _ = _fit_predict_emb_rbf_svm_fold(
                X_tr, y_all[tr_idx], sub_tr_pos, sub_va_pos, sub_tr_w, X_va, None,
                C=best_C, seed=seed + 500 + fold_k * 10,
            )
            l2_va_idx.append(va_idx)
            l2_va_p.append(va_probs)

    return save_all_oof_test_eval_helper(
        name="emb_rbf_svm_ordinal",
        family="embedding_learners",
        formulation="ordinal_4thresh_rbf_svc_internal_platt",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_p,
        use_overrides=False,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "in_dim": int(in_dim),
            "kernel": "rbf",
            "gamma": "scale",
            "C": float(best_C),
            "C_grid": list(c_grid),
            "platt_calibration": "fold_internal_sub_va_logreg",
        },
        out_dir=save_dir,
    )


def run_session4_embedding_learners(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
) -> list[ModelResult]:
    """Run all 3 Family 2 embedding learner models (GPU CORAL-MLP first, then LogReg+Ridge and RBF-SVM)."""
    eff_cfg = cfg or load_config("configs/session4.yaml")
    active_profile = profile or detect_hardware_profile()
    s4 = _load_s4_paths(eff_cfg)
    save_dir = Path(out_dir) if out_dir is not None else s4["models_s4_dir"]

    w_lt713 = float(s4["w_lt713"])
    dup_weight = float(s4["dup_weight"])
    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )

    ctx = _resolve_embedding_context(
        eff_cfg,
        active_profile,
        cache_l1,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
    )

    res_mlp = run_emb_coral_mlp(
        eff_cfg, active_profile, cache_l1=cache_l1, cache_l2=cache_l2, ctx=ctx, out_dir=save_dir
    )
    res_lr = run_emb_ordinal_logreg_ridge(
        eff_cfg, active_profile, cache_l1=cache_l1, cache_l2=cache_l2, ctx=ctx, out_dir=save_dir
    )
    res_svm = run_emb_rbf_svm_ordinal(
        eff_cfg, active_profile, cache_l1=cache_l1, cache_l2=cache_l2, ctx=ctx, out_dir=save_dir
    )
    return [res_lr, res_svm, res_mlp]


def _resolve_v3_embedding_context(
    cfg: ProjectConfig,
    s6: dict[str, Any],
    cache_l1: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    doi_train_df: pd.DataFrame | None = None,
    doi_test_df: pd.DataFrame | None = None,
    enrichment_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Load all 6 Session 5 Dual-View caches, compact citation scalars, and venue/subvenue/auth_miss metadata."""
    from src.features.citation_graph import _resolve_enrichment_splits, compute_within_venue_citation_features

    s1_dir = Path(s6["artifacts_dir"])
    id_thresh = int(s6["id_threshold"])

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

    raw_cfg = s6.get("raw", {}) or {}
    root = Path(s6["project_root"])
    emb_rel = raw_cfg.get(
        "embeddings_s5_dir",
        (raw_cfg.get("paths", {}) or {}).get("embeddings_s5_dir", "artifacts/session5/embeddings"),
    )
    emb_dir = Path(str(emb_rel))
    if not emb_dir.is_absolute():
        emb_dir = root / emb_dir

    dv_cfg = dict(s6.get("dual_view_embeddings", {}) or {})
    encoders = list((dv_cfg.get("encoders") or {"specter2": "", "bge_large": "", "e5_large_v2": ""}).keys())
    views = list(dv_cfg.get("views") or ["view_t", "view_f"])

    tr_ids = train_df["id"].to_numpy(dtype=np.int64)
    te_ids = test_df["id"].to_numpy(dtype=np.int64)

    dv_mats: list[tuple[str, np.ndarray, np.ndarray]] = []
    for enc_name in encoders:
        for view in views:
            key = f"{enc_name}__{view}"
            npz_p = emb_dir / f"{key}.npz"
            if not npz_p.exists():
                raise FileNotFoundError(f"Missing Session 5 dual-view embedding cache: {npz_p}")
            with np.load(npz_p, allow_pickle=False) as zf:
                if not (np.array_equal(zf["train_ids"], tr_ids) and np.array_equal(zf["test_ids"], te_ids)):
                    raise ValueError(f"ID alignment mismatch in {npz_p}")
                x_tr = _l2_normalize_rows(zf["X_train"].astype(np.float32))
                x_te = _l2_normalize_rows(zf["X_test"].astype(np.float32))
            dv_mats.append((key, x_tr, x_te))

    # Compact within-venue citation scalars + cit_svd_0..7
    unlabeled_cols = [str(c) for c in cache_l1["unlabeled_cols"]]
    req_cit_cols = [
        "cit_pctl_in_vy",
        "cit_infl_pctl_in_vy",
        "cited_ai_ml_ratio",
        *[f"cit_svd_{j}" for j in range(8)],
    ]
    if all(c in unlabeled_cols for c in req_cit_cols):
        cit_idx = [unlabeled_cols.index(c) for c in req_cit_cols]
        cit_raw_tr = cache_l1["X_unlabeled_tr"][:, cit_idx].astype(np.float32)
        cit_raw_te = cache_l1["X_unlabeled_te"][:, cit_idx].astype(np.float32)
    else:
        if enrichment_df is None:
            enrichment_df = pd.read_parquet(Path(s6["external_enrichment_path"]))
        enr_tr, enr_te = _resolve_enrichment_splits(train_df, test_df, enrichment_df, cfg)
        wv_tr, wv_te = compute_within_venue_citation_features(train_df, test_df, enr_tr, enr_te, cfg=cfg)
        svd_cols = [f"cit_svd_{j}" for j in range(8)]
        svd_idx = [unlabeled_cols.index(c) for c in svd_cols]
        cit_raw_tr = np.hstack(
            [
                wv_tr[["cit_pctl_in_vy", "cit_infl_pctl_in_vy", "cited_ai_ml_ratio"]].to_numpy(dtype=np.float32),
                cache_l1["X_unlabeled_tr"][:, svd_idx].astype(np.float32),
            ]
        )
        cit_raw_te = np.hstack(
            [
                wv_te[["cit_pctl_in_vy", "cit_infl_pctl_in_vy", "cited_ai_ml_ratio"]].to_numpy(dtype=np.float32),
                cache_l1["X_unlabeled_te"][:, svd_idx].astype(np.float32),
            ]
        )

    cat_tr_df = pd.DataFrame(
        {
            "venue": train_df["venue"].fillna("unknown").astype(str).str.strip().str.lower(),
            "sub_venue": doi_train_df["sub_venue"].fillna("unknown").astype(str).str.strip(),
            "auth_miss": train_df["is_author_missing"].fillna(0).astype(int).astype(str),
        }
    )
    cat_te_df = pd.DataFrame(
        {
            "venue": test_df["venue"].fillna("unknown").astype(str).str.strip().str.lower(),
            "sub_venue": doi_test_df["sub_venue"].fillna("unknown").astype(str).str.strip(),
            "auth_miss": test_df["is_author_missing"].fillna(0).astype(int).astype(str),
        }
    )

    emb_cfg = dict(s6.get("models_s6", {}).get("emb_v3", {}) or {})
    cit_scale = float(emb_cfg.get("cit_scale", 0.35))

    return {
        "train_df": train_df,
        "test_df": test_df,
        "dv_mats": dv_mats,
        "cit_raw_tr": cit_raw_tr,
        "cit_raw_te": cit_raw_te,
        "cit_scale": cit_scale,
        "cat_tr_df": cat_tr_df,
        "cat_te_df": cat_te_df,
        "y_all": train_df["Label"].to_numpy(dtype=np.int64),
        "ids_all": train_df["id"].to_numpy(dtype=np.int64),
    }


def _build_v3_fold_embedding_matrices(
    ctx: dict[str, Any],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    w_tr: np.ndarray,
    *,
    include_test: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Build strictly leak-free fold matrices with fold-weighted centering across all 6 Dual-View embeddings."""
    from sklearn.preprocessing import StandardScaler
    from src.features.scientific_embeddings import fold_weighted_center_embeddings

    tr_parts: list[np.ndarray] = []
    va_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []

    for _key, emb_tr_all, emb_te_all in ctx["dv_mats"]:
        eval_arrs = [emb_tr_all[va_idx], emb_te_all] if include_test else [emb_tr_all[va_idx]]
        x_tr_c, ev_c, _ = fold_weighted_center_embeddings(
            x_fit=emb_tr_all[tr_idx],
            fit_weights=w_tr,
            eval_arrays=eval_arrs,
            center=True,
        )
        tr_parts.append(x_tr_c)
        va_parts.append(ev_c[0])
        if include_test:
            te_parts.append(ev_c[1])

    # Compact citation scalars standardized strictly on tr_idx, L2-normalized, scaled by cit_scale
    cit_scaler = StandardScaler()
    cit_tr_s = _l2_normalize_rows(cit_scaler.fit_transform(ctx["cit_raw_tr"][tr_idx]).astype(np.float32)) * np.float32(
        ctx["cit_scale"]
    )
    cit_va_s = _l2_normalize_rows(cit_scaler.transform(ctx["cit_raw_tr"][va_idx]).astype(np.float32)) * np.float32(
        ctx["cit_scale"]
    )
    tr_parts.append(cit_tr_s)
    va_parts.append(cit_va_s)
    if include_test:
        cit_te_s = _l2_normalize_rows(cit_scaler.transform(ctx["cit_raw_te"]).astype(np.float32)) * np.float32(
            ctx["cit_scale"]
        )
        te_parts.append(cit_te_s)

    # Venue / sub_venue / auth_miss one-hot fit strictly on tr_idx
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe_tr = _l2_normalize_rows(ohe.fit_transform(ctx["cat_tr_df"].iloc[tr_idx])) * np.float32(0.50)
    ohe_va = _l2_normalize_rows(ohe.transform(ctx["cat_tr_df"].iloc[va_idx])) * np.float32(0.50)
    tr_parts.append(ohe_tr)
    va_parts.append(ohe_va)
    if include_test:
        ohe_te = _l2_normalize_rows(ohe.transform(ctx["cat_te_df"])) * np.float32(0.50)
        te_parts.append(ohe_te)

    X_tr = np.hstack(tr_parts).astype(np.float32)
    X_va = np.hstack(va_parts).astype(np.float32)
    X_te = np.hstack(te_parts).astype(np.float32) if include_test else None
    return X_tr, X_va, X_te


def _fit_predict_v3_logreg_ridge_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray | None,
    *,
    C: float,
    ridge_alphas: tuple[float, ...],
    ridge_blend_w: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Fit 4-threshold Ordinal LogReg + Ridge ordinal/gain blend per fold."""
    p_gt_lr_va = np.empty((X_va.shape[0], 4), dtype=np.float64)
    p_gt_lr_te = np.empty((X_te.shape[0], 4), dtype=np.float64) if X_te is not None else None

    p_gt_rg_va = np.zeros((X_va.shape[0], 4), dtype=np.float64)
    p_gt_rg_te = np.zeros((X_te.shape[0], 4), dtype=np.float64) if X_te is not None else None

    mean_alpha = float(np.mean(ridge_alphas))
    for col_idx, th in enumerate((1, 2, 3, 4)):
        y_bin = (y_tr > th).astype(np.int64)
        if np.unique(y_bin).size < 2:
            const = float(np.average(y_bin.astype(np.float64), weights=w_tr))
            p_gt_lr_va[:, col_idx] = const
            p_gt_rg_va[:, col_idx] = const
            if p_gt_lr_te is not None and p_gt_rg_te is not None:
                p_gt_lr_te[:, col_idx] = const
                p_gt_rg_te[:, col_idx] = const
            continue
        clf = LogisticRegression(
            C=float(C),
            max_iter=1000,
            random_state=int(seed) + th,
            solver="lbfgs",
        )
        clf.fit(X_tr, y_bin, sample_weight=w_tr)
        p_gt_lr_va[:, col_idx] = clf.predict_proba(X_va)[:, 1]
        if p_gt_lr_te is not None and X_te is not None:
            p_gt_lr_te[:, col_idx] = clf.predict_proba(X_te)[:, 1]

        reg_b = Ridge(alpha=mean_alpha, random_state=int(seed) + th)
        reg_b.fit(X_tr, y_bin.astype(np.float64), sample_weight=w_tr)
        p_gt_rg_va[:, col_idx] = np.clip(reg_b.predict(X_va), 0.01, 0.99)
        if p_gt_rg_te is not None and X_te is not None:
            p_gt_rg_te[:, col_idx] = np.clip(reg_b.predict(X_te), 0.01, 0.99)

    probs_lr_va = ordinal_gt_to_probs(p_gt_lr_va)
    probs_rg_va = ordinal_gt_to_probs(p_gt_rg_va)
    va_probs = (1.0 - float(ridge_blend_w)) * probs_lr_va + float(ridge_blend_w) * probs_rg_va
    va_probs = np.clip(va_probs, 1e-6, None)
    va_probs /= np.sum(va_probs, axis=1, keepdims=True)
    va_pw = np.clip(1.0 - va_probs[:, 0], 1e-6, 1.0 - 1e-6)

    g_tr = ((y_tr.astype(np.float64) - 1.0) / 4.0).astype(np.float64)
    va_mu_preds: list[np.ndarray] = []
    te_mu_preds: list[np.ndarray] = []
    for alpha in ridge_alphas:
        reg = Ridge(alpha=float(alpha), random_state=int(seed))
        reg.fit(X_tr, g_tr, sample_weight=w_tr)
        va_mu_preds.append(reg.predict(X_va).astype(np.float64))
        if X_te is not None:
            te_mu_preds.append(reg.predict(X_te).astype(np.float64))

    gains = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    va_mu_ridge = np.clip(np.mean(np.stack(va_mu_preds, axis=0), axis=0), 0.0, 1.0)
    va_mu = np.clip(0.5 * va_mu_ridge + 0.5 * (va_probs @ gains), 0.0, 1.0)

    if p_gt_lr_te is not None and p_gt_rg_te is not None and X_te is not None:
        probs_lr_te = ordinal_gt_to_probs(p_gt_lr_te)
        probs_rg_te = ordinal_gt_to_probs(p_gt_rg_te)
        te_probs = (1.0 - float(ridge_blend_w)) * probs_lr_te + float(ridge_blend_w) * probs_rg_te
        te_probs = np.clip(te_probs, 1e-6, None)
        te_probs /= np.sum(te_probs, axis=1, keepdims=True)
        te_pw = np.clip(1.0 - te_probs[:, 0], 1e-6, 1.0 - 1e-6)
        te_mu_ridge = np.clip(np.mean(np.stack(te_mu_preds, axis=0), axis=0), 0.0, 1.0)
        te_mu = np.clip(0.5 * te_mu_ridge + 0.5 * (te_probs @ gains), 0.0, 1.0)
    else:
        te_probs, te_pw, te_mu = None, None, None

    return va_probs, va_pw, va_mu, te_probs, te_pw, te_mu


def run_session6_dual_view_embedding_learner(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    *,
    config_path: str | Path = "configs/session6.yaml",
    cache_l1: dict[str, Any] | None = None,
    cache_l2: dict[str, Any] | None = None,
    ctx: dict[str, Any] | None = None,
    out_dir: Path | None = None,
) -> ModelResult:
    """Train Session 6 Dual-View Embedding Learner (`emb_v3_dual_view_logreg_ridge`)."""
    from src.features.stage2_stack_features import load_session6_settings

    eff_cfg = cfg or load_config(config_path)
    active_profile = profile or detect_hardware_profile()
    s6 = load_session6_settings(eff_cfg, config_path=config_path)
    save_dir = Path(out_dir) if out_dir is not None else Path(s6["models_s6_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    seed = int(s6["seed"])
    id_thresh = int(s6["id_threshold"])
    n_trials = int(s6["n_sim_trials"])
    target_eval_n = int(s6["target_eval_n"])
    w_lt713 = float(s6["w_lt713"])
    dup_weight = float(s6["dup_weight"])
    set_global_determinism(seed, use_gpu=active_profile.use_gpu)

    if cache_l1 is None:
        cache_l1 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer1"
        )
    if cache_l2 is None:
        cache_l2 = build_or_load_session3_nested_oof_cache(
            eff_cfg, active_profile, w_lt713=w_lt713, dup_weight=dup_weight, layer="layer2"
        )
    if ctx is None:
        ctx = _resolve_v3_embedding_context(eff_cfg, s6, cache_l1)

    emb_cfg = dict(s6.get("models_s6", {}).get("emb_v3", {}) or {})
    c_grid = tuple(float(c) for c in emb_cfg.get("logreg_C_grid", [0.05, 0.15, 0.50]))
    ridge_alphas = tuple(float(a) for a in emb_cfg.get("ridge_alpha_grid", [10.0, 30.0, 100.0]))
    ridge_blend_grid = (0.0, 0.25, 0.40)

    train_df = ctx["train_df"]
    y_all = ctx["y_all"]
    ids_all = ctx["ids_all"]
    ge713_mask = ids_all >= id_thresh
    ge_indices = np.flatnonzero(ge713_mask)
    pos_in_ge = {int(g): i for i, g in enumerate(ge_indices)}
    ids_ge = ids_all[ge_indices]
    y_ge = y_all[ge_indices]
    fzm_ge = (
        train_df["is_non_paper_header"].to_numpy()[ge_indices] == 1
        if "is_non_paper_header" in train_df.columns
        else np.zeros(len(ge_indices), dtype=bool)
    )

    splits_l1 = list(cache_l1["splits"])
    splits_l2 = list(cache_l2["splits"])
    rep0_splits = [sp for sp in splits_l1 if int(getattr(sp, "repeat_idx", 0)) == 0]
    if not rep0_splits:
        rep0_splits = splits_l1[:5]

    best_C = c_grid[0]
    best_rw = 0.25
    best_key = (-1.0, float("inf"))

    with resource_monitor("session6:emb_v3_dual_view_logreg_ridge", logger=_LOGGER) as st:
        rep0_mats = []
        for sp in rep0_splits:
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float64)
            X_tr, X_va, _ = _build_v3_fold_embedding_matrices(ctx, tr_idx, va_idx, w_tr, include_test=False)
            rep0_mats.append((tr_idx, va_idx, w_tr, X_tr, X_va))

        for cand_C in c_grid:
            for cand_rw in ridge_blend_grid:
                oof_p = np.zeros((len(ge_indices), 5), dtype=np.float64)
                oof_pw = np.zeros(len(ge_indices), dtype=np.float64)
                oof_mu = np.zeros(len(ge_indices), dtype=np.float64)
                oof_cnt = np.zeros(len(ge_indices), dtype=np.int64)

                for fold_k, (tr_idx, va_idx, w_tr, X_tr, X_va) in enumerate(rep0_mats):
                    va_probs, va_pw, va_mu, _, _, _ = _fit_predict_v3_logreg_ridge_fold(
                        X_tr,
                        y_all[tr_idx],
                        w_tr,
                        X_va,
                        None,
                        C=cand_C,
                        ridge_alphas=ridge_alphas,
                        ridge_blend_w=cand_rw,
                        seed=seed + fold_k,
                    )
                    for loc_i, g_i in enumerate(va_idx):
                        p_ge = pos_in_ge.get(int(g_i))
                        if p_ge is not None:
                            oof_p[p_ge] += va_probs[loc_i]
                            oof_pw[p_ge] += va_pw[loc_i]
                            oof_mu[p_ge] += va_mu[loc_i]
                            oof_cnt[p_ge] += 1

                cnt_s = np.maximum(oof_cnt, 1)
                stats = evaluate_model_predictions(
                    ids_ge=ids_ge,
                    y_ge=y_ge,
                    force_zero_ge=fzm_ge,
                    probs=oof_p / cnt_s[:, None],
                    p_worth=oof_pw / cnt_s,
                    mu_gain=oof_mu / cnt_s,
                    n_trials=min(200, n_trials),
                    seed=seed,
                    use_overrides=True,
                    target_eval_n=target_eval_n,
                )
                cand_key = (float(stats["mean_298"]), -float(stats["logloss_cal"]))
                if cand_key > best_key:
                    best_key = cand_key
                    best_C = float(cand_C)
                    best_rw = float(cand_rw)

        _LOGGER.info(
            "emb_v3_dual_view_logreg_ridge tuned C=%.2f ridge_blend_w=%.2f on repeat-0 (mean_298=%.4f)",
            best_C,
            best_rw,
            best_key[0],
        )

        l1_va_idx, l1_va_p, l1_va_pw, l1_va_mu = [], [], [], []
        l1_te_p, l1_te_pw, l1_te_mu = [], [], []
        l2_va_idx, l2_va_p, l2_va_pw, l2_va_mu = [], [], [], []
        in_dim = 0

        for fold_k, sp in enumerate(splits_l1):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float64)
            X_tr, X_va, X_te = _build_v3_fold_embedding_matrices(ctx, tr_idx, va_idx, w_tr, include_test=True)
            in_dim = X_tr.shape[1]
            va_probs, va_pw, va_mu, te_probs, te_pw, te_mu = _fit_predict_v3_logreg_ridge_fold(
                X_tr,
                y_all[tr_idx],
                w_tr,
                X_va,
                X_te,
                C=best_C,
                ridge_alphas=ridge_alphas,
                ridge_blend_w=best_rw,
                seed=seed + fold_k,
            )
            l1_va_idx.append(va_idx)
            l1_va_p.append(va_probs)
            l1_va_pw.append(va_pw)
            l1_va_mu.append(va_mu)
            l1_te_p.append(te_probs)
            l1_te_pw.append(te_pw)
            l1_te_mu.append(te_mu)

        for fold_k, sp in enumerate(splits_l2):
            tr_idx = np.asarray(sp.train_idx, dtype=np.int64)
            va_idx = np.asarray(sp.val_idx, dtype=np.int64)
            w_tr = np.asarray(sp.train_weights, dtype=np.float64)
            X_tr, X_va, _ = _build_v3_fold_embedding_matrices(ctx, tr_idx, va_idx, w_tr, include_test=False)
            va_probs, va_pw, va_mu, _, _, _ = _fit_predict_v3_logreg_ridge_fold(
                X_tr,
                y_all[tr_idx],
                w_tr,
                X_va,
                None,
                C=best_C,
                ridge_alphas=ridge_alphas,
                ridge_blend_w=best_rw,
                seed=seed + 500 + fold_k,
            )
            l2_va_idx.append(va_idx)
            l2_va_p.append(va_probs)
            l2_va_pw.append(va_pw)
            l2_va_mu.append(va_mu)

    return save_all_oof_test_eval_helper(
        name="emb_v3_dual_view_logreg_ridge",
        family="embedding_learners_v3",
        formulation="dual_view_6rep_ordinal_logreg_ridge_blend",
        train_df=train_df,
        id_threshold=id_thresh,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_p,
        l1_test_probs=l1_te_p,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_p,
        l1_val_p_worth=l1_va_pw,
        l1_val_mu_gain=l1_va_mu,
        l1_test_p_worth=l1_te_pw,
        l1_test_mu_gain=l1_te_mu,
        l2_val_p_worth=l2_va_pw,
        l2_val_mu_gain=l2_va_mu,
        use_overrides=True,
        n_trials=n_trials,
        seed=seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "in_dim": int(in_dim),
            "logreg_C": float(best_C),
            "logreg_C_grid": list(c_grid),
            "ridge_alphas": list(ridge_alphas),
            "ridge_blend_w": float(best_rw),
            "cit_scale": float(ctx["cit_scale"]),
            "n_dual_view_caches": len(ctx["dv_mats"]),
        },
        out_dir=save_dir,
    )

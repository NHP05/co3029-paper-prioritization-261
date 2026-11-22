"""Family 5: Neural and Kernel models (RBF-SVM Ordinal and CORAL-MLP)."""

from __future__ import annotations

import copy
import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from src.features.nested_oof_cache import get_fold_dense_matrices
from src.models.base import (
    ModelResult,
    inner_train_val_split,
    load_session2_settings,
    ordinal_gt_to_probs,
    save_all_oof_test_eval_helper,
)
from src.utils.hardware_runtime import RuntimeProfile, resource_monitor, set_global_determinism
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)


def _resolve_train_df(cfg: Any, train_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load cleaned training DataFrame from Session 1 cache or raw data."""
    if train_df is not None:
        return train_df
    s1_candidates = [
        Path(getattr(cfg, "artifacts_dir", cfg.project_root / "artifacts" / "session1")),
        cfg.project_root / "artifacts" / "session1",
    ]
    for p in s1_candidates:
        pq = p / "train_clean.parquet"
        if pq.exists():
            return pd.read_parquet(pq)
    raw_tr, _, _ = load_raw_datasets(cfg)
    return clean_dataframe(raw_tr, is_train=True, id_threshold=int(getattr(cfg, "id_threshold", 713)))


def _scale_fold_matrices(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    clip_val: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit RobustScaler + StandardScaler strictly on X_tr, sanitize NaN/Inf, and clip."""
    tr_clean = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    va_clean = np.nan_to_num(np.asarray(X_va, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    te_clean = np.nan_to_num(np.asarray(X_te, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    robust = RobustScaler()
    tr_r = np.nan_to_num(robust.fit_transform(tr_clean), nan=0.0, posinf=0.0, neginf=0.0)
    va_r = np.nan_to_num(robust.transform(va_clean), nan=0.0, posinf=0.0, neginf=0.0)
    te_r = np.nan_to_num(robust.transform(te_clean), nan=0.0, posinf=0.0, neginf=0.0)

    std = StandardScaler()
    tr_s = std.fit_transform(tr_r)
    va_s = std.transform(va_r)
    te_s = std.transform(te_r)

    tr_s = np.clip(np.nan_to_num(tr_s, nan=0.0, posinf=0.0, neginf=0.0), -clip_val, clip_val)
    va_s = np.clip(np.nan_to_num(va_s, nan=0.0, posinf=0.0, neginf=0.0), -clip_val, clip_val)
    te_s = np.clip(np.nan_to_num(te_s, nan=0.0, posinf=0.0, neginf=0.0), -clip_val, clip_val)

    return tr_s.astype(np.float32), va_s.astype(np.float32), te_s.astype(np.float32)


class CoralMLP(nn.Module):
    """Shallow regularized CORAL ordinal MLP with shared weight and 4 threshold biases."""

    def __init__(
        self,
        in_dim: int,
        hidden1: int = 64,
        hidden2: int = 32,
        dropout1: float = 0.4,
        dropout2: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.SiLU(),
            nn.Dropout(dropout1),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.SiLU(),
            nn.Dropout(dropout2),
        )
        self.head = nn.Linear(hidden2, 1, bias=False)
        self.coral_bias = nn.Parameter(torch.zeros(4, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw CORAL cumulative logits of shape (batch, 4) for y > 1..4."""
        z = self.head(self.backbone(x))
        return z + self.coral_bias.unsqueeze(0)


def _predict_rbf_svm_fold(
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va_s: np.ndarray,
    X_te_s: np.ndarray,
    *,
    C: float,
    gamma: str | float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 4 binary RBF-SVC classifiers (y > 1..4) and return 5-class val/test probs."""
    p_gt_va = np.empty((X_va_s.shape[0], 4), dtype=np.float64)
    p_gt_te = np.empty((X_te_s.shape[0], 4), dtype=np.float64)

    for th in (1, 2, 3, 4):
        y_bin = (y_tr > th).astype(np.int64)
        if len(np.unique(y_bin)) < 2:
            const_p = float(y_bin[0]) if len(y_bin) > 0 else 0.5
            p_gt_va[:, th - 1] = const_p
            p_gt_te[:, th - 1] = const_p
            continue

        clf = SVC(
            kernel="rbf",
            C=float(C),
            gamma=gamma,
            probability=True,
            random_state=int(seed) + th,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            clf.fit(X_tr_s, y_bin, sample_weight=w_tr)
        pos_col = int(np.where(clf.classes_ == 1)[0][0])
        p_gt_va[:, th - 1] = clf.predict_proba(X_va_s)[:, pos_col]
        p_gt_te[:, th - 1] = clf.predict_proba(X_te_s)[:, pos_col]

    return ordinal_gt_to_probs(p_gt_va), ordinal_gt_to_probs(p_gt_te)


def _predict_coral_mlp_fold(
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    sub_tr_pos: np.ndarray,
    sub_va_pos: np.ndarray,
    sub_tr_weights: np.ndarray,
    X_va_s: np.ndarray,
    X_te_s: np.ndarray,
    profile: RuntimeProfile,
    *,
    hidden_dims: tuple[int, int],
    dropouts: tuple[float, float],
    lr: float,
    weight_decay: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Train CORAL-MLP with inner-split early stopping and return 5-class val/test probs."""
    set_global_determinism(seed, use_gpu=profile.use_gpu)
    device = torch.device(profile.device)

    X_sub_tr = X_tr_s[sub_tr_pos]
    y_sub_tr = y_tr[sub_tr_pos]
    X_sub_va = X_tr_s[sub_va_pos]
    y_sub_va = y_tr[sub_va_pos]

    thresholds = np.array([1, 2, 3, 4], dtype=np.int64)[None, :]
    Y_bin_tr = (y_sub_tr[:, None] > thresholds).astype(np.float32)
    Y_bin_va = (y_sub_va[:, None] > thresholds).astype(np.float32)

    ds_tr = TensorDataset(
        torch.from_numpy(X_sub_tr),
        torch.from_numpy(Y_bin_tr),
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
    X_va_t = torch.from_numpy(X_va_s).to(device)
    X_te_t = torch.from_numpy(X_te_s).to(device)

    model = CoralMLP(
        in_dim=X_tr_s.shape[1],
        hidden1=int(hidden_dims[0]),
        hidden2=int(hidden_dims[1]),
        dropout1=float(dropouts[0]),
        dropout2=float(dropouts[1]),
    ).to(device)

    # Initialize CORAL threshold biases from inner training fold's empirical log-odds
    w_emp = np.where(np.asarray(sub_tr_weights, dtype=np.float64) > 0.0, sub_tr_weights, 0.0)
    if np.sum(w_emp) <= 0.0:
        w_emp = np.ones(len(Y_bin_tr), dtype=np.float64)
    p_emp = np.clip(np.average(Y_bin_tr, axis=0, weights=w_emp), 0.02, 0.98)
    init_bias = np.log(p_emp / (1.0 - p_emp)).astype(np.float32)
    with torch.no_grad():
        model.coral_bias.copy_(torch.from_numpy(init_bias).to(device))

    # Do not apply L2 weight decay to biases or 1D LayerNorm weights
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
        optimizer,
        T_max=max(1, int(max_epochs)),
    )
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for _epoch in range(int(max_epochs)):
        model.train()
        for xb, yb, wb in loader_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            per_row_bce = bce_none(logits, yb).mean(dim=1)
            w_sum = torch.clamp(wb.sum(), min=1e-8)
            loss = (per_row_bce * wb).sum() / w_sum
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        if len(X_sub_va) > 0:
            model.eval()
            with torch.no_grad():
                val_logits = model(X_sub_va_t)
                val_loss = float(bce_none(val_logits, Y_bin_va_t).mean().item())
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
        p_gt_va = torch.sigmoid(model(X_va_t)).cpu().numpy()
        p_gt_te = torch.sigmoid(model(X_te_t)).cpu().numpy()

    return ordinal_gt_to_probs(p_gt_va), ordinal_gt_to_probs(p_gt_te)


def _run_layer_folds(
    cache: dict[str, Any],
    y_all: np.ndarray,
    ids_all: np.ndarray,
    fold_fn: Any,
    *,
    feature_mask: np.ndarray | list[int] | list[str] | None,
    seed: int,
    needs_inner_val: bool = False,
    id_threshold: int = 713,
    inner_val_frac: float = 0.15,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    """Run fold_fn across all outer folds in nested OOF cache."""
    folds = cache["folds"]
    val_idx_list: list[np.ndarray] = []
    val_probs_list: list[np.ndarray] = []
    test_probs_list: list[np.ndarray] = []
    n_features_used = 0

    for fold_k, fold in enumerate(folds):
        tr_idx = np.asarray(fold["train_idx"], dtype=np.int64)
        va_idx = np.asarray(fold["val_idx"], dtype=np.int64)
        w_tr = np.asarray(fold["train_weights"], dtype=np.float32)

        X_tr, X_va, X_te, feat_names = get_fold_dense_matrices(cache, fold_k, feature_mask=feature_mask)
        n_features_used = len(feat_names)
        X_tr_s, X_va_s, X_te_s = _scale_fold_matrices(X_tr, X_va, X_te)
        y_tr = y_all[tr_idx]

        if needs_inner_val:
            sub_tr_pos, sub_va_pos, sub_tr_weights = inner_train_val_split(
                tr_idx,
                w_tr,
                y_all,
                ids_all,
                id_threshold=id_threshold,
                val_frac=inner_val_frac,
                seed=int(seed) + fold_k,
            )
            va_probs, te_probs = fold_fn(
                X_tr_s,
                y_tr,
                sub_tr_pos,
                sub_va_pos,
                sub_tr_weights,
                X_va_s,
                X_te_s,
                fold_k,
            )
        else:
            va_probs, te_probs = fold_fn(
                X_tr_s,
                y_tr,
                w_tr,
                X_va_s,
                X_te_s,
                fold_k,
            )

        val_idx_list.append(va_idx)
        val_probs_list.append(va_probs)
        test_probs_list.append(te_probs)

    return val_idx_list, val_probs_list, test_probs_list, n_features_used


def run_rbf_svm_ordinal(
    cfg: Any,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    C: float | None = None,
    gamma: str | float | None = None,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "rbf_svm_ordinal",
) -> ModelResult:
    """Train and evaluate 4-threshold RBF-SVM Ordinal across Layer 1 and Layer 2."""
    s2 = load_session2_settings(cfg)
    nk_cfg = dict(s2["models"].get("neural_kernel", {}) or {})
    eff_C = float(nk_cfg.get("svm_C", 1.5) if C is None else C)
    eff_gamma = nk_cfg.get("svm_gamma", "scale") if gamma is None else gamma
    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    save_dir = (out_dir or s2["models_dir"]) if save else None

    df_tr = _resolve_train_df(cfg, train_df)
    y_all = df_tr["Label"].to_numpy(dtype=np.int64)
    ids_all = df_tr["id"].to_numpy(dtype=np.int64)

    with resource_monitor(f"train:{name}", logger=_LOGGER) as st:
        def _fold_fn(X_tr_s, y_tr, w_tr, X_va_s, X_te_s, fold_k):
            return _predict_rbf_svm_fold(
                X_tr_s,
                y_tr,
                w_tr,
                X_va_s,
                X_te_s,
                C=eff_C,
                gamma=eff_gamma,
                seed=eff_seed + fold_k * 10,
            )

        l1_va_idx, l1_va_probs, l1_te_probs, n_feats = _run_layer_folds(
            cache_l1,
            y_all,
            ids_all,
            _fold_fn,
            feature_mask=feature_mask,
            seed=eff_seed,
            needs_inner_val=False,
            id_threshold=id_threshold,
        )
        l2_va_idx, l2_va_probs, _, _ = _run_layer_folds(
            cache_l2,
            y_all,
            ids_all,
            _fold_fn,
            feature_mask=feature_mask,
            seed=eff_seed,
            needs_inner_val=False,
            id_threshold=id_threshold,
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="neural_kernel",
        formulation="4_threshold_ordinal_rbf_svc",
        train_df=df_tr,
        id_threshold=id_threshold,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "kernel": "rbf",
            "C": eff_C,
            "gamma": str(eff_gamma),
            "scaler": "RobustScaler+StandardScaler_clip6",
            "seed": eff_seed,
            "n_features": n_feats,
            "w_lt713": float(cache_l1.get("w_lt713", 0.5)),
            "dup_weight": float(cache_l1.get("dup_weight", 1.0)),
        },
        out_dir=save_dir,
    )


def run_coral_mlp(
    cfg: Any,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    hidden_dims: tuple[int, int] | None = None,
    dropouts: tuple[float, float] | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    batch_size: int | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
    inner_val_frac: float | None = None,
    feature_mask: np.ndarray | list[int] | list[str] | None = None,
    seed: int | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "coral_mlp",
) -> ModelResult:
    """Train and evaluate PyTorch CORAL-MLP across Layer 1 and Layer 2."""
    s2 = load_session2_settings(cfg)
    nk_cfg = dict(s2["models"].get("neural_kernel", {}) or {})
    eff_hidden = hidden_dims or (
        int(nk_cfg.get("mlp_hidden1", 64)),
        int(nk_cfg.get("mlp_hidden2", 32)),
    )
    eff_dropouts = dropouts or (
        float(nk_cfg.get("mlp_dropout1", 0.4)),
        float(nk_cfg.get("mlp_dropout2", 0.3)),
    )
    eff_lr = float(nk_cfg.get("mlp_lr", 1e-3) if lr is None else lr)
    eff_wd = float(nk_cfg.get("mlp_weight_decay", 1e-2) if weight_decay is None else weight_decay)
    eff_bs = int(nk_cfg.get("mlp_batch_size", 64) if batch_size is None else batch_size)
    eff_epochs = int(nk_cfg.get("mlp_max_epochs", 65) if max_epochs is None else max_epochs)
    eff_patience = int(nk_cfg.get("mlp_patience", 12) if patience is None else patience)
    eff_val_frac = float(s2.get("inner_val_frac", 0.15) if inner_val_frac is None else inner_val_frac)

    eff_seed = int(getattr(cfg, "seed", 42) if seed is None else seed)
    id_threshold = int(getattr(cfg, "id_threshold", 713))
    n_trials = int(getattr(cfg, "n_sim_trials", 1000))
    target_eval_n = int(getattr(cfg, "target_eval_n", 298))
    save_dir = (out_dir or s2["models_dir"]) if save else None

    df_tr = _resolve_train_df(cfg, train_df)
    y_all = df_tr["Label"].to_numpy(dtype=np.int64)
    ids_all = df_tr["id"].to_numpy(dtype=np.int64)

    with resource_monitor(f"train:{name}", logger=_LOGGER) as st:
        def _fold_fn(X_tr_s, y_tr, sub_tr_pos, sub_va_pos, sub_tr_weights, X_va_s, X_te_s, fold_k):
            return _predict_coral_mlp_fold(
                X_tr_s,
                y_tr,
                sub_tr_pos,
                sub_va_pos,
                sub_tr_weights,
                X_va_s,
                X_te_s,
                profile,
                hidden_dims=eff_hidden,
                dropouts=eff_dropouts,
                lr=eff_lr,
                weight_decay=eff_wd,
                batch_size=eff_bs,
                max_epochs=eff_epochs,
                patience=eff_patience,
                seed=eff_seed + fold_k * 10,
            )

        l1_va_idx, l1_va_probs, l1_te_probs, n_feats = _run_layer_folds(
            cache_l1,
            y_all,
            ids_all,
            _fold_fn,
            feature_mask=feature_mask,
            seed=eff_seed,
            needs_inner_val=True,
            id_threshold=id_threshold,
            inner_val_frac=eff_val_frac,
        )
        l2_va_idx, l2_va_probs, _, _ = _run_layer_folds(
            cache_l2,
            y_all,
            ids_all,
            _fold_fn,
            feature_mask=feature_mask,
            seed=eff_seed,
            needs_inner_val=True,
            id_threshold=id_threshold,
            inner_val_frac=eff_val_frac,
        )

    return save_all_oof_test_eval_helper(
        name=name,
        family="neural_kernel",
        formulation="coral_ordinal_mlp",
        train_df=df_tr,
        id_threshold=id_threshold,
        l1_val_idx=l1_va_idx,
        l1_val_probs=l1_va_probs,
        l1_test_probs=l1_te_probs,
        l2_val_idx=l2_va_idx,
        l2_val_probs=l2_va_probs,
        n_trials=n_trials,
        seed=eff_seed,
        target_eval_n=target_eval_n,
        wall_seconds=float(st["wall_seconds"]),
        peak_rss_mb=float(st["rss_peak_mb"]),
        params={
            "hidden_dims": list(eff_hidden),
            "dropouts": list(eff_dropouts),
            "lr": eff_lr,
            "weight_decay": eff_wd,
            "batch_size": eff_bs,
            "max_epochs": eff_epochs,
            "patience": eff_patience,
            "inner_val_frac": eff_val_frac,
            "device": profile.device,
            "seed": eff_seed,
            "n_features": n_feats,
            "w_lt713": float(cache_l1.get("w_lt713", 0.5)),
            "dup_weight": float(cache_l1.get("dup_weight", 1.0)),
        },
        out_dir=save_dir,
    )


def train_neural_kernel_models(
    cfg: Any,
    profile: RuntimeProfile,
    cache_l1: dict[str, Any],
    cache_l2: dict[str, Any],
    *,
    train_df: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    seed: int | None = None,
) -> list[ModelResult]:
    """Train both Family 5 models (rbf_svm_ordinal and coral_mlp)."""
    df_tr = _resolve_train_df(cfg, train_df)
    svm_res = run_rbf_svm_ordinal(
        cfg, profile, cache_l1, cache_l2, train_df=df_tr, seed=seed, out_dir=out_dir, save=save
    )
    mlp_res = run_coral_mlp(
        cfg, profile, cache_l1, cache_l2, train_df=df_tr, seed=seed, out_dir=out_dir, save=save
    )
    return [svm_res, mlp_res]

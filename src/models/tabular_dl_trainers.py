"""8-fold tabular deep learning and foundation model trainers: TabM-CORN, TabICLv2, TabPFN-2.5."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from src.models.common import (
    FoldModelResult,
    build_base_trainer_fold_arrays,
    expected_gain_from_cum4,
    extract_meta_bool,
    prepare_fold_matrices,
    probs5_to_cum4,
    resample_indices_for_domain_weight,
)
from src.models.gbdt_trainers import (
    _align_multiclass_proba,
    _compute_domain_sample_weights,
    _init_bundle_containers,
    _finalize_bundle_results,
    _run_binary_fold_projection,
    _split_internal_es_indices,
)
from src.utils.hardware_runtime import HardwareRuntime
from src.utils.logger import get_logger

logger = get_logger("Method4.TabularDL")


def _unavailable_bundle(
    specs: Sequence[Tuple[str, str, Tuple[int, ...]]],
    n_train: int,
    n_folds: int,
    n_test: int,
    reason: str,
) -> Dict[str, FoldModelResult]:
    """Builds standardized unavailable FoldModelResult placeholders for skipped models."""
    out: Dict[str, FoldModelResult] = {}
    for name, task_type, active_thr in specs:
        out[name] = FoldModelResult(
            model_name=name,
            task_type=task_type,
            oof_cum=np.full((n_train, 4), 0.5, dtype=np.float64),
            test_cum_per_fold=np.full((n_folds, n_test, 4), 0.5, dtype=np.float64),
            oof_raw_score=np.zeros(n_train, dtype=np.float64),
            test_raw_score_per_fold=np.zeros((n_folds, n_test), dtype=np.float64),
            active_thresholds=active_thr,
            available=False,
            notes=reason,
        )
    return out


class TabMOrdinalTrainer:
    """8-fold TabM + rtdl_num_embeddings trainer using exact CORN conditional ordinal loss."""

    def __init__(
        self,
        max_features: int = 64,
        n_bins: int = 32,
        d_embedding: int = 16,
        n_blocks: int = 2,
        d_block: int = 128,
        k_heads: int = 16,
        dropout: float = 0.2,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 128,
        epochs: int = 40,
        patience: int = 8,
        random_state: int = 42,
        cpu_only: bool = False,
    ) -> None:
        self.max_features = int(max_features)
        self.n_bins = int(n_bins)
        self.d_embedding = int(d_embedding)
        self.n_blocks = int(n_blocks)
        self.d_block = int(d_block)
        self.k_heads = int(k_heads)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.random_state = int(random_state)
        self.cpu_only = bool(cpu_only)

    @staticmethod
    def _corn_loss(logits: Any, y: Any, weights: Any) -> Any:
        """Exact CORN conditional BCE loss averaged over ensemble heads and active pairs.

        logits shape: (B, k, 4) for conditional tasks c in {2, 3, 4, 5}.
        Condition for task index c_idx (threshold c = c_idx + 2) is y >= c - 1.
        Target is 1[y >= c].
        """
        import torch
        import torch.nn.functional as F

        y_col = y.view(-1, 1, 1)
        thresholds = torch.arange(2, 6, device=y.device, dtype=y.dtype).view(1, 1, 4)
        cond_mask = (y_col >= (thresholds - 1)).to(logits.dtype)  # (B, 1, 4)
        targets = (y_col >= thresholds).to(logits.dtype).expand_as(logits)  # (B, k, 4)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")  # (B, k, 4)
        eff_weight = cond_mask * weights.view(-1, 1, 1).to(logits.dtype)  # (B, 1, 4)
        weighted = bce * eff_weight
        denom = eff_weight.sum() * float(logits.shape[1]) + 1e-8
        return weighted.sum() / denom

    @staticmethod
    def _predict_cum4(model: Any, X_np: np.ndarray, device: Any, amp_dtype: Any) -> np.ndarray:
        """Evaluates TabM and applies CORN chain rule P(y>=c) = prod_{j=2}^c P(y>=j|y>=j-1)."""
        import torch

        model.eval()
        preds = []
        bs = 256
        use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
        with torch.no_grad():
            for start in range(0, len(X_np), bs):
                xb = torch.from_numpy(X_np[start : start + bs]).to(device=device, dtype=torch.float32)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(xb)
                else:
                    logits = model(xb)
                cond_probs = torch.sigmoid(logits.float())  # (b, k, 4)
                cum_probs = torch.cumprod(cond_probs, dim=2)  # exact monotonic chain rule
                mean_cum = cum_probs.mean(dim=1).cpu().numpy()  # (b, 4)
                preds.append(mean_cum)
        out = np.vstack(preds).astype(np.float64)
        return np.clip(out, 1e-6, 1.0 - 1e-6)

    def _build_num_embeddings(self, X_tr: np.ndarray, y_tr: np.ndarray) -> Any:
        """Builds rtdl piecewise-linear or fallback ReLU numerical embeddings strictly on X_tr."""
        import rtdl_num_embeddings as rtdl
        import torch

        n_features = X_tr.shape[1]
        try:
            x_t = torch.from_numpy(X_tr).float()
            y_t = torch.from_numpy((y_tr >= 2).astype(np.int64))
            eff_bins = max(2, min(self.n_bins, max(2, len(X_tr) // 8)))
            bins = rtdl.compute_bins(
                x_t,
                n_bins=eff_bins,
                tree_kwargs={"min_samples_leaf": 8, "random_state": self.random_state},
                y=y_t,
                regression=False,
            )
            return rtdl.PiecewiseLinearEmbeddings(
                bins,
                d_embedding=self.d_embedding,
                activation=False,
                version="B",
            )
        except Exception as exc:
            logger.warning(f"TabM compute_bins fallback to LinearReLUEmbeddings: {exc}")
            return rtdl.LinearReLUEmbeddings(n_features, d_embedding=self.d_embedding)

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        import tabm
        import torch

        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [("tabm_corn", "ordinal_corn", (2, 3, 4, 5))]
        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)

        use_cuda = (not self.cpu_only) and torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        amp_dtype = HardwareRuntime.get_amp_dtype() if use_cuda else torch.float32

        for f_idx, fd in enumerate(fold_datasets):
            seed = self.random_state + int(fd.fold)
            torch.manual_seed(seed)
            np.random.seed(seed)

            X_tr, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold,
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=fd.y_train_fold,
                scale=True,
                max_features=self.max_features,
            )
            # Drop constant columns strictly based on Train_Fold_k variance
            non_const = np.flatnonzero(np.std(X_tr, axis=0) > 1e-6)
            if len(non_const) > 0:
                X_tr = X_tr[:, non_const]
                X_va = X_va[:, non_const]
                X_te = X_te[:, non_const]

            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist).astype(np.float32)

            es_split = _split_internal_es_indices(y_tr, is_target_tr, seed=seed)
            if es_split is not None:
                fit_idx, es_idx = es_split
            else:
                fit_idx = np.arange(len(y_tr))
                es_idx = None

            num_emb = self._build_num_embeddings(X_tr[fit_idx], y_tr[fit_idx])
            model = tabm.TabM.make(
                n_num_features=X_tr.shape[1],
                d_out=4,
                num_embeddings=num_emb,
                n_blocks=self.n_blocks,
                d_block=self.d_block,
                k=self.k_heads,
                dropout=self.dropout,
                arch_type="tabm",
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

            x_fit_t = torch.from_numpy(X_tr[fit_idx]).float()
            y_fit_t = torch.from_numpy(y_tr[fit_idx]).long()
            w_fit_t = torch.from_numpy(sw_tr[fit_idx]).float()

            best_state: Optional[Dict[str, Any]] = None
            best_es_loss = float("inf")
            no_improve = 0
            rng = np.random.default_rng(seed)

            for epoch in range(self.epochs):
                model.train()
                perm = rng.permutation(len(fit_idx))
                for start in range(0, len(fit_idx), self.batch_size):
                    b_idx = perm[start : start + self.batch_size]
                    xb = x_fit_t[b_idx].to(device)
                    yb = y_fit_t[b_idx].to(device)
                    wb = w_fit_t[b_idx].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    if use_cuda and amp_dtype in (torch.float16, torch.bfloat16):
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            logits = model(xb)
                            loss = self._corn_loss(logits, yb, wb)
                    else:
                        logits = model(xb)
                        loss = self._corn_loss(logits, yb, wb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                if es_idx is not None:
                    model.eval()
                    with torch.no_grad():
                        xes = torch.from_numpy(X_tr[es_idx]).to(device=device, dtype=torch.float32)
                        yes = torch.from_numpy(y_tr[es_idx]).to(device=device, dtype=torch.long)
                        wes = torch.ones(len(es_idx), device=device, dtype=torch.float32)
                        es_logits = model(xes)
                        es_loss = float(self._corn_loss(es_logits, yes, wes).item())
                    if es_loss + 1e-5 < best_es_loss:
                        best_es_loss = es_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= self.patience:
                            break

            if best_state is not None:
                model.load_state_dict(best_state)
                model.to(device)

            val_cum = self._predict_cum4(model, X_va, device, amp_dtype)
            test_cum = self._predict_cum4(model, X_te, device, amp_dtype)
            buffers["tabm_corn"]["oof_cum"][v_idx] = val_cum
            buffers["tabm_corn"]["test_cum_per_fold"][f_idx] = test_cum
            buffers["tabm_corn"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_cum)
            buffers["tabm_corn"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_cum)

            del model, optimizer, scheduler, best_state
            HardwareRuntime.reclaim_memory()

        logger.info(f"Completed 8-fold TabM-CORN (w_hist={w_hist:.3f}, device={device.type})")
        return _finalize_bundle_results(buffers)


class TabICLTrainer:
    """8-fold TabICLv2 foundation classifier: binary (y>=2) and multiclass (1..5)."""

    def __init__(
        self,
        n_estimators: int = 8,
        max_features: int = 64,
        checkpoint_version: str = "tabicl-classifier-v2-20260212.ckpt",
        allow_auto_download: Optional[bool] = None,
        random_state: int = 42,
        cpu_only: bool = False,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_features = int(max_features)
        self.checkpoint_version = str(checkpoint_version)
        self.cpu_only = bool(cpu_only)
        if allow_auto_download is None:
            self.allow_auto_download = not self.cpu_only
        else:
            self.allow_auto_download = bool(allow_auto_download)
        self.random_state = int(random_state)

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("tabicl_binary", "binary", (2,)),
            ("tabicl_multiclass", "multiclass", (2, 3, 4, 5)),
        ]
        try:
            from tabicl import TabICLClassifier
        except Exception as exc:
            msg = f"tabicl import unavailable: {exc}"
            logger.warning(msg)
            return _unavailable_bundle(specs, n_train, n_folds, n_test, msg)

        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)
        device = "cpu" if self.cpu_only else None

        for f_idx, fd in enumerate(fold_datasets):
            seed = self.random_state + int(fd.fold)
            X_tr, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold,
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=fd.y_train_fold,
                scale=False,
                max_features=self.max_features,
            )
            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist)
            res_idx = resample_indices_for_domain_weight(is_target_tr, w_hist=w_hist, seed=seed)

            X_fit = X_tr[res_idx]
            y_fit = y_tr[res_idx]

            try:
                bin_clf = TabICLClassifier(
                    n_estimators=self.n_estimators,
                    checkpoint_version=self.checkpoint_version,
                    allow_auto_download=self.allow_auto_download,
                    device=device,
                    random_state=seed,
                )
                bin_clf.fit(X_fit, (y_fit >= 2).astype(np.int64))
                val_c, test_c, val_raw, test_raw = _run_binary_fold_projection(
                    bin_clf.predict_proba(X_tr)[:, 1],
                    bin_clf.predict_proba(X_va)[:, 1],
                    bin_clf.predict_proba(X_te)[:, 1],
                    y_tr,
                    sw_tr,
                )
                buffers["tabicl_binary"]["oof_cum"][v_idx] = val_c
                buffers["tabicl_binary"]["test_cum_per_fold"][f_idx] = test_c
                buffers["tabicl_binary"]["oof_raw_score"][v_idx] = val_raw
                buffers["tabicl_binary"]["test_raw_score_per_fold"][f_idx] = test_raw

                mc_clf = TabICLClassifier(
                    n_estimators=self.n_estimators,
                    checkpoint_version=self.checkpoint_version,
                    allow_auto_download=self.allow_auto_download,
                    device=device,
                    random_state=seed,
                )
                mc_clf.fit(X_fit, np.clip(y_fit - 1, 0, 4))
                classes_ = getattr(mc_clf, "classes_", None)
                val_mc_cum = probs5_to_cum4(_align_multiclass_proba(mc_clf.predict_proba(X_va), classes_))
                test_mc_cum = probs5_to_cum4(_align_multiclass_proba(mc_clf.predict_proba(X_te), classes_))
                buffers["tabicl_multiclass"]["oof_cum"][v_idx] = val_mc_cum
                buffers["tabicl_multiclass"]["test_cum_per_fold"][f_idx] = test_mc_cum
                buffers["tabicl_multiclass"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mc_cum)
                buffers["tabicl_multiclass"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mc_cum)
                del bin_clf, mc_clf
                HardwareRuntime.reclaim_memory()
            except Exception as exc:
                msg = f"TabICLv2 unavailable or checkpoint uncached: {exc}"
                logger.warning(msg)
                HardwareRuntime.reclaim_memory()
                return _unavailable_bundle(specs, n_train, n_folds, n_test, msg)

        logger.info(f"Completed 8-fold TabICLv2 bundle (w_hist={w_hist:.3f})")
        return _finalize_bundle_results(buffers)


def _predict_proba_batched(clf: Any, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    """Evaluates predict_proba in small chunks to prevent GPU/RAM OOM on large feature blocks."""
    n = len(X)
    if n <= batch_size:
        return np.asarray(clf.predict_proba(X), dtype=np.float64)
    parts = [
        np.asarray(clf.predict_proba(X[start : start + batch_size]), dtype=np.float64)
        for start in range(0, n, batch_size)
    ]
    return np.vstack(parts)


class TabPFNTrainer:
    """8-fold TabPFN-2.5 trainer with automatic ModelVersion.V2 ungated & auth fallbacks."""

    def __init__(
        self,
        n_estimators: int = 4,
        max_features: int = 64,
        predict_batch_size: int = 128,
        ignore_pretraining_limits: bool = True,
        allow_v2_fallback: bool = True,
        random_state: int = 42,
        cpu_only: bool = False,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_features = int(max_features)
        self.predict_batch_size = int(predict_batch_size)
        self.ignore_pretraining_limits = bool(ignore_pretraining_limits)
        self.allow_v2_fallback = bool(allow_v2_fallback)
        self.random_state = int(random_state)
        self.cpu_only = bool(cpu_only)

    def _build_classifier(self, TabPFNClassifier: Any, ModelVersion: Any, use_v2: bool, seed: int) -> Any:
        device = "cpu" if self.cpu_only else "auto"
        kw = {
            "n_estimators": self.n_estimators,
            "device": device,
            "ignore_pretraining_limits": self.ignore_pretraining_limits,
            "random_state": seed,
            "show_progress_bar": False,
        }
        if use_v2:
            return TabPFNClassifier.create_default_for_version(ModelVersion.V2, **kw)
        return TabPFNClassifier(**kw)

    def fit_predict_folds(
        self,
        fold_datasets: Sequence[Any],
        w_hist: float = 0.5,
    ) -> Dict[str, FoldModelResult]:
        n_train, _, _, _, _, _ = build_base_trainer_fold_arrays(fold_datasets)
        n_folds = len(fold_datasets)
        n_test = len(fold_datasets[0].test_ids)
        specs = [
            ("tabpfn_binary", "binary", (2,)),
            ("tabpfn_multiclass", "multiclass", (2, 3, 4, 5)),
        ]
        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
            from tabpfn.errors import (
                TabPFNError,
                TabPFNHuggingFaceGatedRepoError,
                TabPFNLicenseError,
            )
        except Exception as exc:
            msg = f"tabpfn import unavailable: {exc}"
            logger.warning(msg)
            return _unavailable_bundle(specs, n_train, n_folds, n_test, msg)

        buffers = _init_bundle_containers(specs, n_train, n_folds, n_test)
        use_v2 = False
        HardwareRuntime.reclaim_memory()

        for f_idx, fd in enumerate(fold_datasets):
            seed = self.random_state + int(fd.fold)
            fm_tr = extract_meta_bool(fd.train_meta, "is_frontmatter", "is_frontmatter_collision")
            keep = ~fm_tr if int(np.sum(~fm_tr)) >= 20 else np.ones(len(fm_tr), dtype=bool)

            X_tr_clean, X_va, X_te = prepare_fold_matrices(
                fd.X_train_fold[keep],
                fd.X_val_fold,
                fd.X_test_fold_k,
                y_train=np.asarray(fd.y_train_fold, dtype=np.int64)[keep],
                scale=False,
                max_features=self.max_features,
            )
            y_tr = np.asarray(fd.y_train_fold, dtype=np.int64)[keep]
            v_idx = np.asarray(fd.val_idx, dtype=np.int64)
            is_target_tr = extract_meta_bool(fd.train_meta, "is_target_domain")[keep]
            sw_tr = _compute_domain_sample_weights(is_target_tr, w_hist)
            res_idx = resample_indices_for_domain_weight(is_target_tr, w_hist=w_hist, seed=seed)

            X_fit = X_tr_clean[res_idx]
            y_fit = y_tr[res_idx]
            bs = self.predict_batch_size

            # Fit binary + multiclass with automatic v2.5 -> V2 ungated fallback once
            for attempt in range(2):
                try:
                    bin_clf = self._build_classifier(TabPFNClassifier, ModelVersion, use_v2, seed)
                    bin_clf.fit(X_fit, (y_fit >= 2).astype(np.int64))
                    val_c, test_c, val_raw, test_raw = _run_binary_fold_projection(
                        _predict_proba_batched(bin_clf, X_tr_clean, bs)[:, 1],
                        _predict_proba_batched(bin_clf, X_va, bs)[:, 1],
                        _predict_proba_batched(bin_clf, X_te, bs)[:, 1],
                        y_tr,
                        sw_tr,
                    )
                    buffers["tabpfn_binary"]["oof_cum"][v_idx] = val_c
                    buffers["tabpfn_binary"]["test_cum_per_fold"][f_idx] = test_c
                    buffers["tabpfn_binary"]["oof_raw_score"][v_idx] = val_raw
                    buffers["tabpfn_binary"]["test_raw_score_per_fold"][f_idx] = test_raw
                    del bin_clf
                    HardwareRuntime.reclaim_memory()

                    mc_clf = self._build_classifier(TabPFNClassifier, ModelVersion, use_v2, seed)
                    mc_clf.fit(X_fit, np.clip(y_fit - 1, 0, 4))
                    classes_ = getattr(mc_clf, "classes_", None)
                    val_mc_cum = probs5_to_cum4(_align_multiclass_proba(_predict_proba_batched(mc_clf, X_va, bs), classes_))
                    test_mc_cum = probs5_to_cum4(_align_multiclass_proba(_predict_proba_batched(mc_clf, X_te, bs), classes_))
                    buffers["tabpfn_multiclass"]["oof_cum"][v_idx] = val_mc_cum
                    buffers["tabpfn_multiclass"]["test_cum_per_fold"][f_idx] = test_mc_cum
                    buffers["tabpfn_multiclass"]["oof_raw_score"][v_idx] = expected_gain_from_cum4(val_mc_cum)
                    buffers["tabpfn_multiclass"]["test_raw_score_per_fold"][f_idx] = expected_gain_from_cum4(test_mc_cum)
                    del mc_clf
                    HardwareRuntime.reclaim_memory()
                    break
                except (TabPFNLicenseError, TabPFNHuggingFaceGatedRepoError, TabPFNError, OSError, RuntimeError) as exc:
                    if not use_v2 and self.allow_v2_fallback and attempt == 0:
                        logger.info(
                            "TabPFN-2.5 gated/unauthenticated; falling back to ungated ModelVersion.V2."
                        )
                        use_v2 = True
                        HardwareRuntime.reclaim_memory()
                        continue
                    msg = f"TabPFN skipped gracefully (auth/weights unavailable): {exc}"
                    logger.warning(msg)
                    HardwareRuntime.reclaim_memory()
                    return _unavailable_bundle(specs, n_train, n_folds, n_test, msg)

        ver = "V2-fallback" if use_v2 else "2.5"
        logger.info(f"Completed 8-fold TabPFN ({ver}) bundle (w_hist={w_hist:.3f})")
        return _finalize_bundle_results(buffers)

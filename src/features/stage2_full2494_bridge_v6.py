"""Session 11 WP2: Clean Stage-2 Bridge v6 (<= 210 cols, 0 encoders < 0.785 AUC, Full-2494 L1 + Author-GroupKFold L2)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from src.features.pure_tabular_v5 import _load_pure_tabular_v5_npz
from src.features.stage2_full2494_bridge import _normalize_layer_name
from src.optimization.cv_splitter import build_layer1_splits, build_layer2_author_group_splits
from src.utils.config import ProjectConfig, load_config, resolve_project_root
from src.utils.hardware_runtime import RuntimeProfile, detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids, clean_dataframe, load_raw_datasets

_LOGGER = logging.getLogger(__name__)

_FORBIDDEN_WEAK_PREFIXES: tuple[str, ...] = ("s2_enc_", "enc_", "ft_")


def load_stage2_v6_settings(
    cfg: ProjectConfig | None = None,
    config_path: str | Path | None = "configs/session11.yaml",
) -> dict[str, Any]:
    """Load Session 11 YAML settings and `stage2_v6` / `models_s11` parameters without hardcoding."""
    root = cfg.project_root if cfg is not None else resolve_project_root()
    if config_path is None:
        yaml_path = root / "configs" / "session11.yaml"
    else:
        p = Path(config_path)
        yaml_path = p if p.is_absolute() else (root / p)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Session 11 config YAML not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {yaml_path}, got {type(raw)}")

    paths_cfg = dict(raw.get("paths", {}) or {})
    cv_cfg = dict(raw.get("cv", {}) or {})
    s2_v6_cfg = dict(raw.get("stage2_v6", {}) or {})
    if not s2_v6_cfg:
        raise KeyError(f"Missing 'stage2_v6' section in {yaml_path}")

    def _res(key: str, default: str) -> Path:
        val = raw.get(key, paths_cfg.get(key, default))
        p = Path(str(val))
        return p if p.is_absolute() else (root / p)

    return {
        "raw": raw,
        "yaml_path": yaml_path,
        "project_root": root,
        "seed": int(raw.get("seed", cv_cfg.get("seed", 42))),
        "id_threshold": int(raw.get("id_threshold", cv_cfg.get("id_threshold", 713))),
        "n_splits": int(s2_v6_cfg.get("n_splits", cv_cfg.get("n_splits", 5))),
        "w_lt713": float(s2_v6_cfg.get("w_lt713", raw.get("w_lt713", cv_cfg.get("w_lt713", 0.75)))),
        "dup_weight": float(s2_v6_cfg.get("dup_weight", raw.get("dup_weight", cv_cfg.get("dup_weight", 0.5)))),
        "inner_val_frac": float(raw.get("inner_val_frac", cv_cfg.get("inner_val_frac", 0.15))),
        "n_sim_trials": int(cv_cfg.get("n_sim_trials", raw.get("n_sim_trials", 1000))),
        "target_eval_n": int(cv_cfg.get("target_eval_n", raw.get("target_eval_n", 298))),
        "artifacts_dir": _res("artifacts_dir", "artifacts/session1"),
        "artifacts_s3_dir": _res("artifacts_s3_dir", "artifacts/session3"),
        "artifacts_s10_dir": _res("artifacts_s10_dir", "artifacts/session10"),
        "artifacts_s11_dir": _res("artifacts_s11_dir", "artifacts/session11"),
        "models_s5_dir": _res("models_s5_dir", "artifacts/session5/models"),
        "models_s7_dir": _res("models_s7_dir", "artifacts/session7/models"),
        "models_s8_dir": _res("models_s8_dir", "artifacts/session8/models"),
        "models_s9_dir": _res("models_s9_dir", "artifacts/session9/models"),
        "models_s10_dir": _res("models_s10_dir", "artifacts/session10/models"),
        "models_s11_dir": _res("models_s11_dir", "artifacts/session11/models"),
        "stage2_v6": s2_v6_cfg,
        "models_s11": dict(raw.get("models_s11", {}) or {}),
        "optimization_s11": dict(raw.get("optimization_s11", {}) or {}),
    }


def _discover_clean_encoders(
    preferred_encoders: Sequence[str],
    search_dirs: Sequence[Path],
    cross_encoder_set: set[str],
    min_encoder_l1_auc: float,
    min_hard_encoder_auc: float,
    max_primary_encoders: int,
) -> list[dict[str, Any]]:
    """Search model dirs in order and select up to `max_primary_encoders` clean encoders."""
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for enc_name in preferred_encoders:
        if len(selected) >= int(max_primary_encoders):
            break
        enc_str = str(enc_name)
        found_dir: Path | None = None
        for d in search_dirs:
            npz_p = Path(d) / f"{enc_str}.npz"
            json_p = Path(d) / f"{enc_str}.json"
            if npz_p.exists() and json_p.exists():
                found_dir = Path(d)
                break
        if found_dir is None:
            skipped.append({"name": enc_str, "reason": "missing_artifact"})
            continue

        meta = json.loads((found_dir / f"{enc_str}.json").read_text(encoding="utf-8"))
        l1_auc = float(meta.get("metrics_l1", {}).get("binary_auc", 0.0))
        l2_auc = float(meta.get("metrics_l2", {}).get("binary_auc", 0.0))
        if l1_auc < float(min_encoder_l1_auc) or l1_auc < float(min_hard_encoder_auc):
            skipped.append(
                {
                    "name": enc_str,
                    "l1_auc": l1_auc,
                    "reason": f"below_auc_floor({min_encoder_l1_auc:.3f}/{min_hard_encoder_auc:.3f})",
                }
            )
            continue

        family_tag = (
            "cross_encoder"
            if (enc_str in cross_encoder_set or "_ce_" in enc_str.lower() or "cross_encoder" in enc_str.lower())
            else "bi_encoder"
        )
        selected.append(
            {
                "name": enc_str,
                "npz_path": found_dir / f"{enc_str}.npz",
                "json_path": found_dir / f"{enc_str}.json",
                "l1_binary_auc": l1_auc,
                "l2_binary_auc": l2_auc,
                "encoder_family": family_tag,
            }
        )

    if not selected:
        raise RuntimeError(
            f"No encoders passed selection (min_l1_auc={min_encoder_l1_auc}, hard={min_hard_encoder_auc}). "
            f"Skipped={skipped}"
        )

    weak = [s for s in selected if float(s["l1_binary_auc"]) < float(min_hard_encoder_auc)]
    if weak:
        raise AssertionError(
            f"Hard AUC violation: {len(weak)} selected encoders have L1 binary_auc < {min_hard_encoder_auc}: {weak}"
        )

    return selected


def _build_block_a_v6_arrays(
    selected_encoders: Sequence[dict[str, Any]],
    layer: str,
    block_a_max_cols: int,
) -> dict[str, Any]:
    """Assemble <= 48 Clean Block A features + equal-weighted consensus baseline."""
    norm_layer = _normalize_layer_name(layer)
    use_all2494 = norm_layer == "layer1"
    enc_data: dict[str, dict[str, np.ndarray]] = {}
    n_oof: int | None = None
    n_test: int | None = None

    for item in selected_encoders:
        enc_name = str(item["name"])
        npz_path = Path(item["npz_path"])
        with np.load(npz_path, allow_pickle=False) as zf:
            if use_all2494:
                oof_logits = zf["oof_logits_all2494_l1"].astype(np.float64)
                oof_probs = zf["oof_probs_all2494_l1"].astype(np.float64)
                oof_p_worth = zf["oof_p_worth_all2494_l1"].astype(np.float64)
                oof_mu_gain = zf["oof_mu_gain_all2494_l1"].astype(np.float64)
            else:
                oof_logits = zf["oof_logits_l2"].astype(np.float64)
                oof_probs = zf["oof_probs_l2"].astype(np.float64)
                oof_p_worth = zf["oof_p_worth_l2"].astype(np.float64)
                oof_mu_gain = zf["oof_mu_gain_l2"].astype(np.float64)

            test_logits = zf["test_logits_l1"].astype(np.float64)
            test_probs = zf["test_probs_l1"].astype(np.float64)
            test_p_worth = zf["test_p_worth_l1"].astype(np.float64)
            test_mu_gain = zf["test_mu_gain_l1"].astype(np.float64)

        if n_oof is None:
            n_oof = int(oof_probs.shape[0])
            n_test = int(test_probs.shape[0])
        elif oof_probs.shape[0] != n_oof or test_probs.shape[0] != n_test:
            raise ValueError(f"Shape mismatch in {npz_path}: oof={oof_probs.shape}, test={test_probs.shape}")

        enc_data[enc_name] = {
            "oof_logits": oof_logits - np.mean(oof_logits, axis=1, keepdims=True),
            "oof_probs": oof_probs,
            "oof_p_worth": oof_p_worth,
            "oof_mu_gain": oof_mu_gain,
            "test_logits": test_logits - np.mean(test_logits, axis=1, keepdims=True),
            "test_probs": test_probs,
            "test_p_worth": test_p_worth,
            "test_mu_gain": test_mu_gain,
        }

    assert n_oof is not None and n_test is not None
    ce_names = [str(item["name"]) for item in selected_encoders if item["encoder_family"] == "cross_encoder"]
    bi_names = [str(item["name"]) for item in selected_encoders if item["encoder_family"] != "cross_encoder"]

    def _assemble_split(split_prefix: str) -> tuple[np.ndarray, list[str]]:
        cols: list[str] = []
        mats: list[np.ndarray] = []
        mu_by_name: dict[str, np.ndarray] = {}
        lpw_by_name: dict[str, np.ndarray] = {}
        ent_list: list[np.ndarray] = []

        for item in selected_encoders:
            enc_name = str(item["name"])
            d = enc_data[enc_name]
            logits = d[f"{split_prefix}_logits"]
            probs = np.clip(d[f"{split_prefix}_probs"], 1e-12, 1.0)
            probs = probs / np.sum(probs, axis=1, keepdims=True)
            pw = np.clip(d[f"{split_prefix}_p_worth"], 1e-5, 1.0 - 1e-5)
            mu = np.clip(d[f"{split_prefix}_mu_gain"], 0.0, 1.0)
            logit_pw = np.log(pw / (1.0 - pw))
            entropy = -np.sum(probs * np.log(probs), axis=1)

            for c in range(1, 6):
                cols.append(f"s2_enc_{enc_name}_logit_c{c}")
            cols.extend(
                [
                    f"s2_enc_{enc_name}_logit_pworth",
                    f"s2_enc_{enc_name}_mu_gain",
                    f"s2_enc_{enc_name}_entropy",
                ]
            )
            mats.append(np.column_stack([logits, logit_pw, mu, entropy]).astype(np.float32))
            mu_by_name[enc_name] = mu
            lpw_by_name[enc_name] = logit_pw
            ent_list.append(entropy)

        n_rows = n_oof if split_prefix == "oof" else n_test
        mu_all = np.column_stack([mu_by_name[str(it["name"])] for it in selected_encoders])
        ent_all = np.column_stack(ent_list)

        if ce_names and bi_names:
            ce_mu_mean = np.mean(np.column_stack([mu_by_name[n] for n in ce_names]), axis=1)
            bi_mu_mean = np.mean(np.column_stack([mu_by_name[n] for n in bi_names]), axis=1)
            ce_minus_bi_mu = ce_mu_mean - bi_mu_mean
        else:
            ce_minus_bi_mu = np.zeros(n_rows, dtype=np.float64)

        if len(ce_names) >= 2:
            ce_std_pw = np.std(np.column_stack([lpw_by_name[n] for n in ce_names]), axis=1)
        else:
            ce_std_pw = np.zeros(n_rows, dtype=np.float64)

        disagree_cols = [
            "s2_v6_ce_minus_bi_mu",
            "s2_v6_ce_std_pworth",
            "s2_v6_enc_entropy_mean",
            "s2_v6_enc_mu_mean",
            "s2_v6_enc_mu_std",
        ]
        disagree_mat = np.column_stack(
            [
                ce_minus_bi_mu,
                ce_std_pw,
                np.mean(ent_all, axis=1),
                np.mean(mu_all, axis=1),
                np.std(mu_all, axis=1),
            ]
        ).astype(np.float32)

        cols.extend(disagree_cols)
        mats.append(disagree_mat)
        out = np.nan_to_num(np.hstack(mats), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return out, cols

    block_a_oof, block_a_cols = _assemble_split("oof")
    block_a_test, block_a_cols_te = _assemble_split("test")
    assert block_a_cols == block_a_cols_te
    if len(block_a_cols) > int(block_a_max_cols):
        raise ValueError(
            f"Block A v6 columns ({len(block_a_cols)}) exceed block_a_max_cols={block_a_max_cols}."
        )

    def _consensus_base(split_prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_rows = n_oof if split_prefix == "oof" else n_test
        p_sum = np.zeros(n_rows, dtype=np.float64)
        mu_sum = np.zeros(n_rows, dtype=np.float64)
        probs_sum = np.zeros((n_rows, 5), dtype=np.float64)
        w = 1.0 / max(1, len(selected_encoders))
        for item in selected_encoders:
            d = enc_data[str(item["name"])]
            p_sum += w * d[f"{split_prefix}_p_worth"]
            mu_sum += w * d[f"{split_prefix}_mu_gain"]
            probs_sum += w * d[f"{split_prefix}_probs"]
        probs_sum = np.clip(probs_sum, 1e-6, None)
        probs_sum /= np.sum(probs_sum, axis=1, keepdims=True)
        return np.clip(p_sum, 0.0, 1.0), np.clip(mu_sum, 0.0, 1.0), probs_sum

    base_p_oof, base_mu_oof, base_probs_oof = _consensus_base("oof")
    base_p_te, base_mu_te, base_probs_te = _consensus_base("test")

    return {
        "block_a_oof": block_a_oof,
        "block_a_test": block_a_test,
        "block_a_cols": block_a_cols,
        "base_p_oof": base_p_oof,
        "base_mu_oof": base_mu_oof,
        "base_probs_oof": base_probs_oof,
        "base_p_test": base_p_te,
        "base_mu_test": base_mu_te,
        "base_probs_test": base_probs_te,
    }


def _save_stage2_v6_cache_npz(cache: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "layer": np.array([cache["layer"]]),
        "n_folds": np.array([cache["n_folds"]], dtype=np.int64),
        "feature_names": np.array(cache["feature_names"], dtype=str),
        "block_a_cols": np.array(cache["block_a_cols"], dtype=str),
        "block_b_cols": np.array(cache["block_b_cols"], dtype=str),
        "block_c_cols": np.array(cache["block_c_cols"], dtype=str),
        "block_a_mask": np.asarray(cache["block_a_mask"], dtype=bool),
        "block_b_mask": np.asarray(cache["block_b_mask"], dtype=bool),
        "block_c_mask": np.asarray(cache["block_c_mask"], dtype=bool),
        "residual_feature_names": np.array(cache["residual_feature_names"], dtype=str),
        "residual_col_indices": np.asarray(cache["residual_col_indices"], dtype=np.int64),
        "selected_encoders": np.array(cache["selected_encoders"], dtype=str),
        "selected_encoder_aucs": np.asarray(cache["selected_encoder_aucs"], dtype=np.float64),
        "selected_encoder_l2_aucs": np.asarray(cache["selected_encoder_l2_aucs"], dtype=np.float64),
        "selected_encoder_families": np.array(cache["selected_encoder_families"], dtype=str),
        "cat_feature_names": np.array(cache["cat_feature_names"], dtype=str),
        "text_feature_names": np.array(cache["text_feature_names"], dtype=str),
        "cat_tr": np.asarray(cache["cat_tr"], dtype=str),
        "cat_te": np.asarray(cache["cat_te"], dtype=str),
        "text_tr": np.asarray(cache["text_tr"], dtype=str),
        "text_te": np.asarray(cache["text_te"], dtype=str),
        "global_to_ge": np.asarray(cache["global_to_ge"], dtype=np.int64),
        "base_p_ge": np.asarray(cache["base_p_ge"], dtype=np.float64),
        "base_mu_ge": np.asarray(cache["base_mu_ge"], dtype=np.float64),
        "base_probs_ge": np.asarray(cache["base_probs_ge"], dtype=np.float64),
        "base_p_te": np.asarray(cache["base_p_te"], dtype=np.float64),
        "base_mu_te": np.asarray(cache["base_mu_te"], dtype=np.float64),
        "base_probs_te": np.asarray(cache["base_probs_te"], dtype=np.float64),
    }
    if cache.get("base_probs_all2494") is not None:
        payload["base_p_all2494"] = np.asarray(cache["base_p_all2494"], dtype=np.float64)
        payload["base_mu_all2494"] = np.asarray(cache["base_mu_all2494"], dtype=np.float64)
        payload["base_probs_all2494"] = np.asarray(cache["base_probs_all2494"], dtype=np.float64)

    for k, fold in enumerate(cache["folds"]):
        payload[f"train_idx_{k}"] = np.asarray(fold["train_idx"], dtype=np.int64)
        payload[f"val_idx_{k}"] = np.asarray(fold["val_idx"], dtype=np.int64)
        payload[f"train_weights_{k}"] = np.asarray(fold["train_weights"], dtype=np.float32)
        payload[f"full_train_pos_{k}"] = np.asarray(fold["full_train_pos"], dtype=np.int64)
        payload[f"X_tr_{k}"] = np.asarray(fold["X_tr"], dtype=np.float32)
        payload[f"X_va_{k}"] = np.asarray(fold["X_va"], dtype=np.float32)
        payload[f"X_te_{k}"] = np.asarray(fold["X_te"], dtype=np.float32)
    np.savez_compressed(path, **payload)


def _load_stage2_v6_cache_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as zf:
        layer = str(zf["layer"][0])
        n_folds = int(zf["n_folds"][0])
        feature_names = [str(c) for c in zf["feature_names"].tolist()]
        block_a_cols = [str(c) for c in zf["block_a_cols"].tolist()]
        block_b_cols = [str(c) for c in zf["block_b_cols"].tolist()]
        block_c_cols = [str(c) for c in zf["block_c_cols"].tolist()]
        block_a_mask = zf["block_a_mask"].astype(bool)
        block_b_mask = zf["block_b_mask"].astype(bool)
        block_c_mask = zf["block_c_mask"].astype(bool)
        residual_feature_names = [str(c) for c in zf["residual_feature_names"].tolist()]
        residual_col_indices = zf["residual_col_indices"].astype(np.int64)
        selected_encoders = [str(c) for c in zf["selected_encoders"].tolist()]
        selected_encoder_aucs = zf["selected_encoder_aucs"].astype(np.float64)
        selected_encoder_l2_aucs = zf["selected_encoder_l2_aucs"].astype(np.float64)
        selected_encoder_families = [str(c) for c in zf["selected_encoder_families"].tolist()]
        cat_feature_names = [str(c) for c in zf["cat_feature_names"].tolist()]
        text_feature_names = [str(c) for c in zf["text_feature_names"].tolist()]
        cat_tr = zf["cat_tr"].astype(str)
        cat_te = zf["cat_te"].astype(str)
        text_tr = zf["text_tr"].astype(str)
        text_te = zf["text_te"].astype(str)
        global_to_ge = zf["global_to_ge"].astype(np.int64)
        base_p_ge = zf["base_p_ge"].astype(np.float64)
        base_mu_ge = zf["base_mu_ge"].astype(np.float64)
        base_probs_ge = zf["base_probs_ge"].astype(np.float64)
        base_p_te = zf["base_p_te"].astype(np.float64)
        base_mu_te = zf["base_mu_te"].astype(np.float64)
        base_probs_te = zf["base_probs_te"].astype(np.float64)
        base_p_all2494 = zf["base_p_all2494"].astype(np.float64) if "base_p_all2494" in zf.files else None
        base_mu_all2494 = zf["base_mu_all2494"].astype(np.float64) if "base_mu_all2494" in zf.files else None
        base_probs_all2494 = (
            zf["base_probs_all2494"].astype(np.float64) if "base_probs_all2494" in zf.files else None
        )

        folds: list[dict[str, Any]] = []
        for k in range(n_folds):
            folds.append(
                {
                    "fold_k": k,
                    "train_idx": zf[f"train_idx_{k}"].astype(np.int64),
                    "val_idx": zf[f"val_idx_{k}"].astype(np.int64),
                    "train_weights": zf[f"train_weights_{k}"].astype(np.float32),
                    "full_train_pos": zf[f"full_train_pos_{k}"].astype(np.int64),
                    "X_tr": zf[f"X_tr_{k}"].astype(np.float32),
                    "X_va": zf[f"X_va_{k}"].astype(np.float32),
                    "X_te": zf[f"X_te_{k}"].astype(np.float32),
                }
            )

    return {
        "layer": layer,
        "n_folds": n_folds,
        "cache_path": str(path),
        "feature_names": feature_names,
        "block_a_cols": block_a_cols,
        "block_b_cols": block_b_cols,
        "block_c_cols": block_c_cols,
        "block_a_mask": block_a_mask,
        "block_b_mask": block_b_mask,
        "block_c_mask": block_c_mask,
        "residual_feature_names": residual_feature_names,
        "residual_col_indices": residual_col_indices,
        "selected_encoders": selected_encoders,
        "selected_encoder_aucs": selected_encoder_aucs,
        "selected_encoder_l2_aucs": selected_encoder_l2_aucs,
        "selected_encoder_families": selected_encoder_families,
        "cat_feature_names": cat_feature_names,
        "text_feature_names": text_feature_names,
        "cat_tr": cat_tr,
        "cat_te": cat_te,
        "text_tr": text_tr,
        "text_te": text_te,
        "global_to_ge": global_to_ge,
        "base_p_ge": base_p_ge,
        "base_mu_ge": base_mu_ge,
        "base_probs_ge": base_probs_ge,
        "base_p_te": base_p_te,
        "base_mu_te": base_mu_te,
        "base_probs_te": base_probs_te,
        "base_p_all2494": base_p_all2494,
        "base_mu_all2494": base_mu_all2494,
        "base_probs_all2494": base_probs_all2494,
        "folds": folds,
    }


def get_stage2_v6_fold_data(
    cache: dict[str, Any],
    fold_k: int,
    view: str = "full",
) -> dict[str, Any]:
    """Return fold matrices, indices, weights, and `block_a_mask` for 'full' or 'residual' view."""
    fold = cache["folds"][int(fold_k)]
    if view == "full":
        pos = np.asarray(fold["full_train_pos"], dtype=np.int64)
        return {
            "X_tr": fold["X_tr"][pos],
            "X_va": fold["X_va"],
            "X_te": fold["X_te"],
            "col_names": list(cache["feature_names"]),
            "block_a_mask": np.asarray(cache["block_a_mask"], dtype=bool),
            "train_idx": fold["train_idx"][pos],
            "val_idx": fold["val_idx"],
            "train_weights": fold["train_weights"][pos],
        }
    if view == "residual":
        r_idx = np.asarray(cache["residual_col_indices"], dtype=np.int64)
        return {
            "X_tr": fold["X_tr"][:, r_idx],
            "X_va": fold["X_va"][:, r_idx],
            "X_te": fold["X_te"][:, r_idx],
            "col_names": list(cache["residual_feature_names"]),
            "block_a_mask": np.zeros(len(r_idx), dtype=bool),
            "train_idx": fold["train_idx"],
            "val_idx": fold["val_idx"],
            "train_weights": fold["train_weights"],
        }
    raise ValueError(f"Unsupported Stage-2 v6 view '{view}'; expected 'full' or 'residual'.")


def _write_stage2_v6_audit_json(
    audit_path: Path,
    norm_layer: str,
    selected_encoders: Sequence[dict[str, Any]],
    cache: dict[str, Any],
    s2_v6_cfg: dict[str, Any],
) -> None:
    """Persist inspectable `artifacts/session11/stage2_full2494_v6_audit.json`."""
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            audit = {}
    else:
        audit = {}

    min_hard = float(s2_v6_cfg.get("min_hard_encoder_auc", 0.785))
    aucs = [float(it["l1_binary_auc"]) for it in selected_encoders]
    audit.update(
        {
            "max_total_cols": int(s2_v6_cfg["max_total_cols"]),
            "block_a_max_cols": int(s2_v6_cfg["block_a_max_cols"]),
            "min_encoder_l1_auc": float(s2_v6_cfg["min_encoder_l1_auc"]),
            "min_hard_encoder_auc": min_hard,
            "n_total_cols": len(cache["feature_names"]),
            "n_block_a_cols": len(cache["block_a_cols"]),
            "n_block_b_cols": len(cache["block_b_cols"]),
            "n_block_c_cols": len(cache["block_c_cols"]),
            "n_residual_cols": len(cache["residual_feature_names"]),
            "zero_weak_encoders_lt_0785": bool(all(a >= min_hard for a in aucs)),
            "selected_encoders": [
                {
                    "name": str(it["name"]),
                    "encoder_family": str(it["encoder_family"]),
                    "l1_binary_auc": float(it["l1_binary_auc"]),
                    "l2_binary_auc": float(it["l2_binary_auc"]),
                    "npz_path": str(it["npz_path"]),
                }
                for it in selected_encoders
            ],
            "block_a_cols": list(cache["block_a_cols"]),
            "cat_feature_names": list(cache["cat_feature_names"]),
            "text_feature_names": list(cache["text_feature_names"]),
        }
    )
    layers_dict = dict(audit.get("layers", {}) or {})
    layers_dict[norm_layer] = {
        "cache_path": str(cache["cache_path"]),
        "n_folds": int(cache["n_folds"]),
        "fold_shapes": [
            {
                "fold_k": int(f["fold_k"]),
                "train_rows": int(f["X_tr"].shape[0]),
                "full_train_rows": int(len(f["full_train_pos"])),
                "val_rows": int(f["X_va"].shape[0]),
                "test_rows": int(f["X_te"].shape[0]),
            }
            for f in cache["folds"]
        ],
    }
    audit["layers"] = layers_dict
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")


def build_or_load_stage2_full2494_v6_cache(
    cfg: ProjectConfig | None = None,
    profile: RuntimeProfile | None = None,
    layer: str = "layer1",
    config_path: str | Path = "configs/session11.yaml",
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Build or load Clean Stage-2 Bridge v6 (<= 210 cols, 0 encoders < 0.785 AUC)."""
    norm_layer = _normalize_layer_name(layer)
    suffix = "l1" if norm_layer == "layer1" else "l2"

    active_cfg = cfg if cfg is not None else load_config(config_path)
    _ = profile or detect_hardware_profile()
    s11 = load_stage2_v6_settings(active_cfg, config_path=config_path)
    s2_cfg = dict(s11["stage2_v6"])

    art_s11_dir = Path(s11["artifacts_s11_dir"])
    cache_path = art_s11_dir / f"stage2_full2494_v6_{suffix}.npz"
    if cache_path.exists() and not force_rebuild:
        _LOGGER.info("Loading cached Stage-2 v6 (%s) from %s", norm_layer, cache_path)
        return _load_stage2_v6_cache_npz(cache_path)

    max_total_cols = int(s2_cfg["max_total_cols"])
    block_a_max_cols = int(s2_cfg["block_a_max_cols"])
    min_encoder_l1_auc = float(s2_cfg["min_encoder_l1_auc"])
    min_hard_encoder_auc = float(s2_cfg["min_hard_encoder_auc"])
    max_primary_encoders = int(s2_cfg["max_primary_encoders"])
    preferred_encoders = [str(e) for e in s2_cfg["preferred_encoders"]]
    cat_expected = [str(c) for c in s2_cfg["cat_features"]]
    text_expected = [str(c) for c in s2_cfg["text_features"]]

    seed = int(s11["seed"])
    id_thresh = int(s11["id_threshold"])
    n_splits = int(s11["n_splits"])
    w_lt713 = float(s11["w_lt713"])

    # 1. Discover & assert zero weak (< 0.785 AUC) Block A encoders
    search_dirs = [
        Path(s11["models_s11_dir"]),
        Path(s11["models_s10_dir"]),
        Path(s11["models_s9_dir"]),
        Path(s11["models_s7_dir"]),
        Path(s11["models_s5_dir"]),
    ]
    cross_enc_set = {str(e) for e in s11.get("optimization_s11", {}).get("cross_encoder_models", [])}
    selected_encoders = _discover_clean_encoders(
        preferred_encoders=preferred_encoders,
        search_dirs=search_dirs,
        cross_encoder_set=cross_enc_set,
        min_encoder_l1_auc=min_encoder_l1_auc,
        min_hard_encoder_auc=min_hard_encoder_auc,
        max_primary_encoders=max_primary_encoders,
    )

    # 2. Load raw datasets & verify split parity + 0% dup overlap
    train_raw, _, _ = load_raw_datasets(active_cfg)
    train_df = clean_dataframe(train_raw, is_train=True, id_threshold=id_thresh)
    n_train = len(train_df)
    ids_all = train_df["id"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)

    ge_global_idx = np.flatnonzero(ids_all >= id_thresh).astype(np.int64)
    global_to_ge = np.full(n_train, -1, dtype=np.int64)
    global_to_ge[ge_global_idx] = np.arange(len(ge_global_idx), dtype=np.int64)

    if norm_layer == "layer1":
        raw_splits = build_layer1_splits(
            train_df=train_df,
            n_splits=n_splits,
            n_repeats=1,
            seed=seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )
    else:
        raw_splits = build_layer2_author_group_splits(
            train_df=train_df,
            n_splits=n_splits,
            seed=seed,
            w_lt713=w_lt713,
            id_threshold=id_thresh,
        )

    # 3. Block A Clean v6
    block_a_bundle = _build_block_a_v6_arrays(
        selected_encoders=selected_encoders,
        layer=norm_layer,
        block_a_max_cols=block_a_max_cols,
    )
    block_a_cols = list(block_a_bundle["block_a_cols"])
    if norm_layer == "layer1":
        base_p_ge = block_a_bundle["base_p_oof"][ge_global_idx]
        base_mu_ge = block_a_bundle["base_mu_oof"][ge_global_idx]
        base_probs_ge = block_a_bundle["base_probs_oof"][ge_global_idx]
        base_p_all2494 = block_a_bundle["base_p_oof"]
        base_mu_all2494 = block_a_bundle["base_mu_oof"]
        base_probs_all2494 = block_a_bundle["base_probs_oof"]
    else:
        base_p_ge = block_a_bundle["base_p_oof"]
        base_mu_ge = block_a_bundle["base_mu_oof"]
        base_probs_ge = block_a_bundle["base_probs_oof"]
        base_p_all2494 = None
        base_mu_all2494 = None
        base_probs_all2494 = None

    # 4. Block B + C reused from Pure-Tabular v5 repeat-0 folds 0..4
    v5_path = Path(s11["artifacts_s10_dir"]) / f"pure_tabular_v5_{suffix}.npz"
    if not v5_path.exists():
        raise FileNotFoundError(f"Required Pure-Tabular v5 cache not found: {v5_path}")
    v5_cache = _load_pure_tabular_v5_npz(v5_path)

    v5_features = list(v5_cache["feature_names"])
    bad_v5 = [c for c in v5_features if str(c).startswith(_FORBIDDEN_WEAK_PREFIXES)]
    if bad_v5:
        raise AssertionError(f"Pure-Tabular v5 contains forbidden encoder cols: {bad_v5[:10]}")

    if not np.array_equal(np.asarray(v5_cache["ids_all"], dtype=np.int64), ids_all):
        raise AssertionError("Pure-Tabular v5 ids_all does not match train_df ids_all.")

    v5_cat_names = list(v5_cache["cat_feature_names"])
    v5_text_names = list(v5_cache["text_feature_names"])
    if v5_cat_names != cat_expected:
        raise AssertionError(f"cat_features mismatch: v5={v5_cat_names} vs s11={cat_expected}")
    if v5_text_names != text_expected:
        raise AssertionError(f"text_features mismatch: v5={v5_text_names} vs s11={text_expected}")

    v5_folds_r0 = [f for f in v5_cache["folds"] if int(f["repeat_idx"]) == 0]
    v5_folds_r0.sort(key=lambda d: int(d["fold_idx"]))
    if len(v5_folds_r0) != len(raw_splits):
        raise AssertionError(
            f"Pure-Tabular v5 repeat-0 fold count ({len(v5_folds_r0)}) != raw_splits ({len(raw_splits)})."
        )

    for k, (sp, v5_f) in enumerate(zip(raw_splits, v5_folds_r0)):
        tr_raw_idx = np.asarray(sp.train_idx, dtype=np.int64)
        va_raw_idx = np.asarray(sp.val_idx, dtype=np.int64)
        val_dup_set = set(dup_groups[va_raw_idx].tolist())
        keep_mask = np.array([int(dup_groups[r]) not in val_dup_set for r in tr_raw_idx.tolist()], dtype=bool)
        expected_tr = tr_raw_idx[keep_mask]

        got_tr = np.asarray(v5_f["train_idx"], dtype=np.int64)
        got_va = np.asarray(v5_f["val_idx"], dtype=np.int64)
        if not (np.array_equal(got_tr, expected_tr) and np.array_equal(got_va, va_raw_idx)):
            raise AssertionError(
                f"Pure-Tabular v5 ({norm_layer}) fold {k} train/val alignment mismatch vs raw_splits+dup_strip."
            )
        overlap = set(dup_groups[got_tr].tolist()) & val_dup_set
        if overlap:
            raise AssertionError(f"Fold {k} ({norm_layer}) duplicate-group leakage detected: {overlap}")

    # Select all 58 Deep v3 + 31 Clean Dual-View & CARs + curated S3 core cols trimmed from end if > 210
    v5_b1_cols = list(v5_cache["block1_cols"])
    v5_b2_cols = list(v5_cache["block2_cols"])
    v5_b3_cols = list(v5_cache["block3_cols"])
    dv_cols = [c for c in v5_b3_cols if str(c).startswith("dv_")]
    car_cols = [c for c in v5_b3_cols if not str(c).startswith("dv_")]

    bc_budget = max_total_cols - len(block_a_cols)
    s3_budget = bc_budget - len(v5_b2_cols) - len(v5_b3_cols)
    if s3_budget < 0:
        raise ValueError(
            f"Block A ({len(block_a_cols)}) + Deep v3 ({len(v5_b2_cols)}) + DV+CAR ({len(v5_b3_cols)}) "
            f"exceeds max_total_cols={max_total_cols}."
        )
    s3_kept_cols = v5_b1_cols[:s3_budget] if len(v5_b1_cols) > s3_budget else v5_b1_cols

    v5_col_to_idx = {c: i for i, c in enumerate(v5_features)}
    block_b_cols = v5_b2_cols + dv_cols
    block_c_cols = s3_kept_cols + car_cols
    b_idx = np.array([v5_col_to_idx[c] for c in block_b_cols], dtype=np.int64)
    c_idx = np.array([v5_col_to_idx[c] for c in block_c_cols], dtype=np.int64)

    feature_names = block_a_cols + block_b_cols + block_c_cols
    n_total = len(feature_names)
    if n_total > max_total_cols:
        raise AssertionError(f"Total cols {n_total} exceeds max_total_cols={max_total_cols}.")
    if len(set(feature_names)) != n_total:
        raise AssertionError("Duplicate feature names in Stage-2 v6.")

    n_a = len(block_a_cols)
    n_b = len(block_b_cols)
    block_a_mask = np.zeros(n_total, dtype=bool)
    block_b_mask = np.zeros(n_total, dtype=bool)
    block_c_mask = np.zeros(n_total, dtype=bool)
    block_a_mask[:n_a] = True
    block_b_mask[n_a : n_a + n_b] = True
    block_c_mask[n_a + n_b :] = True
    residual_col_indices = np.flatnonzero(~block_a_mask).astype(np.int64)
    residual_feature_names = [feature_names[int(i)] for i in residual_col_indices]
    if any(str(c).startswith(_FORBIDDEN_WEAK_PREFIXES) or str(c).startswith("s2_v6_") for c in residual_feature_names):
        raise AssertionError("Residual view contains Block A columns.")

    # 5. Assemble 5 folds
    folds_out: list[dict[str, Any]] = []
    for k, v5_f in enumerate(v5_folds_r0):
        tr_idx = np.asarray(v5_f["train_idx"], dtype=np.int64)
        va_idx = np.asarray(v5_f["val_idx"], dtype=np.int64)
        tr_w = np.asarray(v5_f["train_weights"], dtype=np.float32)

        va_ge_local = global_to_ge[va_idx]
        if np.any(va_ge_local < 0):
            raise ValueError(f"Fold {k} val_idx has id < {id_thresh}.")

        if norm_layer == "layer1":
            full_train_pos = np.arange(len(tr_idx), dtype=np.int64)
            x_tr_a = block_a_bundle["block_a_oof"][tr_idx]
            x_va_a = block_a_bundle["block_a_oof"][va_idx]
        else:
            full_train_pos = np.flatnonzero(ids_all[tr_idx] >= id_thresh).astype(np.int64)
            x_tr_a = np.zeros((len(tr_idx), n_a), dtype=np.float32)
            tr_ge_global = tr_idx[full_train_pos]
            tr_ge_local = global_to_ge[tr_ge_global]
            if np.any(tr_ge_local < 0):
                raise ValueError(f"Fold {k} L2 has unmapped ge713 index.")
            x_tr_a[full_train_pos] = block_a_bundle["block_a_oof"][tr_ge_local]
            x_va_a = block_a_bundle["block_a_oof"][va_ge_local]
        x_te_a = block_a_bundle["block_a_test"]

        x_tr_v5 = np.asarray(v5_f["X_tr"], dtype=np.float32)
        x_va_v5 = np.asarray(v5_f["X_va"], dtype=np.float32)
        x_te_v5 = np.asarray(v5_f["X_te"], dtype=np.float32)

        x_tr_b, x_tr_c = x_tr_v5[:, b_idx], x_tr_v5[:, c_idx]
        x_va_b, x_va_c = x_va_v5[:, b_idx], x_va_v5[:, c_idx]
        x_te_b, x_te_c = x_te_v5[:, b_idx], x_te_v5[:, c_idx]

        x_tr = np.nan_to_num(np.hstack([x_tr_a, x_tr_b, x_tr_c]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        x_va = np.nan_to_num(np.hstack([x_va_a, x_va_b, x_va_c]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        x_te = np.nan_to_num(np.hstack([x_te_a, x_te_b, x_te_c]), nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
        if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_va)) and np.all(np.isfinite(x_te))):
            raise AssertionError(f"Non-finite values in Stage-2 v6 ({norm_layer}) fold {k}.")
        assert x_tr.shape[1] == n_total and x_va.shape[1] == n_total and x_te.shape[1] == n_total

        folds_out.append(
            {
                "fold_k": k,
                "train_idx": tr_idx,
                "val_idx": va_idx,
                "train_weights": tr_w,
                "full_train_pos": full_train_pos,
                "X_tr": x_tr,
                "X_va": x_va,
                "X_te": x_te,
            }
        )

    cache: dict[str, Any] = {
        "layer": norm_layer,
        "n_folds": len(folds_out),
        "cache_path": str(cache_path),
        "feature_names": feature_names,
        "block_a_cols": block_a_cols,
        "block_b_cols": block_b_cols,
        "block_c_cols": block_c_cols,
        "block_a_mask": block_a_mask,
        "block_b_mask": block_b_mask,
        "block_c_mask": block_c_mask,
        "residual_feature_names": residual_feature_names,
        "residual_col_indices": residual_col_indices,
        "selected_encoders": [str(it["name"]) for it in selected_encoders],
        "selected_encoder_aucs": np.asarray([float(it["l1_binary_auc"]) for it in selected_encoders], dtype=np.float64),
        "selected_encoder_l2_aucs": np.asarray([float(it["l2_binary_auc"]) for it in selected_encoders], dtype=np.float64),
        "selected_encoder_families": [str(it["encoder_family"]) for it in selected_encoders],
        "cat_feature_names": v5_cat_names,
        "text_feature_names": v5_text_names,
        "cat_tr": v5_cache["cat_tr"],
        "cat_te": v5_cache["cat_te"],
        "text_tr": v5_cache["text_tr"],
        "text_te": v5_cache["text_te"],
        "global_to_ge": global_to_ge,
        "base_p_ge": base_p_ge,
        "base_mu_ge": base_mu_ge,
        "base_probs_ge": base_probs_ge,
        "base_p_te": block_a_bundle["base_p_test"],
        "base_mu_te": block_a_bundle["base_mu_test"],
        "base_probs_te": block_a_bundle["base_probs_test"],
        "base_p_all2494": base_p_all2494,
        "base_mu_all2494": base_mu_all2494,
        "base_probs_all2494": base_probs_all2494,
        "folds": folds_out,
    }
    _save_stage2_v6_cache_npz(cache, cache_path)
    _write_stage2_v6_audit_json(
        audit_path=art_s11_dir / "stage2_full2494_v6_audit.json",
        norm_layer=norm_layer,
        selected_encoders=selected_encoders,
        cache=cache,
        s2_v6_cfg=s2_cfg,
    )
    _LOGGER.info(
        "Built Stage-2 v6 (%s): %d cols (A=%d, B=%d, C=%d), encoders=%s -> %s",
        norm_layer,
        n_total,
        len(block_a_cols),
        len(block_b_cols),
        len(block_c_cols),
        cache["selected_encoders"],
        cache_path,
    )
    return cache


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Session 11 Clean Stage-2 Bridge v6 caches (L1 & L2).")
    parser.add_argument("--config", type=str, default="configs/session11.yaml", help="YAML config path.")
    parser.add_argument("--force-rebuild", action="store_true", help="Rebuild cached .npz files.")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU hardware profile.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    profile = detect_hardware_profile(force_cpu=bool(args.force_cpu))

    for layer_name in ("layer1", "layer2"):
        c = build_or_load_stage2_full2494_v6_cache(
            cfg=cfg,
            profile=profile,
            layer=layer_name,
            config_path=args.config,
            force_rebuild=bool(args.force_rebuild),
        )
        print(
            f"[{layer_name}] cols={len(c['feature_names'])} "
            f"(A={len(c['block_a_cols'])}, B={len(c['block_b_cols'])}, C={len(c['block_c_cols'])}) "
            f"encoders={list(zip(c['selected_encoders'], [round(float(a), 4) for a in c['selected_encoder_aucs']]))} "
            f"fold0_tr={len(c['folds'][0]['train_idx'])} "
            f"fold0_full_tr={len(c['folds'][0]['full_train_pos'])} "
            f"fold0_va={len(c['folds'][0]['val_idx'])} "
            f"path={c['cache_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())

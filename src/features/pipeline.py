"""Session 1 end-to-end feature engineering, caching, and Layer-1/Layer-2 ablation pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

from src.features.coauthor_graph import build_coauthor_graph_features
from src.features.doi_forensics import build_doi_forensic_features
from src.features.itemset_rules import build_oof_car_features
from src.features.oof_text_meta import build_oof_text_meta_features
from src.features.temporal_block import build_temporal_block_features
from src.features.text_mining import build_transductive_text_features
from src.models.baseline_linear import evaluate_oof_feature_set
from src.optimization.cv_splitter import (
    FoldSplit,
    build_layer1_splits,
    build_layer2_author_group_splits,
    build_lt713_internal_splits,
)
from src.optimization.metrics import compute_oracle_ceiling
from src.utils.config import ProjectConfig
from src.utils.hardware_runtime import (
    RuntimeProfile,
    detect_hardware_profile,
    resource_monitor,
    set_global_determinism,
)
from src.utils.io_cleaner import clean_dataframe, load_raw_datasets

_DOI_CAT_COLS = ("doi_prefix", "springer_isbn", "sub_venue")

_PILLAR_LEAKAGE_SCOPES = {
    "doi_forensics": "unlabeled_deterministic_and_transductive_freq",
    "text_mining": "unsupervised_transductive",
    "oof_text_meta": "strict_oof_cv",
    "itemset_rules": "strict_oof_cv",
    "coauthor_graph": "strict_oof_cv_and_unlabeled_topology",
    "temporal_block": "strict_oof_cv_and_unlabeled_block",
}


def _extract_numeric_doi(
    doi_train_df: pd.DataFrame, doi_test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return strictly numeric float32 DOI forensic subframes (excluding string categoricals)."""
    num_cols = [c for c in doi_train_df.columns if c not in _DOI_CAT_COLS]
    tr_num = doi_train_df[num_cols].astype(np.float32).copy()
    te_num = doi_test_df[num_cols].astype(np.float32).copy()
    return tr_num, te_num


def _build_feature_inventory(
    pillar_frames: list[tuple[str, pd.DataFrame]],
    train_df: pd.DataFrame,
    id_threshold: int,
) -> pd.DataFrame:
    """Summarize pillar, dtype, leakage scope, stats, and id>=threshold univariate signal."""
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(id_threshold)
    y_ge = train_df["Label"].to_numpy(dtype=np.int64)[ge_mask]
    y_worth_ge = (y_ge > 1).astype(np.int64)
    has_two_classes = len(np.unique(y_worth_ge)) > 1

    rows: list[dict[str, Any]] = []
    for pillar, df in pillar_frames:
        scope = _PILLAR_LEAKAGE_SCOPES.get(pillar, "unknown")
        for col in df.columns:
            series = df[col]
            non_null_rate = float(series.notna().mean()) if len(series) > 0 else 1.0
            if pd.api.types.is_numeric_dtype(series):
                vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                finite = vals[np.isfinite(vals)]
                tr_mean = float(np.mean(finite)) if len(finite) > 0 else 0.0
                tr_std = float(np.std(finite)) if len(finite) > 0 else 0.0

                x_ge = np.nan_to_num(vals[ge_mask], nan=0.0, posinf=0.0, neginf=0.0)
                if has_two_classes and len(x_ge) > 1 and float(np.std(x_ge)) > 1e-12:
                    raw_auc = float(roc_auc_score(y_worth_ge, x_ge))
                    uni_auc = max(raw_auc, 1.0 - raw_auc)
                    rho_val = spearmanr(y_ge, x_ge).statistic
                    rho = float(rho_val) if np.isfinite(rho_val) else 0.0
                else:
                    uni_auc = 0.5
                    rho = 0.0
            else:
                tr_mean = 0.0
                tr_std = 0.0
                uni_auc = 0.5
                rho = 0.0

            rows.append(
                {
                    "pillar": pillar,
                    "feature_name": str(col),
                    "dtype": str(series.dtype),
                    "leakage_scope": scope,
                    "non_null_rate": round(non_null_rate, 6),
                    "train_mean": round(tr_mean, 6),
                    "train_std": round(tr_std, 6),
                    "univariate_auc_ge713": round(uni_auc, 6),
                    "spearman_rho_ge713": round(rho, 6),
                }
            )
    return pd.DataFrame(rows)


def _assemble_dense_matrix(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate dense float32 frames and verify unique column names and finiteness."""
    combined = pd.concat(frames, axis=1)
    if combined.columns.duplicated().any():
        dups = combined.columns[combined.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate feature columns across pillars: {dups}")
    combined = combined.replace([np.inf, -np.inf], 0.0).fillna(0.0).astype(np.float32)
    return combined


def _hstack_sparse_and_dense(
    x_sparse: sparse.csr_matrix, x_dense: pd.DataFrame
) -> sparse.csr_matrix:
    """Combine L2-normalized sparse text matrix with log1p-compressed, L2-normalized dense block."""
    arr = x_dense.to_numpy(dtype=np.float32)
    compressed = np.sign(arr) * np.log1p(np.abs(arr))
    dense_l2 = normalize(
        sparse.csr_matrix(compressed.astype(np.float32)), norm="l2", axis=1
    ).astype(np.float32)
    return sparse.hstack([x_sparse.astype(np.float32), dense_l2], format="csr", dtype=np.float32)


def _build_oof_pillars_for_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_artifacts: dict[str, Any],
    doi_train_df: pd.DataFrame,
    doi_test_df: pd.DataFrame,
    splits: list[FoldSplit],
    lt713_splits: list[tuple[np.ndarray, np.ndarray]],
    cfg: ProjectConfig,
    stage_prefix: str,
    logger: logging.Logger,
    timings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run the 4 supervised OOF feature builders strictly inside the given CV splits."""
    with resource_monitor(f"{stage_prefix}:oof_text_meta", logger=logger) as st:
        oof_text_tr, oof_text_te = build_oof_text_meta_features(
            train_df=train_df,
            test_df=test_df,
            text_artifacts=text_artifacts,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
            splits=splits,
            lt713_splits=lt713_splits,
            cfg=cfg,
        )
    timings.append(st)

    with resource_monitor(f"{stage_prefix}:itemset_rules", logger=logger) as st:
        car_tr, car_te, car_meta = build_oof_car_features(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
            splits=splits,
            lt713_splits=lt713_splits,
            cfg=cfg,
        )
    timings.append(st)

    with resource_monitor(f"{stage_prefix}:coauthor_graph", logger=logger) as st:
        graph_tr, graph_te, graph_meta = build_coauthor_graph_features(
            train_df=train_df,
            test_df=test_df,
            splits=splits,
            lt713_splits=lt713_splits,
            cfg=cfg,
        )
    timings.append(st)

    with resource_monitor(f"{stage_prefix}:temporal_block", logger=logger) as st:
        temp_tr, temp_te = build_temporal_block_features(
            train_df=train_df,
            test_df=test_df,
            doi_train_df=doi_train_df,
            doi_test_df=doi_test_df,
            text_train_df=text_artifacts["X_train_dense"],
            text_test_df=text_artifacts["X_test_dense"],
            oof_text_train_df=oof_text_tr,
            oof_text_test_df=oof_text_te,
            splits=splits,
            lt713_splits=lt713_splits,
            cfg=cfg,
        )
    timings.append(st)

    return {
        "oof_text_tr": oof_text_tr,
        "oof_text_te": oof_text_te,
        "car_tr": car_tr,
        "car_te": car_te,
        "car_meta": car_meta,
        "graph_tr": graph_tr,
        "graph_te": graph_te,
        "graph_meta": graph_meta,
        "temp_tr": temp_tr,
        "temp_te": temp_te,
    }


def _evaluate_stage_row(
    feature_name: str,
    X_train: Any,
    X_test: Any,
    train_df: pd.DataFrame,
    splits: list[FoldSplit],
    cfg: ProjectConfig,
    logger: logging.Logger,
    timings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate a feature set with SparseOrdinalLinearBaseline and track resources."""
    c_val = (
        float(cfg.baseline_sparse_C)
        if sparse.issparse(X_train)
        else float(cfg.baseline_dense_C)
    )
    with resource_monitor(f"eval:{feature_name}", logger=logger) as st:
        res = evaluate_oof_feature_set(
            X_train=X_train,
            X_test=X_test,
            train_df=train_df,
            splits=splits,
            cfg=cfg,
            feature_name=feature_name,
            C=c_val,
            return_preds=False,
        )
    timings.append(st)
    return res


def _save_clean_parquet(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame to Parquet cleanly (handling list columns via pyarrow)."""
    df.to_parquet(path, index=False)


def run_session1_feature_pipeline(
    cfg: ProjectConfig,
    profile: RuntimeProfile | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Execute the complete Session 1 feature pipeline, ablations, Layer 2 check, and caching."""
    log = logger or logging.getLogger(__name__)
    cfg.ensure_output_dirs()
    active_profile = profile or detect_hardware_profile()
    set_global_determinism(cfg.seed, use_gpu=active_profile.use_gpu)

    timings: list[dict[str, Any]] = []

    # 1. Load & clean raw data
    with resource_monitor("load_and_clean", logger=log) as st:
        train_raw, test_raw, sample_sub_df = load_raw_datasets(cfg)
        train_df = clean_dataframe(train_raw, is_train=True, id_threshold=cfg.id_threshold)
        test_df = clean_dataframe(test_raw, is_train=False, id_threshold=cfg.id_threshold)
    timings.append(st)

    # 2. Construct Layer 1, Layer 2, and lt713 internal CV splits
    with resource_monitor("build_cv_splits", logger=log) as st:
        layer1_splits = build_layer1_splits(
            train_df,
            n_splits=cfg.n_splits,
            n_repeats=cfg.n_repeats,
            seed=cfg.seed,
            w_lt713=cfg.w_lt713,
            id_threshold=cfg.id_threshold,
        )
        layer2_splits = build_layer2_author_group_splits(
            train_df,
            n_splits=cfg.n_splits,
            seed=cfg.seed,
            w_lt713=cfg.w_lt713,
            id_threshold=cfg.id_threshold,
        )
        lt713_splits = build_lt713_internal_splits(
            train_df,
            n_splits=cfg.n_splits,
            seed=cfg.seed,
            id_threshold=cfg.id_threshold,
        )
    timings.append(st)

    # 3. Unlabeled transductive pillars (Pillar 3 DOI forensics + Pillar 1 Text Mining)
    with resource_monitor("pillar3:doi_forensics", logger=log) as st:
        doi_train_df, doi_test_df = build_doi_forensic_features(train_df, test_df, cfg)
        doi_num_tr, doi_num_te = _extract_numeric_doi(doi_train_df, doi_test_df)
    timings.append(st)

    with resource_monitor("pillar1:text_mining", logger=log) as st:
        text_artifacts = build_transductive_text_features(train_df, test_df, cfg)
    timings.append(st)

    # 4. Layer 1 strictly OOF supervised pillars
    l1_oof = _build_oof_pillars_for_splits(
        train_df=train_df,
        test_df=test_df,
        text_artifacts=text_artifacts,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        splits=layer1_splits,
        lt713_splits=lt713_splits,
        cfg=cfg,
        stage_prefix="layer1",
        logger=log,
        timings=timings,
    )

    # 5. Assemble combined dense and sparse+dense matrices
    X_train_dense = _assemble_dense_matrix(
        [
            doi_num_tr,
            text_artifacts["X_train_dense"],
            l1_oof["oof_text_tr"],
            l1_oof["car_tr"],
            l1_oof["graph_tr"],
            l1_oof["temp_tr"],
        ]
    )
    X_test_dense = _assemble_dense_matrix(
        [
            doi_num_te,
            text_artifacts["X_test_dense"],
            l1_oof["oof_text_te"],
            l1_oof["car_te"],
            l1_oof["graph_te"],
            l1_oof["temp_te"],
        ]
    )
    X_train_combined_sparse = _hstack_sparse_and_dense(
        text_artifacts["X_train_sparse"], X_train_dense
    )
    X_test_combined_sparse = _hstack_sparse_and_dense(
        text_artifacts["X_test_sparse"], X_test_dense
    )

    # 6. Feature inventory & manifest
    pillar_frames_train = [
        ("doi_forensics", doi_train_df),
        ("text_mining", text_artifacts["X_train_dense"]),
        ("oof_text_meta", l1_oof["oof_text_tr"]),
        ("itemset_rules", l1_oof["car_tr"]),
        ("coauthor_graph", l1_oof["graph_tr"]),
        ("temporal_block", l1_oof["temp_tr"]),
    ]
    inventory_df = _build_feature_inventory(
        pillar_frames_train,
        train_df=train_df,
        id_threshold=cfg.id_threshold,
    )

    # 7. Layer 1 Cumulative + Standalone Pillar Ablation Study
    cum_02_tr = _assemble_dense_matrix([doi_num_tr, text_artifacts["X_train_dense"]])
    cum_02_te = _assemble_dense_matrix([doi_num_te, text_artifacts["X_test_dense"]])
    cum_03_tr = _assemble_dense_matrix([cum_02_tr, l1_oof["oof_text_tr"]])
    cum_03_te = _assemble_dense_matrix([cum_02_te, l1_oof["oof_text_te"]])
    cum_04_tr = _assemble_dense_matrix([cum_03_tr, l1_oof["car_tr"]])
    cum_04_te = _assemble_dense_matrix([cum_03_te, l1_oof["car_te"]])
    cum_05_tr = _assemble_dense_matrix([cum_04_tr, l1_oof["graph_tr"]])
    cum_05_te = _assemble_dense_matrix([cum_04_te, l1_oof["graph_te"]])

    ablation_candidates: list[tuple[str, Any, Any]] = [
        ("01_pillar3_doi_forensics", doi_num_tr, doi_num_te),
        ("02_cum_plus_text_dense", cum_02_tr, cum_02_te),
        ("03_cum_plus_oof_text_meta", cum_03_tr, cum_03_te),
        ("04_cum_plus_itemset_cars", cum_04_tr, cum_04_te),
        ("05_cum_plus_coauthor_graph", cum_05_tr, cum_05_te),
        ("06_cum_all_pillars_dense", X_train_dense, X_test_dense),
        ("07_standalone_text_sparse", text_artifacts["X_train_sparse"], text_artifacts["X_test_sparse"]),
        ("08_standalone_coauthor_graph", l1_oof["graph_tr"], l1_oof["graph_te"]),
        ("09_standalone_temporal_block", l1_oof["temp_tr"], l1_oof["temp_te"]),
        ("10_all_pillars_dense_plus_sparse", X_train_combined_sparse, X_test_combined_sparse),
    ]
    ablation_rows = [
        _evaluate_stage_row(name, x_tr, x_te, train_df, layer1_splits, cfg, log, timings)
        for name, x_tr, x_te in ablation_candidates
    ]
    ablation_df = pd.DataFrame(ablation_rows)

    # 8. Layer 2 Author-GroupKFold diagnostic evaluation (strictly recomputed OOF per Layer 2 split)
    l2_oof = _build_oof_pillars_for_splits(
        train_df=train_df,
        test_df=test_df,
        text_artifacts=text_artifacts,
        doi_train_df=doi_train_df,
        doi_test_df=doi_test_df,
        splits=layer2_splits,
        lt713_splits=lt713_splits,
        cfg=cfg,
        stage_prefix="layer2",
        logger=log,
        timings=timings,
    )
    X_train_l2_dense = _assemble_dense_matrix(
        [
            doi_num_tr,
            text_artifacts["X_train_dense"],
            l2_oof["oof_text_tr"],
            l2_oof["car_tr"],
            l2_oof["graph_tr"],
            l2_oof["temp_tr"],
        ]
    )
    X_test_l2_dense = _assemble_dense_matrix(
        [
            doi_num_te,
            text_artifacts["X_test_dense"],
            l2_oof["oof_text_te"],
            l2_oof["car_te"],
            l2_oof["graph_te"],
            l2_oof["temp_te"],
        ]
    )
    X_train_l2_combined_sparse = _hstack_sparse_and_dense(
        text_artifacts["X_train_sparse"], X_train_l2_dense
    )
    X_test_l2_combined_sparse = _hstack_sparse_and_dense(
        text_artifacts["X_test_sparse"], X_test_l2_dense
    )

    layer2_rows = [
        _evaluate_stage_row(
            "layer2_all_pillars_dense",
            X_train_l2_dense,
            X_test_l2_dense,
            train_df,
            layer2_splits,
            cfg,
            log,
            timings,
        ),
        _evaluate_stage_row(
            "layer2_all_pillars_dense_plus_sparse",
            X_train_l2_combined_sparse,
            X_test_l2_combined_sparse,
            train_df,
            layer2_splits,
            cfg,
            log,
            timings,
        ),
    ]
    layer2_df = pd.DataFrame(layer2_rows)

    # 9. Oracle ceiling on id >= id_threshold
    ge_df = train_df[train_df["is_ge_713"] == 1]
    with resource_monitor("oracle_ceiling", logger=log) as st:
        oracle_ceiling = compute_oracle_ceiling(
            ids=ge_df["id"].to_numpy(),
            y_true=ge_df["Label"].to_numpy(),
            n_trials=cfg.n_sim_trials,
            seed=cfg.seed,
        )
    timings.append(st)

    # 10. Cache artifacts cleanly to artifacts/session1/
    art_dir = cfg.artifacts_dir
    with resource_monitor("cache_artifacts", logger=log) as st:
        _save_clean_parquet(train_df, art_dir / "train_clean.parquet")
        _save_clean_parquet(test_df, art_dir / "test_clean.parquet")
        _save_clean_parquet(doi_train_df, art_dir / "doi_forensics_train.parquet")
        _save_clean_parquet(doi_test_df, art_dir / "doi_forensics_test.parquet")
        _save_clean_parquet(X_train_dense, art_dir / "X_train_dense.parquet")
        _save_clean_parquet(X_test_dense, art_dir / "X_test_dense.parquet")

        sparse.save_npz(art_dir / "X_train_sparse.npz", text_artifacts["X_train_sparse"])
        sparse.save_npz(art_dir / "X_test_sparse.npz", text_artifacts["X_test_sparse"])
        sparse.save_npz(art_dir / "X_train_combined_sparse.npz", X_train_combined_sparse)
        sparse.save_npz(art_dir / "X_test_combined_sparse.npz", X_test_combined_sparse)

        ablation_df.to_csv(art_dir / "ablation_results.csv", index=False)
        layer2_df.to_csv(art_dir / "layer2_eval_results.csv", index=False)
        inventory_df.to_csv(art_dir / "feature_inventory.csv", index=False)

        feature_manifest = {
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "n_sample_sub": int(len(sample_sub_df)),
            "dense_total_cols": int(X_train_dense.shape[1]),
            "text_sparse_cols": int(text_artifacts["X_train_sparse"].shape[1]),
            "combined_sparse_cols": int(X_train_combined_sparse.shape[1]),
            "pillars": {
                pillar: {
                    "columns": [str(c) for c in df.columns],
                    "n_cols": int(df.shape[1]),
                    "leakage_scope": _PILLAR_LEAKAGE_SCOPES[pillar],
                }
                for pillar, df in pillar_frames_train
            },
        }
        (art_dir / "feature_manifest.json").write_text(
            json.dumps(feature_manifest, indent=2), encoding="utf-8"
        )

        metadata_payload = {
            "text_mining": text_artifacts["metadata"],
            "itemset_rules": l1_oof["car_meta"],
            "coauthor_graph": l1_oof["graph_meta"],
            "layer2_coauthor_graph": l2_oof["graph_meta"],
            "timings": timings,
        }
        (art_dir / "metadata.json").write_text(
            json.dumps(metadata_payload, indent=2, default=str), encoding="utf-8"
        )
    timings.append(st)

    best_l1_row = ablation_df.sort_values("mean_298", ascending=False).iloc[0].to_dict()
    best_l2_row = layer2_df.sort_values("mean_298", ascending=False).iloc[0].to_dict()
    peak_rss_mb = max((float(t.get("rss_peak_mb", 0.0)) for t in timings), default=0.0)
    total_wall_s = round(sum(float(t.get("wall_seconds", 0.0)) for t in timings), 3)

    summary_payload: dict[str, Any] = {
        "session": "session1_features_and_baselines",
        "hardware_profile": active_profile.to_dict(),
        "config": cfg.to_dict(),
        "dataset": {
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "n_train_ge_713": int(train_df["is_ge_713"].sum()),
            "n_train_lt_713": int((train_df["is_ge_713"] == 0).sum()),
            "n_dense_features": int(X_train_dense.shape[1]),
            "n_text_sparse_features": int(text_artifacts["X_train_sparse"].shape[1]),
            "n_combined_sparse_features": int(X_train_combined_sparse.shape[1]),
        },
        "oracle_ceiling": oracle_ceiling,
        "layer1_best": best_l1_row,
        "layer1_all_pillars_dense": ablation_df.loc[
            ablation_df["feature_name"] == "06_cum_all_pillars_dense"
        ].iloc[0].to_dict(),
        "layer1_all_pillars_dense_plus_sparse": ablation_df.loc[
            ablation_df["feature_name"] == "10_all_pillars_dense_plus_sparse"
        ].iloc[0].to_dict(),
        "ablation_table": ablation_df[
            [
                "feature_name",
                "n_features",
                "mean_298",
                "std_298",
                "p10_298",
                "mean_Q",
                "mean_R",
                "mean_kept_pct",
                "binary_auc",
                "spearman_rho",
                "oof_logloss_cal",
                "temperature",
            ]
        ].to_dict(orient="records"),
        "layer2_best": best_l2_row,
        "layer2_results": layer2_rows,
        "resources": {
            "total_wall_seconds": total_wall_s,
            "peak_rss_mb": peak_rss_mb,
        },
        "artifacts": {
            "artifacts_dir": str(art_dir),
            "ablation_results_csv": str(art_dir / "ablation_results.csv"),
            "layer2_eval_results_csv": str(art_dir / "layer2_eval_results.csv"),
            "feature_inventory_csv": str(art_dir / "feature_inventory.csv"),
            "feature_manifest_json": str(art_dir / "feature_manifest.json"),
            "metadata_json": str(art_dir / "metadata.json"),
            "session1_summary_json": str(art_dir / "session1_summary.json"),
        },
    }
    (art_dir / "session1_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )

    return {
        "summary": summary_payload,
        "ablation_df": ablation_df,
        "layer2_df": layer2_df,
        "inventory_df": inventory_df,
        "profile": active_profile,
    }

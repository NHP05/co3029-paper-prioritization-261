"""CPU cache portability tests for --cpu-replay without CUDA."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.numpy import save_file

from src.features import compute_fused_embedding
from src.features.cross_encoder_reranker import (
    PAIR_CACHE_COLUMNS,
    CrossEncoderReranker,
)
from src.features.feature_pipeline import build_all_folds
from src.features.neural_embedder import NeuralEmbedder
from src.inference.submission_generator import SubmissionGenerator
from src.models.method4_unified_trainer import Method4UnifiedTrainer
from src.utils.hardware_runtime import HardwareRuntime


def _make_replay_fixture(tmp_path: Path):
    """Create minimal synthetic frames, .safetensors embeddings, and rerank parquet cache."""
    rng = np.random.default_rng(11)
    n_train, n_test, dim = 40, 10, 16
    venues = ["cav", "lics", "kr", "lpnmr"]

    train_rows = []
    for i in range(n_train):
        pid = 680 + i * 10
        train_rows.append({
            "id": pid,
            "title": f"Verification of Transition Systems Case {i}",
            "venue": venues[i % 4],
            "year": 2020 + (i % 5),
            "authors": f"Author A{i % 5}, Author B{i % 4}",
            "doi": f"10.1007/rep_{i}",
            "Label": int((i % 5) + 1),
            "is_target_domain": pid >= 713,
            "is_frontmatter": False,
            "authors_missing": False,
            "is_verified_publisher_doi": True,
            "is_placeholder_doi": False,
            "cites_within_0y": float(i % 2),
            "cites_within_1y": float(i % 4),
            "cites_within_2y": float(i % 6),
            "cites_0y_censored": False,
            "cites_1y_censored": False,
            "cites_2y_censored": False,
            "citations_missing": False,
            "abstract_missing": False,
            "abstract_or_tldr": f"Abstract discussing formal methods and solver algorithms #{i}.",
            "concepts": "formal_methods solver",
            "reference_count": 15,
            "page_count": 12,
        })
    train_df = pd.DataFrame(train_rows)

    test_rows = []
    for j in range(n_test):
        pid = 5000 + j
        test_rows.append({
            "id": pid,
            "title": f"Automated Reasoning Benchmark {j}",
            "venue": venues[j % 4],
            "year": 2024,
            "authors": f"Author A{j % 5}, Author C{j % 3}",
            "doi": f"10.1007/rep_te_{j}",
            "is_target_domain": True,
            "is_frontmatter": j == 0,
            "authors_missing": False,
            "is_verified_publisher_doi": True,
            "is_placeholder_doi": False,
            "cites_within_0y": 1.0,
            "cites_within_1y": 0.0,
            "cites_within_2y": 0.0,
            "cites_0y_censored": False,
            "cites_1y_censored": True,
            "cites_2y_censored": True,
            "citations_missing": False,
            "abstract_missing": False,
            "abstract_or_tldr": f"Automated reasoning evaluation benchmark #{j}.",
            "concepts": "automated_reasoning",
            "reference_count": 12,
            "page_count": 10,
        })
    test_df = pd.DataFrame(test_rows)

    folds_df = pd.DataFrame({
        "id": train_df["id"].to_numpy(dtype=np.int64),
        "fold": np.arange(n_train, dtype=np.int64) % 4,
        "group_id": np.arange(n_train, dtype=np.int64),
        "is_target_domain": train_df["is_target_domain"].to_numpy(dtype=bool),
        "Label": train_df["Label"].to_numpy(dtype=np.int64),
    })

    tr_emb = rng.normal(size=(n_train, dim)).astype(np.float32)
    tr_emb /= np.linalg.norm(tr_emb, axis=1, keepdims=True) + 1e-12
    te_emb = rng.normal(size=(n_test, dim)).astype(np.float32)
    te_emb /= np.linalg.norm(te_emb, axis=1, keepdims=True) + 1e-12

    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "train_emb": tr_emb,
            "test_emb": te_emb,
            "train_ids": train_df["id"].to_numpy(dtype=np.int64),
            "test_ids": test_df["id"].to_numpy(dtype=np.int64),
        },
        str(emb_dir / "sciembed_149m.safetensors"),
    )

    tr_fused, _ = compute_fused_embedding({"sciembed_149m": tr_emb})
    te_fused, _ = compute_fused_embedding({"sciembed_149m": te_emb})

    reranker = CrossEncoderReranker(cache_dir=tmp_path, top_pos=5, top_neg=5)
    plans, fold_arr, _ = reranker.build_fold_anchor_plans(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        train_fused_emb=tr_fused,
        test_fused_emb=te_fused,
        top_pos=5,
        top_neg=5,
    )
    pair_keys = reranker.deduplicate_pairs(
        plans,
        fold_arr=fold_arr,
        train_ids=train_df["id"].to_numpy(dtype=np.int64),
        test_ids=test_df["id"].to_numpy(dtype=np.int64),
    )
    z_logits = rng.normal(0.0, 1.5, size=len(pair_keys)).astype(np.float32)
    z_probs = (1.0 / (1.0 + np.exp(-z_logits / 5.0))).astype(np.float32)
    q_margins = rng.normal(0.0, 1.5, size=len(pair_keys)).astype(np.float32)
    q_probs = (1.0 / (1.0 + np.exp(-q_margins))).astype(np.float32)

    pair_df = pd.DataFrame({
        "cand_split": [k[0] for k in pair_keys],
        "cand_id": np.array([k[1] for k in pair_keys], dtype=np.int64),
        "anchor_id": np.array([k[2] for k in pair_keys], dtype=np.int64),
        "zerank2_logit": z_logits,
        "zerank2_prob": z_probs,
        "qwen3_margin": q_margins,
        "qwen3_prob": q_probs,
    }, columns=list(PAIR_CACHE_COLUMNS))
    pair_df.to_parquet(tmp_path / "rerank_pair_cache.parquet", index=False)

    return train_df, test_df, folds_df


def test_cpu_replay_fails_fast_when_caches_missing(tmp_path: Path) -> None:
    """--cpu-replay raises FileNotFoundError instead of touching HF Hub or CUDA when caches lack files."""
    train_df = pd.DataFrame([
        {"id": 1, "title": "Paper One", "venue": "cav", "year": 2022, "authors": "A", "doi": "", "Label": 4, "is_frontmatter": False},
        {"id": 2, "title": "Paper Two", "venue": "cav", "year": 2022, "authors": "B", "doi": "", "Label": 1, "is_frontmatter": False},
        {"id": 3, "title": "Paper Three", "venue": "lics", "year": 2023, "authors": "C", "doi": "", "Label": 5, "is_frontmatter": False},
        {"id": 4, "title": "Paper Four", "venue": "lics", "year": 2023, "authors": "D", "doi": "", "Label": 1, "is_frontmatter": False},
    ])
    test_df = pd.DataFrame([{"id": 100, "title": "Test Paper", "venue": "cav", "year": 2023, "authors": "E", "doi": ""}])
    folds_df = pd.DataFrame([
        {"id": 1, "fold": 0, "group_id": 0, "is_target_domain": False, "Label": 4},
        {"id": 2, "fold": 0, "group_id": 1, "is_target_domain": False, "Label": 1},
        {"id": 3, "fold": 1, "group_id": 2, "is_target_domain": True, "Label": 5},
        {"id": 4, "fold": 1, "group_id": 3, "is_target_domain": True, "Label": 1},
    ])

    embedder = NeuralEmbedder(cache_dir=tmp_path, model_keys=["sciembed_149m"])
    with pytest.raises(FileNotFoundError):
        embedder.extract_all(train_df, test_df, cpu_replay=True)

    reranker = CrossEncoderReranker(cache_dir=tmp_path)
    rng = np.random.default_rng(5)
    tr_f = rng.normal(size=(4, 8)).astype(np.float32)
    te_f = rng.normal(size=(1, 8)).astype(np.float32)
    with pytest.raises(FileNotFoundError):
        reranker.compute_all_folds(train_df, test_df, folds_df, tr_f, te_f, cpu_replay=True)


def test_cpu_replay_end_to_end_without_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full cached replay (features -> train -> save -> load -> submission) works cleanly with CUDA disabled."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    profile, device = HardwareRuntime.setup(cpu_only=True)
    assert device.type == "cpu"
    assert "CPU" in profile or "PORTABLE" in profile

    cache_dir = tmp_path / "artifacts"
    train_df, test_df, folds_df = _make_replay_fixture(cache_dir)

    fold_datasets = build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cache_dir=cache_dir,
        cpu_replay=True,
        include_reranker=True,
        model_keys=["sciembed_149m"],
    )
    assert len(fold_datasets) == 4
    assert all(fd.X_train_fold.dtype == np.float32 for fd in fold_datasets)

    # Confirm second call hits the cached .npz features cleanly under cpu_replay=True
    fold_datasets_cached = build_all_folds(
        train_df=train_df,
        test_df=test_df,
        folds_df=folds_df,
        cache_dir=cache_dir,
        cpu_replay=True,
        include_reranker=True,
        model_keys=["sciembed_149m"],
    )
    assert np.array_equal(fold_datasets[0].X_val_fold, fold_datasets_cached[0].X_val_fold)

    cfg = {
        "seed": 42,
        "models": {
            "w_hist": 0.5,
            "lgb_n_estimators": 20,
            "cb_iterations": 20,
            "xgb_n_estimators": 20,
            "tabm_epochs": 2,
            "tabm_k_heads": 4,
            "enable_tabicl": False,
            "enable_tabpfn": False,
        },
        "optimization": {"mbr": {"enabled": True, "n_scenarios": 20, "seed": 42}},
    }
    ckpt_dir = cache_dir / "models"
    trainer = Method4UnifiedTrainer(config=cfg, cpu_replay=True, checkpoint_dir=str(ckpt_dir), random_state=42)
    trainer.fit_cv(fold_datasets, save_artifacts=True)

    reloaded = Method4UnifiedTrainer.load_artifacts(checkpoint_dir=str(ckpt_dir))
    tmpl_csv = tmp_path / "template_Submission.csv"
    pd.DataFrame({"id": test_df["id"].to_numpy(dtype=np.int64), "priority": 0}).to_csv(tmpl_csv, index=False)

    out_csv = tmp_path / "submission_replay.csv"
    gen = SubmissionGenerator(
        sample_submission_path=tmpl_csv,
        output_path=out_csv,
        mbr_scenarios=20,
        use_mbr=True,
        seed=42,
    )
    sub_df = gen.generate(artifacts=reloaded, reoptimize=True, output_path=out_csv)

    assert out_csv.is_file()
    assert len(sub_df) == len(test_df)
    assert list(sub_df.columns) == ["id", "priority"]
    assert float(sub_df.loc[sub_df["id"] == 5000, "priority"].iloc[0]) == 0.0
    assert np.all(np.isfinite(sub_df["priority"].to_numpy(dtype=np.float64)))

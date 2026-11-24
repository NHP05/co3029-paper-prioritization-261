"""Contract tests for Session 7 v3 encoder engine, precision, LLRD, FIFO bank, 2494 splits, and RAG."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import yaml

from src.models.deberta_encoders import (
    MultiTaskPaperRankerModel,
    _ALL2494_ARRAY_KEYS,
    _EXTRA_STAGE2_ARRAY_KEYS,
    build_joint_2494_l1_splits,
    build_llrd_param_groups,
    build_session7_encoder_texts,
    compute_multitask_loss,
    format_natural_authors,
    load_session7_encoder_config,
    load_session7_encoder_extras,
    resolve_encoder_precision,
    retrieve_fold_rag_neighbors,
    train_or_load_session7_single_encoder,
)
from src.optimization.cv_splitter import build_layer1_splits
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile
from src.utils.io_cleaner import build_duplicate_group_ids


class _TinyDummyEncoder(nn.Module):
    """Minimal DeBERTa-like dummy transformer with explicit layer.0..3 and embeddings."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            use_cache=True,
        )
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.embeddings.LayerNorm = nn.LayerNorm(hidden_size)
        self.encoder = nn.Module()
        self.encoder.rel_embeddings = nn.Embedding(8, hidden_size)
        self.encoder.layer = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_size, hidden_size),
                    nn.LayerNorm(hidden_size),
                )
                for _ in range(num_layers)
            ]
        )
        self.pooler_norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        x = self.embeddings.LayerNorm(self.embeddings.word_embeddings(input_ids))
        x = x + self.encoder.rel_embeddings(input_ids % 8)
        for block in self.encoder.layer:
            x = x + torch.tanh(block(x))
        x = self.pooler_norm(x)
        return SimpleNamespace(last_hidden_state=x)


class _TinyModernBertEncoder(nn.Module):
    """Minimal ModernBERT-like dummy transformer with `layers.0..3`, `tok_embeddings`, and `rmsnorm`."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
        )
        self.embeddings = nn.Module()
        self.embeddings.tok_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.embeddings.norm = nn.LayerNorm(hidden_size)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": nn.Linear(hidden_size, hidden_size),
                        "rmsnorm": nn.Linear(hidden_size, hidden_size, bias=False),
                    }
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        x = self.embeddings.norm(self.embeddings.tok_embeddings(input_ids))
        for blk in self.layers:
            x = x + torch.tanh(blk["rmsnorm"](blk["attn"](x)))
        x = self.final_norm(x)
        return SimpleNamespace(last_hidden_state=x)


class _TinyWhitespaceTokenizer:
    """Deterministic zero-network tokenizer for synthetic Session 7 contract tests."""

    sep_token = "[SEP]"

    def __call__(
        self,
        texts: list[str],
        *,
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int = 64,
        return_tensors: str = "pt",
        return_token_type_ids: bool = False,
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, return_tensors, return_token_type_ids
        rows_ids: list[list[int]] = []
        rows_mask: list[list[int]] = []
        for txt in texts:
            toks = [1 + (sum(ord(ch) for ch in w) % 120) for w in str(txt).split()[:max_length]]
            if not toks:
                toks = [1]
            pad_len = max(0, max_length - len(toks))
            rows_ids.append(toks + [0] * pad_len)
            rows_mask.append([1] * len(toks) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(rows_ids, dtype=torch.long),
            "attention_mask": torch.tensor(rows_mask, dtype=torch.long),
        }


def test_session7_yaml_schema_and_zero_hardcoding(tmp_path: Path) -> None:
    """configs/session7.yaml parses cleanly and load_session7_encoder_config reflects overrides."""
    cfg = load_config("configs/session7.yaml")
    s7_cfg = load_session7_encoder_config(cfg=cfg)

    expected_models = {
        "ft_bge_large_v3",
        "ft_deberta_v3_large_v3_fixed",
        "ft_modernbert_large_long",
        "ft_rag_contrastive_bge_v3",
    }
    assert expected_models.issubset(set(s7_cfg["models"].keys()))
    assert s7_cfg["deep_enrichment_v3_path"].name == "deep_scholarly_v3.parquet"
    assert s7_cfg["author_profiles_path"].name == "author_profiles.parquet"
    assert s7_cfg["deep_enrichment_v3_audit_path"].name == "deep_enrichment_v3_audit.json"
    assert s7_cfg["rag_embedding_npz"].name == "bge_large__view_f.npz"
    assert s7_cfg["models_s7_dir"].as_posix().endswith("artifacts/session7/models")

    deb = s7_cfg["models"]["ft_deberta_v3_large_v3_fixed"]
    assert deb["precision_mode"] == "fp32"
    assert deb["use_bf16"] is False
    assert deb["fold0_min_auc"] == pytest.approx(0.78)
    assert deb["fallback_lr_encoder"] == pytest.approx(1.5e-5)

    # Zero-hardcoding override check
    custom_raw = dict(s7_cfg["raw"])
    custom_raw["models_s7_dir"] = "custom/s7_models"
    custom_raw["finetuned_encoders_s7"] = {
        "shared": {
            **s7_cfg["raw"]["finetuned_encoders_s7"]["shared"],
            "pairwise_queue_size": 19,
            "rag_embedding_npz": "custom/rag.npz",
        },
        "models": {
            "custom_v3": {
                "backbone": "custom/v3-tiny",
                "prompt_mode": "compact_v3",
                "max_length": 256,
                "precision_mode": "fp16",
                "use_bf16": False,
                "lr_encoder": 2.2e-5,
                "lr_head": 3.3e-4,
                "llrd_decay": 0.89,
                "batch_size": 4,
                "grad_accum_steps": 1,
                "epochs": 2,
                "grad_checkpointing": False,
                "l1_seeds": [11],
                "l2_seeds": [13],
            }
        },
    }
    custom_yaml = tmp_path / "custom_s7.yaml"
    custom_yaml.write_text(yaml.safe_dump(custom_raw), encoding="utf-8")

    loaded = load_session7_encoder_config(cfg=cfg, config_path=custom_yaml)
    assert loaded["models_s7_dir"] == cfg.project_root / "custom/s7_models"
    assert loaded["rag_embedding_npz"] == cfg.project_root / "custom/rag.npz"
    assert list(loaded["models"].keys()) == ["custom_v3"]
    cm = loaded["models"]["custom_v3"]
    assert cm["pairwise_queue_size"] == 19
    assert cm["precision_mode"] == "fp16"
    assert cm["llrd_decay"] == pytest.approx(0.89)


def test_session7_prompt_builder_title_first_natural_authors_and_rag() -> None:
    """Prompts start with Title:, keep natural author capitalization, and never truncate RAG suffixes."""
    authors_str, miss = format_natural_authors(
        raw_authors=", Torsten Schaub; JANE DOE and Alice Smith, ",
        display_names_json='["Torsten Schaub", "Văn Đức Nguyễn"]',
        recovered_authors_json='["schaub torsten"]',
        is_missing_raw=0,
        max_authors=6,
    )
    assert miss == "no"
    assert "Torsten Schaub" in authors_str
    assert "Jane Doe" in authors_str
    assert "Văn Đức Nguyễn" in authors_str
    assert "schaub torsten" not in authors_str.lower()

    authors_fb, miss_fb = format_natural_authors(
        raw_authors="",
        display_names_json="[]",
        recovered_authors_json='["carol lee"]',
        is_missing_raw=1,
        max_authors=6,
    )
    assert miss_fb == "yes"
    assert authors_fb == "Carol Lee"

    long_abs = " ".join(f"token{i}" for i in range(260))
    train_df = pd.DataFrame(
        {
            "id": [713, 714],
            "venue": ["kr", "cav"],
            "year": [2024, 2023],
            "clean_title": ["Answer Set Grounding", "Bounded Safety Synthesis"],
            "authors": ["Torsten Schaub", ""],
            "is_author_missing": [0, 1],
            "Label": [5, 1],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [9001],
            "venue": ["kr"],
            "year": [2024],
            "clean_title": ["Equivalence in ASP"],
            "authors": ["Văn Đức Nguyễn"],
            "is_author_missing": [0],
        }
    )
    doi_tr = pd.DataFrame({"sub_venue": ["kr_main", "cav_main"]})
    doi_te = pd.DataFrame({"sub_venue": ["kr_main"]})
    enr_tr = pd.DataFrame(
        {
            "cited_by_count": [50, 2],
            "topics_json": ['["knowledge representation", "asp"]', '["verification"]'],
            "recovered_authors_json": ["[]", '["fallback name"]'],
            "abstract": [long_abs, ""],
            "tldr": ["Fast grounding.", ""],
            "openalex_id": ["W1", "W2"],
        }
    )
    enr_te = pd.DataFrame(
        {
            "cited_by_count": [10],
            "topics_json": ['["logic programming"]'],
            "recovered_authors_json": ["[]"],
            "abstract": ["Equivalence checking. Second sentence here. Third sentence excluded."],
            "tldr": [""],
            "openalex_id": ["W3"],
        }
    )
    v3_tr = pd.DataFrame(
        {
            "id": [713, 714],
            "author_display_names_json": ['["Torsten Schaub"]', '["Văn Đức Nguyễn"]'],
            "author_career_topics_summary": ["logic programming, asp", "model checking"],
            "citing_venues_top5": ["IJCAI, KR", "CAV"],
            "cited_venues_top5": ["ICLP, AIJ", "TACAS"],
            "recovered_abstract_v3": ["", "Recovered safety abstract. Second sentence."],
            "oa_intro_snippet": ["Intro snippet text.", "Intro 2."],
        }
    )
    v3_te = pd.DataFrame(
        {
            "id": [9001],
            "author_display_names_json": ['["Văn Đức Nguyễn"]'],
            "author_career_topics_summary": ["automated reasoning"],
            "citing_venues_top5": ["AAAI"],
            "cited_venues_top5": ["KR"],
            "recovered_abstract_v3": [""],
            "oa_intro_snippet": ["Intro test."],
        }
    )

    tr_rich, te_rich = build_session7_encoder_texts(
        train_df, test_df, doi_tr, doi_te, enr_tr, enr_te,
        deep_v3_tr=v3_tr, deep_v3_te=v3_te, prompt_mode="rich_v3",
    )
    for txt in tr_rich + te_rich:
        assert txt.startswith("Title: ")
        assert " | Venue: " in txt
        assert " | Authors: " in txt
        assert "schaub torsten" not in txt.lower()
    assert "Torsten Schaub" in tr_rich[0]
    assert "Văn Đức Nguyễn" in tr_rich[1]
    assert "missing_raw=yes" in tr_rich[1]
    assert "Recovered safety abstract." in tr_rich[1]

    tr_comp, te_comp = build_session7_encoder_texts(
        train_df, test_df, doi_tr, doi_te, enr_tr, enr_te,
        deep_v3_tr=v3_tr, deep_v3_te=v3_te, prompt_mode="compact_v3",
    )
    assert tr_comp[0].startswith("Title: ")
    assert "Third sentence excluded." not in te_comp[0]
    assert "Second sentence here." in te_comp[0]

    rag_tr = [(["Loved Paper Alpha"], ["Skipped Paper Beta"]), (["Loved 2"], ["Skipped 2"])]
    rag_te = [(["Loved Test"], ["Skipped Test"])]
    tr_rag, te_rag = build_session7_encoder_texts(
        train_df, test_df, doi_tr, doi_te, enr_tr, enr_te,
        deep_v3_tr=v3_tr, deep_v3_te=v3_te,
        rag_neighbors_tr=rag_tr, rag_neighbors_te=rag_te,
        prompt_mode="rag_rich_v3", rag_abstract_max_words=180,
    )
    assert tr_rag[0].startswith("Title: ")
    assert "Intro:" not in tr_rag[0]
    assert "token179" in tr_rag[0] and "token180" not in tr_rag[0]
    assert " | Similar Loved Papers (L5): Loved Paper Alpha | Similar Skipped Papers (L1): Skipped Paper Beta" in tr_rag[0]
    assert " | Similar Loved Papers (L5): Loved Test | Similar Skipped Papers (L1): Skipped Test" in te_rag[0]


def test_resolve_encoder_precision_forces_fp32_on_deberta() -> None:
    """DeBERTa backbones must force use_bf16=False and override bf16 to fp32."""
    deb_bf16 = resolve_encoder_precision(
        "microsoft/deberta-v3-large",
        {"use_bf16": True, "precision_mode": "bf16"},
        use_cuda=True,
    )
    assert deb_bf16["use_bf16"] is False
    assert deb_bf16["precision_mode"] == "fp32"
    assert deb_bf16["autocast_enabled"] is False
    assert deb_bf16["use_grad_scaler"] is False

    deb_fp16 = resolve_encoder_precision(
        "microsoft/deberta-v3-large",
        {"use_bf16": True, "precision_mode": "fp16"},
        use_cuda=True,
    )
    assert deb_fp16["use_bf16"] is False
    assert deb_fp16["precision_mode"] == "fp16"
    assert deb_fp16["use_grad_scaler"] is True
    assert deb_fp16["autocast_dtype"] == torch.float16

    bge_bf16 = resolve_encoder_precision(
        "BAAI/bge-large-en-v1.5",
        {"use_bf16": True, "precision_mode": "bf16"},
        use_cuda=True,
    )
    assert bge_bf16["use_bf16"] is True
    assert bge_bf16["precision_mode"] == "bf16"
    assert bge_bf16["autocast_dtype"] == torch.bfloat16


def test_build_llrd_param_groups_deberta_and_modernbert() -> None:
    """LLRD orders LRs monotonically across DeBERTa (`layer.i`) and ModernBERT (`layers.i` + `tok_embeddings`)."""
    for enc_cls in (_TinyDummyEncoder, _TinyModernBertEncoder):
        model = MultiTaskPaperRankerModel(
            encoder=enc_cls(vocab_size=64, hidden_size=16, num_layers=4),
            dropout_ps=(0.1, 0.2),
            grad_checkpointing=False,
        )
        groups = build_llrd_param_groups(
            model,
            lr_encoder=2.0e-5,
            lr_head=2.0e-4,
            llrd_decay=0.90,
            weight_decay=0.02,
        )
        role_lrs: dict[str, float] = {}
        for g in groups:
            role_lrs[str(g["role"])] = float(g["lr"])

        ordered_roles = ["embeddings", "layer_0", "layer_1", "layer_2", "layer_3", "encoder_top", "head"]
        for r in ordered_roles:
            assert r in role_lrs, f"Missing role {r} for {enc_cls.__name__}: {list(role_lrs.keys())}"
        lrs = [role_lrs[r] for r in ordered_roles]
        assert all(lrs[i] <= lrs[i + 1] + 1e-15 for i in range(len(lrs) - 1))
        assert role_lrs["embeddings"] < role_lrs["layer_3"] < role_lrs["head"]

        # Verify norm/rmsnorm parameters have weight_decay == 0.0
        param_wd: dict[int, float] = {}
        for g in groups:
            for p in g["params"]:
                param_wd[id(p)] = float(g["weight_decay"])
        for name, p in model.named_parameters():
            nl = name.lower()
            if "norm" in nl or "rmsnorm" in nl or "bias" in nl or "rel_embeddings" in nl:
                assert param_wd[id(p)] == 0.0, f"Expected 0 weight_decay for {name}"


def test_compute_multitask_loss_with_fifo_bank_finite_gradients() -> None:
    """FIFO memory bank pairwise loss produces finite gradients for batch_size=2 all-L1 or all-L5 batches."""
    model = MultiTaskPaperRankerModel(
        encoder=_TinyDummyEncoder(vocab_size=64, hidden_size=16, num_layers=2),
        dropout_ps=(0.1,),
        grad_checkpointing=False,
    )
    x = torch.randint(0, 64, (2, 8))
    m = torch.ones((2, 8), dtype=torch.long)

    # Case A: batch_size=2 all-L1 batch against L5 items in FIFO bank
    out_l1 = model(x, m)
    loss_l1 = compute_multitask_loss(
        out_l1,
        torch.tensor([1, 1], dtype=torch.long),
        torch.ones(2, dtype=torch.float32),
        label_smoothing=0.03,
        loss_weights={"ce": 0.40, "ord_bce": 0.35, "gain_smooth_l1": 0.15, "pairwise_rank": 0.10},
        pairwise_margin=0.15,
        pairwise_high_low_weight=2.0,
        bank_gains=torch.tensor([0.9, 0.85, 0.1], dtype=torch.float32),
        bank_y=torch.tensor([5, 5, 1], dtype=torch.long),
        bank_w=torch.ones(3, dtype=torch.float32),
    )
    loss_l1.backward()
    assert torch.isfinite(loss_l1)
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Non-finite grad for {name}"

    # Case B: batch_size=2 all-L5 batch against L1 items in FIFO bank (active pairwise margin term)
    model.zero_grad(set_to_none=True)
    out_l5 = model(x, m)
    loss_l5 = compute_multitask_loss(
        out_l5,
        torch.tensor([5, 5], dtype=torch.long),
        torch.ones(2, dtype=torch.float32),
        label_smoothing=0.03,
        loss_weights={"ce": 0.40, "ord_bce": 0.35, "gain_smooth_l1": 0.15, "pairwise_rank": 0.10},
        pairwise_margin=0.15,
        pairwise_high_low_weight=2.0,
        bank_gains=torch.tensor([0.8, 0.9], dtype=torch.float32),
        bank_y=torch.tensor([1, 1], dtype=torch.long),
        bank_w=torch.ones(2, dtype=torch.float32),
    )
    loss_l5.backward()
    assert torch.isfinite(loss_l5)
    assert model.gain_head.weight.grad is not None
    assert torch.all(torch.isfinite(model.gain_head.weight.grad))


def test_build_joint_2494_l1_splits_real_train_clean() -> None:
    """build_joint_2494_l1_splits covers all 2,494 rows once, 0 dup overlap, exact ge713 match."""
    cfg = load_config("configs/session7.yaml")
    train_df = pd.read_parquet(cfg.artifacts_dir / "train_clean.parquet")
    assert len(train_df) == 2494

    ids = train_df["id"].to_numpy(dtype=np.int64)
    dup_groups = build_duplicate_group_ids(train_df)
    ge_splits = build_layer1_splits(
        train_df, n_splits=5, n_repeats=1, seed=42, w_lt713=0.75, id_threshold=713
    )
    joint_splits = build_joint_2494_l1_splits(
        train_df, n_splits=5, seed=42, w_lt713=0.75, dup_weight=0.5, id_threshold=713
    )
    assert len(joint_splits) == 5

    val_counts = np.zeros(len(train_df), dtype=np.int64)
    for k, sp in enumerate(joint_splits):
        val_counts[sp.val_idx] += 1
        assert np.array_equal(sp.val_idx[ids[sp.val_idx] >= 713], ge_splits[k].val_idx)
        assert set(dup_groups[sp.train_idx].tolist()) & set(dup_groups[sp.val_idx].tolist()) == set()
        assert len(sp.train_weights) == len(sp.train_idx)
        assert np.all(sp.train_weights > 0.0)
    assert np.all(val_counts == 1)


def test_retrieve_fold_rag_neighbors_zero_label_leakage() -> None:
    """Flipping y_all[va_idx] produces exact 0.0 perturbation on fold-local RAG neighbor retrieval."""
    rng = np.random.default_rng(7)
    emb_tr = rng.normal(size=(12, 8)).astype(np.float32)
    emb_te = rng.normal(size=(4, 8)).astype(np.float32)
    y_all = np.array([5, 1, 5, 1, 3, 2, 5, 1, 5, 1, 2, 4], dtype=np.int64)
    venues_all = ["kr", "kr", "cav", "cav", "kr", "lics", "kr", "cav", "kr", "kr", "lics", "cav"] + ["kr"] * 4
    titles_all = [f"Paper_{i}" for i in range(12)]
    dup_groups = np.arange(12, dtype=np.int64)
    dup_groups[2] = dup_groups[0]  # Duplicate between idx 0 and idx 2

    pool_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    va_idx = np.array([8, 9, 10, 11], dtype=np.int64)

    rag_tr_1 = retrieve_fold_rag_neighbors(
        emb_tr, emb_te, pool_idx=pool_idx, query_idx=va_idx, is_test_query=False,
        y_all=y_all, venues_all=venues_all, titles_all=titles_all, dup_groups=dup_groups,
        top_k_l5=2, top_k_l1=2,
    )
    rag_te_1 = retrieve_fold_rag_neighbors(
        emb_tr, emb_te, pool_idx=pool_idx, query_idx=np.arange(4, dtype=np.int64), is_test_query=True,
        y_all=y_all, venues_all=venues_all, titles_all=titles_all, dup_groups=dup_groups,
        top_k_l5=2, top_k_l1=2,
    )

    y_flipped = y_all.copy()
    y_flipped[va_idx] = np.array([1, 5, 5, 1], dtype=np.int64)
    rag_tr_2 = retrieve_fold_rag_neighbors(
        emb_tr, emb_te, pool_idx=pool_idx, query_idx=va_idx, is_test_query=False,
        y_all=y_flipped, venues_all=venues_all, titles_all=titles_all, dup_groups=dup_groups,
        top_k_l5=2, top_k_l1=2,
    )
    rag_te_2 = retrieve_fold_rag_neighbors(
        emb_tr, emb_te, pool_idx=pool_idx, query_idx=np.arange(4, dtype=np.int64), is_test_query=True,
        y_all=y_flipped, venues_all=venues_all, titles_all=titles_all, dup_groups=dup_groups,
        top_k_l5=2, top_k_l1=2,
    )
    assert rag_tr_1 == rag_tr_2
    assert rag_te_1 == rag_te_2

    # Self and duplicate group exclusion check
    self_rag = retrieve_fold_rag_neighbors(
        emb_tr, emb_te, pool_idx=pool_idx, query_idx=np.array([0], dtype=np.int64), is_test_query=False,
        y_all=y_all, venues_all=venues_all, titles_all=titles_all, dup_groups=dup_groups,
        top_k_l5=2, top_k_l1=2,
    )
    assert "Paper_0" not in self_rag[0][0]
    assert "Paper_2" not in self_rag[0][0]


def test_session7_synthetic_full2494_l2_cycle_and_laptop_offline_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a 1-epoch synthetic Session 7 full-2494 + L2 cycle with _TinyDummyEncoder and reload offline."""
    cfg = load_config("configs/session7.yaml")
    s7_cfg = load_session7_encoder_config(cfg=cfg)
    s7_cfg["n_splits"] = 3
    s7_cfg["n_sim_trials"] = 20
    s7_cfg["target_eval_n"] = 6

    n_lt, n_ge, n_te = 30, 600, 12
    n_tr = n_lt + n_ge
    rng = np.random.default_rng(42)
    venues = ["kr", "cav"]
    labels = [1, 2, 3, 4, 5]

    train_df = pd.DataFrame(
        {
            "id": list(range(100, 100 + n_lt)) + list(range(713, 713 + n_ge)),
            "venue": [venues[(i // 5) % 2] for i in range(n_tr)],
            "year": [2022 + (i % 3) for i in range(n_tr)],
            "clean_title": [f"Synthetic Paper Title {i}" for i in range(n_tr)],
            "authors": [f"First{i} Last{i}" if i % 4 != 0 else "" for i in range(n_tr)],
            "is_author_missing": [1 if i % 4 == 0 else 0 for i in range(n_tr)],
            "is_non_paper_header": [0] * n_tr,
            "Label": [labels[i % 5] for i in range(n_tr)],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": list(range(9000, 9000 + n_te)),
            "venue": [venues[i % 2] for i in range(n_te)],
            "year": [2024] * n_te,
            "clean_title": [f"Synthetic Test Title {i}" for i in range(n_te)],
            "authors": [f"TestFirst{i} TestLast{i}" for i in range(n_te)],
            "is_author_missing": [0] * n_te,
        }
    )
    doi_tr = pd.DataFrame({"sub_venue": [f"{v}_main" for v in train_df["venue"]]})
    doi_te = pd.DataFrame({"sub_venue": [f"{v}_main" for v in test_df["venue"]]})
    enr_tr = pd.DataFrame(
        {
            "cited_by_count": [i * 3 for i in range(n_tr)],
            "topics_json": ['["logic", "ai"]'] * n_tr,
            "recovered_authors_json": ['["recovered person"]'] * n_tr,
            "abstract": [f"Synthetic abstract {i}." for i in range(n_tr)],
            "tldr": [f"TLDR {i}." for i in range(n_tr)],
            "openalex_id": [f"W{i}" for i in range(n_tr)],
        }
    )
    enr_te = pd.DataFrame(
        {
            "cited_by_count": [10] * n_te,
            "topics_json": ['["logic"]'] * n_te,
            "recovered_authors_json": ["[]"] * n_te,
            "abstract": ["Test abstract."] * n_te,
            "tldr": ["Test tldr."] * n_te,
            "openalex_id": [f"WT{i}" for i in range(n_te)],
        }
    )
    v3_tr = pd.DataFrame(
        {
            "id": train_df["id"],
            "author_display_names_json": ['["Natural Author"]'] * n_tr,
            "author_career_topics_summary": ["knowledge representation"] * n_tr,
            "citing_venues_top5": ["KR, IJCAI"] * n_tr,
            "cited_venues_top5": ["CAV"] * n_tr,
            "recovered_abstract_v3": [""] * n_tr,
            "oa_intro_snippet": ["Intro snippet."] * n_tr,
        }
    )
    v3_te = pd.DataFrame(
        {
            "id": test_df["id"],
            "author_display_names_json": ['["Test Natural"]'] * n_te,
            "author_career_topics_summary": ["verification"] * n_te,
            "citing_venues_top5": ["CAV"] * n_te,
            "cited_venues_top5": ["TACAS"] * n_te,
            "recovered_abstract_v3": [""] * n_te,
            "oa_intro_snippet": ["Test intro."] * n_te,
        }
    )

    model_cfg = {
        **s7_cfg["models"]["ft_rag_contrastive_bge_v3"],
        "backbone": "synthetic/tiny-dummy",
        "prompt_mode": "rag_rich_v3",
        "max_length": 32,
        "precision_mode": "fp32",
        "use_bf16": False,
        "batch_size": 64,
        "grad_accum_steps": 1,
        "epochs": 1,
        "grad_checkpointing": False,
        "pairwise_queue_size": 12,
        "fold0_min_auc": 1.01,  # Force fold-0 collapse guard path in unit test
        "fallback_lr_encoder": 1.0e-5,
        "l1_seeds": [42],
        "l2_seeds": [42],
    }

    cpu_profile = detect_hardware_profile(force_cpu=True)
    rag_emb_tr = rng.normal(size=(n_tr, 8)).astype(np.float32)
    rag_emb_te = rng.normal(size=(n_te, 8)).astype(np.float32)

    res = train_or_load_session7_single_encoder(
        "synthetic_s7_tiny",
        model_cfg,
        s7_cfg=s7_cfg,
        cfg=cfg,
        profile=cpu_profile,
        train_df=train_df,
        test_df=test_df,
        doi_train_df=doi_tr,
        doi_test_df=doi_te,
        enr_tr=enr_tr,
        enr_te=enr_te,
        deep_v3_tr=v3_tr,
        deep_v3_te=v3_te,
        rag_emb_tr=rag_emb_tr,
        rag_emb_te=rag_emb_te,
        out_dir=tmp_path,
        force_rebuild=True,
        tokenizer=_TinyWhitespaceTokenizer(),
        encoder_factory=lambda: _TinyDummyEncoder(vocab_size=128, hidden_size=16, num_layers=2),
    )

    assert res.oof_probs_l1.shape == (n_ge, 5)
    assert res.test_probs_l1.shape == (n_te, 5)
    assert res.oof_probs_l2.shape == (n_ge, 5)
    assert res.params["effective_lr_encoder"] == pytest.approx(1.0e-5)

    extras = load_session7_encoder_extras("synthetic_s7_tiny", tmp_path)
    for k in _EXTRA_STAGE2_ARRAY_KEYS + _ALL2494_ARRAY_KEYS:
        assert k in extras, f"Missing saved key {k}"
        assert np.all(np.isfinite(extras[k])), f"Non-finite values in {k}"

    assert extras["oof_probs_all2494_l1"].shape == (n_tr, 5)
    assert extras["oof_logits_ord_all2494_l1"].shape == (n_tr, 4)
    assert extras["oof_p_worth_all2494_l1"].shape == (n_tr,)
    assert extras["oof_mu_gain_all2494_l1"].shape == (n_tr,)
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= 713
    assert np.allclose(extras["oof_probs_all2494_l1"][ge_mask], res.oof_probs_l1, atol=1e-12)

    # Offline laptop reload with 0 network/tokenizer calls
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    laptop_profile = detect_hardware_profile("laptop")
    assert laptop_profile.use_gpu is False
    reloaded = train_or_load_session7_single_encoder(
        "synthetic_s7_tiny",
        model_cfg,
        s7_cfg=s7_cfg,
        cfg=cfg,
        profile=laptop_profile,
        train_df=pd.DataFrame(),
        test_df=pd.DataFrame(),
        doi_train_df=pd.DataFrame(),
        doi_test_df=pd.DataFrame(),
        enr_tr=pd.DataFrame(),
        enr_te=pd.DataFrame(),
        out_dir=tmp_path,
        force_rebuild=False,
    )
    assert reloaded.name == "synthetic_s7_tiny"
    assert np.allclose(reloaded.oof_probs_l1, res.oof_probs_l1, atol=1e-12)


def test_session7_dual_view_clean_block_and_ablation_contract() -> None:
    """Verify clean 24-col dual-view uses inner OOF (no in-sample leak) and passes Gate 7 bounds."""
    import json
    from src.features.dual_view_clean import (
        _fit_and_predict_clean_features_disjoint,
        compute_clean_dual_view_block,
        load_session7_dual_view_clean_settings,
    )

    cfg = load_config("configs/session7.yaml")
    s7_dv = load_session7_dual_view_clean_settings(cfg=cfg)
    assert s7_dv["max_cols"] == 24
    assert s7_dv["logreg_C"] == pytest.approx(0.2)
    assert s7_dv["ridge_alpha"] == pytest.approx(20.0)

    rng = np.random.default_rng(123)
    n_tr, n_te, dim = 90, 12, 24
    y_all = np.array([1 + (i % 5) for i in range(n_tr)], dtype=np.int64)
    g_all = (y_all.astype(np.float64) - 1.0) / 4.0
    encoders = list(s7_dv["encoders"])
    views = list(s7_dv["views"])

    embeddings: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for enc in encoders:
        embeddings[enc] = {}
        for view in views:
            x_tr = rng.normal(size=(n_tr, dim)).astype(np.float32)
            x_te = rng.normal(size=(n_te, dim)).astype(np.float32)
            # Slight signal correlation with y so probes differ between fit/val
            x_tr[:, 0] += 0.6 * (y_all > 1).astype(np.float32)
            x_tr /= np.maximum(np.linalg.norm(x_tr, axis=1, keepdims=True), 1e-12)
            x_te /= np.maximum(np.linalg.norm(x_te, axis=1, keepdims=True), 1e-12)
            embeddings[enc][view] = {"tr": x_tr, "te": x_te}

    fit_idx = np.arange(0, 70, dtype=np.int64)
    val_idx = np.arange(70, 90, dtype=np.int64)
    test_idx = np.arange(0, n_te, dtype=np.int64)
    fit_w = np.ones(len(fit_idx), dtype=np.float64)

    ctx = {
        "n_train": n_tr,
        "n_test": n_te,
        "seed": 42,
        "embeddings": embeddings,
        "encoders": encoders,
        "views": views,
        "y_all": y_all,
        "g_train_all": g_all,
        "dup_groups": np.arange(n_tr, dtype=np.int64),
        "strata_all": y_all.astype(str),
        "dual_view_clean_cfg": {
            "max_cols": s7_dv["max_cols"],
            "logreg_C": s7_dv["logreg_C"],
            "ridge_alpha": s7_dv["ridge_alpha"],
            "inner_cv_folds": s7_dv["inner_cv_folds"],
            "prototype_k_l5": 3,
            "prototype_k_l1": 3,
            "top_m_proto": s7_dv["top_m_proto"],
        },
    }

    [b_fit, b_val, b_te], col_names = compute_clean_dual_view_block(
        fit_idx=fit_idx,
        fit_weights=fit_w,
        eval_idx_batches=[fit_idx, val_idx, test_idx],
        is_test_batch=[False, False, True],
        ctx=ctx,
    )
    assert len(col_names) == 24
    assert len(col_names) <= s7_dv["max_cols"]
    assert b_fit.shape == (len(fit_idx), 24)
    assert b_val.shape == (len(val_idx), 24)
    assert b_te.shape == (len(test_idx), 24)
    assert np.all(np.isfinite(b_fit))
    assert np.all(np.isfinite(b_val))
    assert np.all(np.isfinite(b_te))

    # Naive in-sample probe evaluation on fit_idx MUST differ from clean inner-CV OOF
    [naive_fit] = _fit_and_predict_clean_features_disjoint(
        fit_idx_arr=fit_idx,
        w_fit=fit_w,
        y_fit=y_all[fit_idx],
        g_fit=g_all[fit_idx],
        eval_batches_raw=[(fit_idx, False)],
        ctx=ctx,
        dv_cfg=ctx["dual_view_clean_cfg"],
    )
    assert not np.allclose(b_fit, naive_fit, atol=1e-4)

    ablation_path = cfg.project_root / "artifacts" / "session7" / "dual_view_clean_ablation.json"
    if ablation_path.exists():
        abl = json.loads(ablation_path.read_text(encoding="utf-8"))
        assert int(abl["n_cols"]) <= s7_dv["max_cols"]
        l1_m = abl["layer1_repeat0"]["metrics"]
        assert float(l1_m["logloss_cal"]) < s7_dv["max_cal_logloss"]
        assert s7_dv["temp_min"] <= float(l1_m["temperature"]) <= s7_dv["temp_max"]

        for tag in ("l1", "l2"):
            npz_p = cfg.project_root / "artifacts" / "session7" / f"dual_view_clean_{tag}.npz"
            assert npz_p.exists()
            with np.load(npz_p, allow_pickle=False) as zf:
                assert zf["X_tr"].shape == (2494, 24)
                assert zf["X_te"].shape == (596, 24)
                assert zf["oof_probs_ge"].shape == (1781, 5)
                assert len(zf["feature_names"]) == 24
                assert np.all(np.isfinite(zf["X_tr"]))
                assert np.all(np.isfinite(zf["X_te"]))


def test_session7_cached_models_offline_laptop_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fast (<2s) offline laptop reload and 2494-OOF parity across all 5 cached S7 encoders."""
    import time

    cfg = load_config("configs/session7.yaml")
    s7_cfg = load_session7_encoder_config(cfg=cfg)
    models_dir = s7_cfg["models_s7_dir"]
    model_names = list(s7_cfg["models"].keys())
    if not all((models_dir / f"{m}.json").exists() and (models_dir / f"{m}.npz").exists() for m in model_names):
        pytest.skip("Cached Session 7 encoder models not present.")

    tr_clean_p = cfg.artifacts_dir / "train_clean.parquet"
    ge_mask = (
        pd.read_parquet(tr_clean_p)["id"].to_numpy(dtype=np.int64) >= int(cfg.id_threshold)
        if tr_clean_p.exists()
        else None
    )

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    laptop_profile = detect_hardware_profile("laptop")
    assert laptop_profile.use_gpu is False

    t0 = time.perf_counter()
    for name in model_names:
        m_cfg = s7_cfg["models"][name]
        reloaded = train_or_load_session7_single_encoder(
            name,
            m_cfg,
            s7_cfg=s7_cfg,
            cfg=cfg,
            profile=laptop_profile,
            train_df=pd.DataFrame(),
            test_df=pd.DataFrame(),
            doi_train_df=pd.DataFrame(),
            doi_test_df=pd.DataFrame(),
            enr_tr=pd.DataFrame(),
            enr_te=pd.DataFrame(),
            out_dir=models_dir,
            force_rebuild=False,
        )
        assert reloaded.oof_probs_l1.shape == (1781, 5)
        assert reloaded.test_probs_l1.shape == (596, 5)
        assert np.all(np.isfinite(reloaded.oof_probs_l1))
        assert np.all(np.isfinite(reloaded.test_probs_l1))
        assert np.all(np.isfinite(reloaded.oof_probs_l2))

        extras = load_session7_encoder_extras(name, models_dir)
        assert extras["oof_probs_all2494_l1"].shape == (2494, 5)
        for k, arr in extras.items():
            assert np.all(np.isfinite(arr)), f"Non-finite values in {name}.{k}"
        if ge_mask is not None:
            assert np.allclose(extras["oof_probs_all2494_l1"][ge_mask], reloaded.oof_probs_l1, atol=1e-12)

        with np.load(models_dir / f"{name}.npz", allow_pickle=False) as zf:
            assert np.allclose(zf["oof_probs_l1"], reloaded.oof_probs_l1, atol=1e-12)
            assert np.allclose(zf["test_probs_l1"], reloaded.test_probs_l1, atol=1e-12)
            assert np.allclose(zf["oof_probs_l2"], reloaded.oof_probs_l2, atol=1e-12)

    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Offline laptop reload of 5 S7 encoders took {elapsed:.3f}s (>= 2.0s)"


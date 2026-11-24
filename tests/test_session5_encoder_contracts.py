"""Contract tests for Session 5 YAML config, prompts, Full-LLRD encoder, and offline cache load."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import yaml

from src.models.base import ModelResult
from src.models.deberta_encoders import (
    MultiTaskPaperRankerModel,
    build_llrd_param_groups,
    build_session5_encoder_texts,
    compute_multitask_loss,
    load_session5_encoder_config,
    save_session5_encoder_result,
    train_or_load_session5_single_encoder,
)
from src.utils.config import load_config
from src.utils.hardware_runtime import detect_hardware_profile


class _TinyDummyEncoder(nn.Module):
    """Minimal HuggingFace-like transformer encoder with explicit layer.0..3 and embeddings."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, num_layers: int = 4) -> None:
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


def test_session5_yaml_schema_and_zero_hardcoding(tmp_path: Path) -> None:
    """configs/session5.yaml must parse cleanly and load_session5_encoder_config must reflect YAML edits."""
    cfg = load_config("configs/session5.yaml")
    s5_cfg = load_session5_encoder_config(cfg=cfg)

    raw = s5_cfg["raw"]
    assert "finetuned_encoders_s5" in raw
    assert "calibration_s5" in raw
    assert "dual_view_embeddings" in raw
    assert "citation_v2" in raw
    assert "enrichment_v2" in raw

    expected_models = {
        "ft_specter2_full",
        "ft_deberta_v3_base_title_meta",
        "ft_bge_large_full",
        "ft_deberta_v3_large_full",
    }
    assert expected_models.issubset(set(s5_cfg["models"].keys()))
    for m_name, spec in s5_cfg["models"].items():
        assert spec["backbone"], f"{m_name} missing backbone"
        assert spec["prompt_mode"] in {"full_rich", "title_meta_compact", "specter2_sep"}
        assert float(spec["lr_encoder"]) > 0.0
        assert float(spec["lr_head"]) > float(spec["lr_encoder"])
        assert 0.0 < float(spec["llrd_decay"]) <= 1.0
        assert int(spec["max_length"]) >= 64

    # Verify zero hardcoding: override values in a custom YAML and confirm loader returns them
    custom_raw = dict(raw)
    custom_raw["finetuned_encoders_s5"] = {
        "shared": {**raw["finetuned_encoders_s5"]["shared"], "llrd_decay": 0.77},
        "models": {
            "custom_model": {
                "backbone": "custom/tiny-backbone",
                "prompt_mode": "title_meta_compact",
                "max_length": 128,
                "lr_encoder": 3.3e-5,
                "lr_head": 4.4e-4,
                "llrd_decay": 0.81,
                "batch_size": 4,
                "grad_accum_steps": 1,
                "epochs": 2,
                "grad_checkpointing": False,
                "l1_seeds": [7],
                "l2_seeds": [9],
            }
        },
    }
    custom_yaml = tmp_path / "custom_s5.yaml"
    custom_yaml.write_text(yaml.safe_dump(custom_raw), encoding="utf-8")
    loaded_custom = load_session5_encoder_config(cfg=cfg, config_path=custom_yaml)
    assert list(loaded_custom["models"].keys()) == ["custom_model"]
    cm = loaded_custom["models"]["custom_model"]
    assert cm["backbone"] == "custom/tiny-backbone"
    assert cm["max_length"] == 128
    assert cm["lr_encoder"] == pytest.approx(3.3e-5)
    assert cm["lr_head"] == pytest.approx(4.4e-4)
    assert cm["llrd_decay"] == pytest.approx(0.81)


def test_session5_prompt_builder_contains_authors_citation_rank_and_zero_label_leakage() -> None:
    """Prompt builder includes Authors & Citation Rank at the front and ignores labels."""
    train_df = pd.DataFrame(
        {
            "id": [713, 714],
            "venue": ["cav", "cav"],
            "year": [2024, 2024],
            "clean_title": ["Symbolic Safety Proof", "Neural Automata"],
            "canonical_authors": [["alice smith"], []],
            "is_author_missing": [0, 1],
            "Label": [5, 1],
        }
    )
    test_df = pd.DataFrame(
        {
            "id": [9001],
            "venue": ["cav"],
            "year": [2024],
            "clean_title": ["Bounded Model Checking"],
            "canonical_authors": [["bob jones"]],
            "is_author_missing": [0],
        }
    )
    doi_tr = pd.DataFrame({"sub_venue": ["cav_main", "cav_main"], "n_pages": [18, 12]})
    doi_te = pd.DataFrame({"sub_venue": ["cav_main"], "n_pages": [15]})
    enr_tr = pd.DataFrame(
        {
            "cited_by_count": [120, 0],
            "n_canonical_refs": [24, 5],
            "topics_json": ['["formal verification"]', '["automata"]'],
            "recovered_authors_json": ["[]", '["carol lee"]'],
            "abstract": ["Detailed proof of safety.", "Automata learning."],
            "tldr": ["Safety proof.", ""],
            "openalex_id": ["W1", "W2"],
        }
    )
    enr_te = pd.DataFrame(
        {
            "cited_by_count": [35],
            "n_canonical_refs": [14],
            "topics_json": ['["model checking"]'],
            "recovered_authors_json": ["[]"],
            "abstract": ["Bounded verification."],
            "tldr": [""],
            "openalex_id": ["W3"],
        }
    )

    for mode in ("full_rich", "title_meta_compact", "specter2_sep"):
        tr_texts, te_texts = build_session5_encoder_texts(
            train_df, test_df, doi_tr, doi_te, enr_tr, enr_te, prompt_mode=mode
        )
        assert len(tr_texts) == 2 and len(te_texts) == 1
        for txt in tr_texts + te_texts:
            assert "Authors" in txt
            assert "Citation Rank" in txt
        # Recovered author must be merged when raw is missing
        assert "carol lee" in tr_texts[1].lower()
        assert "raw_missing=yes" in tr_texts[1]

        # Flipping labels must have zero effect on prompts
        train_df_flipped = train_df.copy()
        train_df_flipped["Label"] = [1, 5]
        tr_texts_2, te_texts_2 = build_session5_encoder_texts(
            train_df_flipped, test_df, doi_tr, doi_te, enr_tr, enr_te, prompt_mode=mode
        )
        assert tr_texts == tr_texts_2
        assert te_texts == te_texts_2


def test_multitask_model_zero_frozen_layers_and_llrd_lr_schedule() -> None:
    """MultiTaskPaperRankerModel keeps 0 frozen layers; LLRD assigns non-decreasing LR bottom->top->head."""
    tiny_enc = _TinyDummyEncoder(vocab_size=64, hidden_size=16, num_layers=4)
    model = MultiTaskPaperRankerModel(
        encoder=tiny_enc,
        dropout_ps=(0.1, 0.2, 0.3, 0.4, 0.5),
        grad_checkpointing=False,
    )

    # Zero frozen layers: every encoder parameter has requires_grad=True
    enc_params = list(model.encoder.parameters())
    assert len(enc_params) > 0
    assert all(p.requires_grad for p in enc_params)

    # Forward + backward multitask loss smoke check
    input_ids = torch.randint(0, 64, (4, 12))
    attention_mask = torch.ones((4, 12), dtype=torch.long)
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    assert out.ce_logits.shape == (4, 5)
    assert out.ord_logits.shape == (4, 4)
    assert out.aux_gain.shape == (4,)
    assert torch.all((out.aux_gain >= 0.0) & (out.aux_gain <= 1.0))

    y = torch.tensor([1, 2, 4, 5], dtype=torch.long)
    w = torch.ones(4, dtype=torch.float32)
    loss = compute_multitask_loss(
        out,
        y,
        w,
        label_smoothing=0.03,
        loss_weights={"ce": 0.40, "ord_bce": 0.35, "gain_smooth_l1": 0.15, "pairwise_rank": 0.10},
        pairwise_margin=0.15,
        pairwise_high_low_weight=2.0,
    )
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.all(torch.isfinite(p.grad)), f"Non-finite gradient for {name}"

    # Verify LLRD param group LR ordering: embeddings <= layer_0 <= ... <= layer_3 <= encoder_top <= head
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
        assert r in role_lrs, f"Expected LLRD role {r} in {list(role_lrs.keys())}"
    lrs = [role_lrs[r] for r in ordered_roles]
    assert all(lrs[i] <= lrs[i + 1] + 1e-15 for i in range(len(lrs) - 1))
    assert role_lrs["embeddings"] < role_lrs["layer_3"] < role_lrs["head"]


def test_session5_encoder_offline_load_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline CPU mode loads cached Session 5 encoder artifacts with 0 network/tokenizer calls."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = load_config("configs/session5.yaml")
    s5_cfg = load_session5_encoder_config(cfg=cfg)
    cpu_profile = detect_hardware_profile(force_cpu=True)
    assert cpu_profile.use_gpu is False

    n_tr, n_te = 24, 8
    dummy_p5_tr = np.full((n_tr, 5), 0.2, dtype=np.float64)
    dummy_p5_te = np.full((n_te, 5), 0.2, dtype=np.float64)
    dummy_vec_tr = np.full(n_tr, 0.5, dtype=np.float64)
    dummy_vec_te = np.full(n_te, 0.5, dtype=np.float64)
    dummy_lg_tr = np.zeros((n_tr, 5), dtype=np.float64)
    dummy_lg_te = np.zeros((n_te, 5), dtype=np.float64)

    cached = ModelResult(
        name="ft_deberta_v3_base_title_meta",
        family="finetuned_encoder",
        formulation="s5_full_llrd_test",
        oof_probs_l1=dummy_p5_tr,
        oof_p_worth_l1=dummy_vec_tr,
        oof_mu_gain_l1=dummy_vec_tr,
        test_probs_l1=dummy_p5_te,
        test_p_worth_l1=dummy_vec_te,
        test_mu_gain_l1=dummy_vec_te,
        oof_probs_l2=dummy_p5_tr,
        oof_p_worth_l2=dummy_vec_tr,
        oof_mu_gain_l2=dummy_vec_tr,
        metrics_l1={"mean_298": 0.62},
        metrics_l2={"mean_298": 0.61},
    )
    save_session5_encoder_result(
        cached,
        tmp_path,
        extra_arrays={
            "oof_logits_l1": dummy_lg_tr,
            "test_logits_l1": dummy_lg_te,
            "oof_logits_l2": dummy_lg_tr,
            "oof_logits_ce_l1": dummy_lg_tr,
            "oof_logits_ord_l1": np.zeros((n_tr, 4), dtype=np.float64),
            "oof_probs_ce_l1": dummy_p5_tr,
            "oof_probs_ord_l1": dummy_p5_tr,
            "oof_mu_head_l1": dummy_vec_tr,
            "test_logits_ce_l1": dummy_lg_te,
            "test_logits_ord_l1": np.zeros((n_te, 4), dtype=np.float64),
            "test_probs_ce_l1": dummy_p5_te,
            "test_probs_ord_l1": dummy_p5_te,
            "test_mu_head_l1": dummy_vec_te,
            "oof_logits_ce_l2": dummy_lg_tr,
            "oof_logits_ord_l2": np.zeros((n_tr, 4), dtype=np.float64),
            "oof_probs_ce_l2": dummy_p5_tr,
            "oof_probs_ord_l2": dummy_p5_tr,
            "oof_mu_head_l2": dummy_vec_tr,
        },
    )

    loaded = train_or_load_session5_single_encoder(
        "ft_deberta_v3_base_title_meta",
        s5_cfg["models"]["ft_deberta_v3_base_title_meta"],
        s5_cfg=s5_cfg,
        cfg=cfg,
        profile=cpu_profile,
        cache_l1={"splits": []},
        cache_l2={"splits": []},
        train_df=pd.DataFrame(),
        test_df=pd.DataFrame(),
        doi_train_df=pd.DataFrame(),
        doi_test_df=pd.DataFrame(),
        enr_tr=pd.DataFrame(),
        enr_te=pd.DataFrame(),
        out_dir=tmp_path,
        force_rebuild=False,
    )
    assert loaded.name == "ft_deberta_v3_base_title_meta"
    assert loaded.oof_probs_l1.shape == (n_tr, 5)
    assert loaded.test_probs_l1.shape == (n_te, 5)
    assert np.allclose(loaded.oof_probs_l1, dummy_p5_tr)

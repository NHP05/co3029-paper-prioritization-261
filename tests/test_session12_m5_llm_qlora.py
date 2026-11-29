"""Method-5 / Session 12 tests: LLM QLoRA zero-leakage, external path/secret hygiene, parity, and offline laptop reproducibility."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.base import load_model_result
from src.models.llm_qlora_ranker import (
    DynamicPadCollator,
    QWEN3_INSTRUCT_SUFFIX,
    QWEN3_RERANKER_SUFFIX,
    _extract_last_non_pad_hidden,
    _tokenize_prompt_list,
    build_llm_fold_prompt_texts,
    format_llm_prompt_with_persona,
    load_session12_m5_llm_config,
)
from src.optimization.caruana_ensemble import (
    load_session12_m5_settings,
    run_session12_m5_caruana_pipeline,
)
from src.utils.config import load_config, resolve_project_root
from src.utils.download_llm_models import resolve_external_llm_dir
from src.utils.hardware_runtime import detect_hardware_profile


@pytest.mark.parametrize(
    "template",
    ["qwen3_reranker_v4", "nemotron_rerank_v4", "llm_structured_v4"],
)
def test_llm_fold_prompt_outer_val_label_invariance(template: str) -> None:
    """Verify validation label permutation causes exact 0.0 difference in all LLM fold prompts."""
    rng = np.random.default_rng(1201)
    n_tot = 60
    cards = [
        f"Title: Paper {i} on {'verification synthesis' if i % 2 == 0 else 'hardware circuit'}\nAbstract: detailed study {i}"
        for i in range(n_tot)
    ]
    y_orig = np.array([5 if i % 2 == 0 else 1 for i in range(n_tot)], dtype=np.int64)
    tr_idx = np.arange(0, 45, dtype=np.int64)
    va_idx = np.arange(45, 60, dtype=np.int64)

    p_orig, pr_orig = build_llm_fold_prompt_texts(
        cards, y_orig, tr_idx, va_idx, prompt_template=template, min_df=1
    )

    y_flip = y_orig.copy()
    y_flip[va_idx] = 6 - y_flip[va_idx]
    p_flip, pr_flip = build_llm_fold_prompt_texts(
        cards, y_flip, tr_idx, va_idx, prompt_template=template, min_df=1
    )

    y_shuf = y_orig.copy()
    y_shuf[va_idx] = rng.permutation(y_shuf[va_idx])
    p_shuf, pr_shuf = build_llm_fold_prompt_texts(
        cards, y_shuf, tr_idx, va_idx, prompt_template=template, min_df=1
    )

    assert p_orig == p_flip == p_shuf
    assert pr_orig == pr_flip == pr_shuf


def test_dynamic_pad_collator_and_last_non_pad_extraction() -> None:
    """Verify multiple-of-8 dynamic padding and left/right-pad invariance of last-token extraction."""
    col_r = DynamicPadCollator(pad_token_id=0, pad_to_multiple_of=8, padding_side="right")
    batch_r = col_r(
        [
            {"input_ids": [11, 12, 13], "y": 5, "w": 1.0},
            {"input_ids": [21, 22, 23, 24, 25], "y": 1, "w": 0.5},
        ]
    )
    assert tuple(batch_r["input_ids"].shape) == (2, 8)
    assert batch_r["input_ids"][0, :3].tolist() == [11, 12, 13]
    assert batch_r["attention_mask"][0].sum().item() == 3

    hid = torch.arange(2 * 8 * 4, dtype=torch.float32).reshape(2, 8, 4)
    last_r = _extract_last_non_pad_hidden(hid, batch_r["attention_mask"])
    assert torch.allclose(last_r[0], hid[0, 2])
    assert torch.allclose(last_r[1], hid[1, 4])

    col_l = DynamicPadCollator(pad_token_id=0, pad_to_multiple_of=8, padding_side="left")
    batch_l = col_l(
        [
            {"input_ids": [11, 12, 13], "y": 5, "w": 1.0},
            {"input_ids": [21, 22, 23, 24, 25], "y": 1, "w": 0.5},
        ]
    )
    last_l = _extract_last_non_pad_hidden(hid, batch_l["attention_mask"])
    assert torch.allclose(last_l[0], hid[0, 7])
    assert torch.allclose(last_l[1], hid[1, 7])


def test_external_llm_dir_and_secret_hygiene() -> None:
    """Verify external ../llmmodels path sits outside repo and no HF token is tracked or leaked in git."""
    root = resolve_project_root()
    s12_cfg = load_session12_m5_llm_config(config_path="configs/session12_m5.yaml")
    ext_dir = s12_cfg["external_llm_models_dir"]
    assert ext_dir.name == "llmmodels"
    assert root.resolve() not in ext_dir.resolve().parents
    assert ext_dir.resolve() != root.resolve()

    with pytest.raises(ValueError, match="strictly outside project_root"):
        resolve_external_llm_dir(root, "./llmmodels")

    gitignore_txt = (root / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore_txt
    assert "llmmodels/" in gitignore_txt

    # Ensure no tracked text files contain a real hf_... access token
    proc = subprocess.run(
        ["git", "grep", "-I", "-n", "-E", "hf_[A-Za-z0-9]{20,}"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 1, f"Found unexpected HF token match in git tracked files:\n{proc.stdout}"


def test_session12_m5_trained_llms_full2494_parity_and_no_nan() -> None:
    """Verify saved M5 LLM artifacts match full-2494 OOF parity on id>=713 with zero NaN/Inf."""
    s12 = load_session12_m5_llm_config(config_path="configs/session12_m5.yaml")
    models_dir = Path(s12["models_s12_dir"])
    cfg = load_config("configs/session12_m5.yaml")
    train_df = pd.read_parquet(Path(s12["artifacts_dir"]) / "train_clean.parquet")
    ge_mask = train_df["id"].to_numpy(dtype=np.int64) >= int(s12["id_threshold"])

    model_names = list(s12["models"].keys())
    found_any = False
    for name in model_names:
        npz_p = models_dir / f"{name}.npz"
        json_p = models_dir / f"{name}.json"
        if not (npz_p.exists() and json_p.exists()):
            continue
        found_any = True
        res = load_model_result(name, models_dir)
        assert res.oof_probs_l1.shape == (int(np.sum(ge_mask)), 5)
        assert np.all(np.isfinite(res.oof_probs_l1))
        assert np.all(np.isfinite(res.test_probs_l1))
        assert np.all(np.isfinite(res.oof_probs_l2))
        with np.load(npz_p, allow_pickle=False) as d:
            assert "oof_probs_all2494_l1" in d
            all_probs = np.asarray(d["oof_probs_all2494_l1"], dtype=np.float64)
            assert all_probs.shape == (len(train_df), 5)
            assert np.all(np.isfinite(all_probs))
            assert np.allclose(all_probs[ge_mask], res.oof_probs_l1, atol=1e-12)
    if not found_any:
        pytest.skip("M5 LLM model artifacts not yet trained on disk.")


def test_session12_m5_offline_laptop_reproducibility_sha256(tmp_path: Path) -> None:
    """Verify --profile laptop CPU offline reproduction matches live Method-5 submissions byte-for-byte."""
    root = resolve_project_root()
    s12 = load_session12_m5_settings(config_path="configs/session12_m5.yaml")
    art_dir = Path(s12["artifacts_s12_dir"])
    if not (art_dir / "ensemble_summary.json").exists():
        pytest.skip("Method-5 / Session 12 ensemble artifacts not yet generated.")

    cfg = load_config("configs/session12_m5.yaml")
    arch_prim = cfg.submissions_dir / "archive" / "session12_m5_raw_primary.csv"
    arch_hdg = cfg.submissions_dir / "archive" / "session12_m5_raw_hedge.csv"
    assert arch_prim.exists() and arch_hdg.exists()

    cpu_profile = detect_hardware_profile(force_cpu=True)
    summary = run_session12_m5_caruana_pipeline(
        cfg=cfg,
        profile=cpu_profile,
        config_path="configs/session12_m5.yaml",
        eval_only=True,
        out_dir=tmp_path,
    )
    assert summary["calibration_source"] == "nested_oof_raw"
    assert summary["decoupled"] is False
    assert summary["delta_oof"] == 0.0

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    assert _sha256(tmp_path / "submission.csv") == _sha256(arch_prim)
    assert _sha256(tmp_path / "submission_hedge.csv") == _sha256(arch_hdg)
    assert root.exists()


def test_suffix_preserving_tokenization_over_max_length() -> None:
    """Verify long prompts truncate only the body so ChatML assistant suffixes stay completely intact."""

    class _DummyCharTokenizer:
        vocab_size = 256

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) for c in text]

        def __call__(
            self,
            texts: list[str],
            *,
            padding: bool = False,
            truncation: bool = True,
            max_length: int = 128,
            add_special_tokens: bool = True,
            return_token_type_ids: bool = False,
        ) -> dict[str, list[list[int]]]:
            out = [[ord(c) for c in t[:max_length]] if truncation else [ord(c) for c in t] for t in texts]
            return {"input_ids": out}

    tok = _DummyCharTokenizer()
    long_card = "X" * 300
    for tmpl, suffix in (
        ("qwen3_reranker_v4", QWEN3_RERANKER_SUFFIX),
        ("llm_structured_v4", QWEN3_INSTRUCT_SUFFIX),
    ):
        prompt = format_llm_prompt_with_persona("formal verification synthesis", long_card, prompt_template=tmpl)
        assert prompt.endswith(suffix)
        ids_list = _tokenize_prompt_list(tok, [prompt], max_length=120, preserve_suffix=suffix)
        assert len(ids_list) == 1
        assert len(ids_list[0]) <= 120
        suf_ids = tok.encode(suffix, add_special_tokens=False)
        assert ids_list[0][-len(suf_ids) :] == suf_ids


def test_nemotron_venue_rag_v4_outer_val_label_invariance() -> None:
    """Verify validation label permutation causes exact 0.0 difference in nemotron_venue_rag_v4 prompts."""
    rng = np.random.default_rng(1202)
    n_tot = 60
    venues = ["cav", "kr", "lics", "lpnmr"]
    train_df = pd.DataFrame(
        {
            "id": np.arange(713, 713 + n_tot, dtype=np.int64),
            "venue": [venues[i % 4] for i in range(n_tot)],
            "title": [
                f"Paper {i} on {'symbolic model checking' if i % 2 == 0 else 'noisy hardware'}"
                for i in range(n_tot)
            ],
        }
    )
    cards = [f"Title: {t}\nAbstract: details {i}" for i, t in enumerate(train_df["title"])]
    emb_tr = rng.normal(size=(n_tot, 16)).astype(np.float32)
    dup_groups = np.arange(n_tot, dtype=np.int64)
    y_orig = np.array([5 if i % 2 == 0 else 1 for i in range(n_tot)], dtype=np.int64)
    tr_idx = np.arange(0, 45, dtype=np.int64)
    va_idx = np.arange(45, 60, dtype=np.int64)

    q0, p0 = build_llm_fold_prompt_texts(
        cards,
        y_orig,
        tr_idx,
        va_idx,
        prompt_template="nemotron_venue_rag_v4",
        min_df=1,
        train_df=train_df,
        rag_emb_tr=emb_tr,
        dup_groups=dup_groups,
    )
    y_flip = y_orig.copy()
    y_flip[va_idx] = 6 - y_flip[va_idx]
    q1, p1 = build_llm_fold_prompt_texts(
        cards,
        y_flip,
        tr_idx,
        va_idx,
        prompt_template="nemotron_venue_rag_v4",
        min_df=1,
        train_df=train_df,
        rag_emb_tr=emb_tr,
        dup_groups=dup_groups,
    )
    assert q0 == q1
    assert p0 == p1
    assert any("Loved Anchors (L5):" in x for x in p0)



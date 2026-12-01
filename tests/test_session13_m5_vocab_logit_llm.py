"""Method-5 / Session 13 tests: CausalLM Vocab-Logit Ranker, Left-Padding, Zero-Leakage & Parity."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import openpyxl
import pandas as pd
import torch
import torch.nn as nn

from src.models.llm_qlora_ranker import DynamicPadCollator
from src.models.llm_vocab_logit_ranker import (
    CausalLMVocabLogitRanker,
    _compute_vocab_multitask_loss,
    build_fewshot_analogy_v5_prompts,
    resolve_vocab_token_ids,
)
from src.utils.config import load_config


class _TinyVocabTokenizer:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "right"
        self._vocab = {
            "1": [10],
            "2": [11],
            "3": [12],
            "4": [13],
            "5": [14],
            "yes": [20],
            "no": [21],
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._vocab[text])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        for p in self.lm_head.parameters():
            p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        h = torch.tanh(self.proj(self.embed(input_ids)))
        if logits_to_keep == 1:
            h = h[:, -1:, :]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


def test_fewshot_analogy_v5_zero_leakage_val_perturbation_and_no_self_dup() -> None:
    """Verify outer-val label perturbation yields exact 0.0 prompt change and excludes self/duplicate groups."""
    rng = np.random.default_rng(1301)
    n_tot = 48
    venues = ["cav", "kr", "lics", "lpnmr"]
    train_df = pd.DataFrame(
        {
            "id": np.arange(713, 713 + n_tot, dtype=np.int64),
            "venue": [venues[i % 4] for i in range(n_tot)],
            "year": [2020 + (i % 5) for i in range(n_tot)],
            "title": [f"UniqueTitle{i:03d}" for i in range(n_tot)],
        }
    )
    cards = [f"Title: {t}\nVenue: {v}" for t, v in zip(train_df["title"], train_df["venue"])]
    emb_tr = rng.normal(size=(n_tot, 16)).astype(np.float32)
    dup_groups = np.arange(n_tot, dtype=np.int64)
    # Pair train idx 0 with val idx 36 in the same duplicate group to test exclusion
    dup_groups[0] = 999
    dup_groups[36] = 999
    emb_tr[0] = emb_tr[36]  # identical cosine similarity -> must still be excluded!

    y_orig = np.array([5 if i % 2 == 0 else 1 for i in range(n_tot)], dtype=np.int64)
    tr_idx = np.arange(0, 36, dtype=np.int64)
    va_idx = np.arange(36, 48, dtype=np.int64)

    for tmpl in ("qwen3_instruct_fewshot_v5", "qwen3_reranker_fewshot_v5"):
        p0, sfx0 = build_fewshot_analogy_v5_prompts(
            train_df=train_df,
            deep_v3=None,
            cards_tr=cards,
            y_all=y_orig,
            emb_tr=emb_tr,
            dup_groups=dup_groups,
            pool_idx=tr_idx,
            query_idx=va_idx,
            prompt_template=tmpl,
            persona_min_df=1,
        )
        # Flip ALL outer-val labels violently -> prompts must be 100% bit-identical
        y_flip = y_orig.copy()
        y_flip[va_idx] = 6 - y_flip[va_idx]
        p1, sfx1 = build_fewshot_analogy_v5_prompts(
            train_df=train_df,
            deep_v3=None,
            cards_tr=cards,
            y_all=y_flip,
            emb_tr=emb_tr,
            dup_groups=dup_groups,
            pool_idx=tr_idx,
            query_idx=va_idx,
            prompt_template=tmpl,
            persona_min_df=1,
        )
        assert sfx0 == sfx1
        assert p0 == p1

        # Verify self and duplicate-group train item 0 never appear in the few-shot section of val row 36 (row 0)
        ex_section_va0 = p0[0].split("Target Paper" if "instruct" in tmpl else "<Document>:")[0]
        assert "UniqueTitle000" not in ex_section_va0
        assert "UniqueTitle036" not in ex_section_va0

        # Verify self exclusion inside train query too
        ptr, _ = build_fewshot_analogy_v5_prompts(
            train_df=train_df,
            deep_v3=None,
            cards_tr=cards,
            y_all=y_orig,
            emb_tr=emb_tr,
            dup_groups=dup_groups,
            pool_idx=tr_idx,
            query_idx=tr_idx[:5],
            prompt_template=tmpl,
            persona_min_df=1,
        )
        for q_i in range(5):
            ex_sec = ptr[q_i].split("Target Paper" if "instruct" in tmpl else "<Document>:")[0]
            assert f"UniqueTitle{q_i:03d}" not in ex_sec


def test_left_padding_collator_and_single_token_vocab_ids() -> None:
    """Verify left-padding places final non-pad token at `-1` and single-token digit/yes/no resolution works."""
    tok = _TinyVocabTokenizer()
    vids = resolve_vocab_token_ids(tok)
    assert tok.padding_side == "left"
    assert vids["rating_ids"] == [10, 11, 12, 13, 14]
    assert vids["yes_id"] == 20 and vids["no_id"] == 21

    collator = DynamicPadCollator(pad_token_id=vids["pad_token_id"], pad_to_multiple_of=8, padding_side="left")
    batch = collator([{"input_ids": [3, 4, 15], "y": 5, "w": 1.0}, {"input_ids": [5, 6, 7, 8, 9], "y": 1, "w": 1.0}])
    assert batch["input_ids"].shape == (2, 8)
    # Index -1 must ALWAYS be non-pad (attention_mask == 1) and equal to the sequence's final token
    assert torch.all(batch["attention_mask"][:, -1] == 1)
    assert batch["input_ids"][0, -1].item() == 15
    assert batch["input_ids"][1, -1].item() == 9
    # Left padding zeros must appear on the left for short sequence
    assert torch.all(batch["attention_mask"][0, :5] == 0)

    # Also verify real Qwen3 tokenizers if present outside repo
    cfg = load_config("configs/session13_m5.yaml")
    ext_dir = (cfg.project_root / "../llmmodels").resolve()
    for sub in ("qwen3-4b-instruct-2507", "qwen3-reranker-4b"):
        mdir = ext_dir / sub
        if (mdir / "config.json").exists():
            from transformers import AutoTokenizer

            qtok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
            qv = resolve_vocab_token_ids(qtok)
            assert qtok.padding_side == "left"
            assert len(set(qv["rating_ids"])) == 5
            assert qv["yes_id"] != qv["no_id"]


def test_causallm_vocab_logit_ranker_zero_random_head_and_grad_flow() -> None:
    """Verify 0 random linear heads, monotonic cumulative probs, finite loss, and gradient flow into backbone."""
    tok = _TinyVocabTokenizer()
    vids = resolve_vocab_token_ids(tok)
    b_ids = torch.tensor([[0, 0, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long)
    b_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    b_y = torch.tensor([5, 1], dtype=torch.long)
    b_w = torch.tensor([1.0, 1.0], dtype=torch.float32)

    for mode in ("lm_head_5class", "lm_head_yesno_plus_5class"):
        lm = _TinyCausalLM()
        ranker = CausalLMVocabLogitRanker(
            causal_lm=lm,
            output_mode=mode,
            rating_ids=vids["rating_ids"],
            yes_id=vids["yes_id"],
            no_id=vids["no_id"],
        )
        # Only 1 scalar param alpha_yn for yesno_plus_5class, 0 extra trainable params for 5class
        extra_params = [n for n, _ in ranker.named_parameters() if not n.startswith("causal_lm.")]
        if mode == "lm_head_5class":
            assert extra_params == []
        else:
            assert extra_params == ["alpha_yn"]

        out = ranker(b_ids, b_mask)
        assert out.ce_logits.shape == (2, 5)
        assert out.ord_logits.shape == (2, 4)
        assert out.aux_gain.shape == (2,)
        p_gt = torch.sigmoid(out.ord_logits)
        assert torch.all(p_gt[:, :-1] >= p_gt[:, 1:] - 1e-6)

        loss = _compute_vocab_multitask_loss(
            out,
            b_y,
            b_w,
            label_smoothing=0.03,
            loss_weights={"ce": 0.45, "ord_bce": 0.30, "gain_smooth_l1": 0.15, "pairwise_rank": 0.10, "yesno_bce": 0.25},
            pairwise_margin=0.15,
            pairwise_high_low_weight=2.0,
            bank_gains=None,
            bank_y=None,
            bank_w=None,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert lm.proj.weight.grad is not None and torch.any(lm.proj.weight.grad != 0)
        assert lm.lm_head.weight.grad is None
        if mode == "lm_head_yesno_plus_5class":
            assert ranker.alpha_yn is not None and ranker.alpha_yn.grad is not None


def test_session13_m5_deliverables_xlsx_pdf_archives_and_no_hf_tokens() -> None:
    """Verify S13 deliverables, LibreOffice-recalculated 5-tab XLSX, preserved archives, and zero HF token leaks."""
    cfg = load_config("configs/session13_m5.yaml")
    root = cfg.project_root

    # 1. Preserved immutable archives (596 rows)
    for arch_rel in (
        "submissions/archive/session10_hedge_066528.csv",
        "submissions/archive/session12_5_primary_066117.csv",
        "submissions/archive/session12_5_hedge_066293.csv",
    ):
        ap = root / arch_rel
        assert ap.exists(), f"Missing immutable archive {ap}"
        df_a = pd.read_csv(ap)
        assert len(df_a) == 596

    # 2. WP1/WP2/WP3 artifacts & figures & PDF
    s13_dir = root / "artifacts" / "session13_m5"
    assert (s13_dir / "zero_shot_gate.json").exists()
    assert (s13_dir / "wp2_llm_comparison.json").exists()
    es = json.loads((s13_dir / "ensemble_summary.json").read_text(encoding="utf-8"))
    admitted = {m["name"] for m in es["admitted_models"]}
    assert "llm_qwen3_4b_instruct_vocab_v2" in admitted
    assert "llm_nemotron_rerank_1b_v2_2seed" in admitted
    assert es["decoupled"] is False
    assert es["use_theorem2_selection"] is False

    for fig_rel in (
        "reports/figures/fig1_session13_m5_vocab_logit_llms.png",
        "reports/figures/fig2_session13_m5_pools_and_breakthrough.png",
    ):
        fp = root / fig_rel
        assert fp.exists() and fp.stat().st_size > 10_000

    pdf_p = root / "reports" / "REPORT.pdf"
    assert pdf_p.exists() and pdf_p.stat().st_size > 100_000

    # 3. LibreOffice-recalculated 5-tab Audit XLSX (>= 100 formulas, 0 errors, 0 None cached values)
    xlsx_p = root / "reports" / "tables" / "session13_m5_vocab_logit_llm_audit.xlsx"
    assert xlsx_p.exists()
    wb_f = openpyxl.load_workbook(xlsx_p, data_only=False)
    wb_v = openpyxl.load_workbook(xlsx_p, data_only=True)
    assert len(wb_f.sheetnames) == 5
    err_tokens = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!")
    n_formulas = 0
    for sname in wb_f.sheetnames:
        ws_f, ws_v = wb_f[sname], wb_v[sname]
        for r in range(1, ws_f.max_row + 1):
            for c in range(1, ws_f.max_column + 1):
                vf = ws_f.cell(r, c).value
                if isinstance(vf, str) and vf.startswith("="):
                    n_formulas += 1
                    vv = ws_v.cell(r, c).value
                    assert vv is not None, f"Formula cached None at {sname}!{ws_f.cell(r, c).coordinate}: {vf}"
                    if isinstance(vv, str):
                        assert not any(tok in vv for tok in err_tokens), (
                            f"Formula error {vv} at {sname}!{ws_f.cell(r, c).coordinate}"
                        )
    assert n_formulas >= 100, f"Expected >= 100 formulas, got {n_formulas}"

    # 4. Zero HF tokens in git-tracked files
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    pat = re.compile(r"hf_[A-Za-z0-9]{10,}")
    for rel in tracked:
        fp = root / rel
        if fp.is_file() and fp.suffix.lower() not in (".png", ".pdf", ".xlsx", ".npz", ".parquet"):
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert not pat.search(txt), f"HF token pattern found in tracked file {rel}"


def test_session13_m5_offline_laptop_parity_without_llmmodels(tmp_path: Path) -> None:
    """Verify HF_HUB_OFFLINE=1 + missing ../llmmodels reproduces exact S13 primary/hedge candidate SHA-256."""
    cfg = load_config("configs/session13_m5.yaml")
    root = cfg.project_root
    es = json.loads((root / "artifacts" / "session13_m5" / "ensemble_summary.json").read_text(encoding="utf-8"))
    ref_prim = Path(es["submission_stats"]["primary_path"])
    ref_hedge = Path(es["submission_stats"]["hedge_path"])
    assert ref_prim.exists() and ref_hedge.exists()

    def _sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["EXTERNAL_LLM_DIR"] = str(tmp_path / "nonexistent_llmmodels")

    out_eval = tmp_path / "s13_eval"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.optimization.caruana_ensemble",
            "--config",
            "configs/session13_m5.yaml",
            "--eval-only",
            "--out-dir",
            str(out_eval),
            "--profile",
            "laptop",
        ],
        cwd=str(root),
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "Gate M5-13" in proc.stdout
    assert _sha256(out_eval / "candidate_submission.csv") == _sha256(ref_prim)
    assert _sha256(out_eval / "candidate_submission_hedge.csv") == _sha256(ref_hedge)

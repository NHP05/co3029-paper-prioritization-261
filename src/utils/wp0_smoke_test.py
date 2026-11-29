"""WP0 Blackwell CUDA 12.8 Smoke Test (`bf16_lora` vs `nf4_qlora`) for local ../llmmodels.

Benchmarks downloaded open-weight models 100% locally (`local_files_only=True`) with
4 synthetic training rows, verifies forward + backward + optimizer step + non-zero LoRA grads,
measures peak VRAM and wall time, selects optimal mode (`bf16_lora` if <=14.5 GB and faster
than `nf4_qlora`), handles Gemma-4 fallback cleanly if incompatible/OOM, and persists
`artifacts/session12_m5/wp0_preflight_audit.json` + updates `preferred_mode` in YAML.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.models.deberta_encoders import compute_multitask_loss
from src.models.llm_qlora_ranker import (
    DynamicPadCollator,
    MultiTaskLLMRankerModel,
    _load_tokenizer_local,
    build_lora_head_param_groups,
    load_peft_llm_backbone_local,
    load_session12_m5_llm_config,
    resolve_local_model_dir,
)
from src.utils.download_llm_models import _download_repo, _is_model_dir_complete, _load_hf_token


def _bench_single_mode(
    *,
    local_dir: Path,
    model_spec: dict[str, Any],
    precision_mode: str,
    seq_len: int,
    batch_size: int,
    n_dummy_rows: int = 4,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tok = _load_tokenizer_local(
        local_dir,
        trust_remote_code=bool(model_spec.get("trust_remote_code", False)),
    )
    backbone = load_peft_llm_backbone_local(
        local_dir=local_dir,
        precision_mode=precision_mode,
        trust_remote_code=bool(model_spec.get("trust_remote_code", False)),
        lora_r=int(model_spec.get("lora_r", 16)),
        lora_alpha=int(model_spec.get("lora_alpha", 32)),
        lora_dropout=float(model_spec.get("lora_dropout", 0.05)),
        lora_target_modules=list(model_spec.get("lora_target_modules", [])),
        grad_checkpointing=bool(model_spec.get("gradient_checkpointing", True)),
    )
    if hasattr(backbone, "config") and getattr(backbone.config, "pad_token_id", None) is None:
        backbone.config.pad_token_id = int(tok.pad_token_id)

    device = torch.device("cuda:0")
    is_kbit = precision_mode in ("nf4", "nf4_qlora", "4bit")
    model = MultiTaskLLMRankerModel(
        backbone=backbone,
        architecture_mode=str(model_spec["architecture_mode"]),
        dropout_ps=[float(p) for p in model_spec.get("multi_sample_dropouts", (0.1, 0.2, 0.3, 0.4, 0.5))],
    ).move_to_device(device, is_kbit=is_kbit)

    param_groups = build_lora_head_param_groups(
        model,
        lr_lora=float(model_spec["lr_lora"]),
        lr_head=float(model_spec["lr_head"]),
        weight_decay=float(model_spec.get("weight_decay", 0.01)),
    )
    optimizer = torch.optim.AdamW(param_groups)
    vocab_sz = max(32, int(getattr(tok, "vocab_size", 32000) or 32000))
    collator = DynamicPadCollator(
        pad_token_id=int(tok.pad_token_id),
        pad_to_multiple_of=8,
        padding_side="right",
    )

    dummy_rows = []
    for i in range(n_dummy_rows):
        ids_seq = torch.randint(10, min(vocab_sz, 30000), (seq_len,)).tolist()
        dummy_rows.append({"input_ids": ids_seq, "y": (i % 5) + 1, "w": 1.0})

    model.train()
    loss_weights = {k: float(v) for k, v in dict(model_spec["loss_weights"]).items()}

    t_step0 = time.perf_counter()
    n_nan = 0
    for start in range(0, n_dummy_rows, batch_size):
        batch = collator(dummy_rows[start : start + batch_size])
        b_ids = batch["input_ids"].to(device)
        b_mask = batch["attention_mask"].to(device)
        b_y = batch["y"].to(device)
        b_w = batch["w"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            out = model(b_ids, b_mask)
        loss = compute_multitask_loss(
            out,
            b_y,
            b_w,
            label_smoothing=0.03,
            loss_weights=loss_weights,
            pairwise_margin=0.15,
            pairwise_high_low_weight=2.0,
        )
        if not torch.isfinite(loss):
            n_nan += 1
        loss.backward()

    has_lora_grad = False
    for n, p in model.named_parameters():
        if p.grad is not None:
            if not torch.all(torch.isfinite(p.grad)):
                n_nan += 1
            if "lora_" in n and p.grad.abs().sum().item() > 0:
                has_lora_grad = True
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    step_s = float(time.perf_counter() - t_step0)
    total_s = float(time.perf_counter() - t0)
    peak_gb = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3)

    del model, backbone, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "precision_mode": precision_mode,
        "status": "OK" if (n_nan == 0 and has_lora_grad) else "BAD_GRADS",
        "peak_vram_gb": round(peak_gb, 3),
        "step_seconds": round(step_s, 3),
        "total_seconds": round(total_s, 3),
        "n_nan": int(n_nan),
        "has_lora_grad": bool(has_lora_grad),
    }


def run_wp0_smoke_tests(config_path: str | Path = "configs/session12_m5.yaml") -> dict[str, Any]:
    s12 = load_session12_m5_llm_config(config_path=config_path)
    yaml_path = Path(s12["yaml_path"])
    raw_cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    ext_dir = Path(s12["external_llm_models_dir"])
    vram_bf16_thresh = float(s12["shared"].get("vram_bf16_threshold_gb", 14.5))
    vram_hard_limit = float(s12["shared"].get("vram_hard_limit_gb", 15.2))

    audit: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_bf16_threshold_gb": vram_bf16_thresh,
        "vram_hard_limit_gb": vram_hard_limit,
        "models": {},
    }

    for model_key, spec in s12["models"].items():
        print(f"\n[WP0 Smoke Test] === {model_key} ===", flush=True)
        local_dir, active_repo = resolve_local_model_dir(ext_dir, spec)
        pref = str(spec.get("preferred_mode", "auto_from_smoke_test"))
        modes_to_try = ["bf16_lora"] if pref == "bf16_lora" else ["bf16_lora", "nf4_qlora"]
        seq_len = int(spec["max_length"])
        bsz = int(spec["batch_size"])

        benchmarks: list[dict[str, Any]] = []
        used_fallback = False
        fallback_reason: str | None = None

        def _try_modes(dir_to_test: Path) -> list[dict[str, Any]]:
            res_list = []
            for pm in modes_to_try:
                try:
                    r = _bench_single_mode(
                        local_dir=dir_to_test,
                        model_spec=spec,
                        precision_mode=pm,
                        seq_len=seq_len,
                        batch_size=bsz,
                    )
                    res_list.append(r)
                    print(f"  {pm}: {r}", flush=True)
                except Exception as exc:
                    err_r = {
                        "precision_mode": pm,
                        "status": f"ERROR: {type(exc).__name__}",
                        "detail": str(exc)[:400],
                        "peak_vram_gb": 99.9,
                        "step_seconds": 999.0,
                    }
                    res_list.append(err_r)
                    print(f"  {pm}: ERROR {type(exc).__name__}: {str(exc)[:220]}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
            return res_list

        benchmarks = _try_modes(local_dir)
        valid = [b for b in benchmarks if b.get("status") == "OK" and float(b["peak_vram_gb"]) <= vram_hard_limit]

        # Handle fallback if primary failed on RTX 5070 Ti
        if not valid and spec.get("fallback_repo_id") and spec.get("fallback_local_subdir"):
            fb_repo = str(spec["fallback_repo_id"])
            fb_sub = str(spec["fallback_local_subdir"])
            fb_dir = ext_dir / fb_sub
            used_fallback = True
            fallback_reason = "; ".join(f"{b['precision_mode']}: {b['status']} ({b.get('peak_vram_gb')}GB)" for b in benchmarks)
            print(f"  Primary incompatible/OOM ({fallback_reason}). Switching to fallback {fb_repo}...", flush=True)
            if not _is_model_dir_complete(fb_dir):
                tok = _load_hf_token(Path(s12["project_root"]))
                _download_repo(fb_repo, fb_dir, tok)
            local_dir = fb_dir
            active_repo = fb_repo
            benchmarks = _try_modes(local_dir)
            valid = [b for b in benchmarks if b.get("status") == "OK" and float(b["peak_vram_gb"]) <= vram_hard_limit]
            raw_cfg["llm_qlora_m5"]["models"][model_key]["force_use_fallback"] = True

        if not valid:
            raise RuntimeError(f"[WP0] Smoke test failed for {model_key}: {benchmarks}")

        bf16_ok = next((b for b in valid if b["precision_mode"] == "bf16_lora" and float(b["peak_vram_gb"]) <= vram_bf16_thresh), None)
        nf4_ok = next((b for b in valid if b["precision_mode"] == "nf4_qlora"), None)

        if bf16_ok is not None and (nf4_ok is None or float(bf16_ok["step_seconds"]) <= float(nf4_ok["step_seconds"])):
            chosen_mode = "bf16_lora"
            chosen_bench = bf16_ok
        elif nf4_ok is not None:
            chosen_mode = "nf4_qlora"
            chosen_bench = nf4_ok
        else:
            chosen_mode = str(valid[0]["precision_mode"])
            chosen_bench = valid[0]

        raw_cfg["llm_qlora_m5"]["models"][model_key]["preferred_mode"] = chosen_mode
        audit["models"][model_key] = {
            "active_repo": active_repo,
            "local_dir": str(local_dir),
            "used_fallback": used_fallback,
            "fallback_reason": fallback_reason,
            "chosen_mode": chosen_mode,
            "chosen_benchmark": chosen_bench,
            "all_benchmarks": benchmarks,
        }
        print(f"  => SELECTED {chosen_mode} (peak_vram={chosen_bench['peak_vram_gb']:.3f} GB, step={chosen_bench['step_seconds']:.2f}s)", flush=True)

    yaml_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    out_p = Path(s12["artifacts_s12_dir"]) / "wp0_preflight_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n[WP0] Updated {yaml_path} preferred_mode entries and saved {out_p}", flush=True)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WP0 Blackwell Smoke Test for external ../llmmodels")
    parser.add_argument("--config", type=str, default="configs/session12_m5.yaml")
    args = parser.parse_args(argv)
    run_wp0_smoke_tests(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

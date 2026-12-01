"""Pre-download Open-Weight LLM / Reranker weights into external ../llmmodels directory.

Security guarantees:
- Reads HF_TOKEN strictly from `.env` (gitignored) or process environment.
- Never prints or logs the raw token value.
- Resolves `external_llm_models_dir` strictly outside `project_root`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_url

from src.utils.config import resolve_project_root


def resolve_external_llm_dir(project_root: Path, raw_dir: str | Path) -> Path:
    """Resolve the external LLM weights directory and enforce it sits outside project_root."""
    p = Path(str(raw_dir))
    resolved = p.resolve() if p.is_absolute() else (project_root / p).resolve()
    root_resolved = project_root.resolve()
    if resolved == root_resolved or root_resolved in resolved.parents:
        raise ValueError(
            f"external_llm_models_dir must be strictly outside project_root ({root_resolved}), got {resolved}"
        )
    return resolved


def _is_model_dir_complete(model_dir: Path) -> bool:
    """Check if model_dir already holds config.json and at least one non-empty .safetensors file."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists() or cfg_path.stat().st_size == 0:
        return False
    safetensors = [p for p in model_dir.rglob("*.safetensors") if p.is_file() and p.stat().st_size > 0]
    if not safetensors:
        return False
    incomplete = list(model_dir.rglob("*.part")) + list(model_dir.rglob("*.incomplete"))
    return len(incomplete) == 0


def _dir_size_and_count(model_dir: Path) -> tuple[int, int]:
    files = [
        p
        for p in model_dir.rglob("*")
        if p.is_file() and ".cache" not in p.parts and not p.name.endswith(".part")
    ]
    total_bytes = sum(p.stat().st_size for p in files)
    return len(files), int(total_bytes)


def _load_hf_token(project_root: Path) -> str | None:
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    for key in ("HF_TOKEN", "HF_Token", "HUGGINGFACE_HUB_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val and val != "<DÁN_HF_TOKEN_CỦA_BẠN_VÀO_ĐÂY>":
            return val
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _download_file_resumable(
    url: str,
    dest: Path,
    *,
    token: str | None,
    expected_size: int | None,
    expected_sha256: str | None,
    max_retries: int = 12,
) -> None:
    """Download one file via HTTP/1.1 streaming with Range-resume and strict timeout/retry."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Check if already present and verified
    if dest.exists():
        cur_size = dest.stat().st_size
        if expected_size is None or cur_size == expected_size:
            if expected_sha256 is None or _sha256_file(dest) == expected_sha256:
                return
            dest.unlink(missing_ok=True)
        else:
            dest.unlink(missing_ok=True)

    part = dest.with_name(dest.name + ".part")
    base_headers: dict[str, str] = {}
    if token:
        base_headers["Authorization"] = f"Bearer {token}"

    timeout = httpx.Timeout(connect=30.0, read=30.0, write=30.0, pool=30.0)
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        existing = part.stat().st_size if part.exists() else 0
        if expected_size is not None and existing > expected_size:
            part.unlink(missing_ok=True)
            existing = 0

        if expected_size is not None and existing == expected_size:
            break

        headers = dict(base_headers)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        try:
            with httpx.Client(http2=False, timeout=timeout, follow_redirects=True) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code == 416 and expected_size is not None and existing == expected_size:
                        break
                    resp.raise_for_status()
                    mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
                    if mode == "wb":
                        existing = 0
                    downloaded = existing
                    t_last = time.perf_counter()
                    with part.open(mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            downloaded += len(chunk)
                            now = time.perf_counter()
                            if expected_size and expected_size > 50_000_000 and (now - t_last) >= 10.0:
                                pct = 100.0 * downloaded / float(expected_size)
                                print(
                                    f"  ... {dest.name}: {downloaded / 1e9:.2f}/{expected_size / 1e9:.2f} GB ({pct:.1f}%)",
                                    flush=True,
                                )
                                t_last = now
            cur_sz = part.stat().st_size if part.exists() else 0
            if expected_size is not None and cur_sz != expected_size:
                raise IOError(f"Short read for {dest.name}: got {cur_sz} vs expected {expected_size}")
            break
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                raise RuntimeError(f"Failed downloading {dest.name} after {max_retries} attempts: {exc}") from exc
            wait_s = min(15.0, 2.0 * (attempt + 1))
            print(f"  [retry {attempt + 1}/{max_retries}] {dest.name}: {type(exc).__name__} -> wait {wait_s:.0f}s", flush=True)
            time.sleep(wait_s)
    else:
        raise RuntimeError(f"Download failed for {dest.name}: {last_exc}")

    if expected_sha256:
        actual_sha = _sha256_file(part)
        if actual_sha != expected_sha256:
            part.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch on {dest.name}: {actual_sha} != {expected_sha256}")
    part.replace(dest)


def _download_repo(repo_id: str, target_dir: Path, token: str | None) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    # Clean any stale huggingface .cache lock/incomplete artifacts from earlier stalled runs
    stale_cache = target_dir / ".cache"
    if stale_cache.exists():
        import shutil
        shutil.rmtree(stale_cache, ignore_errors=True)

    api = HfApi(token=token)
    info = api.model_info(repo_id=repo_id, files_metadata=True)
    siblings = list(info.siblings or [])
    has_safetensors = any((s.rfilename or "").endswith(".safetensors") for s in siblings)

    filtered = []
    for sib in siblings:
        rf = str(sib.rfilename or "")
        if not rf or rf.startswith(".git"):
            continue
        if has_safetensors and (rf.startswith("pytorch_model.bin") or rf.endswith(".bin") or rf.endswith(".msgpack") or rf.endswith(".h5")):
            continue
        filtered.append(sib)

    for sib in filtered:
        rf = str(sib.rfilename)
        dest = target_dir / rf
        url = hf_hub_url(repo_id=repo_id, filename=rf)
        exp_size = int(sib.size) if sib.size is not None else None
        exp_sha = None
        if getattr(sib, "lfs", None) is not None:
            lfs_obj = sib.lfs
            exp_sha = lfs_obj.get("sha256") if isinstance(lfs_obj, dict) else getattr(lfs_obj, "sha256", None)
        _download_file_resumable(
            url,
            dest,
            token=token,
            expected_size=exp_size,
            expected_sha256=exp_sha,
        )


def predownload_llm_models(
    config_path: str | Path = "configs/session12_m5.yaml",
    force: bool = False,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Download all (or one selected) configured M5 open-weight models into external `../llmmodels`."""
    project_root = resolve_project_root()
    cfg_p = Path(config_path)
    yaml_path = cfg_p if cfg_p.is_absolute() else (project_root / cfg_p)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Config not found: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    llm_section = "llm_vocab_m5" if "llm_vocab_m5" in raw_cfg else "llm_qlora_m5"
    llm_cfg = dict(raw_cfg.get(llm_section, {}) or {})
    ext_dir_raw = llm_cfg.get("external_llm_models_dir", raw_cfg.get("external_llm_models_dir", "../llmmodels"))
    external_llm_dir = resolve_external_llm_dir(project_root, ext_dir_raw)
    external_llm_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    hf_cache_dir = external_llm_dir / "_hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache_dir)

    token = _load_hf_token(project_root)
    print(f"[WP0] external_llm_dir={external_llm_dir} | hf_token_loaded={bool(token)} | mode=httpx_resumable", flush=True)

    models_cfg = dict(llm_cfg.get("models", {}) or {})
    if model_name is not None:
        if model_name not in models_cfg:
            raise KeyError(f"Model '{model_name}' not found under {llm_section}.models in {yaml_path}")
        models_cfg = {model_name: models_cfg[model_name]}
    manifest: dict[str, Any] = {
        "external_llm_dir": str(external_llm_dir),
        "models": {},
    }

    for model_key, spec in models_cfg.items():
        repo_id = str(spec["repo_id"])
        local_subdir = str(spec["local_subdir"])
        target_dir = external_llm_dir / local_subdir

        fallback_repo_id = spec.get("fallback_repo_id")
        fallback_subdir = spec.get("fallback_local_subdir")

        active_repo = repo_id
        active_subdir = local_subdir
        active_dir = target_dir
        used_fallback = False
        fallback_reason: str | None = None
        skipped = False

        if not force and _is_model_dir_complete(target_dir):
            # Ensure cache folder is removed and verify missing files are topped up cleanly
            skipped = True
            print(f"[WP0] SKIP (complete): {model_key} -> {target_dir}", flush=True)
        else:
            print(f"[WP0] Downloading {model_key}: {repo_id} -> {target_dir}", flush=True)
            t0 = time.perf_counter()
            try:
                _download_repo(repo_id, target_dir, token)
                print(f"[WP0] Completed {model_key} in {time.perf_counter() - t0:.1f}s", flush=True)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                if fallback_repo_id and fallback_subdir:
                    used_fallback = True
                    fallback_reason = err_msg
                    active_repo = str(fallback_repo_id)
                    active_subdir = str(fallback_subdir)
                    active_dir = external_llm_dir / active_subdir
                    print(f"[WP0] Primary failed ({err_msg[:180]}). Falling back to {active_repo} -> {active_dir}", flush=True)
                    if not force and _is_model_dir_complete(active_dir):
                        skipped = True
                    else:
                        _download_repo(active_repo, active_dir, token)
                else:
                    raise

        n_files, n_bytes = _dir_size_and_count(active_dir)
        manifest["models"][model_key] = {
            "primary_repo_id": repo_id,
            "active_repo_id": active_repo,
            "active_local_subdir": active_subdir,
            "active_dir": str(active_dir),
            "used_fallback": used_fallback,
            "fallback_reason": fallback_reason,
            "skipped_already_complete": skipped,
            "n_files": int(n_files),
            "total_bytes": int(n_bytes),
            "total_gb": round(n_bytes / (1024**3), 3),
        }

    print("\n=== WP0 External LLM Download Summary ===")
    print(f"{'Model Key':<32} | {'Active Repo':<34} | {'Files':>5} | {'Size (GB)':>9} | {'Status'}")
    print("-" * 105)
    for k, info in manifest["models"].items():
        status = "CACHED" if info["skipped_already_complete"] else ("FALLBACK" if info["used_fallback"] else "DOWNLOADED")
        print(
            f"{k:<32} | {info['active_repo_id']:<34} | {info['n_files']:>5} | {info['total_gb']:>9.3f} | {status}"
        )

    art_key = "artifacts_s13_dir" if "llm_vocab_m5" in raw_cfg else "artifacts_s12_dir"
    art_default = "artifacts/session13_m5" if "llm_vocab_m5" in raw_cfg else "artifacts/session12_m5"
    art_dir = project_root / str(raw_cfg.get(art_key, art_default))
    art_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = art_dir / "wp0_download_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[WP0] Saved download manifest -> {out_manifest}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-download open-weight LLMs into external ../llmmodels")
    parser.add_argument("--config", type=str, default="configs/session12_m5.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--model", type=str, default=None, help="Optional single model key to download")
    args = parser.parse_args(argv)
    predownload_llm_models(config_path=args.config, force=args.force, model_name=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

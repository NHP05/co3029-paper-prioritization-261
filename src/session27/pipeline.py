"""Session 27 / Last Dance 5: CPU-only Pure-Duo (0% S21P, 0% SPECTER2, 0% LLM) audit and replay."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.session25.pipeline import ARCH, LIVE, audit as s25_audit, digest, serialize
from src.session26.pipeline import VENUES, align, offsets, select

ROOT = Path("artifacts/session27_ld5")
PRED = ROOT / "oof_and_test_predictions_s27.npz"
SUMMARY = ROOT / "ensemble_summary_s27.json"
GRID_CSV = ROOT / "grid_s27.csv"
LOCK = ARCH / "session27_ld5_final.csv"
CONFIG = Path("configs/session27_ld5.yaml")

S26_ROOT = Path("artifacts/session26_ld4")
S26_PRED = S26_ROOT / "oof_and_test_predictions_s26.npz"
S26_SUMMARY = S26_ROOT / "ensemble_summary_s26.json"

ARCHIVE_FILES: dict[str, str] = {
    "S16H": "session16_hedge_066810.csv",
    "S21P": "session21_primary_066732.csv",
    "S23": "session23_ld1_066842.csv",
    "S24": "session24_ld2_066528.csv",
    "S25": "session25_ld3_066270.csv",
    "S26A": "session26_ld4_066563.csv",
    "S26F": "session26_ld4_final.csv",
}

ARCHIVE_HASHES: dict[str, str] = {
    "session16_hedge_066810.csv": "91d20d8051e3213c9149c6ba1b3026ae1baed47da8b2f5aa83c5bac923f26681",
    "session21_primary_066732.csv": "47991280a125770406985b0eaea396127b8d4179afd7ea28a4d5c97032b58ab6",
    "session23_ld1_066842.csv": "2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17",
    "session24_ld2_066528.csv": "5fdd98b73cf053fb2f58aaaf2547cb7ccff57cebd9e6514705a3c2c997af13a2",
    "session25_ld3_066270.csv": "6300bc1bc0a7a1c9a658aef3f6fcac2e1f4fa719272481e0c98531ca8576c140",
    "session26_ld4_066563.csv": "35d77e9c26e4c797feaad62da866f89cb36aaa0ca7a313553c9b36af785a18e8",
    "session26_ld4_final.csv": "35d77e9c26e4c797feaad62da866f89cb36aaa0ca7a313553c9b36af785a18e8",
}

PURE_DUO_NAMES: tuple[str, ...] = (
    "B_dual_nested",
    "B_dual_fixed0",
    "B_dual_fixed1",
    "B_dual_fixed2",
    "B_unified_nested",
    "B_unified_fixed0",
    "B_unified_fixed1",
    "B_unified_fixed2",
)


def load_config_s27(path: Path = CONFIG) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_bytes())
    assert cfg.get("session27_ld5") is True
    assert cfg.get("single_best_submission_only") is True
    assert cfg.get("zero_llm") is True and cfg.get("zero_specter2") is True and cfg.get("zero_s21p") is True
    assert cfg.get("gpu_training") is False and int(cfg.get("api_calls", -1)) == 0
    assert int(cfg.get("seed", 0)) == 42
    return cfg


def load_verified_archives(ids: np.ndarray) -> dict[str, np.ndarray]:
    for fname, expected_sha in ARCHIVE_HASHES.items():
        fpath = ARCH / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing immutable archive: {fpath}")
        if digest(fpath.read_bytes()) != expected_sha:
            raise ValueError(f"Archive SHA-256 mismatch on {fname}")
    out: dict[str, np.ndarray] = {}
    for label, fname in ARCHIVE_FILES.items():
        frame = pd.read_csv(ARCH / fname)
        if not np.array_equal(ids, frame["id"].to_numpy()):
            raise ValueError(f"ID order mismatch on archive {fname}")
        out[label] = frame["priority"].to_numpy(dtype=np.float64)
    return out


def boundary_stats(ids: np.ndarray, pr: np.ndarray, refs: dict[str, np.ndarray]) -> dict[str, Any]:
    m = pr > 0.0
    a = refs["S23"] > 0.0
    b = refs["S16H"] > 0.0
    return {
        "flips": {k: int(((v > 0.0) != m).sum()) for k, v in refs.items()},
        "broke_both_drop": ids[m & (~a) & (~b)].astype(int).tolist(),
        "broke_both_keep": ids[(~m) & a & b].astype(int).tolist(),
    }


def audit_s27(
    z: dict[str, Any],
    pr: np.ndarray,
    drift: dict[str, float],
    refs: dict[str, np.ndarray],
    guards_cfg: dict[str, Any],
) -> dict[str, Any]:
    a = s25_audit(z, pr)
    c = a["by_venue"]
    md = float(max(abs(v) for v in drift.values()))
    b = boundary_stats(z["test_ids"], pr, refs)
    bd = len(b["broke_both_drop"])
    bk = len(b["broke_both_keep"])

    g = dict(a["guards"])
    g.update(
        cav_count=bool(int(guards_cfg["cav_min"]) <= c["cav"] <= int(guards_cfg["cav_max"])),
        lics=bool(int(guards_cfg["lics_min"]) <= c["lics"] <= int(guards_cfg["lics_max"])),
        lpnmr=bool((z["venue_test"] == "lpnmr").sum() == 37 and c["lpnmr"] <= int(guards_cfg["lpnmr_max"])),
        count=bool(325 <= a["kept"] <= 328),
        prior=bool(md <= float(guards_cfg["max_venue_drift_pp"])),
        bd_zero=bool((bd == 0) if guards_cfg.get("require_bd_zero", True) else True),
        bk_zero=bool((bk == 0) if guards_cfg.get("require_bk_zero", True) else True),
        flips_s26=bool(b["flips"]["S26A"] >= int(guards_cfg.get("min_flips_vs_s26", 4))),
    )
    a["max_drift"] = md
    a["bd"] = bd
    a["bk"] = bk
    a["boundary"] = b
    a["guards"] = g
    a["passed"] = all(g.values())
    return a


def replay(config_path: Path = CONFIG) -> str:
    cfg = load_config_s27(config_path)
    s = json.loads(SUMMARY.read_bytes())
    b = s["best"]
    if digest(PRED.read_bytes()) != s["bundle_sha256"]:
        raise ValueError("Prediction bundle SHA-256 mismatch")

    with np.load(PRED) as f:
        z: dict[str, Any] = {k: f[k] for k in ("venue_test", "test_ids", "force_zero_test", "test")}
    z.update(targets=s["targets"], overall=s["overall"])
    ids = z["test_ids"]
    refs = load_verified_archives(ids)
    tmpl = pd.read_csv("data/raw/Submission.csv")
    if not np.array_equal(ids, tmpl["id"].to_numpy()):
        raise ValueError("Test IDs do not match data/raw/Submission.csv")

    gate, drift = align(z["test"], z, float(b["alpha"]))
    pr = select(z["test"], z, gate, float(b["gamma"]), int(b["k"]))
    chk = audit_s27(z, pr, drift, refs, cfg["guards"])
    if not chk["passed"]:
        raise ValueError(f"Session 27 forensic guard failed on replay: {chk['guards']}")

    buf = serialize(ids, pr)
    sha = digest(buf)
    if sha != s["sha256"]:
        raise ValueError(f"Replay SHA-256 mismatch: {sha} != {s['sha256']}")

    if LOCK.exists():
        if LOCK.read_bytes() != buf:
            raise ValueError("Immutable lock session27_ld5_final.csv mismatch")
    else:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open("xb") as fh:
            fh.write(buf)
        LOCK.chmod(0o444)

    # Single-submission policy: only submissions/submission.csv is written; remove any stale hedge CSV
    stale_hedge = LIVE.with_name("submission_hedge.csv")
    if stale_hedge.exists():
        stale_hedge.unlink()

    allowed_live = {ARCHIVE_HASHES["session26_ld4_066563.csv"], s["sha256"]}
    if LIVE.exists() and digest(LIVE.read_bytes()) not in allowed_live:
        raise ValueError(f"Unexpected pre-existing live submission SHA-256: {digest(LIVE.read_bytes())}")

    LIVE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE.with_suffix(".tmp")
    tmp.write_bytes(buf)
    tmp.replace(LIVE)
    print(f"Session 27 CPU replay PASS | SHA-256: {digest(LIVE.read_bytes())} | kept={chk['kept']}/596")
    return sha


def run(args: Any) -> int:
    cfg_p = Path(args.config) if getattr(args, "config", None) else CONFIG
    load_config_s27(cfg_p)
    if args.mode == "evaluate":
        replay(cfg_p)
    elif args.mode in ("full", "train"):
        subprocess.run([sys.executable, "-m", "src.session27.choose"], check=True)
    else:
        raise ValueError(f"Unsupported mode for session27_ld5: {args.mode}")
    return 0

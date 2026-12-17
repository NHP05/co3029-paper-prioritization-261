"""Final CO3029 delivery verification: offline CPU replays, zero-hardcode audit, and archive invariants."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tests.raw_snapshot import assert_raw_snapshot

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ARCHIVES = {
    "session16_hedge_066810.csv": "91d20d8051e3213c9149c6ba1b3026ae1baed47da8b2f5aa83c5bac923f26681",
    "session21_primary_066732.csv": "47991280a125770406985b0eaea396127b8d4179afd7ea28a4d5c97032b58ab6",
    "session23_ld1_066842.csv": "2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17",
    "session24_ld2_066528.csv": "5fdd98b73cf053fb2f58aaaf2547cb7ccff57cebd9e6514705a3c2c997af13a2",
    "session25_ld3_066270.csv": "6300bc1bc0a7a1c9a658aef3f6fcac2e1f4fa719272481e0c98531ca8576c140",
    "session26_ld4_066563.csv": "35d77e9c26e4c797feaad62da866f89cb36aaa0ca7a313553c9b36af785a18e8",
    "session27_ld5_066524.csv": "a69610618b4a0792f77998a73d41e492fd77d9d6a76dbb023013893028276cb0",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _offline_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "CUDA_VISIBLE_DEVICES": "-1",
            "OPENAI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "GEMINI_API_KEY": "",
            "PYTHONUTF8": "1",
        }
    )
    if extra:
        env.update(extra)
    return env


def test_invariants_raw_archives_and_assets() -> None:
    """Confirm raw competition data, logo asset, specs, and immutable submission archives are intact."""
    assert_raw_snapshot(ROOT)
    assert (ROOT / "reports/overleaf/hcmut.png").exists()
    for spec in ("Overview.txt", "Data_description.txt", "Rules.txt"):
        assert (ROOT / "docs/specs" / spec).exists(), f"Missing spec: {spec}"

    for fname, expected_sha in EXPECTED_ARCHIVES.items():
        p = ROOT / "submissions/archive" / fname
        assert p.exists(), f"Missing archive: {fname}"
        assert _sha256(p) == expected_sha, f"Archive SHA-256 mismatch for {fname}"

    live = ROOT / "submissions/submission.csv"
    assert live.exists()
    assert _sha256(live) == EXPECTED_ARCHIVES["session23_ld1_066842.csv"]
    assert not (ROOT / "submissions/submission_hedge.csv").exists()

    df = pd.read_csv(live)
    tmpl = pd.read_csv(ROOT / "data/raw/Submission.csv")
    assert df.columns.tolist() == ["id", "priority"]
    assert len(df) == 596
    assert np.array_equal(df["id"].to_numpy(), tmpl["id"].to_numpy())
    assert np.isfinite(df["priority"].to_numpy()).all()
    assert (df["priority"].to_numpy() >= 0.0).all()


def test_zero_hardcode_and_security_audit() -> None:
    """Verify 0 absolute local paths, 0 hardcoded HW/paper IDs, and 0 secrets across src/, configs/, main.py."""
    rx_abs = re.compile(r"[A-Za-z]:[/\\](DM|Users)|" + r"\.\./llm" + r"models|file:///")
    rx_hw = re.compile(
        r"RTX\s*5070|5070\s*Ti|cuda:0|31\.72|15\.89|10\.18"
        r"|n_jobs\s*[:=]\s*(16|20)\b|num_threads\s*[:=]\s*(16|20)\b|thread_count\s*[:=]\s*(16|20)\b"
    )
    rx_ids = re.compile(
        r"\b(1372|1626|1747|751|1648|1925|1837|1710|1627|2062|1964|1178|1736|912|3008|2437|2205|1791|2305|2161)\b"
    )
    rx_sec = re.compile(r"AIza[0-9A-Za-z_-]{10,}|sk-[0-9A-Za-z]{16,}|hf_[0-9A-Za-z]{10,}|@hcmut|@gmail")

    scan_files = [ROOT / "main.py"]
    for sub in ("src", "configs"):
        for p in sorted((ROOT / sub).rglob("*")):
            if p.is_file() and p.suffix in {".py", ".yaml", ".yml"} and "__pycache__" not in p.parts:
                scan_files.append(p)

    violations: list[str] = []
    for p in scan_files:
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, rx in (("abs_path", rx_abs), ("hw_const", rx_hw), ("paper_id", rx_ids), ("secret", rx_sec)):
            for m in rx.finditer(txt):
                violations.append(f"{label} in {rel}: {m.group(0)}")
    assert not violations, "Hardcode/security violations found:\n" + "\n".join(violations[:20])


def test_offline_cpu_replay_final1_s23_and_final2_s16h(tmp_path: Path) -> None:
    """Verify exact bit-for-bit offline CPU CLI replay of BOTH Final #1 (S23) and Final #2 (S16H)."""
    site_dir = tmp_path / "netblock"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(
        "import socket\ndef _block(*a, **k): raise RuntimeError('Network disabled in offline test')\n"
        "socket.socket.connect = _block\n",
        encoding="utf-8",
    )
    env = _offline_env({"PYTHONPATH": f"{site_dir}{os.pathsep}{ROOT}"})

    out_s23 = tmp_path / "s23_replay.csv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "main.py"),
            "--mode",
            "evaluate",
            "--config",
            "configs/session23_ld1.yaml",
            "--profile",
            "cpu",
            "--seed",
            "42",
            "--output",
            str(out_s23),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    assert _sha256(out_s23) == EXPECTED_ARCHIVES["session23_ld1_066842.csv"]

    out_s16h = tmp_path / "s16h_replay.csv"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "main.py"),
            "--mode",
            "evaluate",
            "--config",
            "configs/session16_dm.yaml",
            "--profile",
            "cpu",
            "--seed",
            "42",
            "--output",
            str(out_s16h),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    assert _sha256(out_s16h) == EXPECTED_ARCHIVES["session16_hedge_066810.csv"]
    # Live submission.csv must remain Final #1 (S23 0.66842)
    assert _sha256(ROOT / "submissions/submission.csv") == EXPECTED_ARCHIVES["session23_ld1_066842.csv"]

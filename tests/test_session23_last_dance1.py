"""Session 23 offline reproducibility, zero-LLM AST audit, and exact Monte Carlo decision tests."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.session23.alignment import LEGACY
from src.session23.data import MODELS
from src.session23.decision import exact_expected_harmonic_dcg_select, shift
from src.session23.pipeline import PRED, PREV, SHA, SUMMARY, check, replay


def _offline(*args, **kwargs):
    raise AssertionError("Unexpected network request")


def test_local_only_and_model_allowlist(monkeypatch, tmp_path):
    monkeypatch.setattr(socket.socket, "connect", _offline)
    monkeypatch.setattr(socket, "create_connection", _offline)
    assert set(MODELS) == {"m3", "arctic", "specter", "e5", "ce"}
    assert set(LEGACY) == {"compact", "bge", "persona", "pair", "rag"}
    for f in Path("src/session23").glob("*.py"):
        tree = ast.parse(f.read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not {a.name.split(".")[0] for a in node.names}.intersection(
                    {"requests", "httpx", "urllib", "openai", "anthropic", "google", "socket"}
                )
            if isinstance(node, ast.ImportFrom):
                assert not any(
                    k in (node.module or "") for k in ("frontier", "openai", "google", "httpx", "llm_")
                )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_pretrained"
            ):
                assert any(
                    k.arg == "local_files_only" and ast.literal_eval(k.value) is True
                    for k in node.keywords
                )
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "frontier_llm_rubric" not in node.value
    a = json.loads(SUMMARY.read_text(encoding="utf8"))
    assert a["zero_llm"] and a["api_calls"] == 0
    assert replay(tmp_path / "replay.csv") == a["sha256"]


def test_decision_precision_order_and_seed():
    p = np.array([0.9, 0.6, 0.7, 0.93, 0.22, 0.5])
    mu = p * np.array([0.42, 0.99, 0.65, 0.7, 0.3, 0.58])
    mask = np.array([0, 0, 0, 1, 0, 0], bool)
    a = exact_expected_harmonic_dcg_select(p, mu, mask, 3)
    assert np.array_equal(a, exact_expected_harmonic_dcg_select(p, mu, mask, 3))
    assert not a[3] and np.array_equal(a[a > 0], mu[a > 0])
    assert not exact_expected_harmonic_dcg_select(p, mu, np.ones(6, bool)).any()
    with pytest.raises(ValueError):
        shift(p, np.array(["a"] * 6), {"a": 0.5}, 0.31)
    z = np.load(PRED)
    summary = json.loads(SUMMARY.read_text(encoding="utf8"))
    test = z["test_" + summary["winner"]]
    p_t, g_t = test[:, :2].T
    gate = shift(p_t, z["venue_test"], summary["prior"], summary["alpha"])
    x, detail = exact_expected_harmonic_dcg_select(
        p_t,
        p_t * g_t,
        z["force_zero_test"],
        band=(0.538, 0.558),
        gate=gate,
        draws=summary["decision"]["draws"],
        probs=test[:, 2:],
        detail=True,
    )
    assert np.array_equal(10 * x, z["priority"])
    assert set(k[1] for k in detail["scores"]) == set(range(321, 333))
    for head in ["dual", "unified"]:
        for split in ["clean", "mixed"]:
            for policy in ["mu_band", "kappa_band", "band"]:
                score = summary["ablation"][head][split + "_" + policy]
                assert 0.538 <= score["kept"] <= 0.558
                assert score["trials"] == 1000


def test_single_live_file_and_offline_cli_reproduction(tmp_path):
    sub = Path("submissions/archive/session23_ld1_066842.csv")
    assert hashlib.sha256(PREV.read_bytes()).hexdigest() == SHA
    assert not Path("submissions/submission_hedge.csv").exists()
    live = pd.read_csv(sub)
    z = np.load(PRED)
    assert live.columns.tolist() == ["id", "priority"]
    assert check(live.id.values, live.priority.values, z["force_zero_test"], z["venue_test"])["passed"]
    assert hashlib.sha256(sub.read_bytes()).hexdigest() == json.loads(SUMMARY.read_text(encoding="utf8"))["sha256"]
    assert (
        hashlib.sha256(sub.read_bytes()).hexdigest()
        == "2181ccd4cb25614bcc03bd6b170cdaa0c8f625aac111e6c8515d12b6f2efcf17"
    )
    root = Path.cwd()
    for file in [PREV, PRED, SUMMARY, Path("data/raw/Submission.csv"), Path("configs/session23_ld1.yaml")]:
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, tmp_path / file)
    (tmp_path / "sitecustomize.py").write_text(
        'import socket\ndef block(*a,**k): raise RuntimeError("offline")\nsocket.socket.connect=block\n',
        encoding="utf8",
    )
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "-1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(tmp_path),
        "PYTHONUTF8": "1",
        "GEMINI_API_KEY": "",
        "GOOGLE_API_KEY": "",
        "OPENAI_API_KEY": "",
    }
    subprocess.run(
        [
            sys.executable,
            str(root / "main.py"),
            "--mode",
            "evaluate",
            "--profile",
            "cpu",
            "--config",
            "configs/session23_ld1.yaml",
            "--seed",
            "42",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    assert (tmp_path / "submissions/submission.csv").read_bytes() == sub.read_bytes()
    assert not (tmp_path / "submissions/submission_hedge.csv").exists()

"""Tests for clean pause/resume (PAUSE file & SIGTERM via run_train.py) and --milestone-every."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
import torch

from test_budget_and_shapes import make_tiny_config


def _setup_tiny_workspace(tmp_path: Path):
    cfg = make_tiny_config()
    cfg_path = tmp_path / "cfg.json"
    cfg.save_json(cfg_path)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(7)
    train_toks = rng.integers(4, cfg.vocab_size - 2, size=2049, dtype="<u2")
    val_toks = rng.integers(4, cfg.vocab_size - 2, size=513, dtype="<u2")
    train_toks.tofile(data_dir / "train.bin")
    val_toks.tofile(data_dir / "val.bin")
    (data_dir / "manifest.json").write_text(
        json.dumps({"train_path": "train.bin", "val_path": "val.bin", "train_tokens": len(train_toks), "val_tokens": len(val_toks)})
    )
    return cfg_path, data_dir


def test_pause_file_resume_and_milestone_every(tmp_path: Path) -> None:
    cfg_path, data_dir = _setup_tiny_workspace(tmp_path)
    run_dir = tmp_path / "run_pause"

    # Part 1: Run 2 steps (2 * 64 = 128 tokens) with milestone every 128 tokens, then stop cleanly via --max-steps
    cmd_base = [
        sys.executable, "-m", "smollm2.train",
        "--config", str(cfg_path),
        "--data", str(data_dir),
        "--run", str(run_dir),
        "--tokens", "256",
        "--lr-horizon-tokens", "256",
        "--sequence", "32",
        "--microbatch", "2",
        "--sequences-per-update", "2",
        "--eval-every", "128",
        "--eval-batches", "2",
        "--milestone-every", "128",
        "--milestones",
        "--save-every-steps", "10",
        "--device", "cpu",
    ]
    r1 = subprocess.run(cmd_base + ["--max-steps", "2"], check=True, capture_output=True, text=True)
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "milestone-128.pt").exists()

    ckpt1 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt1["step"] == 2
    assert ckpt1["tokens"] == 128
    assert ckpt1["cursor"] == 128
    # Verify SparseInt8AdamW dtypes preserved cleanly
    sparse_states = ckpt1["stepper"]["table_opt"]["state"]
    assert len(sparse_states) > 0
    for st in sparse_states.values():
        assert st["m_q"].dtype == torch.int8
        assert st["s_q"].dtype == torch.uint8
        assert st["scale_m"].dtype == torch.float32
        assert st["scale_s"].dtype == torch.float32
        assert st["step"].dtype == torch.int32

    # Part 2: Put PAUSE file in place before step 3? First verify PAUSE stops cleanly after step 3 when touched mid-run,
    # or immediately if already present. Here test immediate PAUSE detection & cleanup:
    (run_dir / "PAUSE").write_text("")
    r_pause = subprocess.run(cmd_base + ["--resume"], check=True, capture_output=True, text=True)
    assert "[PAUSED CLEANLY]" in r_pause.stdout
    assert not (run_dir / "PAUSE").exists()

    # Part 3: Resume to completion (256 tokens) and verify milestone-256.pt + exact continuation
    r2 = subprocess.run(cmd_base + ["--resume"], check=True, capture_output=True, text=True)
    assert "[RESUMED]" in r2.stdout
    assert "[COMPLETED]" in r2.stdout
    assert (run_dir / "milestone-256.pt").exists()

    ckpt2 = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt2["step"] == 4
    assert ckpt2["tokens"] == 256
    assert ckpt2["cursor"] == 256
    assert ckpt2["extra"]["saved_milestones"] == [128, 256]


def test_sigterm_via_run_train_saves_full_state(tmp_path: Path) -> None:
    cfg_path, data_dir = _setup_tiny_workspace(tmp_path)
    run_dir = tmp_path / "run_sigterm"

    cmd = [
        sys.executable, "scripts/run_train.py",
        "--config", str(cfg_path),
        "--data", str(data_dir),
        "--run", str(run_dir),
        "--tokens", "1024",
        "--lr-horizon-tokens", "1024",
        "--milestone-every", "512",
        "--save-every-steps", "100",
        "--sequence", "32",
        "--microbatch", "2",
        "--sequences-per-update", "2",
        "--device", "cpu",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # Wait until at least 1 step prints, then send SIGTERM
    saw_step = False
    out_lines = []
    assert proc.stdout is not None
    t_start = time.time()
    while time.time() - t_start < 30:
        line = proc.stdout.readline()
        if not line:
            break
        out_lines.append(line)
        if "step=" in line and not saw_step:
            saw_step = True
            proc.send_signal(signal.SIGTERM)
    rc = proc.wait(timeout=30)
    full_out = "".join(out_lines)
    assert rc == 0, f"Expected clean exit 0, got {rc}:\n{full_out}"
    assert "[PAUSED CLEANLY]" in full_out
    assert (run_dir / "latest.pt").exists()
    ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] >= 1
    assert ckpt["tokens"] >= 64
    assert "stepper" in ckpt and "dense_opt" in ckpt["stepper"] and "table_opt" in ckpt["stepper"]

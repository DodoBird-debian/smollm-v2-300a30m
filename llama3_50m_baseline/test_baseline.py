"""Self-contained verification tests for the 40-layer dense Llama-3-style 50M baseline."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from llama3_50m_baseline.config import Llama3BaselineConfig, exact_parameter_budget
from llama3_50m_baseline.model import KVCache, Llama3Baseline


def test_exact_50m_40_layer_parameter_budget() -> None:
    cfg = Llama3BaselineConfig()
    assert cfg.n_layers == 40
    assert cfg.dim == 256
    assert cfg.n_heads == 4
    assert cfg.head_dim == 64
    assert cfg.intermediate_size == 1024
    assert cfg.tie_word_embeddings is False

    budget = exact_parameter_budget(cfg)
    model = Llama3Baseline(cfg)
    actual = sum(p.numel() for p in model.parameters())
    assert actual == budget["total"] == 50_352_384
    assert budget["non_embedding"] == 41_963_776
    assert len(model.layers) == 40

    # Verify zero forbidden experimental components exist anywhere in module names
    mod_names = " ".join(name.lower() for name, _ in model.named_modules())
    for forbidden in ("moe", "expert", "router", "ple", "engram", "ngram", "sinkhorn", "hc_", "loop", "swa", "index", "compress"):
        assert forbidden not in mod_names, f"Forbidden module token '{forbidden}' found!"


def test_strict_causal_attention_and_kv_cache_parity() -> None:
    torch.manual_seed(7)
    cfg = Llama3BaselineConfig(n_layers=4, dim=64, n_heads=4, intermediate_size=256, vocab_size=128, max_seq_len=64)
    model = Llama3Baseline(cfg).eval()

    # 1. Strict causality: mutating token t+1 must produce exact 0 diff at positions <= t
    ids_a = torch.randint(4, 120, (1, 16))
    ids_b = ids_a.clone()
    ids_b[0, 10] = (ids_b[0, 10] + 1) % 120
    with torch.no_grad():
        la = model(ids_a)
        lb = model(ids_b)
    assert float((la[:, :10, :] - lb[:, :10, :]).abs().max().item()) == 0.0
    assert float((la[:, 10:, :] - lb[:, 10:, :]).abs().max().item()) > 0.0

    # 2. Exact KV-cache parity: full prefix vs cached prefill (10 tok) + single-token decode (6 tok)
    cache = KVCache.allocate(cfg, batch_size=1, max_seq_len=64, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        prefill_out = model(ids_a[:, :10], kv_cache=cache)
        dec_outs = [model(ids_a[:, t : t + 1], kv_cache=cache) for t in range(10, 16)]
    cached_full = torch.cat([prefill_out] + dec_outs, dim=1)
    max_diff = float((cached_full - la).abs().max().item())
    assert max_diff < 1e-5, f"KV cache parity mismatch: {max_diff}"
    assert cache.seq_len == 16


def test_training_snapshot_and_pause_resume(tmp_path: Path) -> None:
    cfg = Llama3BaselineConfig(n_layers=4, dim=64, n_heads=4, intermediate_size=256, vocab_size=128, max_seq_len=64)
    cfg_path = tmp_path / "cfg.json"
    cfg.save_json(cfg_path)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(123)
    rng.integers(4, 120, size=1025, dtype="<u2").tofile(data_dir / "train.bin")
    rng.integers(4, 120, size=257, dtype="<u2").tofile(data_dir / "val.bin")
    (data_dir / "manifest.json").write_text(json.dumps({"train_path": "train.bin", "val_path": "val.bin"}))

    run_dir = tmp_path / "run"
    base_cmd = [
        sys.executable, "-m", "llama3_50m_baseline.train",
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
        "--snapshot-every", "128",
        "--save-every-steps", "10",
        "--device", "cpu",
    ]
    subprocess.run(base_cmd + ["--max-steps", "2"], check=True, capture_output=True, text=True)
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "snapshot-128.pt").exists()

    # Verify clean resume to 256 tokens + second snapshot
    r2 = subprocess.run(base_cmd + ["--resume"], check=True, capture_output=True, text=True)
    assert "[RESUMED]" in r2.stdout
    assert "[COMPLETED]" in r2.stdout
    assert (run_dir / "snapshot-256.pt").exists()
    ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["tokens"] == 256 and ckpt["step"] == 4 and ckpt["cursor"] == 256

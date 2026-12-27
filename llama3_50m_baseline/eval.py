"""Standalone 32K held-out validation & KV-cache parity/speed evaluator for the 50M Llama-3 baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from .config import Llama3BaselineConfig
from .data import load_shards
from .model import KVCache, Llama3Baseline
from .train import evaluate


@torch.no_grad()
def verify_kv_cache_and_speed(model: Llama3Baseline, device: str) -> dict:
    model.eval()
    torch.manual_seed(0)
    seq = torch.randint(4, model.config.vocab_size - 4, (1, 96), device=device)
    eager = model(seq).float()

    cache = KVCache.allocate(model.config, batch_size=1, max_seq_len=1024, dtype=torch.float32, device=device)
    prefill_logits = model(seq[:, :64], kv_cache=cache).float()
    max_prefill_diff = float((prefill_logits - eager[:, :64, :]).abs().max().item())

    dec_diffs = []
    for t in range(64, 96):
        step_logits = model(seq[:, t : t + 1], kv_cache=cache).float()
        dec_diffs.append(float((step_logits - eager[:, t : t + 1, :]).abs().max().item()))
    max_decode_diff = max(dec_diffs)

    # Decode speed (64 tokens)
    cache.reset()
    prompt = torch.randint(4, model.config.vocab_size - 4, (1, 64), device=device)
    nxt = model(prompt, kv_cache=cache)[:, -1, :].argmax(dim=-1, keepdim=True)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(64):
        nxt = model(nxt, kv_cache=cache)[:, -1, :].argmax(dim=-1, keepdim=True)
    if device == "cuda":
        torch.cuda.synchronize()
    dec_tps = 64.0 / max(1e-6, time.perf_counter() - t0)
    peak_vram = (torch.cuda.max_memory_reserved() / (1024**3)) if device == "cuda" else 0.0
    return {
        "max_prefill_diff": max_prefill_diff,
        "max_decode_diff": max_decode_diff,
        "decode_64_tok_per_s": round(dec_tps, 1),
        "peak_vram_gib": round(peak_vram, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    _, val_arr, _ = load_shards(args.data)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Llama3BaselineConfig.from_dict(ckpt["config"])
    model = Llama3Baseline(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()

    ev = evaluate(model, val_arr, seq_len=1024, eval_batches=args.eval_batches, device=args.device, amp_dtype=None)
    kv = verify_kv_cache_and_speed(model, args.device)
    out = {"step": ckpt["step"], "tokens": ckpt["tokens"], "val": ev, "kv_check": kv}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

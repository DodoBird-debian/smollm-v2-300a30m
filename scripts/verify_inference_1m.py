"""Verify 1M checkpoint inference parity, prefill >= 1000 tok/s, and CUDA-graphed decode >= 100 tok/s."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
from tokenizers import Tokenizer

from smollm2 import SmolLM2, SmolLM2Config
from smollm2.fast_inference import FastInferenceEngine


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/smoke_1m/milestone-1000000.pt"))
    p.add_argument("--tokenizer", type=Path, default=Path("data/fineweb_edu_16k/tokenizer.json"))
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--trials", type=int, default=5)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    tok = Tokenizer.from_file(str(args.tokenizer))
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = SmolLM2Config.from_dict(ckpt["config"])
    model = SmolLM2(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()

    engine = FastInferenceEngine(model, max_seq_len=1024)
    t_cap = time.perf_counter()
    engine.capture_decode_graph()
    torch.cuda.synchronize()
    print(f"CUDA graph captured in {(time.perf_counter() - t_cap)*1000:.1f} ms | VRAM alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    # 1. Exact parity check: full-prefix forward vs prefill + CUDA-graphed decode
    test_ids = torch.randint(4, cfg.vocab_size, (1, 40), device="cuda")
    test_ids[:, 15] = cfg.eos_token_id
    with torch.no_grad():
        ref = model(test_ids)
        out_p = engine.prefill(test_ids[:, :21])
        out_d = [engine.decode_token(test_ids[:, t : t + 1]).unsqueeze(1).clone() for t in range(21, 40)]
        fast = torch.cat([out_p] + out_d, dim=1)
    max_diff = float((ref - fast).abs().max().item())
    greedy_match = bool(torch.equal(ref.argmax(-1), fast.argmax(-1)))
    print(f"Parity check (prefill=21 + 19 CUDA-graph decode steps): max_diff={max_diff:.6f} | greedy_exact={greedy_match}")

    # 2. Prefill benchmark across prompt lengths
    for plen in (128, 512, 960):
        prompt = torch.randint(4, cfg.vocab_size, (1, plen), device="cuda")
        # Warmup
        for _ in range(2):
            _ = engine.prefill(prompt)
        torch.cuda.synchronize()
        times = []
        for _ in range(args.trials):
            t0 = time.perf_counter()
            _ = engine.prefill(prompt)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = sorted(times)[len(times) // 2]
        print(f"[PREFILL len={plen:4d}] median={med*1000:6.2f} ms | {plen / med:7.1f} tok/s")

    # 3. Single-stream CUDA-graphed decode benchmark
    prompt = torch.randint(4, cfg.vocab_size, (1, 128), device="cuda")
    # Warmup
    logits = engine.prefill(prompt)
    next_tok = logits[:, -1:].argmax(-1)
    for _ in range(8):
        next_tok = engine.decode_token(next_tok).argmax(-1, keepdim=True)
    torch.cuda.synchronize()

    dec_rates = []
    for _ in range(args.trials):
        logits = engine.prefill(prompt)
        next_tok = logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.new_tokens):
            next_tok = engine.decode_token(next_tok).argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        dec_rates.append(args.new_tokens / dt)
    med_dec = sorted(dec_rates)[len(dec_rates) // 2]
    print(f"[DECODE  64 tok @ prompt=128] median={med_dec:6.1f} tok/s (range {min(dec_rates):.1f}-{max(dec_rates):.1f})")

    # 4. Real text generation sanity sample
    text = "The Earth revolves around the Sun because"
    p_ids = torch.tensor([tok.encode(text).ids], dtype=torch.long, device="cuda")
    logits = engine.prefill(p_ids)
    next_tok = logits[:, -1:].argmax(-1)
    gen = [int(next_tok.item())]
    for _ in range(31):
        next_tok = engine.decode_token(next_tok).argmax(-1, keepdim=True)
        gen.append(int(next_tok.item()))
    print(f"\nSample output (1M tok smoke): {text}{tok.decode(gen)}")


if __name__ == "__main__":
    main()

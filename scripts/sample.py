"""CLI fast CUDA-graphed text generation for SmolLM v2."""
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
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=Path("data/fineweb_edu_16k/tokenizer.json"))
    p.add_argument("--prompt", type=str, default="The Earth revolves around the Sun because")
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = SmolLM2Config.from_dict(ckpt["config"])
    model = SmolLM2(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()

    engine = FastInferenceEngine(model, max_seq_len=args.max_seq_len, use_compile=(args.device == "cuda"))
    if args.device == "cuda":
        engine.capture_decode_graph()

    bos_id = cfg.bos_token_id
    prompt_ids = [bos_id] + tok.encode(args.prompt).ids
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)

    t0 = time.perf_counter()
    logits = engine.prefill(ids)[:, -1, :].float()
    if args.device == "cuda":
        torch.cuda.synchronize()
    prefill_dt = time.perf_counter() - t0

    def pick(l: torch.Tensor) -> torch.Tensor:
        if args.temperature <= 0.0:
            return l.argmax(dim=-1, keepdim=True)
        l = l / args.temperature
        if args.top_k > 0:
            vals, _ = l.topk(min(args.top_k, l.shape[-1]), dim=-1)
            l = l.masked_fill(l < vals[:, -1:], -torch.inf)
        return torch.multinomial(l.softmax(dim=-1), num_samples=1)

    next_tok = pick(logits)
    generated = [int(next_tok.item())]
    t1 = time.perf_counter()
    for _ in range(args.new_tokens - 1):
        if generated[-1] == cfg.eos_token_id:
            break
        logits = engine.decode_token(next_tok).float()
        next_tok = pick(logits)
        generated.append(int(next_tok.item()))
    if args.device == "cuda":
        torch.cuda.synchronize()
    decode_dt = time.perf_counter() - t1

    print(args.prompt + tok.decode(generated))
    print(
        f"\n--- prefill {len(prompt_ids)} tok in {prefill_dt*1000:.1f} ms ({len(prompt_ids)/max(1e-6, prefill_dt):.1f} tok/s) | "
        f"decode {max(1, len(generated)-1)} tok in {decode_dt*1000:.1f} ms ({max(1, len(generated)-1)/max(1e-6, decode_dt):.1f} tok/s) ---"
    )


if __name__ == "__main__":
    main()

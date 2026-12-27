"""Standalone autoregressive inference with standard KV caching for the 50M Llama-3 baseline."""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from tokenizers import Tokenizer
import torch

from .config import Llama3BaselineConfig
from .data import load_tokenizer
from .model import KVCache, Llama3Baseline


@torch.no_grad()
def generate(
    model: Llama3Baseline,
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int = 40,
    device: str = "cuda",
) -> tuple[list[int], float, float]:
    model.eval()
    max_len = len(prompt_ids) + max_new_tokens + 1
    cache = KVCache.allocate(model.config, batch_size=1, max_seq_len=max_len, dtype=torch.float32, device=device)

    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    t0 = time.perf_counter()
    logits = model(ids, kv_cache=cache)[:, -1, :].float()
    if device == "cuda":
        torch.cuda.synchronize()
    prefill_dt = time.perf_counter() - t0

    def sample(l: torch.Tensor) -> torch.Tensor:
        if temperature <= 0.0:
            return l.argmax(dim=-1, keepdim=True)
        l = l / temperature
        if top_k > 0:
            vals, _ = l.topk(min(top_k, l.shape[-1]), dim=-1)
            l = l.masked_fill(l < vals[:, -1:], -torch.inf)
        return torch.multinomial(l.softmax(dim=-1), num_samples=1)

    nxt = sample(logits)
    out = [int(nxt.item())]
    t1 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if out[-1] == model.config.eos_token_id:
            break
        logits = model(nxt, kv_cache=cache)[:, -1, :].float()
        nxt = sample(logits)
        out.append(int(nxt.item()))
    if device == "cuda":
        torch.cuda.synchronize()
    decode_dt = time.perf_counter() - t1
    return out, prefill_dt, decode_dt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--tokenizer", type=Path, default=None, help="Direct path to tokenizer.json (optional)")
    p.add_argument("--prompt", type=str, default="Photosynthesis is the biological process by which plants")
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.tokenizer is not None:
        tok = Tokenizer.from_file(str(args.tokenizer))
    elif (args.data / "tokenizer.json").exists():
        tok = load_tokenizer(args.data)
    elif Path("tokenizer/tokenizer.json").exists():
        tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    else:
        raise FileNotFoundError(f"Tokenizer not found at {args.data / 'tokenizer.json'} or tokenizer/tokenizer.json")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Llama3BaselineConfig.from_dict(ckpt["config"])
    model = Llama3Baseline(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()

    prompt_ids = [cfg.bos_token_id] + tok.encode(args.prompt).ids
    gen_ids, p_dt, d_dt = generate(
        model, prompt_ids, max_new_tokens=args.new_tokens,
        temperature=args.temperature, top_k=args.top_k, device=args.device,
    )
    print(args.prompt + tok.decode(gen_ids))
    print(
        f"\n--- prefill {len(prompt_ids)} tok in {p_dt*1000:.1f} ms ({len(prompt_ids)/max(1e-6, p_dt):.1f} tok/s) | "
        f"decode {max(1, len(gen_ids)-1)} tok in {d_dt*1000:.1f} ms ({max(1, len(gen_ids)-1)/max(1e-6, d_dt):.1f} tok/s) ---"
    )


if __name__ == "__main__":
    main()

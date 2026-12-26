"""Stage-2 GTX 1660 Ti hardware gate: real VRAM and training/decode throughput for full 299.17M SmolLM v2."""
from __future__ import annotations

import argparse
import gc
import time
import torch

from smollm2 import SmolLM2, exact_parameter_budget, make_default_config
from smollm2.inference import CachedInferenceEngine
from smollm2.optim import DualOptimizerStepper, build_optimizers


def bench_train_config(
    microbatch: int,
    seq_len: int = 1024,
    accum: int = 4,
    compile_blocks: bool = False,
    precision: str = "fp32",
    warmup_steps: int = 1,
    timed_steps: int = 2,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = make_default_config()
    model = SmolLM2(cfg).cuda()
    model.gradient_checkpointing = True
    if compile_blocks:
        model.compile_compute_blocks(mode="default")

    amp = precision == "fp16"
    dense_opt, table_opt = build_optimizers(model, lr=3e-4, table_lr_multiplier=5.0)
    stepper = DualOptimizerStepper(dense_opt, table_opt, amp_enabled=amp, device_type="cuda")

    def run_update():
        stepper.zero_grad()
        model.set_collect_load(True)
        for _ in range(accum):
            ids = torch.randint(4, cfg.vocab_size, (microbatch, seq_len), device="cuda")
            ids[:, seq_len // 2] = cfg.eos_token_id
            targets = torch.randint(4, cfg.vocab_size, (microbatch, seq_len), device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss, aux = model(ids, targets)
                total = (loss + 0.01 * aux) / accum
            stepper.scale_loss(total).backward()
            stepper.coalesce_sparse_grads()
        model.set_collect_load(False)
        info = stepper.step()
        balance = model.update_router_balance()
        return info, balance, float(loss.detach().item())

    for _ in range(warmup_steps):
        info, _, _ = run_update()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    last_loss = 0.0
    last_info = {}
    last_bal = {}
    for _ in range(timed_steps):
        last_info, last_bal, last_loss = run_update()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    tokens_total = timed_steps * accum * microbatch * seq_len
    tok_per_s = tokens_total / elapsed
    peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res = torch.cuda.max_memory_reserved() / (1024**3)

    del model, dense_opt, table_opt, stepper
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "microbatch": microbatch,
        "accum": accum,
        "seq_len": seq_len,
        "compile": compile_blocks,
        "tokens_per_s": tok_per_s,
        "peak_alloc_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "stepped": last_info.get("stepped"),
        "grad_norm": last_info.get("grad_norm"),
        "scale": last_info.get("scale"),
        "loss": last_loss,
        "worst_load_ratio": last_bal.get("worst_max_mean_load"),
    }


def bench_decode(prompt_len: int = 128, new_tokens: int = 32, use_fp16: bool = True) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = make_default_config()
    model = SmolLM2(cfg).cuda().eval()
    if use_fp16:
        model = model.half()
    engine = CachedInferenceEngine(model)

    prompt = torch.randint(4, cfg.vocab_size, (1, prompt_len), device="cuda")
    # Warmup
    cache = engine.make_cache(batch_size=1, max_seq_len=prompt_len + new_tokens + 4)
    logits = engine.forward_chunk(prompt, cache)
    tok = logits[:, -1:].argmax(dim=-1)
    for _ in range(4):
        logits = engine.forward_chunk(tok, cache)
        tok = logits[:, -1:].argmax(dim=-1)
    torch.cuda.synchronize()

    # Timed run
    cache = engine.make_cache(batch_size=1, max_seq_len=prompt_len + new_tokens + 4)
    t0 = time.perf_counter()
    logits = engine.forward_chunk(prompt, cache)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    tok = logits[:, -1:].argmax(dim=-1)
    t1 = time.perf_counter()
    for _ in range(new_tokens):
        logits = engine.forward_chunk(tok, cache)
        tok = logits[:, -1:].argmax(dim=-1)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)

    del model, engine, cache
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "dtype": "fp16" if use_fp16 else "fp32",
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "prefill_ms": prefill_ms,
        "decode_tokens_per_s": new_tokens / decode_s,
        "peak_alloc_gib": peak_alloc,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--microbatches", nargs="+", type=int, default=[2, 4, 8])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seq-len", type=int, default=1024)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA required for 1660 Ti benchmark"
    cfg = make_default_config()
    budget = exact_parameter_budget(cfg)
    print(f"GPU: {torch.cuda.get_device_name(0)} | Total params: {budget['total']:,} | Active non-emb: {budget['active_non_emb']:,}")

    for mb in args.microbatches:
        accum = max(1, 32 // mb)  # keep 32,768 tokens/update at seq=1024
        try:
            res = bench_train_config(mb, seq_len=args.seq_len, accum=accum, compile_blocks=False, warmup_steps=1, timed_steps=1)
            print(
                f"[TRAIN eager   mb={mb:2d} accum={accum:2d}] "
                f"{res['tokens_per_s']:7.1f} tok/s | "
                f"alloc={res['peak_alloc_gib']:.2f} GiB | res={res['peak_reserved_gib']:.2f} GiB | "
                f"stepped={res['stepped']} | norm={res['grad_norm']:.3f} | loss={res['loss']:.3f}"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"[TRAIN eager   mb={mb:2d}] OOM")
            gc.collect()
            torch.cuda.empty_cache()

        if args.compile:
            try:
                res = bench_train_config(mb, seq_len=args.seq_len, accum=accum, compile_blocks=True, warmup_steps=1, timed_steps=1)
                print(
                    f"[TRAIN compile mb={mb:2d} accum={accum:2d}] "
                    f"{res['tokens_per_s']:7.1f} tok/s | "
                    f"alloc={res['peak_alloc_gib']:.2f} GiB | res={res['peak_reserved_gib']:.2f} GiB | "
                    f"stepped={res['stepped']} | norm={res['grad_norm']:.3f} | loss={res['loss']:.3f}"
                )
            except Exception as exc:
                print(f"[TRAIN compile mb={mb:2d}] FAILED: {exc}")
                gc.collect()
                torch.cuda.empty_cache()

    dec = bench_decode(prompt_len=128, new_tokens=32, use_fp16=True)
    print(
        f"[DECODE {dec['dtype']} prompt={dec['prompt_len']}] "
        f"prefill={dec['prefill_ms']:.1f} ms | decode={dec['decode_tokens_per_s']:.1f} tok/s | "
        f"alloc={dec['peak_alloc_gib']:.2f} GiB"
    )


if __name__ == "__main__":
    main()

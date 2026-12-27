"""Self-contained resumable trainer for the 40-layer dense Llama-3-style 50M baseline."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import inspect
import json
import math
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch

from .config import Llama3BaselineConfig, exact_parameter_budget
from .data import load_shards
from .model import Llama3Baseline


def cosine_lr(tokens: int, total_tokens: int, peak_lr: float, warmup_frac: float = 0.02, min_frac: float = 0.1) -> float:
    warmup_tokens = max(1, int(total_tokens * warmup_frac))
    if tokens < warmup_tokens:
        return peak_lr * (tokens + 1) / warmup_tokens
    progress = min(1.0, (tokens - warmup_tokens) / max(1, total_tokens - warmup_tokens))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_frac + (1.0 - min_frac) * cosine)


def build_optimizer(
    model: Llama3Baseline,
    lr: float,
    weight_decay: float = 0.1,
    fused: bool = True,
) -> tuple[torch.optim.AdamW, bool]:
    decay, no_decay = [], []
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2 and "tok_embeddings" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    all_cuda = bool(decay or no_decay) and all(p.is_cuda for p in decay + no_decay)
    supports_fused = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = bool(fused and all_cuda and supports_fused)
    kwargs: dict = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if supports_fused:
        kwargs["fused"] = use_fused
    return torch.optim.AdamW(groups, **kwargs), use_fused


@torch.no_grad()
def evaluate(
    model: Llama3Baseline,
    val_arr: np.memmap,
    seq_len: int,
    eval_batches: int,
    device: str,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_nll = 0.0
    n_tok = 0
    ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (amp_dtype is not None and device == "cuda") else nullcontext

    for b in range(eval_batches):
        start = b * seq_len
        if start + seq_len + 1 > len(val_arr):
            break
        chunk = np.asarray(val_arr[start : start + seq_len + 1], dtype=np.int64)
        ids = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        targets = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        targets = targets.masked_fill(ids == model.config.eos_token_id, -100)
        valid_n = int((targets != -100).sum().item())
        with ctx():
            loss = model(ids, targets)
        total_nll += float(loss.item()) * valid_n
        n_tok += valid_n

    model.train()
    nll = total_nll / max(1, n_tok)
    return {"val_nll": nll, "val_ppl": math.exp(min(20.0, nll)), "val_tokens": n_tok}


def save_checkpoint(
    path: Path,
    model: Llama3Baseline,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    cfg: Llama3BaselineConfig,
    tokens: int,
    step: int,
    cursor: int,
    compute_seconds: float,
    best_val_nll: float,
    extra: dict,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "config": cfg.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "tokens": tokens,
        "step": step,
        "cursor": cursor,
        "compute_seconds": compute_seconds,
        "best_val_nll": best_val_nll,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "extra": extra,
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--run", type=Path, default=Path("llama3_50m_baseline/runs/llama3_50m_300m"))
    p.add_argument("--tokens", type=int, default=300_000_000)
    p.add_argument("--lr-horizon-tokens", type=int, default=300_000_000)
    p.add_argument("--sequence", type=int, default=1024)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--sequences-per-update", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=5_000_000)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--snapshot-every", type=int, default=50_000_000)
    p.add_argument("--save-every-steps", type=int, default=25)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on the training forward/backward")
    p.add_argument(
        "--compile-mode",
        choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"],
        default="default",
    )
    p.add_argument("--no-fused-adam", action="store_true", help="Disable fused CUDA AdamW")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()

    args.run.mkdir(parents=True, exist_ok=True)
    latest = args.run / "latest.pt"
    if latest.exists() and not args.resume:
        raise SystemExit(f"{latest} exists; pass --resume to continue")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    cfg = Llama3BaselineConfig.load_json(args.config) if args.config else Llama3BaselineConfig()
    cfg.save_json(args.run / "config.json")

    train_arr, val_arr, _ = load_shards(args.data)
    if args.tokens + 1 > len(train_arr):
        raise ValueError(f"Requested {args.tokens} targets exceeds train shard length {len(train_arr) - 1}")

    raw_model = Llama3Baseline(cfg).to(args.device)
    raw_model.gradient_checkpointing = args.gradient_checkpointing
    budget = exact_parameter_budget(cfg)
    actual = sum(x.numel() for x in raw_model.parameters())
    if actual != budget["total"]:
        raise ValueError(f"Parameter mismatch: {actual} != {budget['total']}")

    optimizer, use_fused_adam = build_optimizer(
        raw_model, lr=args.lr, weight_decay=args.weight_decay, fused=(not args.no_fused_adam)
    )
    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    scaler = torch.amp.GradScaler("cuda") if (amp_dtype == torch.float16 and args.device == "cuda") else None

    tokens, step, cursor, compute_seconds = 0, 0, 0, 0.0
    best_val_nll = math.inf
    last_eval_tokens = 0
    saved_snapshots: set[int] = set()

    if args.resume and latest.exists():
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        tokens = int(ckpt["tokens"])
        step = int(ckpt["step"])
        cursor = int(ckpt["cursor"])
        compute_seconds = float(ckpt["compute_seconds"])
        best_val_nll = float(ckpt["best_val_nll"])
        extra = ckpt.get("extra", {})
        last_eval_tokens = int(extra.get("last_eval_tokens", tokens))
        saved_snapshots = set(extra.get("saved_snapshots", []))
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"])
        if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        del ckpt
        if args.device == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[RESUMED] Loaded {latest}: step={step:,} tokens={tokens:,} cursor={cursor:,} best_val_nll={best_val_nll:.4f}",
            flush=True,
        )

    train_model: torch.nn.Module = raw_model
    if args.compile:
        train_model = torch.compile(raw_model, mode=args.compile_mode)

    pause_file = args.run / "PAUSE"
    stop_requested = False
    stop_reason = ""

    def handle_stop(signum, _frame):
        nonlocal stop_requested, stop_reason
        if not stop_requested:
            stop_requested = True
            stop_reason = f"signal {signum}"
            print(f"\n[PAUSE REQUESTED via {stop_reason}] Finishing current step & saving...", flush=True)

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, handle_stop)

    snapshots: list[int] = []
    if args.snapshot_every > 0:
        m = args.snapshot_every
        while m <= args.tokens:
            if m > tokens:
                snapshots.append(m)
            m += args.snapshot_every
    if args.tokens not in snapshots and args.tokens > tokens:
        snapshots.append(args.tokens)
    snapshots.sort()

    def current_extra() -> dict:
        return {"saved_snapshots": sorted(saved_snapshots), "last_eval_tokens": last_eval_tokens}

    ctx = (lambda: torch.amp.autocast("cuda", dtype=amp_dtype)) if (amp_dtype is not None and args.device == "cuda") else nullcontext
    metrics_path = args.run / "metrics.jsonl"
    print(
        f"Starting Llama3Baseline ({actual:,} params, {cfg.n_layers}L dense) | target={args.tokens:,} tok | "
        f"precision={args.precision} | grad_ckpt={args.gradient_checkpointing} | "
        f"fused_adam={use_fused_adam} | compile={args.compile}"
        + (f" ({args.compile_mode})" if args.compile else "")
        + f" | snapshots={snapshots}",
        flush=True,
    )

    steps_this_session = 0
    while tokens < args.tokens and not stop_requested:
        if pause_file.exists():
            stop_requested = True
            stop_reason = f"pause file {pause_file}"
            break
        if args.max_steps > 0 and steps_this_session >= args.max_steps:
            break

        next_stop = min(args.tokens, snapshots[0]) if snapshots else args.tokens
        target_budget = min(args.sequences_per_update * args.sequence, next_stop - tokens)
        seq_counts: list[int] = []
        rem = target_budget
        while rem > 0:
            s_len = min(args.sequence, rem)
            seq_counts.append(s_len)
            rem -= s_len

        lr_now = cosine_lr(tokens, args.lr_horizon_tokens, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        raw_model.train()
        update_loss_t = torch.zeros((), device=args.device, dtype=torch.float32)
        update_tokens = 0

        idx = 0
        while idx < len(seq_counts):
            s_len = seq_counts[idx]
            mb = 1
            while idx + mb < len(seq_counts) and mb < args.microbatch and seq_counts[idx + mb] == s_len:
                mb += 1

            batch_ids = np.empty((mb, s_len), dtype=np.int64)
            batch_tgt = np.empty((mb, s_len), dtype=np.int64)
            for j in range(mb):
                chunk = train_arr[cursor : cursor + s_len + 1]
                batch_ids[j] = chunk[:-1]
                batch_tgt[j] = chunk[1:]
                cursor += s_len
            idx += mb

            ids_t = torch.from_numpy(batch_ids).to(args.device, non_blocking=True)
            tgt_t = torch.from_numpy(batch_tgt).to(args.device, non_blocking=True)
            tgt_t = tgt_t.masked_fill(ids_t == cfg.eos_token_id, -100)
            weight = (mb * s_len) / target_budget

            # Avoid one-off recompiles on rare snapshot-boundary short microbatches
            step_model = train_model if (mb == args.microbatch and s_len == args.sequence) else raw_model
            with ctx():
                loss = step_model(ids_t, tgt_t)
                scaled = loss * weight
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            update_loss_t = update_loss_t + loss.detach().float() * (mb * s_len)
            update_tokens += mb * s_len

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if args.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        update_loss = float(update_loss_t.item())
        compute_seconds += dt
        tokens += update_tokens
        step += 1
        steps_this_session += 1

        rec = {
            "step": step,
            "tokens": tokens,
            "lr": lr_now,
            "train_nll": update_loss / max(1, update_tokens),
            "tok_per_s": update_tokens / max(1e-6, dt),
            "grad_norm": grad_norm,
            "peak_vram_gib": (torch.cuda.max_memory_reserved() / (1024**3)) if args.device == "cuda" else 0.0,
        }

        hit_snapshot = bool(snapshots and tokens >= snapshots[0])
        if hit_snapshot or (tokens - last_eval_tokens >= args.eval_every) or tokens >= args.tokens:
            ev = evaluate(raw_model, val_arr, args.sequence, args.eval_batches, args.device, amp_dtype)
            rec.update(ev)
            last_eval_tokens = tokens
            if ev["val_nll"] < best_val_nll:
                best_val_nll = ev["val_nll"]
                save_checkpoint(
                    args.run / "best.pt", raw_model, optimizer, scaler, cfg,
                    tokens, step, cursor, compute_seconds, best_val_nll, current_extra()
                )

        with metrics_path.open("a") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"step={step:5d} tok={tokens:>11,d} nll={rec['train_nll']:.4f} "
            f"{rec['tok_per_s']:6.1f} tok/s norm={rec['grad_norm']:.2f} "
            + (f"val={rec['val_nll']:.4f} (ppl={rec['val_ppl']:.2f})" if "val_nll" in rec else ""),
            flush=True,
        )

        if hit_snapshot:
            m = snapshots.pop(0)
            saved_snapshots.add(m)
            snap_path = args.run / f"snapshot-{m}.pt"
            save_checkpoint(
                snap_path, raw_model, optimizer, scaler, cfg,
                tokens, step, cursor, compute_seconds, best_val_nll, current_extra()
            )
            print(f"[SNAPSHOT] Saved {snap_path} at step={step:,} tokens={tokens:,}", flush=True)

        if pause_file.exists() and not stop_requested:
            stop_requested = True
            stop_reason = f"pause file {pause_file}"

        hit_max_steps = args.max_steps > 0 and steps_this_session >= args.max_steps
        periodic_save = args.save_every_steps > 0 and (step % args.save_every_steps == 0)
        if hit_snapshot or periodic_save or stop_requested or hit_max_steps or tokens >= args.tokens:
            save_checkpoint(
                latest, raw_model, optimizer, scaler, cfg,
                tokens, step, cursor, compute_seconds, best_val_nll, current_extra()
            )

    if stop_requested:
        if pause_file.exists():
            try:
                pause_file.unlink()
            except OSError:
                pass
        print(
            f"[PAUSED CLEANLY] Reason: {stop_reason}. Saved {latest} at step={step:,} tokens={tokens:,}.",
            flush=True,
        )
    elif tokens >= args.tokens:
        print(f"[COMPLETED] Reached {tokens:,}/{args.tokens:,} tokens at step={step:,}.", flush=True)


if __name__ == "__main__":
    main()

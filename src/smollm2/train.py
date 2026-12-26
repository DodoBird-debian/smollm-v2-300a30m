"""Single-GPU resumable exact-token trainer for SmolLM v2 (FP16 AMP + SparseInt8AdamW)."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch

from .config import SmolLM2Config, exact_parameter_budget
from .model import SmolLM2
from .optim import DualOptimizerStepper, build_optimizers


def filehash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cosine_lr(tokens: int, total_tokens: int, peak_lr: float, warmup_frac: float = 0.02, min_frac: float = 0.1) -> float:
    warmup_tokens = max(1, int(total_tokens * warmup_frac))
    if tokens < warmup_tokens:
        return peak_lr * (tokens + 1) / warmup_tokens
    progress = min(1.0, (tokens - warmup_tokens) / max(1, total_tokens - warmup_tokens))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_frac + (1.0 - min_frac) * cosine)


@torch.no_grad()
def evaluate(
    model: SmolLM2,
    val_tokens: np.memmap,
    seq_len: int,
    eval_batches: int,
    device: str,
    amp: bool,
    run_ablations: bool = False,
) -> dict[str, float]:
    model.eval()
    total_nll = 0.0
    total_no_eng = 0.0
    total_no_ple = 0.0
    n_tok = 0
    ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if amp else nullcontext

    for b in range(eval_batches):
        start = b * seq_len
        if start + seq_len + 1 > len(val_tokens):
            break
        chunk = np.asarray(val_tokens[start : start + seq_len + 1], dtype=np.int64)
        ids = torch.from_numpy(chunk[:-1]).unsqueeze(0).to(device)
        targets = torch.from_numpy(chunk[1:]).unsqueeze(0).to(device)
        targets = targets.masked_fill(ids == model.config.eos_token_id, -100)
        valid_n = int((targets != -100).sum().item())
        with ctx():
            loss, _ = model(ids, targets)
        total_nll += float(loss.item()) * valid_n
        if run_ablations:
            with ctx():
                l_no_eng, _ = model(ids, targets, disable_engram=True)
                l_no_ple, _ = model(ids, targets, disable_ple=True)
            total_no_eng += float(l_no_eng.item()) * valid_n
            total_no_ple += float(l_no_ple.item()) * valid_n
        n_tok += valid_n

    model.train()
    nll = total_nll / max(1, n_tok)
    out = {"val_nll": nll, "val_ppl": math.exp(min(20.0, nll)), "val_tokens": n_tok}
    if run_ablations and n_tok > 0:
        nll_no_eng = total_no_eng / n_tok
        nll_no_ple = total_no_ple / n_tok
        out["val_nll_no_engram"] = nll_no_eng
        out["engram_benefit_nats"] = nll_no_eng - nll
        out["val_nll_no_ple"] = nll_no_ple
        out["ple_benefit_nats"] = nll_no_ple - nll
    return out


def save_checkpoint(
    path: Path,
    model: SmolLM2,
    stepper: DualOptimizerStepper,
    cfg: SmolLM2Config,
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
        "stepper": stepper.state_dict(),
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
    p.add_argument("--config", type=Path, default=Path("configs/smollm2_300m.json"))
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--run", type=Path, default=Path("runs/smollm2_300m"))
    p.add_argument("--tokens", type=int, default=100_000_000)
    p.add_argument("--lr-horizon-tokens", type=int, default=1_000_000_000)
    p.add_argument("--sequence", type=int, default=1024)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--sequences-per-update", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--table-lr-multiplier", type=float, default=5.0)
    p.add_argument("--index-loss-weight", type=float, default=0.01)
    p.add_argument("--balance-rate", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=5_000_000)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--save-every-steps", type=int, default=15)
    p.add_argument("--milestone-every", type=int, default=0)
    p.add_argument("--milestones", nargs="*", type=int, default=[50_000_000, 100_000_000, 150_000_000, 300_000_000, 500_000_000, 1_000_000_000])
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--compile", action="store_true")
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

    cfg = SmolLM2Config.load_json(args.config)
    manifest = json.loads((args.data / "manifest.json").read_text())
    train_arr = np.memmap(args.data / manifest["train_path"], dtype="<u2", mode="r")
    val_arr = np.memmap(args.data / manifest["val_path"], dtype="<u2", mode="r")
    if args.tokens + 1 > len(train_arr):
        raise ValueError(f"Requested {args.tokens} targets exceeds train shard length {len(train_arr) - 1}")

    model = SmolLM2(cfg).to(args.device)
    model.gradient_checkpointing = True
    budget = exact_parameter_budget(cfg)
    actual = sum(x.numel() for x in model.parameters())
    if actual != budget["total"]:
        raise ValueError(f"Parameter count mismatch: {actual} != {budget['total']}")

    dense_opt, table_opt = build_optimizers(model, lr=args.lr, table_lr_multiplier=args.table_lr_multiplier)
    amp = args.precision == "fp16" and args.device == "cuda"
    stepper = DualOptimizerStepper(dense_opt, table_opt, amp_enabled=amp, device_type=args.device)

    tokens, step, cursor, compute_seconds = 0, 0, 0, 0.0
    best_val_nll = math.inf
    last_eval_tokens = 0
    saved_milestones: set[int] = set()

    if args.resume and latest.exists():
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        stepper.load_state_dict(ckpt["stepper"])
        tokens = int(ckpt["tokens"])
        step = int(ckpt["step"])
        cursor = int(ckpt["cursor"])
        compute_seconds = float(ckpt["compute_seconds"])
        best_val_nll = float(ckpt["best_val_nll"])
        extra = ckpt.get("extra", {})
        last_eval_tokens = int(extra.get("last_eval_tokens", tokens))
        saved_milestones = set(extra.get("saved_milestones", []))
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"])
        if ckpt.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        del ckpt
        if args.device == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[RESUMED] Loaded full state from {latest}: step={step:,} tokens={tokens:,} "
            f"cursor={cursor:,} best_val_nll={best_val_nll:.4f}",
            flush=True,
        )

    if args.compile:
        model.compile_compute_blocks(mode="default")

    pause_file = args.run / "PAUSE"
    stop_requested = False
    stop_reason = ""

    def handle_stop(signum, _frame):
        nonlocal stop_requested, stop_reason
        if not stop_requested:
            stop_requested = True
            stop_reason = f"signal {signum}"
            print(
                f"\n[PAUSE REQUESTED via {stop_reason}] Finishing current step and saving full checkpoint...",
                flush=True,
            )

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, handle_stop)

    ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.float16)) if amp else nullcontext
    metrics_path = args.run / "metrics.jsonl"
    all_milestones = set(args.milestones)
    if args.milestone_every > 0:
        m = args.milestone_every
        while m <= args.tokens:
            all_milestones.add(m)
            m += args.milestone_every
    pending_milestones = sorted(m for m in all_milestones if tokens < m <= args.tokens)

    def current_extra() -> dict:
        return {
            "saved_milestones": sorted(saved_milestones),
            "last_eval_tokens": last_eval_tokens,
        }

    steps_this_session = 0
    while tokens < args.tokens and not stop_requested:
        if pause_file.exists():
            stop_requested = True
            stop_reason = f"pause file {pause_file}"
            break
        if args.max_steps > 0 and steps_this_session >= args.max_steps:
            break

        next_stop = args.tokens
        if pending_milestones:
            next_stop = min(next_stop, pending_milestones[0])

        target_budget = min(args.sequences_per_update * args.sequence, next_stop - tokens)
        # Split target_budget into equal-length sequences up to args.sequence
        seq_counts = []
        rem = target_budget
        while rem > 0:
            s_len = min(args.sequence, rem)
            seq_counts.append(s_len)
            rem -= s_len

        lr_now = cosine_lr(tokens, args.lr_horizon_tokens, args.lr)
        stepper.set_lr(lr_now, args.table_lr_multiplier)
        stepper.zero_grad()

        t0 = time.perf_counter()
        model.train()
        model.set_collect_load(True)
        update_loss = 0.0
        update_aux = 0.0
        update_tokens = 0

        # Group equal-length sequences into microbatches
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
            # Never penalize predicting the first token of an unrelated next document from <eos>
            tgt_t = tgt_t.masked_fill(ids_t == cfg.eos_token_id, -100)
            weight = (mb * s_len) / target_budget

            with ctx():
                loss, aux = model(ids_t, tgt_t)
                total = (loss + args.index_loss_weight * aux) * weight
            stepper.scale_loss(total).backward()
            stepper.coalesce_sparse_grads()

            update_loss += float(loss.detach().item()) * (mb * s_len)
            update_aux += float(aux.detach().item()) * (mb * s_len)
            update_tokens += mb * s_len

        model.set_collect_load(False)
        opt_info = stepper.step()
        bal_info = model.update_router_balance(rate=args.balance_rate)
        if args.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        compute_seconds += dt
        tokens += update_tokens
        step += 1
        steps_this_session += 1

        rec = {
            "step": step,
            "tokens": tokens,
            "lr": lr_now,
            "train_nll": update_loss / max(1, update_tokens),
            "index_kl": update_aux / max(1, update_tokens),
            "tok_per_s": update_tokens / max(1e-6, dt),
            "stepped": opt_info["stepped"],
            "grad_norm": opt_info["grad_norm"],
            "scale": opt_info["scale"],
            "worst_load": bal_info["worst_max_mean_load"],
            "zero_experts": bal_info["zero_load_experts"],
            "peak_vram_gib": (torch.cuda.max_memory_reserved() / (1024**3)) if args.device == "cuda" else 0.0,
        }

        hit_milestone = bool(pending_milestones and tokens >= pending_milestones[0])
        if hit_milestone or (tokens - last_eval_tokens >= args.eval_every) or tokens >= args.tokens:
            ev = evaluate(model, val_arr, args.sequence, args.eval_batches, args.device, amp, run_ablations=hit_milestone)
            rec.update(ev)
            last_eval_tokens = tokens
            if ev["val_nll"] < best_val_nll:
                best_val_nll = ev["val_nll"]
                save_checkpoint(
                    args.run / "best.pt",
                    model,
                    stepper,
                    cfg,
                    tokens,
                    step,
                    cursor,
                    compute_seconds,
                    best_val_nll,
                    current_extra(),
                )

        with metrics_path.open("a") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"step={step:5d} tok={tokens:>11,d} nll={rec['train_nll']:.4f} "
            f"kl={rec['index_kl']:.4f} {rec['tok_per_s']:6.1f} tok/s "
            f"norm={rec['grad_norm']:.2f} load={rec['worst_load']:.2f}x "
            + (f"val={rec['val_nll']:.4f} (ppl={rec['val_ppl']:.2f})" if "val_nll" in rec else ""),
            flush=True,
        )

        if hit_milestone:
            m = pending_milestones.pop(0)
            saved_milestones.add(m)
            save_checkpoint(
                args.run / f"milestone-{m}.pt",
                model,
                stepper,
                cfg,
                tokens,
                step,
                cursor,
                compute_seconds,
                best_val_nll,
                current_extra(),
            )
            print(f"[MILESTONE] Saved {args.run / f'milestone-{m}.pt'} at step={step:,} tokens={tokens:,}", flush=True)

        if pause_file.exists() and not stop_requested:
            stop_requested = True
            stop_reason = f"pause file {pause_file}"

        hit_max_steps = args.max_steps > 0 and steps_this_session >= args.max_steps
        periodic_save = args.save_every_steps > 0 and (step % args.save_every_steps == 0)
        if hit_milestone or periodic_save or stop_requested or hit_max_steps or tokens >= args.tokens:
            save_checkpoint(
                latest,
                model,
                stepper,
                cfg,
                tokens,
                step,
                cursor,
                compute_seconds,
                best_val_nll,
                current_extra(),
            )

    if stop_requested:
        if pause_file.exists():
            try:
                pause_file.unlink()
            except OSError:
                pass
        print(
            f"[PAUSED CLEANLY] Reason: {stop_reason}. Full state (model + dense/sparse optimizers + RNG + cursor) "
            f"saved to {latest} at step={step:,} tokens={tokens:,}. Resume anytime with --resume.",
            flush=True,
        )
    elif tokens >= args.tokens:
        print(f"[COMPLETED] Reached target {tokens:,}/{args.tokens:,} tokens at step={step:,}.", flush=True)


if __name__ == "__main__":
    main()

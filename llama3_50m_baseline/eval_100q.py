"""Full inference check (prefill, TG, KV parity, VRAM, 32K val) + exact 100-question benchmark for 50M Llama-3 baseline."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from .config import Llama3BaselineConfig
from .data import load_shards, load_tokenizer
from .model import KVCache, Llama3Baseline
from .train import evaluate


GENERAL_50: list[tuple[str, str]] = [
    ("Physics & Astronomy", "The Earth revolves around the Sun because"),
    ("Physics & Astronomy", "Gravity is a fundamental force of nature that"),
    ("Physics & Astronomy", "The speed of light in a vacuum is approximately"),
    ("Physics & Astronomy", "Isaac Newton formulated three laws of motion, the first of which states that"),
    ("Physics & Astronomy", "A solar eclipse occurs when the Moon"),
    ("Biology & Medicine", "Photosynthesis is the biological process by which plants"),
    ("Biology & Medicine", "DNA, or deoxyribonucleic acid, carries the genetic instructions that"),
    ("Biology & Medicine", "The human heart pumps oxygenated blood through arteries to"),
    ("Biology & Medicine", "Mitochondria are often called the powerhouses of the cell because they"),
    ("Biology & Medicine", "Vaccines protect the human body against infectious diseases by"),
    ("Chemistry & Earth Science", "Water is a chemical compound composed of"),
    ("Chemistry & Earth Science", "The periodic table organizes chemical elements according to their"),
    ("Chemistry & Earth Science", "Plate tectonics explains how earthquakes and volcanoes occur along"),
    ("Chemistry & Earth Science", "The water cycle describes the continuous movement of water through"),
    ("Chemistry & Earth Science", "When an acid reacts with a base in a neutralization reaction, it produces"),
    ("World History", "During the Industrial Revolution in the 18th and 19th centuries, new machines"),
    ("World History", "The Roman Empire expanded across the Mediterranean world and left a lasting legacy in"),
    ("World History", "World War II began in September 1939 when"),
    ("World History", "The invention of the printing press by Johannes Gutenberg in the 15th century"),
    ("World History", "Ancient Egypt developed along the banks of the Nile River because"),
    ("Geography", "The capital city of France is"),
    ("Geography", "The Amazon Rainforest, located primarily in South America, is famous for"),
    ("Geography", "Mount Everest, the highest mountain above sea level on Earth, is located in"),
    ("Geography", "The Pacific Ocean is the largest and deepest ocean on Earth, covering"),
    ("Geography", "The Sahara is the largest hot desert in the world, stretching across"),
    ("Math & Logic", "A prime number is a natural number greater than 1 that"),
    ("Math & Logic", "In a right triangle, the Pythagorean theorem states that the square of the hypotenuse"),
    ("Math & Logic", "The area of a circle with radius r is calculated using the formula"),
    ("Math & Logic", "If a train travels at a constant speed of 60 miles per hour for 3 hours, it travels"),
    ("Math & Logic", "Probability is a branch of mathematics that measures the likelihood of"),
    ("Technology & Computing", "A computer's central processing unit (CPU) is responsible for"),
    ("Technology & Computing", "The Internet connects billions of devices worldwide using standard protocols such as"),
    ("Technology & Computing", "Renewable energy sources such as solar panels and wind turbines generate electricity without"),
    ("Technology & Computing", "An artificial neural network learns patterns from data by adjusting"),
    ("Technology & Computing", "Electricity flows through a closed circuit when electrons move from"),
    ("Literature & Culture", "William Shakespeare was an English playwright and poet best known for plays such as"),
    ("Literature & Culture", "During the Renaissance in Italy, artists like Leonardo da Vinci and Michelangelo"),
    ("Literature & Culture", "Classical music in the Baroque and Classical periods featured composers such as"),
    ("Literature & Culture", "A metaphor is a figure of speech in literature that"),
    ("Literature & Culture", "Ancient Greek philosophy, led by thinkers such as Socrates, Plato, and Aristotle,"),
    ("Commonsense", "If you leave an ice cube on a kitchen counter on a hot summer day, it will"),
    ("Commonsense", "Regular physical exercise and a balanced diet help people maintain"),
    ("Commonsense", "When dark clouds gather and thunder rumbles in the distance, people usually"),
    ("Commonsense", "Reading books regularly improves a student's vocabulary and"),
    ("Commonsense", "Washing your hands with soap and warm water before eating is important because"),
    ("Direct Q&A", "Question: Why is the sky blue during a clear day?\nAnswer:"),
    ("Direct Q&A", "Question: What is the main difference between mammals and reptiles?\nAnswer:"),
    ("Direct Q&A", "Question: How do airplanes stay in the air?\nAnswer:"),
    ("Direct Q&A", "Question: Why do seasons change throughout the year?\nAnswer:"),
    ("Direct Q&A", "Question: What causes the ocean tides on Earth?\nAnswer:"),
]


def extract_data_prompts(
    arr: np.memmap,
    tok,
    bos_id: int,
    eos_id: int,
    count: int,
    start_offset: int,
    end_offset: int,
    prompt_toks: int = 20,
    ref_toks: int = 36,
) -> list[dict]:
    """Extract identical <bos>-started documents evenly across [start_offset, end_offset]."""
    prompts = []
    positions = np.linspace(start_offset, end_offset - 65536, count, dtype=np.int64)
    for idx_i, pos in enumerate(positions):
        window = arr[int(pos) : int(pos) + 65536]
        bos_locs = np.where(window == bos_id)[0]
        if len(bos_locs) == 0:
            continue
        for b_loc in bos_locs:
            doc_start = int(pos) + int(b_loc) + 1
            tail = arr[doc_start : doc_start + 256]
            eos_locs = np.where(tail == eos_id)[0]
            doc_len = int(eos_locs[0]) if len(eos_locs) > 0 else len(tail)
            if doc_len >= prompt_toks + ref_toks:
                p_ids = tail[:prompt_toks].astype(np.int64).tolist()
                r_ids = tail[prompt_toks : prompt_toks + ref_toks].astype(np.int64).tolist()
                p_text = tok.decode(p_ids).strip()
                r_text = tok.decode(r_ids).strip()
                if len(p_text) >= 25:
                    prompts.append({
                        "index": idx_i + 1,
                        "offset_tok": doc_start,
                        "prompt_ids": [bos_id] + p_ids,
                        "ref_ids": r_ids,
                        "prompt_text": p_text,
                        "ref_text": r_text,
                    })
                    break
    return prompts


@torch.no_grad()
def benchmark_prefill_tg_and_parity(model: Llama3Baseline) -> dict:
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    cache = KVCache.allocate(model.config, batch_size=1, max_seq_len=1024, dtype=torch.float32, device="cuda")

    # 1. Exact eager vs KV-cached parity (64 prefill + 32 decode)
    torch.manual_seed(123)
    seq = torch.randint(4, model.config.vocab_size - 4, (1, 96), device="cuda")
    eager_logits = model(seq).float()

    cache.reset()
    p_logits = model(seq[:, :64], kv_cache=cache).float()
    max_prefill_diff = float((p_logits - eager_logits[:, :64, :]).abs().max().item())

    dec_diffs = []
    for t in range(64, 96):
        step_logits = model(seq[:, t : t + 1], kv_cache=cache).float()
        dec_diffs.append(float((step_logits - eager_logits[:, t : t + 1, :]).abs().max().item()))
    max_decode_diff = max(dec_diffs)

    # 2. Prefill throughput at 128, 512, 960
    prefill_bench = {}
    for plen in (128, 512, 960):
        inp = torch.randint(4, model.config.vocab_size - 4, (1, plen), device="cuda")
        cache.reset()
        _ = model(inp, kv_cache=cache)
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            cache.reset()
            t0 = time.perf_counter()
            _ = model(inp, kv_cache=cache)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        prefill_bench[str(plen)] = {"ms": round(med * 1000.0, 2), "tok_per_s": round(plen / med, 1)}

    # 3. Single-stream Token Generation (TG) speed across 128 tokens (standard KV cache)
    prompt = torch.randint(4, model.config.vocab_size - 4, (1, 32), device="cuda")
    cache.reset()
    tok_t = model(prompt, kv_cache=cache)[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    tg_rates = []
    for _ in range(3):
        cache.reset()
        _ = model(prompt, kv_cache=cache)
        nxt = tok_t
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(128):
            nxt = model(nxt, kv_cache=cache)[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tg_rates.append(128.0 / dt)
    med_tg = float(np.median(tg_rates))
    peak_vram_gib = torch.cuda.max_memory_reserved() / (1024**3)
    return {
        "max_prefill_diff": max_prefill_diff,
        "max_decode_diff": max_decode_diff,
        "prefill": prefill_bench,
        "tg_128_tok_per_s_median": round(med_tg, 1),
        "tg_ms_per_tok": round(1000.0 / med_tg, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
    }


@torch.no_grad()
def generate_one(
    model: Llama3Baseline,
    cache: KVCache,
    prompt_ids: list[int],
    eos_id: int,
    new_tokens: int = 48,
    temperature: float = 0.65,
    top_k: int = 40,
    rep_penalty: float = 1.15,
    gen_rng: torch.Generator | None = None,
) -> tuple[list[int], float, float]:
    cache.reset()
    ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    t0 = time.perf_counter()
    logits = model(ids, kv_cache=cache)[:, -1, :].float()
    torch.cuda.synchronize()
    prefill_dt = time.perf_counter() - t0

    seen: list[int] = list(prompt_ids)

    def sample_next(l: torch.Tensor) -> torch.Tensor:
        l = l.clone()
        if rep_penalty != 1.0 and seen:
            uniq = torch.tensor(list(set(seen[-64:])), dtype=torch.long, device=l.device)
            vals = l[0, uniq]
            l[0, uniq] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
        if temperature <= 0.0:
            return l.argmax(dim=-1, keepdim=True)
        l = l / temperature
        if top_k > 0:
            v, _ = l.topk(min(top_k, l.shape[-1]), dim=-1)
            l = l.masked_fill(l < v[:, -1:], -torch.inf)
        return torch.multinomial(l.softmax(dim=-1), num_samples=1, generator=gen_rng)

    nxt = sample_next(logits)
    gen = [int(nxt.item())]
    seen.append(gen[-1])

    t1 = time.perf_counter()
    for _ in range(new_tokens - 1):
        if gen[-1] == eos_id:
            break
        logits = model(nxt, kv_cache=cache)[:, -1, :].float()
        nxt = sample_next(logits)
        tid = int(nxt.item())
        gen.append(tid)
        seen.append(tid)
    torch.cuda.synchronize()
    decode_dt = time.perf_counter() - t1
    return gen, prefill_dt, decode_dt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("llama3_50m_baseline/runs/llama3_50m_300m/latest.pt"))
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--out-dir", type=Path, default=Path("llama3_50m_baseline/runs/llama3_50m_300m/eval_100q"))
    p.add_argument("--new-tokens", type=int, default=48)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_arr, val_arr, _ = load_shards(args.data)
    tok = load_tokenizer(args.data)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = Llama3BaselineConfig.from_dict(ckpt["config"])
    meta = {
        "step": int(ckpt["step"]),
        "tokens": int(ckpt["tokens"]),
        "cursor": int(ckpt["cursor"]),
        "compute_hours": round(float(ckpt["compute_seconds"]) / 3600.0, 2),
        "best_val_nll": round(float(ckpt["best_val_nll"]), 4),
    }
    print("Paused 50M baseline checkpoint:", json.dumps(meta), flush=True)

    model = Llama3Baseline(cfg)
    model.load_state_dict(ckpt["model"])
    del ckpt
    model = model.cuda().eval()

    print("Evaluating 32K held-out val...", flush=True)
    val_32k = evaluate(model, val_arr, seq_len=1024, eval_batches=32, device="cuda", amp_dtype=None)
    print("32K Val:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in val_32k.items()}), flush=True)

    print("Benchmarking prefill, TG, KV-cache parity, and VRAM...", flush=True)
    inf = benchmark_prefill_tg_and_parity(model)
    print("Inference benchmark:", json.dumps(inf), flush=True)

    # Exact same 100 prompts as the 300M model eval (25 unseen val + 25 train[0..185M] + 50 general)
    val_prompts = extract_data_prompts(val_arr, tok, cfg.bos_token_id, cfg.eos_token_id, 25, 40_000, len(val_arr) - 2048)
    train_prompts = extract_data_prompts(train_arr, tok, cfg.bos_token_id, cfg.eos_token_id, 25, 10_000, 185_000_000)
    assert len(val_prompts) == 25 and len(train_prompts) == 25

    cache = KVCache.allocate(cfg, batch_size=1, max_seq_len=1024, dtype=torch.float32, device="cuda")
    gen_rng = torch.Generator(device="cuda")
    gen_rng.manual_seed(42)

    results = []
    t_q0 = time.perf_counter()
    tot_tok = 0
    tot_dec = 0.0

    for i, item in enumerate(val_prompts, 1):
        g_ids, _, d_dt = generate_one(model, cache, item["prompt_ids"], cfg.eos_token_id, args.new_tokens, 0.65, 40, 1.15, gen_rng)
        tot_tok += max(0, len(g_ids) - 1)
        tot_dec += d_dt
        results.append({
            "q_num": len(results) + 1, "split": "data_val_unseen",
            "category": f"Val Doc #{i} (offset {item['offset_tok']:,})",
            "prompt": item["prompt_text"], "response": tok.decode(g_ids).strip(),
            "ground_truth": item["ref_text"], "gen_tokens": len(g_ids),
        })

    for i, item in enumerate(train_prompts, 1):
        g_ids, _, d_dt = generate_one(model, cache, item["prompt_ids"], cfg.eos_token_id, args.new_tokens, 0.65, 40, 1.15, gen_rng)
        tot_tok += max(0, len(g_ids) - 1)
        tot_dec += d_dt
        results.append({
            "q_num": len(results) + 1, "split": "data_train_seen",
            "category": f"Train Doc #{i} (offset {item['offset_tok'] / 1e6:.1f}M)",
            "prompt": item["prompt_text"], "response": tok.decode(g_ids).strip(),
            "ground_truth": item["ref_text"], "gen_tokens": len(g_ids),
        })

    for cat, pr in GENERAL_50:
        p_ids = [cfg.bos_token_id] + tok.encode(pr).ids
        g_ids, _, d_dt = generate_one(model, cache, p_ids, cfg.eos_token_id, args.new_tokens, 0.65, 40, 1.15, gen_rng)
        tot_tok += max(0, len(g_ids) - 1)
        tot_dec += d_dt
        results.append({
            "q_num": len(results) + 1, "split": "general", "category": cat,
            "prompt": pr, "response": tok.decode(g_ids).strip(),
            "ground_truth": None, "gen_tokens": len(g_ids),
        })

    wall_s = time.perf_counter() - t_q0
    batch_stats = {
        "total_questions": len(results),
        "total_wall_s": round(wall_s, 2),
        "total_decoded_tokens": tot_tok,
        "avg_tg_tok_per_s": round(tot_tok / max(1e-6, tot_dec), 1),
    }
    print("100Q batch done:", json.dumps(batch_stats), flush=True)

    payload = {"checkpoint": meta, "val_32k": val_32k, "inference": inf, "batch_100q": batch_stats, "results": results}
    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2))

    # Write clean full 100-question markdown table
    def clean(s: str | None) -> str:
        return "" if s is None else s.replace("\n", " ↵ ").replace("|", "\\|")

    md = [
        f"# Llama-3 50M Dense 40L Baseline — Inference Check & 100-Question Eval @ {meta['tokens']/1e6:.2f}M Tokens\n",
        f"- **Checkpoint:** `step {meta['step']:,}` | **`{meta['tokens']:,}` tokens** (`{meta['compute_hours']:.2f}` compute hrs)",
        f"- **32K Held-Out Val:** **`NLL {val_32k['val_nll']:.4f}` / `PPL {val_32k['val_ppl']:.2f}`** (`{val_32k['val_tokens']:,}` valid tokens)",
        f"- **KV-Cache Parity:** prefill `max_diff = {inf['max_prefill_diff']:.2e}` | decode `max_diff = {inf['max_decode_diff']:.2e}`",
        f"- **Prefill Speed (`128 / 512 / 960`):** **`{inf['prefill']['128']['tok_per_s']:,.1f}` / `{inf['prefill']['512']['tok_per_s']:,.1f}` / `{inf['prefill']['960']['tok_per_s']:,.1f} tok/s`**",
        f"- **Token Generation (`TG`, `128` tok):** **`{inf['tg_128_tok_per_s_median']:.1f} tok/s`** (`{inf['tg_ms_per_tok']:.2f} ms/tok`) | 100Q batch avg: **`{batch_stats['avg_tg_tok_per_s']:.1f} tok/s`** (`{batch_stats['total_wall_s']:.1f}s`)",
        f"- **Peak Inference VRAM:** **`{inf['peak_vram_gib']:.3f} GiB`**\n",
    ]
    for sp, title in [
        ("data_val_unseen", "Part A — 25 Unseen Validation Data Prompts (`val.bin`)"),
        ("data_train_seen", "Part B — 25 Train Data Prompts (`train.bin`, `0 → 185M`)"),
        ("general", "Part C — 50 General Knowledge, Reasoning & Q&A Prompts"),
    ]:
        md.append(f"## {title}\n")
        if sp == "general":
            md.append("| # | Category | Prompt | 50M Dense Baseline Response |")
            md.append("|---:|---|---|---|")
            for r in results:
                if r["split"] == sp:
                    md.append(f"| {r['q_num']} | {r['category']} | {clean(r['prompt'])} | {clean(r['response'])} |")
        else:
            md.append("| # | Source | Prompt | 50M Dense Baseline Response | Ground Truth |")
            md.append("|---:|---|---|---|---|")
            for r in results:
                if r["split"] == sp:
                    md.append(f"| {r['q_num']} | {r['category']} | {clean(r['prompt'])} | {clean(r['response'])} | {clean(r['ground_truth'])} |")
        md.append("")
    (args.out_dir / "all_100_responses.md").write_text("\n".join(md) + "\n")
    print(f"Saved {args.out_dir / 'results.json'} and {args.out_dir / 'all_100_responses.md'}", flush=True)


if __name__ == "__main__":
    main()

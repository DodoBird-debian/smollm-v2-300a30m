"""Full inference verification + 100-question benchmark (50 from data + 50 general) on paused SmolLM v2 checkpoint."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from tokenizers import Tokenizer

from smollm2 import SmolLM2, SmolLM2Config
from smollm2.fast_inference import FastInferenceEngine


GENERAL_50: list[tuple[str, str]] = [
    # 1. Physics & Astronomy (5)
    ("Physics & Astronomy", "The Earth revolves around the Sun because"),
    ("Physics & Astronomy", "Gravity is a fundamental force of nature that"),
    ("Physics & Astronomy", "The speed of light in a vacuum is approximately"),
    ("Physics & Astronomy", "Isaac Newton formulated three laws of motion, the first of which states that"),
    ("Physics & Astronomy", "A solar eclipse occurs when the Moon"),
    # 2. Biology & Medicine (5)
    ("Biology & Medicine", "Photosynthesis is the biological process by which plants"),
    ("Biology & Medicine", "DNA, or deoxyribonucleic acid, carries the genetic instructions that"),
    ("Biology & Medicine", "The human heart pumps oxygenated blood through arteries to"),
    ("Biology & Medicine", "Mitochondria are often called the powerhouses of the cell because they"),
    ("Biology & Medicine", "Vaccines protect the human body against infectious diseases by"),
    # 3. Chemistry & Earth Science (5)
    ("Chemistry & Earth Science", "Water is a chemical compound composed of"),
    ("Chemistry & Earth Science", "The periodic table organizes chemical elements according to their"),
    ("Chemistry & Earth Science", "Plate tectonics explains how earthquakes and volcanoes occur along"),
    ("Chemistry & Earth Science", "The water cycle describes the continuous movement of water through"),
    ("Chemistry & Earth Science", "When an acid reacts with a base in a neutralization reaction, it produces"),
    # 4. World History (5)
    ("World History", "During the Industrial Revolution in the 18th and 19th centuries, new machines"),
    ("World History", "The Roman Empire expanded across the Mediterranean world and left a lasting legacy in"),
    ("World History", "World War II began in September 1939 when"),
    ("World History", "The invention of the printing press by Johannes Gutenberg in the 15th century"),
    ("World History", "Ancient Egypt developed along the banks of the Nile River because"),
    # 5. Geography & Capitals (5)
    ("Geography", "The capital city of France is"),
    ("Geography", "The Amazon Rainforest, located primarily in South America, is famous for"),
    ("Geography", "Mount Everest, the highest mountain above sea level on Earth, is located in"),
    ("Geography", "The Pacific Ocean is the largest and deepest ocean on Earth, covering"),
    ("Geography", "The Sahara is the largest hot desert in the world, stretching across"),
    # 6. Math & Logic (5)
    ("Math & Logic", "A prime number is a natural number greater than 1 that"),
    ("Math & Logic", "In a right triangle, the Pythagorean theorem states that the square of the hypotenuse"),
    ("Math & Logic", "The area of a circle with radius r is calculated using the formula"),
    ("Math & Logic", "If a train travels at a constant speed of 60 miles per hour for 3 hours, it travels"),
    ("Math & Logic", "Probability is a branch of mathematics that measures the likelihood of"),
    # 7. Technology & Computing (5)
    ("Technology & Computing", "A computer's central processing unit (CPU) is responsible for"),
    ("Technology & Computing", "The Internet connects billions of devices worldwide using standard protocols such as"),
    ("Technology & Computing", "Renewable energy sources such as solar panels and wind turbines generate electricity without"),
    ("Technology & Computing", "An artificial neural network learns patterns from data by adjusting"),
    ("Technology & Computing", "Electricity flows through a closed circuit when electrons move from"),
    # 8. Literature, Art & Music (5)
    ("Literature & Culture", "William Shakespeare was an English playwright and poet best known for plays such as"),
    ("Literature & Culture", "During the Renaissance in Italy, artists like Leonardo da Vinci and Michelangelo"),
    ("Literature & Culture", "Classical music in the Baroque and Classical periods featured composers such as"),
    ("Literature & Culture", "A metaphor is a figure of speech in literature that"),
    ("Literature & Culture", "Ancient Greek philosophy, led by thinkers such as Socrates, Plato, and Aristotle,"),
    # 9. Everyday Commonsense & Cause-Effect (5)
    ("Commonsense", "If you leave an ice cube on a kitchen counter on a hot summer day, it will"),
    ("Commonsense", "Regular physical exercise and a balanced diet help people maintain"),
    ("Commonsense", "When dark clouds gather and thunder rumbles in the distance, people usually"),
    ("Commonsense", "Reading books regularly improves a student's vocabulary and"),
    ("Commonsense", "Washing your hands with soap and warm water before eating is important because"),
    # 10. Direct Q&A Format (5)
    ("Direct Q&A", "Question: Why is the sky blue during a clear day?\nAnswer:"),
    ("Direct Q&A", "Question: What is the main difference between mammals and reptiles?\nAnswer:"),
    ("Direct Q&A", "Question: How do airplanes stay in the air?\nAnswer:"),
    ("Direct Q&A", "Question: Why do seasons change throughout the year?\nAnswer:"),
    ("Direct Q&A", "Question: What causes the ocean tides on Earth?\nAnswer:"),
]


def extract_data_prompts(
    arr: np.memmap,
    tok: Tokenizer,
    bos_id: int,
    eos_id: int,
    count: int,
    start_offset: int,
    end_offset: int,
    prompt_toks: int = 20,
    ref_toks: int = 36,
) -> list[dict]:
    """Extract clean <bos>-started documents evenly across [start_offset, end_offset]."""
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


def generate_one(
    engine: FastInferenceEngine,
    prompt_ids: list[int],
    eos_id: int,
    new_tokens: int = 48,
    temperature: float = 0.65,
    top_k: int = 40,
    rep_penalty: float = 1.15,
    gen_rng: torch.Generator | None = None,
) -> tuple[list[int], float, float]:
    ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
    t0 = time.perf_counter()
    logits = engine.prefill(ids)[:, -1, :].float()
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
        probs = l.softmax(dim=-1)
        return torch.multinomial(probs, num_samples=1, generator=gen_rng)

    nxt = sample_next(logits)
    generated = [int(nxt.item())]
    seen.append(generated[-1])

    t1 = time.perf_counter()
    for _ in range(new_tokens - 1):
        if generated[-1] == eos_id:
            break
        logits = engine.decode_token(nxt).float()
        nxt = sample_next(logits)
        tok_id = int(nxt.item())
        generated.append(tok_id)
        seen.append(tok_id)
    torch.cuda.synchronize()
    decode_dt = time.perf_counter() - t1
    return generated, prefill_dt, decode_dt


@torch.no_grad()
def eval_32k_and_ablations(model: SmolLM2, val_arr: np.memmap, seq_len: int = 1024, batches: int = 32) -> dict:
    model.eval()
    totals = {"full": 0.0, "no_loop": 0.0, "no_engram": 0.0, "no_ple": 0.0}
    n_tok = 0
    for b in range(batches):
        start = b * seq_len
        chunk = np.asarray(val_arr[start : start + seq_len + 1], dtype=np.int64)
        ids = torch.from_numpy(chunk[:-1]).unsqueeze(0).cuda()
        tgt = torch.from_numpy(chunk[1:]).unsqueeze(0).cuda()
        tgt = tgt.masked_fill(ids == model.config.eos_token_id, -100)
        valid = int((tgt != -100).sum().item())
        l_full, _ = model(ids, tgt)
        orig_r = model.config.loop_repeats
        model.config.loop_repeats = 1
        l_noloop, _ = model(ids, tgt)
        model.config.loop_repeats = orig_r
        l_noeng, _ = model(ids, tgt, disable_engram=True)
        l_nople, _ = model(ids, tgt, disable_ple=True)
        totals["full"] += float(l_full.item()) * valid
        totals["no_loop"] += float(l_noloop.item()) * valid
        totals["no_engram"] += float(l_noeng.item()) * valid
        totals["no_ple"] += float(l_nople.item()) * valid
        n_tok += valid
    out = {k: v / max(1, n_tok) for k, v in totals.items()}
    return {
        "tokens": n_tok,
        "full_nll": out["full"],
        "full_ppl": math.exp(out["full"]),
        "no_loop_nll": out["no_loop"],
        "no_loop_ppl": math.exp(out["no_loop"]),
        "loop_delta_nats": out["no_loop"] - out["full"],
        "no_engram_nll": out["no_engram"],
        "no_engram_ppl": math.exp(out["no_engram"]),
        "engram_delta_nats": out["no_engram"] - out["full"],
        "no_ple_nll": out["no_ple"],
        "no_ple_ppl": math.exp(out["no_ple"]),
        "ple_delta_nats": out["no_ple"] - out["full"],
    }


@torch.no_grad()
def verify_inference_parity_and_speed(model: SmolLM2, engine: FastInferenceEngine) -> dict:
    # 1. Exact eager vs FastInferenceEngine parity (prefill 64 + decode 32)
    torch.manual_seed(123)
    seq = torch.randint(4, model.config.vocab_size - 4, (1, 96), device="cuda")
    eager_logits = model(seq).float()

    p_logits = engine.prefill(seq[:, :64]).float()
    max_prefill_diff = float((p_logits - eager_logits[:, :64, :]).abs().max().item())

    dec_diffs = []
    for t in range(64, 96):
        step_logits = engine.decode_token(seq[:, t : t + 1]).float()
        dec_diffs.append(float((step_logits - eager_logits[:, t : t + 1, :]).abs().max().item()))
    max_decode_diff = max(dec_diffs)

    # 2. Prefill throughput across lengths 128, 512, 960
    prefill_bench = {}
    for plen in (128, 512, 960):
        inp = torch.randint(4, model.config.vocab_size - 4, (1, plen), device="cuda")
        # Warmup
        _ = engine.prefill(inp)
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = engine.prefill(inp)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        prefill_bench[str(plen)] = {"ms": round(med * 1000.0, 2), "tok_per_s": round(plen / med, 1)}

    # 3. Single-stream CUDA-graphed decode benchmark (128 tokens)
    prompt = torch.randint(4, model.config.vocab_size - 4, (1, 32), device="cuda")
    tok_t = engine.prefill(prompt)[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    dec_rates = []
    for _ in range(3):
        _ = engine.prefill(prompt)
        nxt = tok_t
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(128):
            nxt = engine.decode_token(nxt).argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        dec_rates.append(128.0 / dt)
    med_dec = float(np.median(dec_rates))

    peak_vram_gib = torch.cuda.max_memory_reserved() / (1024**3)
    return {
        "max_prefill_diff": max_prefill_diff,
        "max_decode_diff": max_decode_diff,
        "prefill": prefill_bench,
        "decode_128_tok_per_s_median": round(med_dec, 1),
        "decode_ms_per_tok": round(1000.0 / med_dec, 2),
        "peak_vram_gib": round(peak_vram_gib, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/smollm2_300m/latest.pt"))
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/smollm2_300m/eval_paused"))
    p.add_argument("--new-tokens", type=int, default=48)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    train_arr = np.memmap(args.data / "train.bin", dtype="<u2", mode="r")
    val_arr = np.memmap(args.data / "val.bin", dtype="<u2", mode="r")

    print(f"Loading paused checkpoint {args.checkpoint}...", flush=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_meta = {
        "step": int(ckpt["step"]),
        "tokens": int(ckpt["tokens"]),
        "cursor": int(ckpt["cursor"]),
        "compute_hours": round(float(ckpt["compute_seconds"]) / 3600.0, 2),
        "best_val_nll": round(float(ckpt["best_val_nll"]), 4),
        "saved_milestones": ckpt.get("extra", {}).get("saved_milestones", []),
        "dense_opt_keys": len(ckpt["stepper"]["dense_opt"]["state"]),
        "sparse_opt_tables": len(ckpt["stepper"]["table_opt"]["state"]),
        "sparse_dtypes_ok": all(
            st["m_q"].dtype == torch.int8 and st["s_q"].dtype == torch.uint8 and st["step"].dtype == torch.int32
            for st in ckpt["stepper"]["table_opt"]["state"].values()
        ),
    }
    print("Checkpoint integrity:", json.dumps(ckpt_meta), flush=True)

    cfg = SmolLM2Config.from_dict(ckpt["config"])
    model = SmolLM2(cfg)
    model.load_state_dict(ckpt["model"])
    del ckpt
    model = model.cuda().eval()

    print("Running 32K held-out val + 3-way ablations (Loop / Engram / PLE)...", flush=True)
    val_32k = eval_32k_and_ablations(model, val_arr, seq_len=1024, batches=32)
    print("32K Val & Ablations:", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in val_32k.items()}), flush=True)

    torch.cuda.reset_peak_memory_stats()
    print("Building FastInferenceEngine & capturing CUDA decode graph...", flush=True)
    engine = FastInferenceEngine(model, max_seq_len=1024, use_compile=True)
    engine.capture_decode_graph()

    print("Verifying exact parity & prefill/decode throughput...", flush=True)
    inf_bench = verify_inference_parity_and_speed(model, engine)
    print("Inference benchmark:", json.dumps(inf_bench), flush=True)

    # Prepare 100 prompts: 25 unseen val.bin + 25 seen train.bin + 50 general
    val_prompts = extract_data_prompts(
        val_arr, tok, cfg.bos_token_id, cfg.eos_token_id, count=25, start_offset=40_000, end_offset=len(val_arr) - 2048
    )
    seen_end = min(ckpt_meta["cursor"] - 4096, 185_000_000)
    train_prompts = extract_data_prompts(
        train_arr, tok, cfg.bos_token_id, cfg.eos_token_id, count=25, start_offset=10_000, end_offset=seen_end
    )
    assert len(val_prompts) == 25 and len(train_prompts) == 25, f"Got {len(val_prompts)} val, {len(train_prompts)} train"

    gen_rng = torch.Generator(device="cuda")
    gen_rng.manual_seed(42)

    all_results: list[dict] = []
    t_q0 = time.perf_counter()
    total_gen_toks = 0
    total_dec_s = 0.0

    print("Running 25 unseen validation-data prompts...", flush=True)
    for i, item in enumerate(val_prompts, 1):
        gen_ids, p_dt, d_dt = generate_one(
            engine, item["prompt_ids"], cfg.eos_token_id, new_tokens=args.new_tokens,
            temperature=0.65, top_k=40, rep_penalty=1.15, gen_rng=gen_rng
        )
        total_gen_toks += max(0, len(gen_ids) - 1)
        total_dec_s += d_dt
        all_results.append({
            "q_num": len(all_results) + 1,
            "split": "data_val_unseen",
            "category": f"Val Doc #{i} (offset {item['offset_tok']:,})",
            "prompt": item["prompt_text"],
            "response": tok.decode(gen_ids).strip(),
            "ground_truth": item["ref_text"],
            "gen_tokens": len(gen_ids),
        })

    print("Running 25 seen training-data prompts...", flush=True)
    for i, item in enumerate(train_prompts, 1):
        gen_ids, p_dt, d_dt = generate_one(
            engine, item["prompt_ids"], cfg.eos_token_id, new_tokens=args.new_tokens,
            temperature=0.65, top_k=40, rep_penalty=1.15, gen_rng=gen_rng
        )
        total_gen_toks += max(0, len(gen_ids) - 1)
        total_dec_s += d_dt
        all_results.append({
            "q_num": len(all_results) + 1,
            "split": "data_train_seen",
            "category": f"Train Doc #{i} (offset {item['offset_tok'] / 1e6:.1f}M)",
            "prompt": item["prompt_text"],
            "response": tok.decode(gen_ids).strip(),
            "ground_truth": item["ref_text"],
            "gen_tokens": len(gen_ids),
        })

    print("Running 50 general knowledge & Q&A prompts...", flush=True)
    for cat, prompt_str in GENERAL_50:
        p_ids = [cfg.bos_token_id] + tok.encode(prompt_str).ids
        gen_ids, p_dt, d_dt = generate_one(
            engine, p_ids, cfg.eos_token_id, new_tokens=args.new_tokens,
            temperature=0.65, top_k=40, rep_penalty=1.15, gen_rng=gen_rng
        )
        total_gen_toks += max(0, len(gen_ids) - 1)
        total_dec_s += d_dt
        all_results.append({
            "q_num": len(all_results) + 1,
            "split": "general",
            "category": cat,
            "prompt": prompt_str,
            "response": tok.decode(gen_ids).strip(),
            "ground_truth": None,
            "gen_tokens": len(gen_ids),
        })

    total_q_s = time.perf_counter() - t_q0
    batch_stats = {
        "total_questions": len(all_results),
        "total_wall_s": round(total_q_s, 2),
        "total_decoded_tokens": total_gen_toks,
        "avg_decode_tok_per_s": round(total_gen_toks / max(1e-6, total_dec_s), 1),
    }
    print("100-question batch finished:", json.dumps(batch_stats), flush=True)

    payload = {
        "checkpoint": ckpt_meta,
        "val_32k": val_32k,
        "inference": inf_bench,
        "batch_100q": batch_stats,
        "results": all_results,
    }
    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved full JSON to {args.out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()

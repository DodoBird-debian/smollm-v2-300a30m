"""English completion, knowledge probe, and Engram/PLE ablation evaluator for SmolLM v2."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

from smollm2 import SmolLM2, SmolLM2Config
from smollm2.inference import CachedInferenceEngine
from smollm2.train import evaluate


ENGLISH_PROBES = [
    ("capital_france", "The capital of France is"),
    ("sunrise", "The sun rises in the"),
    ("water_formula", "The chemical formula for water is"),
    ("gravity", "Isaac Newton is famous for describing the law of"),
    ("photosynthesis", "Plants convert sunlight into chemical energy through a process called"),
    ("continents", "The largest continent on Earth is"),
    ("dna", "In biology, genetic information is stored in molecules called"),
    ("boiling_point", "At standard atmospheric pressure, pure water boils at"),
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--new-tokens", type=int, default=48)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    manifest = json.loads((args.data / "manifest.json").read_text())
    val_arr = np.memmap(args.data / manifest["val_path"], dtype="<u2", mode="r")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = SmolLM2Config.from_dict(ckpt["config"])
    model = SmolLM2(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()

    metrics = evaluate(
        model,
        val_arr,
        seq_len=args.seq_len,
        eval_batches=args.eval_batches,
        device=args.device,
        amp=(args.device == "cuda"),
        run_ablations=True,
    )
    print("=== Held-Out Validation & Memory Ablations ===")
    print(f"Tokens trained:  {ckpt.get('tokens', 0):,}")
    print(f"Val NLL / PPL:   {metrics['val_nll']:.4f} / {metrics['val_ppl']:.2f}")
    print(
        f"No Engram NLL:   {metrics['val_nll_no_engram']:.4f} "
        f"(Engram delta: {metrics['engram_benefit_nats']:+.4f} nats)"
    )
    print(
        f"No PLE NLL:      {metrics['val_nll_no_ple']:.4f} "
        f"(PLE delta:    {metrics['ple_benefit_nats']:+.4f} nats)"
    )

    print("\n=== English Probes (Greedy, Cached) ===")
    engine = CachedInferenceEngine(model)
    for name, prompt in ENGLISH_PROBES:
        ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=args.device)
        out = engine.generate(ids, max_new_tokens=args.new_tokens, temperature=0.0)
        cont = tok.decode(out[0, ids.shape[1] :].tolist()).replace("\n", "\\n")
        print(f"[{name:16s}] {prompt} -> {cont}")


if __name__ == "__main__":
    main()

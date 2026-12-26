"""Audit FineWeb-Edu tokenizer quality, EOS packing, token distribution, and Engram compression."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

from smollm2.config import SmolLM2Config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--config", type=Path, default=Path("configs/smollm2_300m.json"))
    p.add_argument("--sample-tokens", type=int, default=200_000)
    args = p.parse_args()

    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    manifest = json.loads((args.data / "manifest.json").read_text())
    cfg = SmolLM2Config.load_json(args.config)
    train_arr = np.memmap(args.data / manifest["train_path"], dtype="<u2", mode="r")
    val_arr = np.memmap(args.data / manifest["val_path"], dtype="<u2", mode="r")

    print("=== Tokenizer & Special IDs ===")
    print(f"Vocab size: {tok.get_vocab_size()} (config: {cfg.vocab_size})")
    for sp in ("<pad>", "<bos>", "<eos>", "<unk>"):
        print(f"  {sp:6s} -> id={tok.token_to_id(sp)}")
    print(f"Engram compressed vocab size: {max(cfg.engram_token_map) + 1} / {cfg.vocab_size} "
          f"({100.0 * (max(cfg.engram_token_map) + 1) / cfg.vocab_size:.1f}%)")

    # Round-trip fidelity on clean English sentences
    probes = [
        "The Earth revolves around the Sun once every 365.25 days.",
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen.",
        "In 1969, Apollo 11 landed the first humans on the Moon.",
    ]
    for s in probes:
        enc = tok.encode(s).ids
        dec = tok.decode(enc)
        assert dec == s, f"Round-trip mismatch: {s!r} != {dec!r}"
    print(f"Round-trip fidelity: PASS ({len(probes)}/{len(probes)})")

    # Inspect train & val distributions
    eos_id = tok.token_to_id("<eos>")
    pad_id = tok.token_to_id("<pad>")
    unk_id = tok.token_to_id("<unk>")
    for name, arr in (("train", train_arr), ("val", val_arr)):
        n = min(args.sample_tokens, len(arr))
        sl = np.asarray(arr[:n], dtype=np.int64)
        eos_pos = np.where(sl == eos_id)[0]
        doc_lens = np.diff(np.concatenate(([-1], eos_pos))) if len(eos_pos) > 0 else np.array([n])
        unique_toks = len(np.unique(sl))
        text_sample = tok.decode(sl[:20_000].tolist())
        chars_per_tok = len(text_sample) / 20_000
        print(f"\n=== {name.upper()} Split Audit (first {n:,} of {len(arr):,} tokens) ===")
        print(f"  Unique tokens seen: {unique_toks:,} / {tok.get_vocab_size():,} | chars/tok: {chars_per_tok:.2f}")
        print(f"  PAD count: {int((sl == pad_id).sum())} | UNK count: {int((sl == unk_id).sum())} | EOS count: {len(eos_pos)}")
        print(f"  Doc length (tokens): min={int(doc_lens.min())}, median={int(np.median(doc_lens))}, "
              f"mean={float(doc_lens.mean()):.1f}, p95={int(np.percentile(doc_lens, 95))}, max={int(doc_lens.max())}")
        # Check cross-boundary sample
        if len(eos_pos) >= 2:
            e0 = int(eos_pos[0])
            lo, hi = max(0, e0 - 12), min(n, e0 + 13)
            before = tok.decode(sl[lo:e0].tolist())
            after = tok.decode(sl[e0 + 1 : hi].tolist())
            print(f"  First EOS boundary @{e0}: ...{before!r} <eos> {after!r}...")


if __name__ == "__main__":
    main()

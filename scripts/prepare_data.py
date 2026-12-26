"""Stream shuffled FineWeb-Edu, train 16,384 English BPE on 500MB random sample, pack <bos>..doc..<eos> shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from smollm2.config import SmolLM2Config, exact_parameter_budget
from smollm2.engram import build_compressed_token_map


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_validation_doc(text: str, mod: int = 50) -> bool:
    """Deterministic 2% held-out document split by content hash."""
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod == 0


def train_tokenizer(
    output_path: Path,
    vocab_size: int = 16384,
    sample_mb: int = 500,
    seed: int = 42,
    shuffle_buffer: int = 10_000,
) -> Tokenizer:
    target_bytes = sample_mb * 1_000_000
    print(
        f"Streaming randomly shuffled FineWeb-Edu ({sample_mb} MB target across shards, seed={seed}) "
        f"to train {vocab_size}-token English BPE tokenizer...",
        flush=True,
    )
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    def text_iter():
        collected = 0
        docs = 0
        next_log = 50_000_000
        for row in ds:
            txt = row["text"].strip()
            if not txt:
                continue
            if is_validation_doc(txt):
                continue
            b_len = len(txt.encode("utf-8", errors="ignore"))
            yield txt
            collected += b_len
            docs += 1
            if collected >= next_log:
                print(f"  Tokenizer stream: {collected / 1e6:.1f} / {sample_mb} MB ({docs:,} docs)", flush=True)
                next_log += 50_000_000
            if collected >= target_bytes:
                break
        print(f"  Tokenizer corpus collected: {collected / 1e6:.1f} MB ({docs:,} docs). Training BPE...", flush=True)

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(text_iter(), trainer=trainer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(output_path))
    assert tok.get_vocab_size() == vocab_size
    assert tok.token_to_id("<pad>") == 0
    assert tok.token_to_id("<bos>") == 1
    assert tok.token_to_id("<eos>") == 2
    assert tok.token_to_id("<unk>") == 3
    return tok


def pack_shards(
    tok: Tokenizer,
    out_dir: Path,
    train_tokens: int,
    val_tokens: int,
    seed: int = 1337,
    shuffle_buffer: int = 10_000,
) -> dict:
    bos_id = tok.token_to_id("<bos>")
    eos_id = tok.token_to_id("<eos>")
    train_path = out_dir / "train.bin"
    val_path = out_dir / "val.bin"

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    train_buf: list[int] = []
    val_buf: list[int] = []
    train_written = 0
    val_written = 0
    flush_size = 1_000_000

    with train_path.open("wb") as tf, val_path.open("wb") as vf:
        for row in ds:
            txt = row["text"].strip()
            if not txt:
                continue
            val_doc = is_validation_doc(txt)
            if val_doc and val_written >= val_tokens:
                continue
            if not val_doc and train_written >= train_tokens:
                if val_written >= val_tokens:
                    break
                continue

            # Explicit <bos> ...doc... <eos> framing so document starts are clean & <eos>->next is masked
            ids = [bos_id] + tok.encode(txt).ids + [eos_id]
            if val_doc:
                need = val_tokens - val_written
                val_buf.extend(ids[:need])
                val_written += min(len(ids), need)
                if len(val_buf) >= flush_size or val_written >= val_tokens:
                    np.asarray(val_buf, dtype="<u2").tofile(vf)
                    val_buf.clear()
            else:
                need = train_tokens - train_written
                train_buf.extend(ids[:need])
                train_written += min(len(ids), need)
                if len(train_buf) >= flush_size or train_written >= train_tokens:
                    np.asarray(train_buf, dtype="<u2").tofile(tf)
                    train_buf.clear()
                    print(f"Packed train={train_written:,}/{train_tokens:,} | val={val_written:,}/{val_tokens:,}", flush=True)

            if train_written >= train_tokens and val_written >= val_tokens:
                break

        if train_buf:
            np.asarray(train_buf, dtype="<u2").tofile(tf)
        if val_buf:
            np.asarray(val_buf, dtype="<u2").tofile(vf)

    return {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "subset": "sample-10BT",
        "vocab_size": tok.get_vocab_size(),
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "doc_framing": "<bos> doc <eos>",
        "shuffled_seed": seed,
        "train_path": "train.bin",
        "val_path": "val.bin",
        "train_tokens": train_written,
        "val_tokens": val_written,
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--config-out", type=Path, default=Path("configs/smollm2_300m.json"))
    p.add_argument("--train-tokens", type=int, default=150_000_000)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--tokenizer-mb", type=int, default=500)
    p.add_argument("--tokenizer-seed", type=int, default=42)
    p.add_argument("--pack-seed", type=int, default=1337)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tok_path = args.out / "tokenizer.json"
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"Loaded existing tokenizer from {tok_path} (vocab={tok.get_vocab_size()})", flush=True)
    else:
        tok = train_tokenizer(
            tok_path,
            vocab_size=16384,
            sample_mb=args.tokenizer_mb,
            seed=args.tokenizer_seed,
            shuffle_buffer=args.shuffle_buffer,
        )

    token_map = build_compressed_token_map(tok)
    cfg = SmolLM2Config(engram_token_map=token_map)
    budget = exact_parameter_budget(cfg)
    cfg.save_json(args.config_out)
    print(f"Saved frozen model config to {args.config_out} (total params={budget['total']:,})", flush=True)

    manifest = pack_shards(
        tok,
        args.out,
        train_tokens=args.train_tokens + 1,
        val_tokens=args.val_tokens + 1,
        seed=args.pack_seed,
        shuffle_buffer=args.shuffle_buffer,
    )
    manifest["tokenizer_mb"] = args.tokenizer_mb
    manifest["tokenizer_seed"] = args.tokenizer_seed
    manifest["tokenizer_sha256"] = sha256_file(tok_path)
    manifest["config_sha256"] = sha256_file(args.config_out)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Done. Manifest written to {args.out / 'manifest.json'}", flush=True)
    # Clean exit without waiting on datasets background HTTP streaming threads
    os._exit(0)


if __name__ == "__main__":
    main()

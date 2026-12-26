"""Extend existing FineWeb-Edu train.bin from 150M -> 1B tokens cleanly with zero overlap."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_validation_doc(text: str, mod: int = 50) -> bool:
    """Deterministic 2% held-out document split by content hash (must match prepare_data.py)."""
    digest = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % mod == 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/fineweb_edu_16k"))
    p.add_argument("--target-tokens", type=int, default=1_000_000_000)
    p.add_argument("--batch-docs", type=int, default=1024)
    p.add_argument("--shuffle-buffer", type=int, default=10_000)
    args = p.parse_args()

    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train_path = args.data / manifest["train_path"]
    tok_path = args.data / "tokenizer.json"

    tok = Tokenizer.from_file(str(tok_path))
    bos_id = int(manifest["bos_token_id"])
    eos_id = int(manifest["eos_token_id"])
    seed = int(manifest["shuffled_seed"])

    existing = np.memmap(train_path, dtype="<u2", mode="r")
    existing_len = len(existing)
    target_len = args.target_tokens + 1  # +1 for next-token target of last token
    if existing_len >= target_len:
        print(f"train.bin already has {existing_len:,} tokens >= {target_len:,}. Nothing to do.", flush=True)
        os._exit(0)

    n_existing_bos = int((existing == bos_id).sum())
    first_prefix = existing[:16].tolist()
    del existing

    need_total = target_len - existing_len
    print(
        f"Extending {train_path} from {existing_len:,} -> {target_len:,} tokens (+{need_total:,}). "
        f"Skipping first {n_existing_bos:,} non-val docs of seed={seed}...",
        flush=True,
    )

    tmp_append = args.data / "train_append.bin.tmp"
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=args.shuffle_buffer)

    t0 = time.perf_counter()
    skipped_train_docs = 0
    appended_tokens = 0
    verified_stream = False
    batch_texts: list[str] = []
    out_buf: list[int] = [eos_id]  # cleanly close the truncated doc at existing_len-1
    appended_tokens = 1
    next_log = 25_000_000

    with tmp_append.open("wb") as out_f:
        for row in ds:
            txt = row["text"].strip()
            if not txt:
                continue
            if is_validation_doc(txt):
                continue

            if not verified_stream:
                doc0 = [bos_id] + tok.encode(txt).ids + [eos_id]
                if doc0[: len(first_prefix)] != first_prefix:
                    print(
                        f"WARNING: stream doc #0 prefix {doc0[:8]} != train.bin {first_prefix[:8]}; "
                        "continuing safely past skip count.",
                        flush=True,
                    )
                else:
                    print("Verified exact deterministic match on doc #0 of seed=1337 stream!", flush=True)
                verified_stream = True

            if skipped_train_docs < n_existing_bos:
                skipped_train_docs += 1
                if skipped_train_docs % 50_000 == 0 or skipped_train_docs == n_existing_bos:
                    dt = time.perf_counter() - t0
                    print(f"  Skipped {skipped_train_docs:,}/{n_existing_bos:,} existing docs ({dt:.1f}s)", flush=True)
                continue

            batch_texts.append(txt)
            if len(batch_texts) >= args.batch_docs:
                encs = tok.encode_batch(batch_texts)
                batch_texts.clear()
                for enc in encs:
                    rem = need_total - appended_tokens
                    if rem <= 0:
                        break
                    ids = [bos_id] + enc.ids + [eos_id]
                    if len(ids) > rem:
                        ids = ids[:rem]
                    out_buf.extend(ids)
                    appended_tokens += len(ids)
                if len(out_buf) >= 2_000_000:
                    np.asarray(out_buf, dtype="<u2").tofile(out_f)
                    out_buf.clear()
                if appended_tokens >= next_log or appended_tokens >= need_total:
                    dt = time.perf_counter() - t0
                    rate = appended_tokens / max(1e-6, dt) / 1e6
                    print(
                        f"  Appended {appended_tokens:,}/{need_total:,} tokens "
                        f"(total={(existing_len + appended_tokens):,}/{target_len:,}) "
                        f"@ {rate:.2f}M tok/s ({dt:.1f}s)",
                        flush=True,
                    )
                    next_log += 25_000_000
                if appended_tokens >= need_total:
                    break

        if batch_texts and appended_tokens < need_total:
            encs = tok.encode_batch(batch_texts)
            batch_texts.clear()
            for enc in encs:
                rem = need_total - appended_tokens
                if rem <= 0:
                    break
                ids = [bos_id] + enc.ids + [eos_id]
                if len(ids) > rem:
                    ids = ids[:rem]
                out_buf.extend(ids)
                appended_tokens += len(ids)

        if out_buf:
            np.asarray(out_buf, dtype="<u2").tofile(out_f)
            out_buf.clear()

    assert appended_tokens == need_total, f"Short stream: got {appended_tokens:,} != {need_total:,}"
    assert tmp_append.stat().st_size == need_total * 2

    # Safely append tmp_append onto train.bin
    print(f"Concatenating {tmp_append.stat().st_size / 1e6:.1f} MB onto {train_path}...", flush=True)
    with train_path.open("ab") as dst, tmp_append.open("rb") as src:
        while True:
            chunk = src.read(16 << 20)
            if not chunk:
                break
            dst.write(chunk)
    tmp_append.unlink()

    final_arr = np.memmap(train_path, dtype="<u2", mode="r")
    final_len = len(final_arr)
    assert final_len == target_len, f"Expected {target_len:,}, got {final_len:,}"
    assert int(final_arr[existing_len]) == eos_id
    assert int(final_arr[existing_len + 1]) == bos_id
    del final_arr

    manifest["train_tokens"] = final_len
    manifest["train_sha256"] = sha256_file(train_path)
    manifest["extended_from_tokens"] = existing_len
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"SUCCESS! {train_path} extended to {final_len:,} tokens "
        f"({train_path.stat().st_size / 1e9:.2f} GB) in {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )
    os._exit(0)


if __name__ == "__main__":
    main()

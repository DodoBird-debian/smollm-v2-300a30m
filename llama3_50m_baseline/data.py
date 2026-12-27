"""Minimal standalone data-loading & tokenizer utilities for the 50M Llama-3 baseline.

Reused generic data assets (read-only):
  - Reads the existing FineWeb-Edu uint16 binary shards (`../data/fineweb_edu_16k/train.bin`, `val.bin`)
    and frozen 16,384 English BPE tokenizer (`../data/fineweb_edu_16k/tokenizer.json`) via standard
    `numpy.memmap` and HuggingFace `tokenizers.Tokenizer` so the 50M baseline trains and evaluates on
    the exact same 300M tokens and vocabulary as the 300M experimental model.
  - Zero code is imported from the `smollm2` package.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer


def load_shards(data_dir: Path) -> tuple[np.memmap, np.memmap, dict]:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    train_arr = np.memmap(data_dir / manifest["train_path"], dtype="<u2", mode="r")
    val_arr = np.memmap(data_dir / manifest["val_path"], dtype="<u2", mode="r")
    return train_arr, val_arr, manifest


def load_tokenizer(data_dir: Path) -> Tokenizer:
    return Tokenizer.from_file(str(data_dir / "tokenizer.json"))

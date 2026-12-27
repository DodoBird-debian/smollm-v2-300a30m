"""Configuration and exact parameter budget for the 40-layer dense Llama-3-style 50M baseline."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass
class Llama3BaselineConfig:
    """Boring, conventional, dense decoder-only Transformer inspired by Llama 3.

    Every one of the 40 layers uses ordinary full multi-head causal self-attention,
    RoPE, RMSNorm, dense SwiGLU FFN, and standard single-stream residual connections.
    """

    name: str = "llama3-50m-40l-dense-baseline"
    vocab_size: int = 16384
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    n_layers: int = 40
    dim: int = 256
    n_heads: int = 4
    intermediate_size: int = 1024
    tie_word_embeddings: bool = False  # Original Llama 3 uses separate input emb & lm_head

    norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    max_seq_len: int = 2048

    def __post_init__(self) -> None:
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Llama3BaselineConfig":
        return cls(**data)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load_json(cls, path: Path) -> "Llama3BaselineConfig":
        return cls.from_dict(json.loads(path.read_text()))


def exact_parameter_budget(cfg: Llama3BaselineConfig) -> dict[str, int]:
    """Compute exact integer parameter counts by component."""
    tok_embeddings = cfg.vocab_size * cfg.dim
    lm_head = 0 if cfg.tie_word_embeddings else cfg.vocab_size * cfg.dim

    # Per-layer full MHA (wq, wk, wv, wo, no biases)
    attn_per_layer = 4 * cfg.dim * cfg.dim
    attn_total = cfg.n_layers * attn_per_layer

    # Per-layer dense SwiGLU FFN (w_gate, w_up, w_down, no biases)
    ffn_per_layer = 3 * cfg.dim * cfg.intermediate_size
    ffn_total = cfg.n_layers * ffn_per_layer

    # RMSNorm: 2 per layer + 1 final norm
    norms_per_layer = 2 * cfg.dim
    norms_total = cfg.n_layers * norms_per_layer + cfg.dim

    per_layer = attn_per_layer + ffn_per_layer + norms_per_layer
    non_embedding = attn_total + ffn_total + norms_total
    total = tok_embeddings + lm_head + non_embedding

    return {
        "tok_embeddings": tok_embeddings,
        "lm_head": lm_head,
        "attention_per_layer": attn_per_layer,
        "attention_total": attn_total,
        "ffn_per_layer": ffn_per_layer,
        "ffn_total": ffn_total,
        "norms_total": norms_total,
        "per_layer_total": per_layer,
        "non_embedding": non_embedding,
        "total": total,
    }

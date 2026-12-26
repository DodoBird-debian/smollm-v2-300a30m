"""Configuration schema, prime allocation, and exact parameter budget for SmolLM v2."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any


def generate_engram_primes(
    layer_ids: list[int],
    max_ngram_size: int = 4,
    n_heads: int = 8,
    start_prime: int = 130303,
) -> list[list[list[int]]]:
    """Generate disjoint prime bucket sizes per Engram layer, n-gram order, and head."""
    seen: set[int] = set()
    primes: list[list[list[int]]] = []
    current = start_prime - 1
    for _ in layer_ids:
        layer_primes: list[list[int]] = []
        for _ in range(2, max_ngram_size + 1):
            order_primes: list[int] = []
            for _ in range(n_heads):
                current += 1
                while current in seen or current < 2 or any(
                    current % d == 0 for d in range(2, math.isqrt(current) + 1)
                ):
                    current += 1
                seen.add(current)
                order_primes.append(current)
            layer_primes.append(order_primes)
        primes.append(layer_primes)
    return primes


def default_compress_ratios(encoder_layers: int = 20, decoder_layers: int = 20) -> list[int]:
    if encoder_layers < 2:
        raise ValueError("encoder_layers must be >= 2 for SWA prelude")
    return [0, 0] + [2] * (encoder_layers - 2) + [1] * decoder_layers


def default_ple_layer_ids() -> list[int]:
    # All 18 CSA2 encoder layers (2..19) + 8 non-looped decoder refresh layers (25..28, 33..36)
    return list(range(2, 20)) + list(range(25, 29)) + list(range(33, 37))


@dataclass
class SmolLM2Config:
    name: str = "smollm2-300m-ds41-ple-loop"
    vocab_size: int = 16384
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    tie_word_embeddings: bool = True

    dim: int = 256
    n_layers: int = 40
    encoder_layers: int = 20
    decoder_layers: int = 20

    # Attention (CSA2 + SWA)
    n_heads: int = 4
    head_dim: int = 64
    rope_head_dim: int = 16
    q_lora_rank: int = 64
    norm_eps: float = 1e-6
    window_size: int = 128
    compress_ratios: list[int] = field(default_factory=default_compress_ratios)
    kv_source_layers: list[int] = field(default_factory=lambda: [2, 8, 14, 20])
    index_source_layers: list[int] = field(
        default_factory=lambda: [2, 8, 14, 20, 21, 25, 29, 33, 37]
    )
    index_n_heads: int = 2
    index_head_dim: int = 32
    index_topk: int = 64
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 128
    candidate_block_size: int = 8
    rope_theta: float = 10000.0
    compress_rope_theta: float = 40000.0

    # MoE FFN
    n_routed_experts: int = 16
    n_activated_experts: int = 2
    routed_inter_dim: int = 176
    shared_inter_dim: int = 128

    # mHC (2-stream exact closed-form Sinkhorn)
    hc_mult: int = 2
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # Looped Decoder Groups
    loop_groups: list[list[int]] = field(
        default_factory=lambda: [[21, 22, 23, 24], [29, 30, 31, 32]]
    )
    loop_repeats: int = 2

    # Unigram PLE (Gemma-4 context-gated)
    ple_enabled: bool = True
    ple_layer_ids: list[int] = field(default_factory=default_ple_layer_ids)
    ple_dim: int = 224
    ple_dropout: float = 0.1

    # Engram N-gram (DeepSeek V4.1 Flash + Pre-normed Causal Conv1D)
    engram_enabled: bool = True
    engram_layer_ids: list[int] = field(default_factory=lambda: [1, 14])
    engram_n_heads: int = 8
    engram_head_dim: int = 16
    engram_max_ngram_size: int = 4
    engram_prime_start: int = 130303
    engram_conv_kernel: int = 4
    engram_dropout: float = 0.1
    engram_primes: list[list[list[int]]] = field(default_factory=list)
    engram_token_map: list[int] = field(default_factory=list)

    max_seq_len: int = 2048

    def __post_init__(self) -> None:
        if self.encoder_layers + self.decoder_layers != self.n_layers:
            raise ValueError("encoder_layers + decoder_layers must equal n_layers")
        if len(self.compress_ratios) != self.n_layers:
            raise ValueError("compress_ratios length must equal n_layers")
        if self.n_heads * self.head_dim != self.dim:
            raise ValueError("n_heads * head_dim must equal dim for full-rank wo")
        if self.rope_head_dim % 2 != 0 or self.rope_head_dim > self.head_dim:
            raise ValueError("rope_head_dim must be even and <= head_dim")
        if self.rope_head_dim > self.index_head_dim:
            raise ValueError("rope_head_dim must be <= index_head_dim")
        if self.loop_repeats < 1:
            raise ValueError("loop_repeats must be >= 1")
        # Validate disjoint, contiguous loop groups
        seen_loop: set[int] = set()
        for grp in self.loop_groups:
            if not grp:
                raise ValueError("empty loop group")
            if grp != list(range(grp[0], grp[0] + len(grp))):
                raise ValueError(f"loop group must be contiguous: {grp}")
            for layer_id in grp:
                if layer_id in seen_loop:
                    raise ValueError(f"overlapping loop layer {layer_id}")
                if layer_id in self.kv_source_layers:
                    raise ValueError(f"looped layer {layer_id} cannot own global KV cache")
                if layer_id in self.ple_layer_ids and self.ple_enabled:
                    raise ValueError(f"looped layer {layer_id} should not also have PLE")
                seen_loop.add(layer_id)
        if self.engram_enabled:
            if not self.engram_primes:
                self.engram_primes = generate_engram_primes(
                    self.engram_layer_ids,
                    self.engram_max_ngram_size,
                    self.engram_n_heads,
                    self.engram_prime_start,
                )
            if not self.engram_token_map:
                self.engram_token_map = list(range(self.vocab_size))
            if len(self.engram_token_map) != self.vocab_size:
                raise ValueError("engram_token_map length must match vocab_size")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SmolLM2Config":
        return cls(**data)

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path: str | Path) -> "SmolLM2Config":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @property
    def effective_layers(self) -> int:
        looped = sum(len(g) for g in self.loop_groups)
        return self.n_layers + looped * (self.loop_repeats - 1)

    def layer_loop_group(self, layer_idx: int) -> int | None:
        for g_idx, grp in enumerate(self.loop_groups):
            if layer_idx in grp:
                return g_idx
        return None


def make_default_config() -> SmolLM2Config:
    return SmolLM2Config()


def exact_parameter_budget(c: SmolLM2Config) -> dict[str, int]:
    """Compute exact trainable parameter counts matching SmolLM2 tensor shapes."""
    d, L, hc = c.dim, c.n_layers, c.hc_mult
    emb = c.vocab_size * d
    moe_routed = L * c.n_routed_experts * 3 * d * c.routed_inter_dim
    moe_shared = L * 3 * d * c.shared_inter_dim
    routers = L * d * c.n_routed_experts

    # Full-rank wo: (n_heads * head_dim) -> d
    attn_per = (
        d * c.q_lora_rank
        + c.q_lora_rank
        + c.q_lora_rank * (c.n_heads * c.head_dim)
        + d * c.head_dim
        + c.head_dim
        + (c.n_heads * c.head_dim) * d
        + c.n_heads
    )
    attn_total = L * attn_per

    comp_total = 0
    for layer in c.kv_source_layers:
        ratio = c.compress_ratios[layer]
        comp_total += (2 * d * c.head_dim + c.head_dim) if ratio > 1 else (d * c.head_dim + c.head_dim)

    idx_total = 0
    for layer in c.index_source_layers:
        idx_total += c.q_lora_rank * (c.index_n_heads * c.index_head_dim) + d * c.index_n_heads
        if layer in c.kv_source_layers:
            idx_total += c.head_dim * c.index_head_dim + c.index_head_dim

    mhc_count = (2 + hc) * hc
    mhc_per = 2 * (mhc_count * (hc * d) + mhc_count + 3)
    mhc_total = L * mhc_per
    norms_total = L * 2 * d + d
    loop_total = len(c.loop_groups) * (c.loop_repeats * d + 1)

    backbone = (
        emb + moe_routed + moe_shared + routers + attn_total + comp_total + idx_total + mhc_total + norms_total + loop_total
    )

    ple_tables = 0
    ple_proj = 0
    if c.ple_enabled:
        n_ple = len(c.ple_layer_ids)
        ple_tables = n_ple * c.vocab_size * c.ple_dim
        ple_proj = n_ple * (d * c.ple_dim + c.ple_dim * d + d + hc)

    engram_tables = 0
    engram_proj = 0
    if c.engram_enabled:
        n_orders = c.engram_max_ngram_size - 1
        concat_dim = n_orders * c.engram_n_heads * c.engram_head_dim
        for layer_primes in c.engram_primes:
            rows = sum(sum(order) for order in layer_primes)
            engram_tables += rows * c.engram_head_dim
            engram_proj += (
                concat_dim * (d * (hc + 1))
                + 2 * hc * d
                + d * c.engram_conv_kernel
                + d
                + d
                + hc
            )

    dense_total = backbone + ple_proj + engram_proj
    sparse_total = ple_tables + engram_tables
    total = dense_total + sparse_total

    # Active non-embedding parameters across effective layers
    L_eff = c.effective_layers
    looped_indexers = sum(
        1 for grp in c.loop_groups for layer in grp if layer in c.index_source_layers
    )
    active_ffn = L_eff * (
        c.n_activated_experts * 3 * d * c.routed_inter_dim + 3 * d * c.shared_inter_dim + d * c.n_routed_experts
    )
    active_attn_mhc = (
        L_eff * (attn_per + mhc_per + 2 * d)
        + comp_total
        + idx_total
        + looped_indexers * (c.loop_repeats - 1) * (c.q_lora_rank * c.index_n_heads * c.index_head_dim + d * c.index_n_heads)
    )
    active_non_emb = active_ffn + active_attn_mhc + ple_proj + engram_proj + d

    return {
        "tied_embed": emb,
        "moe_routed": moe_routed,
        "moe_shared": moe_shared,
        "routers": routers,
        "attention": attn_total,
        "compressors": comp_total,
        "indexers": idx_total,
        "mhc": mhc_total,
        "norms_and_loop": norms_total + loop_total,
        "backbone": backbone,
        "ple_tables": ple_tables,
        "ple_proj": ple_proj,
        "ple_total": ple_tables + ple_proj,
        "engram_tables": engram_tables,
        "engram_proj": engram_proj,
        "engram_total": engram_tables + engram_proj,
        "dense_total": dense_total,
        "sparse_total": sparse_total,
        "total": total,
        "active_non_emb": active_non_emb,
        "active_incl_head": active_non_emb + emb,
    }

"""Conventional 40-layer dense Llama-3-style decoder-only Transformer with standard KV caching."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import Llama3BaselineConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def precompute_rope_cos_sin(
    max_seq_len: int,
    head_dim: int,
    theta: float = 500000.0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard rotary position embedding cos/sin tables of shape [max_seq_len, head_dim // 2]."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to x of shape [B, n_heads, T, head_dim] using cos/sin of shape [T, head_dim // 2]."""
    x_f = x.float()
    x1 = x_f[..., 0::2]
    x2 = x_f[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, head_dim // 2]
    s = sin.unsqueeze(0).unsqueeze(0)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(x.dtype)


@dataclass
class KVCache:
    """Standard per-layer contiguous KV cache for autoregressive inference."""

    k: list[torch.Tensor]
    v: list[torch.Tensor]
    seq_len: int = 0

    @classmethod
    def allocate(
        cls,
        cfg: Llama3BaselineConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> "KVCache":
        cap = max_seq_len or cfg.max_seq_len
        shape = (batch_size, cfg.n_heads, cap, cfg.head_dim)
        k = [torch.empty(shape, dtype=dtype, device=device) for _ in range(cfg.n_layers)]
        v = [torch.empty(shape, dtype=dtype, device=device) for _ in range(cfg.n_layers)]
        return cls(k=k, v=v, seq_len=0)

    def reset(self) -> None:
        self.seq_len = 0


class CausalSelfAttention(nn.Module):
    """Standard full multi-head causal self-attention with RoPE and standard KV caching."""

    def __init__(self, cfg: Llama3BaselineConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dim = cfg.dim

        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            end_pos = past_len + T
            kv_cache.k[self.layer_idx][:, :, past_len:end_pos, :] = k
            kv_cache.v[self.layer_idx][:, :, past_len:end_pos, :] = v
            k_full = kv_cache.k[self.layer_idx][:, :, :end_pos, :]
            v_full = kv_cache.v[self.layer_idx][:, :, :end_pos, :]
        else:
            k_full = k
            v_full = v

        # Ordinary full causal self-attention over the entire context
        if kv_cache is None or past_len == 0:
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=(T > 1))
        elif T == 1:
            # Single-token decode attends to all cached positions [0 .. past_len]
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
        else:
            # Multi-token chunked continuation with explicit full causal mask
            total_k = past_len + T
            q_pos = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos  # [T, total_k] bool
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=causal_mask)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)


class SwiGLUFFN(nn.Module):
    """Standard dense SwiGLU feed-forward network."""

    def __init__(self, cfg: Llama3BaselineConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.w_up = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.w_down = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Standard pre-RMSNorm decoder Transformer block with ordinary residual connections."""

    def __init__(self, cfg: Llama3BaselineConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        past_len: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, kv_cache=kv_cache, past_len=past_len)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Llama3Baseline(nn.Module):
    """40-layer dense Llama-3-style decoder-only Transformer (~50.35M parameters)."""

    def __init__(self, cfg: Llama3BaselineConfig) -> None:
        super().__init__()
        self.config = cfg
        self.gradient_checkpointing = False

        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_cos_sin(cfg.max_seq_len, cfg.head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        # Standard GPT/Llama residual-scaled initialization for 40-layer stability
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        nn.init.normal_(self.tok_embeddings.weight, mean=0.0, std=0.02)
        if not self.config.tie_word_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for block in self.layers:
            nn.init.normal_(block.attn.wq.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.wk.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.wv.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.w_gate.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.ffn.w_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)

    def _get_rope(self, start_pos: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        end_pos = start_pos + seq_len
        if end_pos > self.rope_cos.shape[0]:
            cos, sin = precompute_rope_cos_sin(end_pos, self.config.head_dim, theta=self.config.rope_theta, device=device)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        return self.rope_cos[start_pos:end_pos], self.rope_sin[start_pos:end_pos]

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        chunk_size: int = 1024,
    ) -> torch.Tensor:
        """Forward pass.

        - If `targets is None`: returns logits `[B, T, vocab_size]` (supports `kv_cache`).
        - If `targets is not None`: returns scalar cross-entropy loss (chunked to save VRAM).
        """
        _, T = ids.shape
        past_len = kv_cache.seq_len if kv_cache is not None else 0
        cos, sin = self._get_rope(past_len, T, ids.device)

        x = self.tok_embeddings(ids)
        for block in self.layers:
            if self.training and self.gradient_checkpointing and kv_cache is None:
                x = checkpoint(block, x, cos, sin, None, 0, use_reentrant=False)
            else:
                x = block(x, cos, sin, kv_cache=kv_cache, past_len=past_len)

        if kv_cache is not None:
            kv_cache.seq_len = past_len + T

        x = self.norm(x)
        if targets is None:
            return self.lm_head(x)

        # Chunked cross-entropy avoids materializing full [B*T, V] FP32 logits simultaneously
        h = x.flatten(0, 1)
        y = targets.flatten()
        valid_count = (y != -100).sum().clamp_min(1)
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, len(y), chunk_size):
            h_chunk = h[start : start + chunk_size]
            y_chunk = y[start : start + chunk_size]
            logits_chunk = self.lm_head(h_chunk).float()
            loss = loss + F.cross_entropy(logits_chunk, y_chunk, ignore_index=-100, reduction="sum")
        return loss / valid_count

"""Gemma-4-style context-gated Unigram Per-Layer Embeddings (PLE)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import SmolLM2Config
from .engram import RMSNorm


class UnigramPLEFusion(nn.Module):
    """Compilable context-gated residual fusion using fresh post-FFN stream mean collapse."""

    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.dropout = config.ple_dropout
        self.gate_proj = nn.Linear(config.dim, config.ple_dim, bias=False)
        self.up_proj = nn.Linear(config.ple_dim, config.dim, bias=False)
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.stream_scale = nn.Parameter(torch.full((config.hc_mult,), 0.1))

    def forward(self, x: torch.Tensor, ple_vec: torch.Tensor) -> torch.Tensor:
        e = F.dropout(ple_vec, p=self.dropout, training=self.training) if self.dropout > 0.0 else ple_vec
        # Fresh post-FFN collapse (never reuses stale pre-FFN collapse weights)
        h = x.float().mean(dim=-2).to(x.dtype)
        delta = self.norm(self.up_proj(F.gelu(self.gate_proj(h)) * e))
        scale = self.stream_scale.float()[None, None, :, None]
        return (x.float() + scale * delta.float().unsqueeze(-2)).to(x.dtype)


class UnigramPLE(nn.Module):
    """Sparse per-layer unigram table (eager) + compilable Gemma-4 context-gated fusion."""

    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.embed = nn.Embedding(config.vocab_size, config.ple_dim, sparse=True)
        self.fusion = UnigramPLEFusion(config)

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed(ids)

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.fusion(x, self.lookup(ids))

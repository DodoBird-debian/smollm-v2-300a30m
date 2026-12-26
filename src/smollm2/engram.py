"""DeepSeek V4.1 Flash Engram N-gram memory with strict EOS boundary masking and pre-normed causal Conv1D."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import SmolLM2Config


def compute_doc_ids(ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Assign monotonically increasing document IDs; EOS belongs to the document it ends."""
    if ids.shape[1] == 0:
        return torch.zeros_like(ids, dtype=torch.long)
    is_eos = (ids == eos_id).to(torch.long)
    return F.pad(is_eos[:, :-1].cumsum(dim=-1), (1, 0), value=0)


def build_compressed_token_map(tokenizer) -> list[int]:
    """DeepSeek V4.1 Flash NFKC/lowercase/whitespace token-compression map."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    known: dict[str, int] = {}
    mapping: list[int] = []
    for token_id in range(tokenizer.get_vocab_size()):
        raw = tokenizer.decode([token_id], skip_special_tokens=False)
        key = tokenizer.id_to_token(token_id) if "\ufffd" in raw else (normalizer.normalize_str(raw) or raw)
        if key not in known:
            known[key] = len(known)
        mapping.append(known[key])
    return mapping


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class NgramHash(nn.Module):
    """Causal, EOS-boundary-safe multi-head XOR-rolling prime hash for 2..N-grams."""

    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.max_ngram_size = config.engram_max_ngram_size
        self.n_layers = len(config.engram_layer_ids)
        self.pad_compressed = config.engram_token_map[config.pad_token_id]
        vocab_compressed = max(config.engram_token_map) + 1
        bound = max(1, (np.iinfo(np.int64).max // vocab_compressed) // 2)
        multipliers = np.stack(
            [
                np.random.default_rng(10007 * layer_id).integers(
                    0, bound, size=self.max_ngram_size, dtype=np.int64
                )
                * 2
                + 1
                for layer_id in config.engram_layer_ids
            ]
        )
        primes_arr = np.asarray(config.engram_primes, dtype=np.int64)  # [L_eng, n_orders, n_heads]
        flat = primes_arr.reshape(self.n_layers, -1)
        offsets = np.cumsum(np.pad(flat[:, :-1], ((0, 0), (1, 0))), axis=1)

        self.register_buffer("token_map", torch.tensor(config.engram_token_map, dtype=torch.long))
        self.register_buffer("multipliers", torch.tensor(multipliers, dtype=torch.long))
        self.register_buffer("primes", torch.tensor(primes_arr, dtype=torch.long))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))

    def _hash_history(self, stacked_tokens: torch.Tensor) -> torch.Tensor:
        """stacked_tokens: [B, T, max_ngram_size] -> [B, T, L_eng, n_orders * n_heads]."""
        # products: [B, T, L_eng, max_ngram_size]
        products = stacked_tokens.unsqueeze(2) * self.multipliers
        rolling = products[..., 0]
        hashes = []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets

    def forward(self, ids: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        """Full-sequence parallel hashing with EOS doc_id isolation."""
        mapped = self.token_map[ids]  # [B, T]
        history = [mapped]
        for shift in range(1, self.max_ngram_size):
            if shift < ids.shape[1]:
                prev_tok = F.pad(mapped[:, :-shift], (shift, 0), value=self.pad_compressed)
                same_doc = F.pad(doc_id[:, :-shift] == doc_id[:, shift:], (shift, 0), value=False)
                history.append(torch.where(same_doc, prev_tok, self.pad_compressed))
            else:
                history.append(torch.full_like(mapped, self.pad_compressed))
        return self._hash_history(torch.stack(history, dim=-1))

    def forward_cached(
        self,
        ids: torch.Tensor,
        doc_id: torch.Tensor,
        hist_tokens: torch.Tensor | None,
        hist_doc_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streaming prefill/decode hashing matching full-sequence forward bit-for-bit."""
        b, t = ids.shape
        k_hist = self.max_ngram_size - 1
        mapped = self.token_map[ids]
        if hist_tokens is None or hist_doc_ids is None:
            hist_tokens = torch.full((b, k_hist), self.pad_compressed, device=ids.device, dtype=torch.long)
            hist_doc_ids = torch.full((b, k_hist), -1, device=ids.device, dtype=torch.long)

        full_tok = torch.cat((hist_tokens, mapped), dim=1)  # [B, k_hist + T]
        full_doc = torch.cat((hist_doc_ids, doc_id), dim=1)  # [B, k_hist + T]

        history = []
        for shift in range(self.max_ngram_size):
            start = k_hist - shift
            end = start + t
            tok_slice = full_tok[:, start:end]
            doc_slice = full_doc[:, start:end]
            same_doc = doc_slice == doc_id
            history.append(torch.where(same_doc, tok_slice, self.pad_compressed))

        hashes = self._hash_history(torch.stack(history, dim=-1))
        new_hist_tokens = full_tok[:, -k_hist:].contiguous()
        new_hist_doc_ids = full_doc[:, -k_hist:].contiguous()
        return hashes, new_hist_tokens, new_hist_doc_ids


class EngramFusion(nn.Module):
    """Compilable projection, V4.1 Flash RMS-sqrt-sigmoid gating, pre-normed causal Conv1D, and depth-scaled v_norm."""

    def __init__(self, config: SmolLM2Config, concat_dim: int, init_stream_scale: float = 0.1):
        super().__init__()
        self.dim = config.dim
        self.streams = config.hc_mult
        self.eps = config.norm_eps
        self.conv_kernel = config.engram_conv_kernel
        self.dropout = config.engram_dropout
        self.init_stream_scale = init_stream_scale

        self.wkv = nn.Linear(concat_dim, self.dim * (self.streams + 1), bias=False)
        self.q_weight = nn.Parameter(torch.ones(self.streams, self.dim))
        self.k_weight = nn.Parameter(torch.ones(self.streams, self.dim))
        self.conv_norm = RMSNorm(self.dim, self.eps)
        # Pre-normed zero-init causal depthwise conv1d weight [D, K]: exact 0 output & unit-scale grad at step 0
        self.conv_weight = nn.Parameter(torch.zeros(self.dim, self.conv_kernel))
        # Unit-scale output norm + depth-aware stream_scale so early (L1) & deep (L14) both inject ~3-8% RMS
        self.v_norm = RMSNorm(self.dim, self.eps)
        self.stream_scale = nn.Parameter(torch.full((self.streams,), init_stream_scale))

    def _causal_conv(self, u: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        w = self.conv_weight.to(u.dtype)  # [D, K]
        out = u * w[:, 0]
        t = u.shape[1]
        for shift in range(1, self.conv_kernel):
            if shift < t:
                u_prev = F.pad(u[:, :-shift], (0, 0, shift, 0))
                same_doc = F.pad(doc_id[:, :-shift] == doc_id[:, shift:], (shift, 0), value=False)
                out = out + u_prev * same_doc.unsqueeze(-1).to(u.dtype) * w[:, shift]
        return out

    def _causal_conv_cached(
        self,
        u: torch.Tensor,
        doc_id: torch.Tensor,
        conv_state: torch.Tensor | None,
        conv_doc_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = u.shape
        k_hist = self.conv_kernel - 1
        if conv_state is None or conv_doc_ids is None:
            conv_state = torch.zeros((b, k_hist, d), device=u.device, dtype=u.dtype)
            conv_doc_ids = torch.full((b, k_hist), -1, device=u.device, dtype=torch.long)
        full_u = torch.cat((conv_state.to(u.dtype), u), dim=1)
        full_doc = torch.cat((conv_doc_ids, doc_id), dim=1)
        w = self.conv_weight.to(u.dtype)

        out = u * w[:, 0]
        for shift in range(1, self.conv_kernel):
            start = k_hist - shift
            end = start + t
            u_slice = full_u[:, start:end]
            same_doc = full_doc[:, start:end] == doc_id
            out = out + u_slice * same_doc.unsqueeze(-1).to(u.dtype) * w[:, shift]

        return out, full_u[:, -k_hist:].contiguous(), full_doc[:, -k_hist:].contiguous()

    def forward(
        self,
        x: torch.Tensor,
        engram_vec: torch.Tensor,
        doc_id: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        conv_doc_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and self.dropout > 0.0:
            engram_vec = F.dropout(engram_vec, p=self.dropout, training=True)
        kv = self.wkv(engram_vec)
        key, value = kv.split([self.streams * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.streams, self.dim))

        h = x.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (h * self.q_weight.float() * self.k_weight.float() * key).sum(-1) * rstd * (self.dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))

        # Pre-norm BEFORE zero-init causal Conv1D (avoids 1/sqrt(eps) gradient spike at step 0)
        u = F.silu(self.conv_norm(value))
        s_scale = self.stream_scale.float()[None, None, :, None]
        if use_cache:
            conv_out, new_conv_state, new_conv_doc_ids = self._causal_conv_cached(
                u, doc_id, conv_state, conv_doc_ids
            )
            v_out = self.v_norm(value + conv_out)
            out = (h + (gate.unsqueeze(-1) * s_scale) * v_out.float().unsqueeze(-2)).to(x.dtype)
            return out, new_conv_state, new_conv_doc_ids

        v_out = self.v_norm(value + self._causal_conv(u, doc_id))
        return (h + (gate.unsqueeze(-1) * s_scale) * v_out.float().unsqueeze(-2)).to(x.dtype)


class Engram(nn.Module):
    """Sparse N-gram lookup table (eager) + compilable EngramFusion."""

    def __init__(self, config: SmolLM2Config, table_index: int):
        super().__init__()
        rows = sum(sum(order) for order in config.engram_primes[table_index])
        n_orders = config.engram_max_ngram_size - 1
        concat_dim = n_orders * config.engram_n_heads * config.engram_head_dim
        layer_id = config.engram_layer_ids[table_index]
        # Layer 1 sits before any PLE (residual RMS ~0.03) -> 0.005; deep layers (L14, RMS ~1.0) -> 0.1
        init_scale = 0.005 if layer_id < 2 else 0.1
        self.embed = nn.Embedding(rows, config.engram_head_dim, sparse=True)
        self.fusion = EngramFusion(config, concat_dim, init_stream_scale=init_scale)

    def lookup(self, hashes: torch.Tensor) -> torch.Tensor:
        return self.embed(hashes).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        hashes: torch.Tensor,
        doc_id: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        conv_doc_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        vec = self.lookup(hashes)
        return self.fusion(x, vec, doc_id, conv_state=conv_state, conv_doc_ids=conv_doc_ids, use_cache=use_cache)

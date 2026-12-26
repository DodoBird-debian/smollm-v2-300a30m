"""SmolLM v2: DeepSeek V4.1 Flash (CED) + Engram N-gram + Gemma-4 Unigram PLE + Looped Decoder."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import SmolLM2Config
from .engram import Engram, NgramHash, RMSNorm, compute_doc_ids
from .ple import UnigramPLE


def stable_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic tie-breaking by ascending key position for eval/inference."""
    indices = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
    return indices, scores.gather(-1, indices)


def rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    width: int,
    theta: float = 10000.0,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate the last `width` channels using contiguous complex pairs."""
    frequencies = theta ** (-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width)
    angles = positions.float()[:, None] * frequencies
    shape = [1, len(positions)] + [1] * (x.ndim - 3) + [width // 2]
    cosine, sine = angles.cos().reshape(shape), angles.sin().reshape(shape)
    if inverse:
        sine = -sine
    z = x[..., -width:].float().reshape(*x.shape[:-1], width // 2, 2)
    rotated = torch.stack(
        (z[..., 0] * cosine - z[..., 1] * sine, z[..., 0] * sine + z[..., 1] * cosine),
        dim=-1,
    ).flatten(-2)
    return torch.cat((x[..., :-width], rotated.to(x.dtype)), dim=-1)


class Expert(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """DeepSeek V4.1 Flash MoE: sqrtsoftplus + bias-balanced top-k routed + always-on shared expert."""

    def __init__(self, c: SmolLM2Config):
        super().__init__()
        self.n_experts = c.n_routed_experts
        self.top_k = c.n_activated_experts
        d, m = c.dim, c.routed_inter_dim
        self.router = nn.Linear(d, self.n_experts, bias=False)
        self.register_buffer("correction", torch.zeros(self.n_experts))
        self.w1 = nn.Parameter(torch.empty(self.n_experts, m, d))
        self.w2 = nn.Parameter(torch.empty(self.n_experts, d, m))
        self.w3 = nn.Parameter(torch.empty(self.n_experts, m, d))
        self.shared = Expert(d, c.shared_inter_dim)
        self.register_buffer("load", torch.zeros(self.n_experts), persistent=False)
        self.collect_load = False

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.softplus(F.linear(x.float(), self.router.weight.float())).sqrt()
        sel_scores = scores + self.correction.float()
        if self.training:
            indices = sel_scores.topk(self.top_k, dim=-1).indices
        else:
            indices, _ = stable_topk(sel_scores, self.top_k)
        weights = scores.gather(-1, indices)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return indices, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        d = shape[-1]
        flat = x.reshape(-1, d)
        indices, weights = self.route(flat)
        e, k = self.n_experts, self.top_k

        flat_idx = indices.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=e)
        capacity = int(counts.max().item())
        order = flat_idx.argsort(stable=True)
        expert_ids = flat_idx[order]
        starts = counts.cumsum(0) - counts
        slots = torch.arange(len(order), device=x.device) - starts[expert_ids]
        packed_positions = expert_ids * capacity + slots

        tok_idx = torch.div(order, k, rounding_mode="floor")
        packed = flat.new_zeros(e * capacity, d).index_copy(0, packed_positions, flat[tok_idx])
        packed = packed.reshape(e, capacity, d)

        w1 = self.w1.to(packed.dtype)
        w2 = self.w2.to(packed.dtype)
        w3 = self.w3.to(packed.dtype)
        hidden = F.silu(torch.bmm(packed, w1.transpose(1, 2))) * torch.bmm(packed, w3.transpose(1, 2))
        output = torch.bmm(hidden, w2.transpose(1, 2)).reshape(e * capacity, d)
        output = output[packed_positions] * weights.reshape(-1)[order, None].to(output.dtype)

        if self.training:
            combined = torch.zeros(flat.shape, device=flat.device, dtype=output.dtype).index_add(
                0, tok_idx, output
            )
        else:
            restored = torch.empty_like(output).index_copy(0, order, output)
            combined = restored.reshape(len(flat), k, d).sum(1)

        if self.collect_load:
            self.load.add_(counts.detach().to(self.load.dtype))
        return (combined + self.shared(flat)).reshape(shape)


class Compressor(nn.Module):
    def __init__(self, c: SmolLM2Config, ratio: int):
        super().__init__()
        self.ratio = ratio
        self.wkv = nn.Linear(c.dim, c.head_dim, bias=False)
        self.norm = RMSNorm(c.head_dim, c.norm_eps)
        if ratio > 1:
            self.wgate = nn.Linear(c.dim, c.head_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        count = x.shape[1] // self.ratio
        if count == 0:
            return x.new_empty(x.shape[0], 0, self.wkv.out_features)
        x = x[:, : count * self.ratio]
        latent = self.wkv(x)
        if self.ratio > 1:
            gates = self.wgate(x).float().unflatten(1, (count, self.ratio)).softmax(2)
            latent = (latent.unflatten(1, (count, self.ratio)).float() * gates).sum(2).to(x.dtype)
        return self.norm(latent)


class Indexer(nn.Module):
    def __init__(self, c: SmolLM2Config, owns_key: bool):
        super().__init__()
        self.index_n_heads = c.index_n_heads
        self.index_head_dim = c.index_head_dim
        self.rope_head_dim = c.rope_head_dim
        self.wq = nn.Linear(c.q_lora_rank, c.index_n_heads * c.index_head_dim, bias=False)
        self.weights_proj = nn.Linear(c.dim, c.index_n_heads, bias=False)
        if owns_key:
            self.wk = nn.Linear(c.head_dim, c.index_head_dim, bias=False)
            self.k_norm = RMSNorm(c.index_head_dim, c.norm_eps)

    def project_keys(self, raw: torch.Tensor, gpos: torch.Tensor, theta: float) -> torch.Tensor:
        if raw.shape[1] == 0:
            return raw.new_empty(raw.shape[0], 0, self.index_head_dim)
        return rope(self.k_norm(self.wk(raw)), gpos, self.rope_head_dim, theta)

    def scores(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        keys: torch.Tensor,
        positions: torch.Tensor,
        theta: float,
    ) -> torch.Tensor:
        q = self.wq(qr).unflatten(-1, (self.index_n_heads, self.index_head_dim))
        q = rope(q, positions, self.rope_head_dim, theta)
        # Tensor-Core FP16 matmul under autocast, then FP32 relu & weighted head sum
        affinity = torch.matmul(q.transpose(1, 2), keys.unsqueeze(1).transpose(-1, -2)).float().relu()
        weights = self.weights_proj(x).float() / math.sqrt(self.index_head_dim * self.index_n_heads)
        return (affinity * weights.transpose(1, 2).unsqueeze(-1)).sum(1)


class Attention(nn.Module):
    """DeepSeek V4.1 Flash CSA2 + SWA with full-rank wo, unfolded O(T*W) SWA, 64-sparse global gather & EOS masking."""

    def __init__(self, c: SmolLM2Config, layer: int):
        super().__init__()
        self.c = c
        self.layer = layer
        d, q, h, a = c.dim, c.q_lora_rank, c.n_heads, c.head_dim
        self.ratio = c.compress_ratios[layer]
        self.wq_a = nn.Linear(d, q, bias=False)
        self.q_norm = RMSNorm(q, c.norm_eps)
        self.wq_b = nn.Linear(q, h * a, bias=False)
        self.wkv = nn.Linear(d, a, bias=False)
        self.kv_norm = RMSNorm(a, c.norm_eps)
        # Full-rank wo (256->256): identical 65,536 params to wo_a+wo_b, full rank, half the GEMMs
        self.wo = nn.Linear(h * a, d, bias=False)
        self.sink = nn.Parameter(torch.zeros(h))

        if layer in c.kv_source_layers:
            self.compressor = Compressor(c, self.ratio)
        if layer in c.index_source_layers:
            self.indexer = Indexer(c, layer in c.kv_source_layers)

    def forward(
        self,
        x: torch.Tensor,
        doc_id: torch.Tensor,
        state: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
        c = self.c
        b, t, _ = x.shape
        pos = torch.arange(t, device=x.device)
        theta = c.compress_rope_theta if self.ratio else c.rope_theta
        inv_sqrt_d = 1.0 / math.sqrt(c.head_dim)

        qr = self.q_norm(self.wq_a(x))
        q = rope(self.wq_b(qr).unflatten(-1, (c.n_heads, c.head_dim)), pos, c.rope_head_dim, theta)  # [B, T, H, D]
        local = rope(self.kv_norm(self.wkv(x)), pos, c.rope_head_dim, theta)  # [B, T, D]

        # Exact O(T * W) unfolded sliding-window attention (128 keys/query instead of T)
        w = min(c.window_size, t)
        loc_win = F.pad(local, (0, 0, w - 1, 0)).unfold(1, w, 1)  # [B, T, D, W] (zero-copy view)
        doc_win = F.pad(doc_id, (w - 1, 0), value=-1).unfold(1, w, 1)  # [B, T, W]
        loc_mask = doc_win == doc_id.unsqueeze(-1)  # [B, T, W] (masks pad<0 & cross-EOS)

        loc_scores = torch.matmul(q, loc_win).float() * inv_sqrt_d  # [B, T, H, W]
        loc_scores = loc_scores.masked_fill(~loc_mask[:, :, None, :], -torch.inf)
        aux = x.new_zeros((), dtype=torch.float32)

        global_kv, index_keys, gdoc, gvalid_pair, sel_indices, sel_valid, candidates = state
        has_global = False
        g_scores = None
        g_sel = None

        if self.ratio:
            if hasattr(self, "compressor"):
                raw = self.compressor(x)
                n_comp = raw.shape[1]
                gpos = torch.arange(n_comp, device=x.device) * self.ratio
                if n_comp > 0:
                    global_kv = rope(raw, gpos, c.rope_head_dim, theta)
                    index_keys = self.indexer.project_keys(raw, gpos, theta)
                else:
                    global_kv = raw
                    index_keys = raw.new_empty(b, 0, c.index_head_dim)
                if self.ratio == 1:
                    gdoc = doc_id[:, :n_comp]
                    gvalid_pair = torch.ones((b, n_comp), device=x.device, dtype=torch.bool)
                else:
                    # Ratio-2 compressed entry c covers tokens (2c, 2c+1); exclude pairs straddling EOS
                    grouped = doc_id[:, : n_comp * self.ratio].unflatten(1, (n_comp, self.ratio))
                    gdoc = grouped[:, :, 0]
                    gvalid_pair = (grouped == gdoc.unsqueeze(-1)).all(dim=-1)

            n = global_kv.shape[1]
            if n > 0:
                if hasattr(self, "indexer"):
                    causal_pos = (torch.arange(n, device=x.device)[None, :] + 1) * self.ratio <= pos[:, None] + 1
                    same_doc_global = (gdoc[:, None, :] == doc_id[:, :, None]) & gvalid_pair[:, None, :]
                    causal = causal_pos[None] & same_doc_global  # [B, T, n]
                    valid = causal

                    iscores = self.indexer.scores(x, qr, index_keys, pos, theta)
                    masked = iscores.masked_fill(~valid, -torch.inf)
                    if self.layer == c.candidate_source_layer:
                        block = c.candidate_block_size
                        pad_len = (-n) % block
                        block_scores = F.pad(masked, (0, pad_len), value=-torch.inf).unflatten(-1, (-1, block)).amax(-1)
                        newest = ((pos + 1) // self.ratio - 1) // block
                        n_blocks = block_scores.shape[-1]
                        is_newest = torch.arange(n_blocks, device=x.device)[None, None] == newest[None, :, None]
                        has_any_valid = valid.any(dim=-1, keepdim=True)
                        block_scores = block_scores.masked_fill(is_newest & has_any_valid, torch.inf)
                        kb = min(c.candidate_topk_blocks, n_blocks)
                        if self.training:
                            picks = block_scores.topk(kb, dim=-1)
                            b_idx, b_vals = picks.indices, picks.values
                        else:
                            b_idx, b_vals = stable_topk(block_scores, kb)
                        cand_blocks = torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                            -1, b_idx, torch.isfinite(b_vals) | (b_vals == torch.inf)
                        )
                        candidates = cand_blocks.repeat_interleave(block, dim=-1)[..., :n]
                    elif self.layer > c.candidate_source_layer >= 0:
                        valid = valid & candidates
                        masked = masked.masked_fill(~valid, -torch.inf)

                    k = min(c.index_topk, n)
                    if self.training:
                        picks = masked.topk(k, dim=-1)
                        sel_indices, picked_values = picks.indices, picks.values
                    else:
                        sel_indices, picked_values = stable_topk(masked, k)
                    sel_valid = torch.isfinite(picked_values) & causal.gather(-1, sel_indices)

                    # Detached dense teacher KL supervision (no_grad -> zero [B, H, T, n] backward VRAM!)
                    with torch.no_grad():
                        dense_gscores = (
                            torch.matmul(q.detach().transpose(1, 2), global_kv.detach().unsqueeze(1).transpose(-1, -2)).float()
                            * inv_sqrt_d
                        )
                        teacher_logits = dense_gscores.mean(1).masked_fill(~valid, -1e4)
                        teacher = teacher_logits.softmax(-1) * valid
                        teacher = teacher / (teacher.sum(-1, keepdim=True) + 1e-12)
                    logstudent = iscores.masked_fill(~valid, -1e4).log_softmax(-1)
                    row_loss = (teacher * (teacher.clamp_min(1e-12).log() - logstudent)).sum(-1)
                    nonempty = valid.any(-1)
                    aux = (row_loss * nonempty).sum() / nonempty.sum().clamp_min(1)

                # Sparse gather of ONLY the K<=64 selected global KVs (10x faster & 10x less VRAM!)
                k_sel = sel_indices.shape[-1]
                if k_sel > 0:
                    flat_g = global_kv.reshape(b * n, c.head_dim)
                    batch_off = (torch.arange(b, device=x.device) * n)[:, None, None]
                    g_sel = flat_g[(sel_indices + batch_off).reshape(-1)].reshape(b, t, k_sel, c.head_dim)
                    g_scores = torch.matmul(q, g_sel.transpose(-1, -2)).float() * inv_sqrt_d  # [B, T, H, K]
                    g_scores = g_scores.masked_fill(~sel_valid[:, :, None, :], -torch.inf)
                    has_global = True
            else:
                sel_indices = torch.zeros((b, t, 0), device=x.device, dtype=torch.long)
                sel_valid = torch.zeros((b, t, 0), device=x.device, dtype=torch.bool)
                if self.layer == c.candidate_source_layer:
                    candidates = torch.zeros((b, t, 0), device=x.device, dtype=torch.bool)

        s_sink = self.sink.float()[None, None, :, None].expand(b, t, c.n_heads, 1)
        if has_global and g_scores is not None and g_sel is not None:
            probs = torch.cat((loc_scores, g_scores, s_sink), dim=-1).softmax(-1)
            p_loc = probs[..., :w].to(q.dtype)
            p_g = probs[..., w : w + g_sel.shape[2]].to(q.dtype)
            output = torch.matmul(p_loc, loc_win.transpose(-1, -2)) + torch.matmul(p_g, g_sel)
        else:
            probs = torch.cat((loc_scores, s_sink), dim=-1).softmax(-1)[..., :-1].to(q.dtype)
            output = torch.matmul(probs, loc_win.transpose(-1, -2))

        output = rope(output, pos, c.rope_head_dim, theta, inverse=True)
        new_state = (global_kv, index_keys, gdoc, gvalid_pair, sel_indices, sel_valid, candidates)
        return self.wo(output.flatten(-2)), new_state, aux


class Block(nn.Module):
    """DeepSeek V4.1 Flash block with exact analytical 2x2 Sinkhorn mHC and optional loop conditioning."""

    def __init__(self, c: SmolLM2Config, layer: int):
        super().__init__()
        self.c = c
        self.layer = layer
        d, hc = c.dim, c.hc_mult
        self.attention = Attention(c, layer)
        self.moe = MoE(c)
        self.attn_norm = RMSNorm(d, c.norm_eps)
        self.ffn_norm = RMSNorm(d, c.norm_eps)

        count = (2 + hc) * hc
        for name in ("attn", "ffn"):
            self.register_parameter(f"hc_{name}_fn", nn.Parameter(torch.empty(count, hc * d)))
            self.register_parameter(f"hc_{name}_base", nn.Parameter(torch.zeros(count)))
            self.register_parameter(f"hc_{name}_scale", nn.Parameter(torch.full((3,), 0.01)))
            with torch.no_grad():
                base = getattr(self, f"hc_{name}_base")
                base[:hc].fill_(-math.log(2 * hc - 1))
                base[hc : 2 * hc].fill_(-math.log(hc))
                base[2 * hc :].view(hc, hc).copy_(torch.eye(hc) * 4.0)

    def mixes(self, x: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc, eps = self.c.hc_mult, self.c.hc_eps
        z = x.flatten(-2).float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.c.norm_eps)
        z = F.linear(z, getattr(self, f"hc_{name}_fn").float())
        scale = getattr(self, f"hc_{name}_scale").float()
        base = getattr(self, f"hc_{name}_base").float()
        pre = (z[..., :hc] * scale[0] + base[:hc]).sigmoid() + eps
        post = 2.0 * (z[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc]).sigmoid()

        if hc == 2:
            # Exact analytical fixed point of infinite Sinkhorn-Knopp iterations on exp(M)
            m = (z[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (2, 2))
            p = torch.sigmoid(0.5 * (m[..., 0, 0] + m[..., 1, 1] - m[..., 0, 1] - m[..., 1, 0]))
            q = 1.0 - p
            combination = torch.stack(
                (torch.stack((p, q), dim=-1), torch.stack((q, p), dim=-1)),
                dim=-2,
            )
        else:
            combination = (z[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc)).softmax(-1) + eps
            combination = combination / (combination.sum(-2, keepdim=True) + eps)
            for _ in range(self.c.hc_sinkhorn_iters - 1):
                combination = combination / (combination.sum(-1, keepdim=True) + eps)
                combination = combination / (combination.sum(-2, keepdim=True) + eps)
        return pre, post, combination

    @staticmethod
    def collapse(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        return (x.float() * pre[..., None]).sum(-2).to(x.dtype)

    @staticmethod
    def combine(
        y: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        matrix: torch.Tensor,
    ) -> torch.Tensor:
        return (
            post[..., None] * y.float()[..., None, :]
            + torch.einsum("btij,btjd->btid", matrix, residual.float())
        ).to(residual.dtype)

    def forward(
        self,
        x: torch.Tensor,
        premix: torch.Tensor,
        doc_id: torch.Tensor,
        loop_emb: torch.Tensor | None,
        loop_scale: torch.Tensor | None,
        *state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        apre, apost, amat = self.mixes(x, "attn")
        h_attn = self.collapse(x, premix)
        if loop_emb is not None:
            h_attn = h_attn + loop_emb.to(h_attn.dtype)
        y_attn, new_state, aux = self.attention(self.attn_norm(h_attn), doc_id, state)
        post_a = apost * loop_scale.float() if loop_scale is not None else apost
        x = self.combine(y_attn, x, post_a, amat)

        fpre, fpost, fmat = self.mixes(x, "ffn")
        h_ffn = self.collapse(x, apre)
        if loop_emb is not None:
            h_ffn = h_ffn + loop_emb.to(h_ffn.dtype)
        y_ffn = self.moe(self.ffn_norm(h_ffn))
        post_f = fpost * loop_scale.float() if loop_scale is not None else fpost
        x = self.combine(y_ffn, x, post_f, fmat)
        return (x, fpre, *new_state, aux)


class SmolLM2(nn.Module):
    """Complete 299.17M SmolLM v2 model with eager sparse lookups and compilable compute blocks."""

    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList(Block(config, i) for i in range(config.n_layers))
        self.norm = RMSNorm(config.dim, config.norm_eps)

        # Looped Decoder Group parameters (loop_step_emb [R, D] + loop_scale initialized to 1/sqrt(R))
        self.loop_step_embs = nn.ParameterList(
            [nn.Parameter(torch.empty(config.loop_repeats, config.dim)) for _ in config.loop_groups]
        )
        self.loop_scales = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(1.0 / math.sqrt(config.loop_repeats), dtype=torch.float32))
                for _ in config.loop_groups
            ]
        )

        # Gemma-4 context-gated Unigram PLE (26 layers)
        self.ples = nn.ModuleDict()
        if config.ple_enabled:
            for layer_id in config.ple_layer_ids:
                self.ples[str(layer_id)] = UnigramPLE(config)

        # DeepSeek V4.1 Flash Engram N-gram (Layers 1 & 14)
        self.engram_hash: NgramHash | None = None
        self.engrams = nn.ModuleDict()
        if config.engram_enabled:
            self.engram_hash = NgramHash(config)
            for j, layer_id in enumerate(config.engram_layer_ids):
                self.engrams[str(layer_id)] = Engram(config, j)

        self.gradient_checkpointing = True
        self._compiled_layers: list[nn.Module] | None = None
        self._build_execution_schedule()
        self._reset_parameters()

    def _build_execution_schedule(self) -> None:
        """Build ordered list of execution units: either ('single', i) or ('loop', group_idx, [layers])."""
        group_starts = {grp[0]: (g_idx, grp) for g_idx, grp in enumerate(self.config.loop_groups)}
        in_loop = {l for grp in self.config.loop_groups for l in grp}
        schedule = []
        i = 0
        while i < self.config.n_layers:
            if i in group_starts:
                g_idx, grp = group_starts[i]
                schedule.append(("loop", g_idx, grp))
                i += len(grp)
            elif i not in in_loop:
                schedule.append(("single", i))
                i += 1
            else:
                i += 1
        self._schedule = schedule

        # Exact count of indexer executions per forward (for aux loss normalization)
        idx_set = set(self.config.index_source_layers)
        n_idx = 0
        for item in schedule:
            if item[0] == "single":
                n_idx += int(item[1] in idx_set)
            else:
                _, _, grp = item
                n_idx += self.config.loop_repeats * sum(int(l in idx_set) for l in grp)
        self._n_indexer_calls = max(1, n_idx)

    def _reset_parameters(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

        for emb in self.loop_step_embs:
            nn.init.normal_(emb, std=0.02)
        for scale in self.loop_scales:
            nn.init.constant_(scale, 1.0 / math.sqrt(self.config.loop_repeats))

        for layer in self.layers:
            nn.init.normal_(layer.moe.router.weight, std=0.005)
            nn.init.normal_(layer.moe.w1, std=0.02)
            nn.init.normal_(layer.moe.w3, std=0.02)
            nn.init.normal_(layer.moe.w2, std=residual_std)
            nn.init.normal_(layer.moe.shared.w2.weight, std=residual_std)
            nn.init.normal_(layer.attention.wo.weight, std=residual_std)
            nn.init.normal_(layer.hc_attn_fn, std=0.02)
            nn.init.normal_(layer.hc_ffn_fn, std=0.02)

        for ple in self.ples.values():
            nn.init.normal_(ple.fusion.up_proj.weight, std=residual_std)
            nn.init.constant_(ple.fusion.stream_scale, 0.1)

        for engram in self.engrams.values():
            # Pre-normed Conv1D weight starts at exact zero (clean unit-scale grad at step 0)
            nn.init.zeros_(engram.fusion.conv_weight)
            nn.init.constant_(engram.fusion.stream_scale, engram.fusion.init_stream_scale)

    def compile_compute_blocks(self, mode: str = "default") -> None:
        """Compile dense compute blocks while keeping sparse embedding lookups eager."""
        self._compiled_layers = [torch.compile(layer, mode=mode) for layer in self.layers]
        for ple in self.ples.values():
            ple.fusion = torch.compile(ple.fusion, mode=mode)
        for engram in self.engrams.values():
            engram.fusion = torch.compile(engram.fusion, mode=mode)

    def dense_and_sparse_parameters(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Partition all trainable parameters cleanly into dense vs sparse embedding tables."""
        dense, sparse = [], []
        for module in self.modules():
            if isinstance(module, nn.Embedding) and module.sparse:
                sparse.append(module.weight)
        sparse_ids = {id(p) for p in sparse}
        for p in self.parameters():
            if id(p) not in sparse_ids:
                dense.append(p)
        return dense, sparse

    def _run_layer(
        self,
        layer_idx: int,
        x: torch.Tensor,
        pre: torch.Tensor,
        doc_id: torch.Tensor,
        state: tuple[torch.Tensor, ...],
        ids: torch.Tensor,
        hashes: torch.Tensor | None,
        loop_emb: torch.Tensor | None = None,
        loop_scale: torch.Tensor | None = None,
        disable_engram: bool = False,
        disable_ple: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]:
        key = str(layer_idx)
        # 1. Pre-block Engram (Layers 1 & 14)
        if not disable_engram and key in self.engrams and hashes is not None:
            j = self.config.engram_layer_ids.index(layer_idx)
            engram = self.engrams[key]
            # Eager sparse lookup outside checkpoint/compile
            engram_vec = engram.lookup(hashes[:, :, j])
            if self.training and self.gradient_checkpointing:
                x = checkpoint(engram.fusion, x, engram_vec, doc_id, use_reentrant=False)
            else:
                x = engram.fusion(x, engram_vec, doc_id)

        # 2. Transformer Block (Attention + MoE + mHC)
        layer_fn = self._compiled_layers[layer_idx] if self._compiled_layers is not None else self.layers[layer_idx]
        if self.training and self.gradient_checkpointing:
            result = checkpoint(layer_fn, x, pre, doc_id, loop_emb, loop_scale, *state, use_reentrant=False)
        else:
            result = layer_fn(x, pre, doc_id, loop_emb, loop_scale, *state)
        x, pre = result[0], result[1]
        state, aux = tuple(result[2:-1]), result[-1]

        # 3. Post-FFN Gemma-4 Context-Gated Unigram PLE (26 layers)
        if not disable_ple and key in self.ples:
            ple = self.ples[key]
            # Eager sparse lookup outside checkpoint/compile
            ple_vec = ple.lookup(ids)
            if self.training and self.gradient_checkpointing:
                x = checkpoint(ple.fusion, x, ple_vec, use_reentrant=False)
            else:
                x = ple.fusion(x, ple_vec)

        return x, pre, state, aux

    def hidden(
        self,
        ids: torch.Tensor,
        doc_id: torch.Tensor | None = None,
        disable_engram: bool = False,
        disable_ple: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if doc_id is None:
            doc_id = compute_doc_ids(ids, self.config.eos_token_id)

        x = self.embed(ids).unsqueeze(-2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
        pre = x.new_zeros(*ids.shape, self.config.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1.0

        empty_f = x.new_empty(0)
        empty_l = x.new_empty(0, dtype=torch.long)
        empty_b = x.new_empty(0, dtype=torch.bool)
        state: tuple[torch.Tensor, ...] = (empty_f, empty_f, empty_l, empty_b, empty_l, empty_b, empty_b)

        aux_total = x.new_zeros((), dtype=torch.float32)
        hashes = self.engram_hash(ids, doc_id) if (self.engram_hash is not None and not disable_engram) else None

        for item in self._schedule:
            if item[0] == "single":
                layer_idx = item[1]
                x, pre, state, aux = self._run_layer(
                    layer_idx,
                    x,
                    pre,
                    doc_id,
                    state,
                    ids,
                    hashes,
                    disable_engram=disable_engram,
                    disable_ple=disable_ple,
                )
                aux_total = aux_total + aux
            else:
                _, g_idx, grp = item
                loop_embs = self.loop_step_embs[g_idx]
                loop_scale = self.loop_scales[g_idx]
                for r in range(self.config.loop_repeats):
                    l_emb = loop_embs[r]
                    for layer_idx in grp:
                        x, pre, state, aux = self._run_layer(
                            layer_idx,
                            x,
                            pre,
                            doc_id,
                            state,
                            ids,
                            hashes,
                            loop_emb=l_emb,
                            loop_scale=loop_scale,
                            disable_engram=disable_engram,
                            disable_ple=disable_ple,
                        )
                        aux_total = aux_total + aux

        return self.norm(Block.collapse(x, pre)), aux_total / self._n_indexer_calls

    def forward(
        self,
        ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        chunk_size: int = 1024,
        disable_engram: bool = False,
        disable_ple: bool = False,
    ):
        hidden, aux = self.hidden(
            ids,
            doc_id=doc_id,
            disable_engram=disable_engram,
            disable_ple=disable_ple,
        )
        if targets is None:
            return F.linear(hidden, self.embed.weight.to(hidden.dtype))

        h = hidden.flatten(0, 1)
        y = targets.flatten()
        loss = h.new_zeros((), dtype=torch.float32)
        valid_count = (y != -100).sum().clamp_min(1)
        for start in range(0, len(y), chunk_size):
            h_chunk = h[start : start + chunk_size]
            y_chunk = y[start : start + chunk_size]

            def chunk_loss(states: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
                logits = F.linear(states.float(), self.embed.weight.float())
                return F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")

            if self.training and self.gradient_checkpointing:
                val = checkpoint(chunk_loss, h_chunk, y_chunk, use_reentrant=False)
            else:
                val = chunk_loss(h_chunk, y_chunk)
            loss = loss + val
        return loss / valid_count, aux

    @torch.no_grad()
    def update_router_balance(self, rate: float = 0.01) -> dict[str, float]:
        worst_ratio = 1.0
        zero_experts = 0
        for layer in self.layers:
            moe = layer.moe
            if moe.load.sum() > 0:
                mean_load = moe.load.mean()
                ratio = float((moe.load.max() / mean_load.clamp_min(1e-6)).item())
                worst_ratio = max(worst_ratio, ratio)
                zero_experts += int((moe.load == 0).sum().item())
                # Capped recovery rate (0.01-0.02 max) prevents ping-pong against 0.005 router spread;
                # decays to 0.001 once balanced (ratio <= 1.5).
                eff_rate = min(0.02, rate) if ratio > 1.5 else 0.001
                moe.correction.add_(eff_rate * torch.sign(mean_load - moe.load))
                moe.correction.sub_(moe.correction.mean())
            moe.load.zero_()
        return {"worst_max_mean_load": worst_ratio, "zero_load_experts": zero_experts}

    def set_collect_load(self, enabled: bool) -> None:
        for layer in self.layers:
            layer.moe.collect_load = enabled

"""Fast Triton-fused + CUDA-Graphed single-stream decode (>=100 tok/s) & fast prefill (>=1000 tok/s) for SmolLM v2.

Matches CachedInferenceEngine numerically while eliminating:
  - ~7,500 tiny eager elementwise/reduce kernels via reusable @torch.compile fused T=1 kernels
  - CPU dispatch overhead via a single captured torch.cuda.CUDAGraph for T=1 decode
  - 16-expert MoE padding & double-GEMV via pre-fused w13 + direct top-2 expert GEMV
  - Python branching on odd/even ratio-2 compression boundaries via static masked slot writes
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import torch
from torch.nn import functional as F

from .config import SmolLM2Config
from .engram import compute_doc_ids
from .model import Block, SmolLM2, rope


# ---------------------------------------------------------------------------
# Reusable fused T=1 kernels (compiled once, shared across all 48 eff. layers)
# ---------------------------------------------------------------------------

def _mhc_mix_2stream_impl(
    x: torch.Tensor,
    fn_w: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z = x.reshape(1, -1).float()
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + norm_eps)
    z = F.linear(z, fn_w.float())
    pre = (z[:, :2] * scale[0] + base[:2]).sigmoid() + hc_eps
    post = 2.0 * (z[:, 2:4] * scale[1] + base[2:4]).sigmoid()
    m = (z[:, 4:] * scale[2] + base[4:]).reshape(1, 2, 2)
    p = torch.sigmoid(0.5 * (m[:, 0, 0] + m[:, 1, 1] - m[:, 0, 1] - m[:, 1, 0]))
    q = 1.0 - p
    mat = torch.stack((torch.stack((p, q), -1), torch.stack((q, p), -1)), -2)  # [1, 2, 2]
    return pre, post, mat


def _collapse_norm_impl(
    x: torch.Tensor,
    pre: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    h = (x.float() * pre.reshape(1, 2, 1)).sum(dim=1)  # [1, D]
    y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    return (y * norm_w.float()).to(x.dtype)


def _collapse_loop_norm_impl(
    x: torch.Tensor,
    pre: torch.Tensor,
    loop_emb: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    h = (x.float() * pre.reshape(1, 2, 1)).sum(dim=1) + loop_emb.float().unsqueeze(0)  # [1, D]
    y = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    return (y * norm_w.float()).to(x.dtype)


def _combine_2stream_impl(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    mat: torch.Tensor,
) -> torch.Tensor:
    # y: [1, D], residual: [1, 2, D], post: [1, 2], mat: [1, 2, 2]
    mixed = torch.bmm(mat, residual.float())
    return (post.unsqueeze(-1) * y.float().unsqueeze(1) + mixed).to(residual.dtype)


def _combine_2stream_scaled_impl(
    y: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    mat: torch.Tensor,
    loop_scale: torch.Tensor,
) -> torch.Tensor:
    mixed = torch.bmm(mat, residual.float())
    return ((post * loop_scale.float()).unsqueeze(-1) * y.float().unsqueeze(1) + mixed).to(residual.dtype)


def _rope_vec_impl(
    x: torch.Tensor,
    cos_a: torch.Tensor,
    sin_a: torch.Tensor,
    width: int,
) -> torch.Tensor:
    # x: [..., D], cos_a/sin_a: [width//2]
    z = x[..., -width:].float().reshape(*x.shape[:-1], width // 2, 2)
    rot = torch.stack((z[..., 0] * cos_a - z[..., 1] * sin_a, z[..., 0] * sin_a + z[..., 1] * cos_a), dim=-1).flatten(-2)
    return torch.cat((x[..., :-width], rot.to(x.dtype)), dim=-1)


def _moe_t1_fused_impl(
    xn: torch.Tensor,
    router_w: torch.Tensor,
    corr: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    sw13: torch.Tensor,
    sw2: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    # xn: [1, D]
    scores = F.softplus(F.linear(xn.float(), router_w.float())).sqrt()  # [1, E]
    indices = (scores + corr.float()).topk(top_k, dim=-1).indices  # [1, k]
    weights = scores.gather(-1, indices)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)  # [1, k]

    idx = indices[0]  # [k]
    # Direct indexed GEMV on k=2 selected experts with pre-fused w13 ([E, 2*M, D])
    h13 = torch.einsum("d,kmd->km", xn[0], w13[idx])  # [k, 2*M]
    h1, h3 = h13.chunk(2, dim=-1)
    h = F.silu(h1) * h3  # [k, M]
    routed_each = torch.einsum("km,kdm->kd", h, w2[idx])  # [k, D]
    routed = (routed_each * weights[0, :, None].to(routed_each.dtype)).sum(dim=0, keepdim=True)  # [1, D]

    sh13 = F.linear(xn, sw13)  # [1, 2*Ms]
    sh1, sh3 = sh13.chunk(2, dim=-1)
    shared = F.linear(F.silu(sh1) * sh3, sw2)  # [1, D]
    return routed + shared


def _ple_t1_fused_impl(
    x: torch.Tensor,
    e_ple: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    norm_w: torch.Tensor,
    stream_scale: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    # x: [1, 2, D], e_ple: [1, d_ple]
    h = x.float().mean(dim=1).to(x.dtype)  # [1, D]
    mid = F.gelu(F.linear(h, gate_w)) * e_ple
    d_raw = F.linear(mid, up_w).float()
    delta = d_raw * torch.rsqrt(d_raw.square().mean(-1, keepdim=True) + eps) * norm_w.float()
    return (x.float() + stream_scale.float().reshape(1, 2, 1) * delta.unsqueeze(1)).to(x.dtype)


def _swa_only_attn_t1_impl(
    q: torch.Tensor,
    s_kv: torch.Tensor,
    s_doc: torch.Tensor,
    s_pos: torch.Tensor,
    pos: torch.Tensor,
    doc_id: torch.Tensor,
    sink: torch.Tensor,
    inv_sqrt_d: float,
    w: int,
) -> torch.Tensor:
    # q: [H, D_h], s_kv: [W, D_h], s_doc/s_pos: [W]
    loc_mask = (s_pos <= pos) & (s_pos > pos - w) & (s_doc == doc_id)
    loc_scores = torch.matmul(q, s_kv.transpose(0, 1)).float() * inv_sqrt_d
    loc_scores = loc_scores.masked_fill(~loc_mask[None, :], -torch.inf)
    probs = torch.cat((loc_scores, sink.float()[:, None]), dim=-1).softmax(-1)[:, :-1].to(q.dtype)
    return torch.matmul(probs, s_kv)


def _swa_global_attn_t1_impl(
    q: torch.Tensor,
    s_kv: torch.Tensor,
    s_doc: torch.Tensor,
    s_pos: torch.Tensor,
    g_kv: torch.Tensor,
    sel_idx: torch.Tensor,
    sel_valid: torch.Tensor,
    pos: torch.Tensor,
    doc_id: torch.Tensor,
    sink: torch.Tensor,
    inv_sqrt_d: float,
    w: int,
) -> torch.Tensor:
    loc_mask = (s_pos <= pos) & (s_pos > pos - w) & (s_doc == doc_id)
    loc_scores = torch.matmul(q, s_kv.transpose(0, 1)).float() * inv_sqrt_d
    loc_scores = loc_scores.masked_fill(~loc_mask[None, :], -torch.inf)

    g_sel = g_kv.index_select(0, sel_idx)  # [K, D_h]
    g_scores = torch.matmul(q, g_sel.transpose(0, 1)).float() * inv_sqrt_d
    g_scores = g_scores.masked_fill(~sel_valid[None, :], -torch.inf)

    probs = torch.cat((loc_scores, g_scores, sink.float()[:, None]), dim=-1).softmax(-1)
    p_loc = probs[:, :w].to(q.dtype)
    p_g = probs[:, w : w + g_sel.shape[0]].to(q.dtype)
    return torch.matmul(p_loc, s_kv) + torch.matmul(p_g, g_sel)


@dataclass
class FastKVCache:
    config: SmolLM2Config
    max_seq_len: int
    device: torch.device
    dtype: torch.dtype

    pos: torch.Tensor = field(init=False)
    cur_doc_id: torch.Tensor = field(init=False)
    token_buf: torch.Tensor = field(init=False)
    logits_buf: torch.Tensor = field(init=False)

    swa_kv: list[torch.Tensor] = field(init=False)
    swa_doc: list[torch.Tensor] = field(init=False)
    swa_pos: list[torch.Tensor] = field(init=False)

    global_kv: dict[int, torch.Tensor] = field(default_factory=dict)
    index_keys: dict[int, torch.Tensor] = field(default_factory=dict)
    global_doc: dict[int, torch.Tensor] = field(default_factory=dict)
    global_valid: dict[int, torch.Tensor] = field(default_factory=dict)
    global_pos_end: dict[int, torch.Tensor] = field(default_factory=dict)
    tie_break_cap: dict[int, torch.Tensor] = field(default_factory=dict)
    tie_break_blk: dict[int, torch.Tensor] = field(default_factory=dict)
    blk_arange: dict[int, torch.Tensor] = field(default_factory=dict)

    pending_x: dict[int, torch.Tensor] = field(default_factory=dict)
    pending_doc: dict[int, torch.Tensor] = field(default_factory=dict)

    engram_hist_tok: torch.Tensor = field(init=False)
    engram_hist_doc: torch.Tensor = field(init=False)
    engram_conv_u: dict[int, torch.Tensor] = field(default_factory=dict)
    engram_conv_doc: dict[int, torch.Tensor] = field(default_factory=dict)

    rope_freqs_local: torch.Tensor = field(init=False)
    rope_freqs_global: torch.Tensor = field(init=False)
    ones_bool: torch.Tensor = field(init=False)
    init_pre: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        c = self.config
        dev, dt = self.device, self.dtype
        self.pos = torch.zeros((1,), device=dev, dtype=torch.long)
        self.cur_doc_id = torch.zeros((1, 1), device=dev, dtype=torch.long)
        self.token_buf = torch.zeros((1, 1), device=dev, dtype=torch.long)
        self.logits_buf = torch.zeros((1, c.vocab_size), device=dev, dtype=dt)
        self.ones_bool = torch.ones((1, 1), device=dev, dtype=torch.bool)
        self.init_pre = torch.zeros((1, c.hc_mult), device=dev, dtype=torch.float32)
        self.init_pre[0, 0] = 1.0

        loop_layers = {l for grp in c.loop_groups for l in grp}
        self.swa_kv, self.swa_doc, self.swa_pos = [], [], []
        for layer in range(c.n_layers):
            r = c.loop_repeats if layer in loop_layers else 1
            self.swa_kv.append(torch.zeros((1, r, c.window_size, c.head_dim), device=dev, dtype=dt))
            self.swa_doc.append(torch.full((1, r, c.window_size), -1, device=dev, dtype=torch.long))
            self.swa_pos.append(torch.full((1, r, c.window_size), -1000000, device=dev, dtype=torch.long))

        for layer in c.kv_source_layers:
            ratio = c.compress_ratios[layer]
            raw_cap = max(c.candidate_block_size, self.max_seq_len // ratio)
            blk = c.candidate_block_size
            cap = ((raw_cap + blk - 1) // blk) * blk
            n_blk = cap // blk
            self.global_kv[layer] = torch.zeros((1, cap, c.head_dim), device=dev, dtype=dt)
            self.index_keys[layer] = torch.zeros((1, cap, c.index_head_dim), device=dev, dtype=dt)
            self.global_doc[layer] = torch.full((1, cap), -1, device=dev, dtype=torch.long)
            self.global_valid[layer] = torch.zeros((1, cap), device=dev, dtype=torch.bool)
            self.global_pos_end[layer] = (torch.arange(cap, device=dev, dtype=torch.long) + 1) * ratio - 1
            self.tie_break_cap[layer] = torch.arange(cap, device=dev, dtype=torch.float32)[None, :] * 1e-7
            self.tie_break_blk[layer] = torch.arange(n_blk, device=dev, dtype=torch.float32)[None, :] * 1e-7
            self.blk_arange[layer] = torch.arange(n_blk, device=dev, dtype=torch.long)[None, :]
            self.pending_x[layer] = torch.zeros((1, 1, c.dim), device=dev, dtype=dt)
            self.pending_doc[layer] = torch.full((1, 1), -1, device=dev, dtype=torch.long)

        k_hist = c.engram_max_ngram_size - 1
        pad_c = c.engram_token_map[c.pad_token_id] if c.engram_enabled else 0
        self.engram_hist_tok = torch.full((1, k_hist), pad_c, device=dev, dtype=torch.long)
        self.engram_hist_doc = torch.full((1, k_hist), -1, device=dev, dtype=torch.long)

        k_conv = c.engram_conv_kernel - 1
        for layer in c.engram_layer_ids:
            self.engram_conv_u[layer] = torch.zeros((1, k_conv, c.dim), device=dev, dtype=dt)
            self.engram_conv_doc[layer] = torch.full((1, k_conv), -1, device=dev, dtype=torch.long)

        half_r = torch.arange(0, c.rope_head_dim, 2, device=dev, dtype=torch.float32) / c.rope_head_dim
        self.rope_freqs_local = c.rope_theta ** (-half_r)
        self.rope_freqs_global = c.compress_rope_theta ** (-half_r)

    def reset(self) -> None:
        c = self.config
        self.pos.zero_()
        self.cur_doc_id.zero_()
        for layer in range(c.n_layers):
            self.swa_kv[layer].zero_()
            self.swa_doc[layer].fill_(-1)
            self.swa_pos[layer].fill_(-1000000)
        for layer in c.kv_source_layers:
            self.global_kv[layer].zero_()
            self.index_keys[layer].zero_()
            self.global_doc[layer].fill_(-1)
            self.global_valid[layer].zero_()
            self.pending_x[layer].zero_()
            self.pending_doc[layer].fill_(-1)
        pad_c = c.engram_token_map[c.pad_token_id] if c.engram_enabled else 0
        self.engram_hist_tok.fill_(pad_c)
        self.engram_hist_doc.fill_(-1)
        for layer in c.engram_layer_ids:
            self.engram_conv_u[layer].zero_()
            self.engram_conv_doc[layer].fill_(-1)


class FastInferenceEngine:
    """Triton-fused + CUDA-Graphed single-stream decode + fast unfolded-SWA/64-sparse prefill."""

    def __init__(self, model: SmolLM2, max_seq_len: int = 1024, use_compile: bool = True):
        self.model = model.eval()
        self.config = model.config
        p = next(model.parameters())
        self.device = p.device
        self.dtype = p.dtype
        self.max_seq_len = max_seq_len
        self.cache = FastKVCache(self.config, max_seq_len=max_seq_len, device=self.device, dtype=self.dtype)
        self._graph: torch.cuda.CUDAGraph | None = None

        # Pre-fuse MoE gate+up weights w13 & shared sw13 (zero extra training overhead; inference-only pack)
        self._moe_w13 = [torch.cat((l.moe.w1.data, l.moe.w3.data), dim=1).contiguous() for l in model.layers]
        self._moe_sw13 = [
            torch.cat((l.moe.shared.w1.weight.data, l.moe.shared.w3.weight.data), dim=0).contiguous()
            for l in model.layers
        ]

        # Compile reusable T=1 micro-kernels once on CUDA (takes ~5s, cuts 7500 -> ~600 kernels!)
        if use_compile and self.device.type == "cuda":
            self._mhc_mix = torch.compile(_mhc_mix_2stream_impl, fullgraph=True)
            self._collapse_norm = torch.compile(_collapse_norm_impl, fullgraph=True)
            self._collapse_loop_norm = torch.compile(_collapse_loop_norm_impl, fullgraph=True)
            self._combine = torch.compile(_combine_2stream_impl, fullgraph=True)
            self._combine_scaled = torch.compile(_combine_2stream_scaled_impl, fullgraph=True)
            self._rope_vec = torch.compile(_rope_vec_impl, fullgraph=True)
            self._moe_t1 = torch.compile(_moe_t1_fused_impl, fullgraph=True)
            self._ple_t1 = torch.compile(_ple_t1_fused_impl, fullgraph=True)
            self._swa_only_t1 = torch.compile(_swa_only_attn_t1_impl, fullgraph=True)
            self._swa_global_t1 = torch.compile(_swa_global_attn_t1_impl, fullgraph=True)
        else:
            self._mhc_mix = _mhc_mix_2stream_impl
            self._collapse_norm = _collapse_norm_impl
            self._collapse_loop_norm = _collapse_loop_norm_impl
            self._combine = _combine_2stream_impl
            self._combine_scaled = _combine_2stream_scaled_impl
            self._rope_vec = _rope_vec_impl
            self._moe_t1 = _moe_t1_fused_impl
            self._ple_t1 = _ple_t1_fused_impl
            self._swa_only_t1 = _swa_only_attn_t1_impl
            self._swa_global_t1 = _swa_global_attn_t1_impl

    def _decode_step_impl(self) -> None:
        c = self.config
        cache = self.cache
        ids = cache.token_buf          # [1, 1]
        pos = cache.pos                # [1]
        doc_id = cache.cur_doc_id      # [1, 1]
        doc_s = doc_id[0, 0]
        pos_s = pos[0]
        w = c.window_size
        inv_sqrt_d = 1.0 / math.sqrt(c.head_dim)

        # Precompute cos/sin ONCE per token (shared across all 48 effective layers!)
        ang_loc = pos.float() * cache.rope_freqs_local  # [width//2]
        cos_loc, sin_loc = ang_loc.cos(), ang_loc.sin()
        ang_glb = pos.float() * cache.rope_freqs_global
        cos_glb, sin_glb = ang_glb.cos(), ang_glb.sin()

        # Precompute ratio-2 slot cos/sin ONCE per token
        gslot_r2 = torch.div(pos, 2, rounding_mode="floor")
        ang_r2 = (gslot_r2 * 2).float() * cache.rope_freqs_global
        cos_r2, sin_r2 = ang_r2.cos(), ang_r2.sin()
        is_odd = (pos & 1).bool().unsqueeze(0)

        x = self.model.embed(ids)[0].unsqueeze(1).expand(1, c.hc_mult, c.dim).contiguous()  # [1, 2, D]
        pre = cache.init_pre

        # Static Engram hash update
        hashes = None
        if self.model.engram_hash is not None:
            eh = self.model.engram_hash
            mapped = eh.token_map[ids]  # [1, 1]
            full_tok = torch.cat((cache.engram_hist_tok, mapped), dim=1)
            full_doc = torch.cat((cache.engram_hist_doc, doc_id), dim=1)
            rev_tok = full_tok.flip(1)
            rev_doc = full_doc.flip(1)
            masked_tok = torch.where(rev_doc == doc_id, rev_tok, eh.pad_compressed).unsqueeze(1)
            hashes = eh._hash_history(masked_tok)  # [1, 1, L_eng, 24]
            cache.engram_hist_tok.copy_(full_tok[:, 1:])
            cache.engram_hist_doc.copy_(full_doc[:, 1:])

        kv_src: int | None = None
        sel_idx: torch.Tensor | None = None
        sel_valid: torch.Tensor | None = None
        candidates: torch.Tensor | None = None
        swa_slot = pos % w  # [1]

        def run_layer(layer_idx: int, pass_idx: int, loop_emb=None, loop_scale=None):
            nonlocal x, pre, kv_src, sel_idx, sel_valid, candidates
            key = str(layer_idx)

            # 1. Pre-block Engram
            if key in self.model.engrams and hashes is not None:
                j = c.engram_layer_ids.index(layer_idx)
                eng = self.model.engrams[key]
                vec = eng.embed(hashes[:, :, j]).flatten(-2)  # [1, 1, 384]
                ef = eng.fusion
                kv = ef.wkv(vec)
                k_e, v_e = kv.split([ef.streams * ef.dim, ef.dim], dim=-1)
                k_e = k_e.float().reshape(1, ef.streams, ef.dim)
                hf = x.float()
                rstd = torch.rsqrt(hf.square().mean(-1) + ef.eps) * torch.rsqrt(k_e.square().mean(-1) + ef.eps)
                dot = (hf * ef.q_weight.float() * ef.k_weight.float() * k_e).sum(-1) * rstd * (ef.dim ** -0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))

                u = F.silu(ef.conv_norm(v_e))  # [1, 1, D]
                full_u = torch.cat((cache.engram_conv_u[layer_idx], u), dim=1)
                full_d = torch.cat((cache.engram_conv_doc[layer_idx], doc_id), dim=1)
                same_d = (full_d == doc_id).to(u.dtype)
                w_rev = ef.conv_weight.to(u.dtype).flip(1).transpose(0, 1).unsqueeze(0)
                conv_out = (full_u * same_d.unsqueeze(-1) * w_rev).sum(dim=1, keepdim=True)
                cache.engram_conv_u[layer_idx].copy_(full_u[:, 1:])
                cache.engram_conv_doc[layer_idx].copy_(full_d[:, 1:])
                v_out = ef.v_norm(v_e + conv_out)[0]  # [1, D]
                s_scale = ef.stream_scale.float().reshape(1, ef.streams, 1)
                x = (hf + (gate.unsqueeze(-1) * s_scale) * v_out.float().unsqueeze(1)).to(x.dtype)

            # 2. Block: mHC + Attention
            block = self.model.layers[layer_idx]
            attn = block.attention
            apre, apost, amat = self._mhc_mix(x, block.hc_attn_fn, block.hc_attn_scale, block.hc_attn_base, c.norm_eps, c.hc_eps)
            if loop_emb is not None:
                xn = self._collapse_loop_norm(x, pre, loop_emb, block.attn_norm.weight, c.norm_eps)
            else:
                xn = self._collapse_norm(x, pre, block.attn_norm.weight, c.norm_eps)  # [1, D]

            cos_a, sin_a = (cos_glb, sin_glb) if attn.ratio else (cos_loc, sin_loc)
            qr = attn.q_norm(attn.wq_a(xn))  # [1, q_lora]
            q = self._rope_vec(attn.wq_b(qr).reshape(c.n_heads, c.head_dim), cos_a, sin_a, c.rope_head_dim)
            loc_new = self._rope_vec(attn.kv_norm(attn.wkv(xn)), cos_a, sin_a, c.rope_head_dim)  # [1, D_h]

            cache.swa_kv[layer_idx][0, pass_idx].index_copy_(0, swa_slot, loc_new)
            cache.swa_doc[layer_idx][0, pass_idx].index_copy_(0, swa_slot, doc_id[0])
            cache.swa_pos[layer_idx][0, pass_idx].index_copy_(0, swa_slot, pos)

            s_kv = cache.swa_kv[layer_idx][0, pass_idx]    # [W, D_h]
            s_doc = cache.swa_doc[layer_idx][0, pass_idx]  # [W]
            s_pos = cache.swa_pos[layer_idx][0, pass_idx]  # [W]

            if attn.ratio:
                if hasattr(attn, "compressor"):
                    kv_src = layer_idx
                    if attn.ratio == 1:
                        raw = attn.compressor(xn.unsqueeze(1))[0]  # [1, D_h]
                        gkv_new = self._rope_vec(raw, cos_glb, sin_glb, c.rope_head_dim)
                        ikey_new = self._rope_vec(attn.indexer.k_norm(attn.indexer.wk(raw)), cos_glb, sin_glb, c.rope_head_dim)
                        cache.global_kv[layer_idx][0].index_copy_(0, pos, gkv_new)
                        cache.index_keys[layer_idx][0].index_copy_(0, pos, ikey_new)
                        cache.global_doc[layer_idx][0].index_copy_(0, pos, doc_id[0])
                        cache.global_valid[layer_idx][0].index_copy_(0, pos, cache.ones_bool[0])
                    else:
                        pair_x = torch.cat((cache.pending_x[layer_idx], xn.unsqueeze(1)), dim=1)
                        raw = attn.compressor(pair_x)[0]  # [1, D_h]
                        gkv_new = self._rope_vec(raw, cos_r2, sin_r2, c.rope_head_dim)
                        ikey_new = self._rope_vec(attn.indexer.k_norm(attn.indexer.wk(raw)), cos_r2, sin_r2, c.rope_head_dim)
                        same_pair = (cache.pending_doc[layer_idx] == doc_id) & is_odd
                        cache.global_kv[layer_idx][0].index_copy_(0, gslot_r2, gkv_new)
                        cache.index_keys[layer_idx][0].index_copy_(0, gslot_r2, ikey_new)
                        cache.global_doc[layer_idx][0].index_copy_(0, gslot_r2, doc_id[0])
                        cache.global_valid[layer_idx][0].index_copy_(0, gslot_r2, same_pair[0])
                        cache.pending_x[layer_idx].copy_(xn.unsqueeze(1))
                        cache.pending_doc[layer_idx].copy_(doc_id)

                assert kv_src is not None
                gkv = cache.global_kv[kv_src][0]          # [cap, D_h]
                ikeys = cache.index_keys[kv_src][0]       # [cap, D_idx]
                gdoc = cache.global_doc[kv_src]           # [1, cap]
                gval = cache.global_valid[kv_src]         # [1, cap]
                gpos_end = cache.global_pos_end[kv_src]   # [cap]
                cap = gkv.shape[0]

                if hasattr(attn, "indexer"):
                    causal = (gpos_end[None, :] <= pos_s) & gval & (gdoc == doc_s)  # [1, cap]
                    iq = self._rope_vec(
                        attn.indexer.wq(qr).reshape(c.index_n_heads, c.index_head_dim), cos_a, sin_a, c.rope_head_dim
                    )
                    aff = torch.matmul(iq, ikeys.transpose(0, 1)).float().relu()
                    iw = attn.indexer.weights_proj(xn)[0].float() / math.sqrt(c.index_head_dim * c.index_n_heads)
                    iscores = (aff * iw[:, None]).sum(0, keepdim=True)  # [1, cap]

                    valid = causal
                    masked = iscores.masked_fill(~valid, -torch.inf)
                    if layer_idx == c.candidate_source_layer:
                        blk = c.candidate_block_size
                        n_blk = cap // blk
                        block_scores = masked.view(1, n_blk, blk).amax(-1)
                        newest = torch.div(torch.div(pos + 1, attn.ratio, rounding_mode="floor") - 1, blk, rounding_mode="floor")
                        is_newest = cache.blk_arange[kv_src] == newest[:, None]
                        block_scores = block_scores.masked_fill(is_newest & valid.any(dim=-1, keepdim=True), torch.inf)
                        kb = min(c.candidate_topk_blocks, n_blk)
                        _, b_idx = (block_scores - cache.tie_break_blk[kv_src]).topk(kb, dim=-1)
                        b_vals = block_scores.gather(-1, b_idx)
                        cand_blocks = torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                            -1, b_idx, torch.isfinite(b_vals) | (b_vals == torch.inf)
                        )
                        candidates = cand_blocks.repeat_interleave(blk, dim=-1)
                    elif layer_idx > c.candidate_source_layer >= 0:
                        assert candidates is not None
                        valid = valid & candidates
                        masked = masked.masked_fill(~valid, -torch.inf)

                    k = min(c.index_topk, cap)
                    _, sel_idx_2d = (masked - cache.tie_break_cap[kv_src]).topk(k, dim=-1)
                    picked_vals = masked.gather(-1, sel_idx_2d)
                    sel_idx = sel_idx_2d[0]
                    sel_valid = (torch.isfinite(picked_vals) & causal.gather(-1, sel_idx_2d))[0]

                assert sel_idx is not None and sel_valid is not None
                out = self._swa_global_t1(
                    q, s_kv, s_doc, s_pos, gkv, sel_idx, sel_valid, pos_s, doc_s, attn.sink, inv_sqrt_d, w
                )
            else:
                out = self._swa_only_t1(q, s_kv, s_doc, s_pos, pos_s, doc_s, attn.sink, inv_sqrt_d, w)

            out = self._rope_vec(out, cos_a, -sin_a, c.rope_head_dim).reshape(1, -1)  # [1, D]
            y_attn = attn.wo(out)
            if loop_scale is not None:
                x = self._combine_scaled(y_attn, x, apost, amat, loop_scale)
            else:
                x = self._combine(y_attn, x, apost, amat)

            # 3. Block: mHC + Fused Top-2 MoE
            fpre, fpost, fmat = self._mhc_mix(x, block.hc_ffn_fn, block.hc_ffn_scale, block.hc_ffn_base, c.norm_eps, c.hc_eps)
            if loop_emb is not None:
                xfn = self._collapse_loop_norm(x, apre, loop_emb, block.ffn_norm.weight, c.norm_eps)
            else:
                xfn = self._collapse_norm(x, apre, block.ffn_norm.weight, c.norm_eps)
            y_ffn = self._moe_t1(
                xfn,
                block.moe.router.weight,
                block.moe.correction,
                self._moe_w13[layer_idx],
                block.moe.w2,
                self._moe_sw13[layer_idx],
                block.moe.shared.w2.weight,
                block.moe.top_k,
            )
            if loop_scale is not None:
                x = self._combine_scaled(y_ffn, x, fpost, fmat, loop_scale)
            else:
                x = self._combine(y_ffn, x, fpost, fmat)
            pre = fpre

            # 4. Post-FFN Gemma-4 Unigram PLE
            if key in self.model.ples:
                ple = self.model.ples[key]
                e = ple.embed(ids[0])  # [1, d_ple]
                x = self._ple_t1(
                    x, e, ple.fusion.gate_proj.weight, ple.fusion.up_proj.weight,
                    ple.fusion.norm.weight, ple.fusion.stream_scale, c.norm_eps
                )

        for item in self.model._schedule:
            if item[0] == "single":
                run_layer(item[1], 0)
            else:
                _, g_idx, grp = item
                loop_embs = self.model.loop_step_embs[g_idx]
                loop_scale = self.model.loop_scales[g_idx]
                for r in range(c.loop_repeats):
                    for layer_idx in grp:
                        run_layer(layer_idx, r, loop_emb=loop_embs[r], loop_scale=loop_scale)

        hidden = self._collapse_norm(x, pre, self.model.norm.weight, c.norm_eps)  # [1, D]
        cache.logits_buf.copy_(F.linear(hidden, self.model.embed.weight.to(hidden.dtype)))

        is_eos = (ids == c.eos_token_id).to(torch.long)
        cache.cur_doc_id.add_(is_eos)
        cache.pos.add_(1)

    @torch.no_grad()
    def capture_decode_graph(self) -> None:
        if self.device.type != "cuda":
            return
        self.cache.reset()
        self.cache.token_buf.fill_(4)
        # Warmup (triggers Triton compile of the 10 small micro-kernels on first run)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._decode_step_impl()
        torch.cuda.current_stream().wait_stream(s)

        self.cache.reset()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._decode_step_impl()
        self._graph = g
        self.cache.reset()

    @torch.no_grad()
    def prefill(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Fast parallel prefill for prompt [1, T] using unfolded SWA + 64-sparse CSA2, populating FastKVCache."""
        c = self.config
        cache = self.cache
        cache.reset()
        b, t = prompt_ids.shape
        assert b == 1 and t <= self.max_seq_len

        pos = torch.arange(t, device=self.device)
        doc_id = compute_doc_ids(prompt_ids, c.eos_token_id)
        w = c.window_size
        inv_sqrt_d = 1.0 / math.sqrt(c.head_dim)

        x = self.model.embed(prompt_ids).unsqueeze(-2).expand(1, t, c.hc_mult, c.dim).contiguous()
        pre = x.new_zeros(1, t, c.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1.0

        hashes = None
        if self.model.engram_hash is not None:
            hashes, hist_tok, hist_doc = self.model.engram_hash.forward_cached(prompt_ids, doc_id, None, None)
            cache.engram_hist_tok.copy_(hist_tok)
            cache.engram_hist_doc.copy_(hist_doc)

        kv_src: int | None = None
        sel_indices: torch.Tensor | None = None
        sel_valid: torch.Tensor | None = None
        candidates: torch.Tensor | None = None

        w_eff = min(w, t)
        write_pos = pos[-w_eff:]
        write_slots = write_pos % w

        def run_layer(layer_idx: int, pass_idx: int, loop_emb=None, loop_scale=None):
            nonlocal x, pre, kv_src, sel_indices, sel_valid, candidates
            key = str(layer_idx)

            if key in self.model.engrams and hashes is not None:
                j = c.engram_layer_ids.index(layer_idx)
                eng = self.model.engrams[key]
                vec = eng.lookup(hashes[:, :, j])
                x, c_u, c_d = eng.fusion(x, vec, doc_id, None, None, use_cache=True)
                cache.engram_conv_u[layer_idx].copy_(c_u)
                cache.engram_conv_doc[layer_idx].copy_(c_d)

            block = self.model.layers[layer_idx]
            attn = block.attention
            apre, apost, amat = block.mixes(x, "attn")
            h_attn = Block.collapse(x, pre)
            if loop_emb is not None:
                h_attn = h_attn + loop_emb.to(h_attn.dtype)
            xn = block.attn_norm(h_attn)

            theta = c.compress_rope_theta if attn.ratio else c.rope_theta
            qr = attn.q_norm(attn.wq_a(xn))
            q = rope(attn.wq_b(qr).unflatten(-1, (c.n_heads, c.head_dim)), pos, c.rope_head_dim, theta)
            local = rope(attn.kv_norm(attn.wkv(xn)), pos, c.rope_head_dim, theta)

            cache.swa_kv[layer_idx][:, pass_idx, write_slots] = local[:, -w_eff:]
            cache.swa_doc[layer_idx][:, pass_idx, write_slots] = doc_id[:, -w_eff:]
            cache.swa_pos[layer_idx][:, pass_idx, write_slots] = write_pos.unsqueeze(0)

            loc_win = F.pad(local, (0, 0, w_eff - 1, 0)).unfold(1, w_eff, 1)
            doc_win = F.pad(doc_id, (w_eff - 1, 0), value=-1).unfold(1, w_eff, 1)
            loc_mask = doc_win == doc_id.unsqueeze(-1)
            loc_scores = torch.matmul(q, loc_win).float() * inv_sqrt_d
            loc_scores = loc_scores.masked_fill(~loc_mask[:, :, None, :], -torch.inf)

            has_global = False
            g_scores = None
            g_sel = None

            if attn.ratio:
                if hasattr(attn, "compressor"):
                    kv_src = layer_idx
                    raw = attn.compressor(xn)
                    n_comp = raw.shape[1]
                    if n_comp > 0:
                        gpos = torch.arange(n_comp, device=self.device) * attn.ratio
                        gkv_c = rope(raw, gpos, c.rope_head_dim, theta)
                        ikey_c = attn.indexer.project_keys(raw, gpos, theta)
                        cache.global_kv[layer_idx][:, :n_comp].copy_(gkv_c)
                        cache.index_keys[layer_idx][:, :n_comp].copy_(ikey_c)
                        if attn.ratio == 1:
                            cache.global_doc[layer_idx][:, :n_comp].copy_(doc_id[:, :n_comp])
                            cache.global_valid[layer_idx][:, :n_comp].fill_(True)
                        else:
                            grouped = doc_id[:, : n_comp * attn.ratio].unflatten(1, (n_comp, attn.ratio))
                            gdoc_c = grouped[:, :, 0]
                            gval_c = (grouped == gdoc_c.unsqueeze(-1)).all(dim=-1)
                            cache.global_doc[layer_idx][:, :n_comp].copy_(gdoc_c)
                            cache.global_valid[layer_idx][:, :n_comp].copy_(gval_c)
                    if attn.ratio > 1 and (t % attn.ratio == 1):
                        cache.pending_x[layer_idx].copy_(xn[:, -1:])
                        cache.pending_doc[layer_idx].copy_(doc_id[:, -1:])

                assert kv_src is not None
                n_comp = t // attn.ratio
                if n_comp > 0:
                    gkv = cache.global_kv[kv_src][:, :n_comp]
                    ikeys = cache.index_keys[kv_src][:, :n_comp]
                    gdoc = cache.global_doc[kv_src][:, :n_comp]
                    gval = cache.global_valid[kv_src][:, :n_comp]

                    if hasattr(attn, "indexer"):
                        causal_pos = (torch.arange(n_comp, device=self.device)[None, :] + 1) * attn.ratio <= pos[:, None] + 1
                        causal = causal_pos[None] & (gdoc[:, None, :] == doc_id[:, :, None]) & gval[:, None, :]
                        valid = causal
                        iscores = attn.indexer.scores(xn, qr, ikeys, pos, theta)
                        masked = iscores.masked_fill(~valid, -torch.inf)

                        if layer_idx == c.candidate_source_layer:
                            blk = c.candidate_block_size
                            pad_len = (-n_comp) % blk
                            block_scores = F.pad(masked, (0, pad_len), value=-torch.inf).unflatten(-1, (-1, blk)).amax(-1)
                            newest = ((pos + 1) // attn.ratio - 1) // blk
                            n_blk = block_scores.shape[-1]
                            is_newest = torch.arange(n_blk, device=self.device)[None, None] == newest[None, :, None]
                            block_scores = block_scores.masked_fill(is_newest & valid.any(dim=-1, keepdim=True), torch.inf)
                            kb = min(c.candidate_topk_blocks, n_blk)
                            _, b_idx = (block_scores - torch.arange(n_blk, device=self.device, dtype=torch.float32)[None, None, :] * 1e-7).topk(kb, dim=-1)
                            b_vals = block_scores.gather(-1, b_idx)
                            cand_blocks = torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                                -1, b_idx, torch.isfinite(b_vals) | (b_vals == torch.inf)
                            )
                            candidates = cand_blocks.repeat_interleave(blk, dim=-1)[..., :n_comp]
                        elif layer_idx > c.candidate_source_layer >= 0:
                            assert candidates is not None
                            valid = valid & candidates
                            masked = masked.masked_fill(~valid, -torch.inf)

                        k = min(c.index_topk, n_comp)
                        _, sel_indices = (masked - torch.arange(n_comp, device=self.device, dtype=torch.float32)[None, None, :] * 1e-7).topk(k, dim=-1)
                        picked_vals = masked.gather(-1, sel_indices)
                        sel_valid = torch.isfinite(picked_vals) & causal.gather(-1, sel_indices)

                    assert sel_indices is not None and sel_valid is not None
                    k_sel = sel_indices.shape[-1]
                    g_sel = gkv[0].index_select(0, sel_indices.reshape(-1)).reshape(1, t, k_sel, c.head_dim)
                    g_scores = torch.matmul(q, g_sel.transpose(-1, -2)).float() * inv_sqrt_d
                    g_scores = g_scores.masked_fill(~sel_valid[:, :, None, :], -torch.inf)
                    has_global = True

            s_sink = attn.sink.float()[None, None, :, None].expand(1, t, c.n_heads, 1)
            if has_global and g_scores is not None and g_sel is not None:
                probs = torch.cat((loc_scores, g_scores, s_sink), dim=-1).softmax(-1)
                p_loc = probs[..., :w_eff].to(q.dtype)
                p_g = probs[..., w_eff : w_eff + g_sel.shape[2]].to(q.dtype)
                out = torch.matmul(p_loc, loc_win.transpose(-1, -2)) + torch.matmul(p_g, g_sel)
            else:
                probs = torch.cat((loc_scores, s_sink), dim=-1).softmax(-1)[..., :-1].to(q.dtype)
                out = torch.matmul(probs, loc_win.transpose(-1, -2))

            out = rope(out, pos, c.rope_head_dim, theta, inverse=True)
            y_attn = attn.wo(out.flatten(-2))
            post_a = apost * loop_scale.float() if loop_scale is not None else apost
            x = Block.combine(y_attn, x, post_a, amat)

            fpre, fpost, fmat = block.mixes(x, "ffn")
            h_ffn = Block.collapse(x, apre)
            if loop_emb is not None:
                h_ffn = h_ffn + loop_emb.to(h_ffn.dtype)
            y_ffn = block.moe(block.ffn_norm(h_ffn))
            post_f = fpost * loop_scale.float() if loop_scale is not None else fpost
            x = Block.combine(y_ffn, x, post_f, fmat)
            pre = fpre

            if key in self.model.ples:
                x = self.model.ples[key](x, prompt_ids)

        for item in self.model._schedule:
            if item[0] == "single":
                run_layer(item[1], 0)
            else:
                _, g_idx, grp = item
                loop_embs = self.model.loop_step_embs[g_idx]
                loop_scale = self.model.loop_scales[g_idx]
                for r in range(c.loop_repeats):
                    for layer_idx in grp:
                        run_layer(layer_idx, r, loop_emb=loop_embs[r], loop_scale=loop_scale)

        cache.pos.fill_(t)
        next_doc = doc_id[0, -1] + int(prompt_ids[0, -1].item() == c.eos_token_id)
        cache.cur_doc_id.fill_(next_doc)
        hidden = self.model.norm(Block.collapse(x, pre))
        return F.linear(hidden, self.model.embed.weight.to(hidden.dtype))

    @torch.no_grad()
    def decode_token(self, token_id: torch.Tensor) -> torch.Tensor:
        self.cache.token_buf.copy_(token_id.reshape(1, 1))
        if self._graph is not None:
            self._graph.replay()
        else:
            self._decode_step_impl()
        return self.cache.logits_buf

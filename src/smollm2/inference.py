"""Cached prefill & autoregressive decode engine for SmolLM v2.

Guarantees exact equivalence with full-prefix SmolLM2.forward(), including:
  - Per-pass SWA ring buffers [B, R, window_size, head_dim] for looped decoder layers
    (R=2 on L21..24 and L29..32; R=1 on non-looped layers; 0 extra Global KV bytes!)
  - Incomplete odd-length ratio-2 compression pending buffer at L2, L8, L14
  - Shared Decoder Global KV + Hierarchical Candidate Pool at Layer 20
  - Per-layer Engram causal Conv1D state + token-history ring buffer
  - Strict EOS doc_id boundary isolation across prefill & decode chunks
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import torch
from torch.nn import functional as F

from .config import SmolLM2Config
from .model import Block, SmolLM2, rope, stable_topk


@dataclass
class KVCache:
    config: SmolLM2Config
    batch_size: int
    max_seq_len: int
    device: torch.device
    dtype: torch.dtype

    pos: int = 0
    current_doc_id: torch.Tensor = field(init=False)  # [B] doc_id for NEXT incoming token

    # Per-layer SWA ring buffers: swa_kv[layer] has shape [B, R_layer, window, head_dim]
    # and swa_doc[layer] has shape [B, R_layer, window] (initialized to -1)
    swa_kv: list[torch.Tensor] = field(init=False)
    swa_doc: list[torch.Tensor] = field(init=False)
    swa_pos: list[torch.Tensor] = field(init=False)

    # Global compressed KV & index keys at kv_source_layers (2, 8, 14, 20)
    global_kv: dict[int, torch.Tensor] = field(default_factory=dict)
    index_keys: dict[int, torch.Tensor] = field(default_factory=dict)
    global_doc: dict[int, torch.Tensor] = field(default_factory=dict)
    global_valid_pair: dict[int, torch.Tensor] = field(default_factory=dict)
    global_len: dict[int, int] = field(default_factory=dict)

    # 1-token pending buffer for incomplete ratio-2 pairs at L2, L8, L14
    pending_x: dict[int, torch.Tensor | None] = field(default_factory=dict)
    pending_doc: dict[int, torch.Tensor | None] = field(default_factory=dict)

    # Engram streaming history & per-Engram-layer Conv1D buffers
    engram_hist_tokens: torch.Tensor | None = None
    engram_hist_doc_ids: torch.Tensor | None = None
    engram_conv_state: dict[int, torch.Tensor | None] = field(default_factory=dict)
    engram_conv_doc: dict[int, torch.Tensor | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        c = self.config
        b, dev, dt = self.batch_size, self.device, self.dtype
        self.current_doc_id = torch.zeros((b,), device=dev, dtype=torch.long)

        loop_layers = {l for grp in c.loop_groups for l in grp}
        self.swa_kv = []
        self.swa_doc = []
        self.swa_pos = []
        for layer in range(c.n_layers):
            r = c.loop_repeats if layer in loop_layers else 1
            self.swa_kv.append(torch.zeros((b, r, c.window_size, c.head_dim), device=dev, dtype=dt))
            self.swa_doc.append(torch.full((b, r, c.window_size), -1, device=dev, dtype=torch.long))
            self.swa_pos.append(torch.full((b, r, c.window_size), -1, device=dev, dtype=torch.long))

        for layer in c.kv_source_layers:
            ratio = c.compress_ratios[layer]
            cap = self.max_seq_len // ratio
            self.global_kv[layer] = torch.zeros((b, cap, c.head_dim), device=dev, dtype=dt)
            self.index_keys[layer] = torch.zeros((b, cap, c.index_head_dim), device=dev, dtype=dt)
            self.global_doc[layer] = torch.full((b, cap), -1, device=dev, dtype=torch.long)
            self.global_valid_pair[layer] = torch.zeros((b, cap), device=dev, dtype=torch.bool)
            self.global_len[layer] = 0
            self.pending_x[layer] = None
            self.pending_doc[layer] = None

        for layer in c.engram_layer_ids:
            self.engram_conv_state[layer] = None
            self.engram_conv_doc[layer] = None

    def advance_doc_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Compute doc_id for incoming chunk `ids` [B, T] and advance current_doc_id."""
        b, t = ids.shape
        eos = self.config.eos_token_id
        doc_ids = torch.empty((b, t), device=ids.device, dtype=torch.long)
        cur = self.current_doc_id.clone()
        for step in range(t):
            doc_ids[:, step] = cur
            cur = cur + (ids[:, step] == eos).to(torch.long)
        self.current_doc_id = cur
        return doc_ids


class CachedInferenceEngine:
    """Reference cached prefill + decode engine with exact looped SWA & CSA2 parity."""

    def __init__(self, model: SmolLM2):
        self.model = model
        self.config = model.config

    def make_cache(self, batch_size: int = 1, max_seq_len: int | None = None) -> KVCache:
        p = next(self.model.parameters())
        return KVCache(
            config=self.config,
            batch_size=batch_size,
            max_seq_len=max_seq_len or self.config.max_seq_len,
            device=p.device,
            dtype=p.dtype,
        )

    def _attention_cached(
        self,
        layer_idx: int,
        pass_idx: int,
        x: torch.Tensor,
        positions: torch.Tensor,
        doc_id: torch.Tensor,
        cache: KVCache,
        shared_state: tuple[int | None, torch.Tensor | None, torch.Tensor | None],
    ) -> tuple[torch.Tensor, tuple[int | None, torch.Tensor | None, torch.Tensor | None]]:
        c = self.config
        attn = self.model.layers[layer_idx].attention
        b, t, _ = x.shape
        theta = c.compress_rope_theta if attn.ratio else c.rope_theta

        qr = attn.q_norm(attn.wq_a(x))
        q = rope(attn.wq_b(qr).unflatten(-1, (c.n_heads, c.head_dim)), positions, c.rope_head_dim, theta)
        local_new = rope(attn.kv_norm(attn.wkv(x)), positions, c.rope_head_dim, theta)

        # Update per-pass SWA ring buffer [B, R, window_size, head_dim]
        w = c.window_size
        # For T > w, only the last w tokens remain in the ring buffer after this chunk,
        # but during this chunk every token attends to previous ring contents + earlier tokens in this chunk.
        prev_len = min(cache.pos, w)
        if prev_len > 0:
            # Extract previous valid SWA entries in chronological order
            prev_abs_pos = torch.arange(cache.pos - prev_len, cache.pos, device=x.device)
            prev_slots = prev_abs_pos % w
            hist_kv = cache.swa_kv[layer_idx][:, pass_idx].index_select(1, prev_slots)
            hist_doc = cache.swa_doc[layer_idx][:, pass_idx].index_select(1, prev_slots)
            hist_pos = cache.swa_pos[layer_idx][:, pass_idx].index_select(1, prev_slots)
            local_kv = torch.cat((hist_kv, local_new), dim=1)
            local_doc = torch.cat((hist_doc, doc_id), dim=1)
            local_pos = torch.cat((hist_pos, positions.unsqueeze(0).expand(b, -1)), dim=1)
        else:
            local_kv = local_new
            local_doc = doc_id
            local_pos = positions.unsqueeze(0).expand(b, -1)

        # Write new tokens into ring buffer slots for this (layer, pass_idx)
        write_len = min(t, w)
        write_pos = positions[-write_len:]
        write_slots = write_pos % w
        cache.swa_kv[layer_idx][:, pass_idx, write_slots] = local_new[:, -write_len:]
        cache.swa_doc[layer_idx][:, pass_idx, write_slots] = doc_id[:, -write_len:]
        cache.swa_pos[layer_idx][:, pass_idx, write_slots] = write_pos.unsqueeze(0).expand(b, -1)

        # Local SWA mask with strict EOS doc_id isolation
        q_pos = positions[None, :, None]  # [1, T, 1]
        k_pos = local_pos[:, None, :]  # [B, 1, L_loc]
        local_mask = (k_pos <= q_pos) & (k_pos > q_pos - w) & (local_doc[:, None, :] == doc_id[:, :, None])

        scores = torch.einsum("bthd,bnd->bhtn", q.float(), local_kv.float()) / math.sqrt(c.head_dim)
        scores = scores.masked_fill(~local_mask[:, None], -torch.inf)
        values = local_kv

        kv_src, selected, candidates = shared_state
        if attn.ratio:
            if hasattr(attn, "compressor"):
                kv_src = layer_idx
                # Combine any 1-token pending buffer from previous odd-length step
                if cache.pending_x[layer_idx] is not None:
                    comp_x = torch.cat((cache.pending_x[layer_idx], x), dim=1)
                    comp_doc = torch.cat((cache.pending_doc[layer_idx], doc_id), dim=1)
                else:
                    comp_x = x
                    comp_doc = doc_id

                n_new = comp_x.shape[1] // attn.ratio
                rem = comp_x.shape[1] % attn.ratio
                if rem > 0:
                    cache.pending_x[layer_idx] = comp_x[:, -rem:].contiguous()
                    cache.pending_doc[layer_idx] = comp_doc[:, -rem:].contiguous()
                else:
                    cache.pending_x[layer_idx] = None
                    cache.pending_doc[layer_idx] = None

                if n_new > 0:
                    old_n = cache.global_len[layer_idx]
                    raw_new = attn.compressor(comp_x[:, : n_new * attn.ratio])
                    gpos_new = torch.arange(old_n, old_n + n_new, device=x.device) * attn.ratio
                    gkv_new = rope(raw_new, gpos_new, c.rope_head_dim, theta)
                    ikeys_new = attn.indexer.project_keys(raw_new, gpos_new, theta)

                    if attn.ratio == 1:
                        gdoc_new = comp_doc[:, :n_new]
                        gvalid_new = torch.ones((b, n_new), device=x.device, dtype=torch.bool)
                    else:
                        grouped = comp_doc[:, : n_new * attn.ratio].unflatten(1, (n_new, attn.ratio))
                        gdoc_new = grouped[:, :, 0]
                        gvalid_new = (grouped == gdoc_new.unsqueeze(-1)).all(dim=-1)

                    cache.global_kv[layer_idx][:, old_n : old_n + n_new] = gkv_new
                    cache.index_keys[layer_idx][:, old_n : old_n + n_new] = ikeys_new
                    cache.global_doc[layer_idx][:, old_n : old_n + n_new] = gdoc_new
                    cache.global_valid_pair[layer_idx][:, old_n : old_n + n_new] = gvalid_new
                    cache.global_len[layer_idx] = old_n + n_new

            assert kv_src is not None
            n = cache.global_len[kv_src]
            if n > 0:
                gkv = cache.global_kv[kv_src][:, :n]
                ikeys = cache.index_keys[kv_src][:, :n]
                gdoc = cache.global_doc[kv_src][:, :n]
                gvalid_pair = cache.global_valid_pair[kv_src][:, :n]

                causal_pos = (torch.arange(n, device=x.device)[None, :] + 1) * attn.ratio <= positions[:, None] + 1
                same_doc_g = (gdoc[:, None, :] == doc_id[:, :, None]) & gvalid_pair[:, None, :]
                causal = causal_pos[None] & same_doc_g
                valid = causal

                gscores = torch.einsum("bthd,bnd->bhtn", q.float(), gkv.float()) / math.sqrt(c.head_dim)
                if hasattr(attn, "indexer"):
                    iscores = attn.indexer.scores(x, qr, ikeys, positions, theta)
                    masked = iscores.masked_fill(~valid, -torch.inf)
                    if layer_idx == c.candidate_source_layer:
                        block = c.candidate_block_size
                        pad_len = (-n) % block
                        block_scores = F.pad(masked, (0, pad_len), value=-torch.inf).unflatten(-1, (-1, block)).amax(-1)
                        newest = ((positions + 1) // attn.ratio - 1) // block
                        n_blocks = block_scores.shape[-1]
                        is_newest = torch.arange(n_blocks, device=x.device)[None, None] == newest[None, :, None]
                        has_any_valid = valid.any(dim=-1, keepdim=True)
                        block_scores = block_scores.masked_fill(is_newest & has_any_valid, torch.inf)
                        kb = min(c.candidate_topk_blocks, n_blocks)
                        b_idx, b_vals = stable_topk(block_scores, kb)
                        cand_blocks = torch.zeros_like(block_scores, dtype=torch.bool).scatter(
                            -1, b_idx, torch.isfinite(b_vals) | (b_vals == torch.inf)
                        )
                        candidates = cand_blocks.repeat_interleave(block, dim=-1)[..., :n]
                    elif layer_idx > c.candidate_source_layer >= 0:
                        assert candidates is not None
                        valid = valid & candidates
                        masked = masked.masked_fill(~valid, -torch.inf)

                    k = min(c.index_topk, n)
                    indices, picked_values = stable_topk(masked, k)
                    selected = torch.zeros_like(valid).scatter(-1, indices, torch.isfinite(picked_values))

                assert selected is not None
                gscores = gscores.masked_fill(~(selected & causal)[:, None], -torch.inf)
                scores = torch.cat((scores, gscores), dim=-1)
                values = torch.cat((local_kv, gkv), dim=1)
            else:
                selected = torch.zeros((b, t, 0), device=x.device, dtype=torch.bool)
                if layer_idx == c.candidate_source_layer:
                    candidates = torch.zeros((b, t, 0), device=x.device, dtype=torch.bool)

        sink = attn.sink.float()[None, :, None, None].expand(b, -1, t, 1)
        probabilities = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
        output = torch.einsum("bhtn,bnd->bthd", probabilities.to(values.dtype), values)
        output = rope(output, positions, c.rope_head_dim, theta, inverse=True)
        return attn.wo(output.flatten(-2)), (kv_src, selected, candidates)

    @torch.no_grad()
    def forward_chunk(
        self,
        ids: torch.Tensor,
        cache: KVCache,
        disable_engram: bool = False,
        disable_ple: bool = False,
    ) -> torch.Tensor:
        """Process a prompt chunk [B, T] or single decode token [B, 1] and return logits [B, T, V]."""
        c = self.config
        b, t = ids.shape
        if cache.pos + t > cache.max_seq_len:
            raise ValueError(f"Sequence length {cache.pos + t} exceeds cache capacity {cache.max_seq_len}")

        positions = torch.arange(cache.pos, cache.pos + t, device=ids.device)
        doc_id = cache.advance_doc_ids(ids)

        x = self.model.embed(ids).unsqueeze(-2).expand(-1, -1, c.hc_mult, -1).contiguous()
        pre = x.new_zeros(b, t, c.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1.0

        hashes = None
        if self.model.engram_hash is not None and not disable_engram:
            hashes, cache.engram_hist_tokens, cache.engram_hist_doc_ids = self.model.engram_hash.forward_cached(
                ids, doc_id, cache.engram_hist_tokens, cache.engram_hist_doc_ids
            )

        shared_state: tuple[int | None, torch.Tensor | None, torch.Tensor | None] = (None, None, None)

        def run_layer(layer_idx: int, pass_idx: int, loop_emb=None, loop_scale=None):
            nonlocal x, pre, shared_state
            key = str(layer_idx)
            # 1. Pre-block Engram
            if not disable_engram and key in self.model.engrams and hashes is not None:
                j = c.engram_layer_ids.index(layer_idx)
                engram = self.model.engrams[key]
                vec = engram.lookup(hashes[:, :, j])
                x, cache.engram_conv_state[layer_idx], cache.engram_conv_doc[layer_idx] = engram.fusion(
                    x,
                    vec,
                    doc_id,
                    conv_state=cache.engram_conv_state[layer_idx],
                    conv_doc_ids=cache.engram_conv_doc[layer_idx],
                    use_cache=True,
                )

            # 2. Block (mHC + Cached Attention + MoE)
            block = self.model.layers[layer_idx]
            apre, apost, amat = block.mixes(x, "attn")
            h_attn = Block.collapse(x, pre)
            if loop_emb is not None:
                h_attn = h_attn + loop_emb.to(h_attn.dtype)
            y_attn, shared_state = self._attention_cached(
                layer_idx, pass_idx, block.attn_norm(h_attn), positions, doc_id, cache, shared_state
            )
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

            # 3. Post-FFN Gemma-4 Unigram PLE
            if not disable_ple and key in self.model.ples:
                ple = self.model.ples[key]
                x = ple(x, ids)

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

        cache.pos += t
        hidden = self.model.norm(Block.collapse(x, pre))
        return F.linear(hidden, self.model.embed.weight.to(hidden.dtype))

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        stop_on_eos: bool = True,
    ) -> torch.Tensor:
        self.model.eval()
        cache = self.make_cache(batch_size=prompt_ids.shape[0], max_seq_len=prompt_ids.shape[1] + max_new_tokens)
        logits = self.forward_chunk(prompt_ids, cache)
        generated = [prompt_ids]
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :].float()
            if temperature <= 0.0:
                next_tok = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    vals, _ = next_logits.topk(min(top_k, next_logits.shape[-1]), dim=-1)
                    next_logits = next_logits.masked_fill(next_logits < vals[:, -1:], -torch.inf)
                probs = next_logits.softmax(dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            generated.append(next_tok)
            if stop_on_eos and bool((next_tok == self.config.eos_token_id).all().item()):
                break
            logits = self.forward_chunk(next_tok, cache)
        return torch.cat(generated, dim=1)

"""Verify exact train/full-prefix vs cached prefill + token-by-token decode parity with looping & EOS."""
import torch
from smollm2 import SmolLM2
from smollm2.inference import CachedInferenceEngine
from test_budget_and_shapes import make_tiny_config


def test_cached_prefill_and_decode_matches_full_prefix():
    torch.manual_seed(123)
    cfg = make_tiny_config(eos_token_id=2, pad_token_id=0)
    model = SmolLM2(cfg).eval()
    # Enable non-zero Conv1D weights to test cached Conv1D parity too!
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.fusion.conv_weight.normal_(std=0.15)

    # Sequence crossing:
    #  - SWA window wrap (window_size=8, seq_len=29)
    #  - odd & even ratio-2 compression boundaries
    #  - EOS boundaries inside prefill and during single-token decode
    #  - Looped decoder group (L5..6, R=2) with 2-slot SWA cache
    ids = torch.randint(4, cfg.vocab_size, (2, 29))
    ids[:, 7] = cfg.eos_token_id   # EOS inside prefill (odd index)
    ids[:, 18] = cfg.eos_token_id  # EOS during decode (even index)

    with torch.no_grad():
        ref_logits = model(ids)

    engine = CachedInferenceEngine(model)
    # Test multiple split boundaries (odd prefill=11, even prefill=12, chunked=1)
    for prefill_len in (1, 11, 12):
        cache = engine.make_cache(batch_size=2, max_seq_len=32)
        out_chunks = [engine.forward_chunk(ids[:, :prefill_len], cache)]
        for t in range(prefill_len, ids.shape[1]):
            out_chunks.append(engine.forward_chunk(ids[:, t : t + 1], cache))
        cached_logits = torch.cat(out_chunks, dim=1)

        max_diff = (ref_logits - cached_logits).abs().max().item()
        assert max_diff < 1e-4, f"Cache mismatch at prefill_len={prefill_len}: max_diff={max_diff}"


def test_looped_swa_cache_distinct_passes():
    """Confirm looped layers actually store distinct Pass 0 and Pass 1 SWA slots."""
    torch.manual_seed(42)
    cfg = make_tiny_config()
    model = SmolLM2(cfg).eval()
    engine = CachedInferenceEngine(model)
    cache = engine.make_cache(batch_size=1, max_seq_len=32)
    ids = torch.randint(4, cfg.vocab_size, (1, 10))
    engine.forward_chunk(ids, cache)

    # Layer 5 is in loop_groups=[[5, 6]] -> shape [1, 2, window, head_dim]
    assert cache.swa_kv[5].shape[1] == 2
    assert cache.swa_kv[7].shape[1] == 1
    # Pass 0 and Pass 1 cached KVs must differ (proving overwriting pass 0 would have caused drift!)
    pass_diff = (cache.swa_kv[5][:, 0] - cache.swa_kv[5][:, 1]).abs().max().item()
    assert pass_diff > 1e-3, f"Expected distinct pass 0 vs pass 1 SWA KVs, got diff={pass_diff}"


def test_fast_inference_engine_matches_full_prefix():
    """Verify FastInferenceEngine (prefill + branchless T=1 decode) matches full-prefix forward."""
    from smollm2.fast_inference import FastInferenceEngine

    torch.manual_seed(321)
    cfg = make_tiny_config(eos_token_id=2, pad_token_id=0)
    model = SmolLM2(cfg).eval()
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.fusion.conv_weight.normal_(std=0.15)

    ids = torch.randint(4, cfg.vocab_size, (1, 29))
    ids[:, 7] = cfg.eos_token_id
    ids[:, 18] = cfg.eos_token_id

    with torch.no_grad():
        ref_logits = model(ids)

    engine = FastInferenceEngine(model, max_seq_len=64)
    for prefill_len in (11, 12):
        out_list = [engine.prefill(ids[:, :prefill_len])]
        for t in range(prefill_len, ids.shape[1]):
            out_list.append(engine.decode_token(ids[:, t : t + 1]).unsqueeze(1).clone())
        fast_logits = torch.cat(out_list, dim=1)
        max_diff = (ref_logits - fast_logits).abs().max().item()
        assert max_diff < 1e-4, f"FastInferenceEngine mismatch at prefill={prefill_len}: max_diff={max_diff}"


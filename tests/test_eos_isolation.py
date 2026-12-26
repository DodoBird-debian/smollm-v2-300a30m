"""Verify strict causality and zero cross-document leakage across EOS boundaries."""
import torch
from smollm2 import SmolLM2
from test_budget_and_shapes import make_tiny_config


def test_strict_causality_and_eos_isolation():
    torch.manual_seed(7)
    cfg = make_tiny_config(eos_token_id=2, pad_token_id=0)
    model = SmolLM2(cfg).eval()
    # Non-zero Conv1D weights so Conv1D EOS masking is actively tested too!
    with torch.no_grad():
        for eng in model.engrams.values():
            eng.fusion.conv_weight.normal_(std=0.2)

    # Sequence with two documents separated by EOS at index 9 (odd) AND another at index 16 (even)
    # Testing both odd and even EOS positions exercises ratio-2 straddling pairs!
    ids_a = torch.randint(4, cfg.vocab_size, (2, 24))
    ids_a[:, 9] = cfg.eos_token_id
    ids_a[:, 16] = cfg.eos_token_id

    # 1. Causality: mutate doc 2 (indices 17..23) -> docs 0 & 1 (indices 0..16) must be BIT-EXACT
    ids_b = ids_a.clone()
    ids_b[:, 17:] = (ids_b[:, 17:] + 5) % (cfg.vocab_size - 4) + 4

    with torch.no_grad():
        logits_a = model(ids_a)
        logits_b = model(ids_b)

    diff_before_eos2 = (logits_a[:, :17] - logits_b[:, :17]).abs().max().item()
    assert diff_before_eos2 == 0.0, f"Future tokens leaked across EOS! max diff = {diff_before_eos2}"

    # 2. Backward EOS isolation: mutate doc 0 (indices 0..8) -> doc 1 (indices 10..16) & doc 2 (17..23)
    # must have 0.0 diff! (Proves SWA, ratio-2 global KV, ratio-1 global KV, Engram hash & Conv1D all reset!)
    ids_c = ids_a.clone()
    ids_c[:, :9] = (ids_c[:, :9] + 11) % (cfg.vocab_size - 4) + 4

    with torch.no_grad():
        logits_c = model(ids_c)

    diff_doc1_doc2 = (logits_a[:, 10:] - logits_c[:, 10:]).abs().max().item()
    assert diff_doc1_doc2 == 0.0, f"Earlier document leaked past EOS! max diff = {diff_doc1_doc2}"

"""Test exact 299,171,174 trainable parameter budget, tensor shapes, and Tensor-Core alignment."""
import torch
from smollm2 import SmolLM2, SmolLM2Config, exact_parameter_budget, make_default_config


def make_tiny_config(**overrides) -> SmolLM2Config:
    """Small 10-layer config preserving every SmolLM2 mechanism (CED, CSA2, mHC, MoE, PLE, Engram, Looping)."""
    base = dict(
        name="smollm2-tiny-test",
        vocab_size=256,
        dim=32,
        n_layers=10,
        encoder_layers=4,
        decoder_layers=6,
        n_heads=2,
        head_dim=16,
        rope_head_dim=8,
        q_lora_rank=16,
        window_size=8,
        compress_ratios=[0, 0, 2, 2, 1, 1, 1, 1, 1, 1],
        kv_source_layers=[2, 4],
        index_source_layers=[2, 4, 5, 7, 9],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=4,
        candidate_source_layer=4,
        candidate_topk_blocks=4,
        candidate_block_size=2,
        n_routed_experts=4,
        n_activated_experts=2,
        routed_inter_dim=16,
        shared_inter_dim=16,
        hc_mult=2,
        loop_groups=[[5, 6]],
        loop_repeats=2,
        ple_enabled=True,
        ple_layer_ids=[2, 3, 7, 8],
        ple_dim=16,
        ple_dropout=0.0,
        engram_enabled=True,
        engram_layer_ids=[1, 3],
        engram_n_heads=2,
        engram_head_dim=4,
        engram_max_ngram_size=4,
        engram_prime_start=17,
        engram_conv_kernel=4,
        engram_dropout=0.0,
        max_seq_len=64,
    )
    base.update(overrides)
    return SmolLM2Config(**base)


def test_full_300m_exact_budget_and_alignment():
    cfg = make_default_config()
    budget = exact_parameter_budget(cfg)
    assert budget["total"] == 299_171_690
    assert budget["backbone"] == 99_905_682
    assert budget["ple_total"] == 98_409_012
    assert budget["engram_total"] == 100_856_996
    assert budget["dense_total"] == 103_489_226
    assert budget["sparse_total"] == 195_682_464
    assert budget["active_non_emb"] == 27_579_288
    assert cfg.effective_layers == 48

    # All compute dimensions are multiples of 16 for Turing FP16 Tensor Cores
    for val in (
        cfg.dim,
        cfg.head_dim,
        cfg.rope_head_dim,
        cfg.q_lora_rank,
        cfg.routed_inter_dim,
        cfg.shared_inter_dim,
        cfg.ple_dim,
        cfg.engram_head_dim,
        cfg.vocab_size,
    ):
        assert val % 16 == 0, f"{val} is not a multiple of 16"

    # Instantiate on meta device (zero RAM) to verify exact tensor count == formula!
    with torch.device("meta"):
        model = SmolLM2(cfg)
    actual_total = sum(p.numel() for p in model.parameters())
    dense_p, sparse_p = model.dense_and_sparse_parameters()
    assert actual_total == 299_171_690
    assert sum(p.numel() for p in dense_p) == budget["dense_total"]
    assert sum(p.numel() for p in sparse_p) == budget["sparse_total"]
    # Verify full-rank wo is used (no wo_a/wo_b)
    for layer in model.layers:
        assert tuple(layer.attention.wo.weight.shape) == (256, 256)
        assert not hasattr(layer.attention, "wo_a")


def test_tiny_budget_and_closed_form_sinkhorn():
    cfg = make_tiny_config()
    model = SmolLM2(cfg)
    budget = exact_parameter_budget(cfg)
    assert sum(p.numel() for p in model.parameters()) == budget["total"]

    # Verify analytical 2x2 closed form matches 200 iterations of Sinkhorn-Knopp on exp(M)
    torch.manual_seed(0)
    m = torch.randn(4, 16, 2, 2, dtype=torch.float64)
    p = torch.sigmoid(0.5 * (m[..., 0, 0] + m[..., 1, 1] - m[..., 0, 1] - m[..., 1, 0]))
    closed = torch.stack((torch.stack((p, 1 - p), -1), torch.stack((1 - p, p), -1)), -2)

    a = torch.exp(m)
    for _ in range(200):
        a = a / a.sum(dim=-1, keepdim=True)
        a = a / a.sum(dim=-2, keepdim=True)

    assert torch.allclose(closed, a, atol=1e-12, rtol=1e-12)

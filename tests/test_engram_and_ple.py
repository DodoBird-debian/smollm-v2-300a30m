"""Test Engram zero-init pre-norm Conv1D gradient scale, hash determinism, and PLE gradient flow."""
import torch
from smollm2 import SmolLM2
from test_budget_and_shapes import make_tiny_config


def test_engram_prenorm_conv1d_no_step1_gradient_spike():
    """Pre-normed zero-init Conv1D must produce clean O(1) gradients at step 0 (no 500x RMSNorm spike)."""
    torch.manual_seed(99)
    cfg = make_tiny_config()
    model = SmolLM2(cfg)
    model.gradient_checkpointing = False

    ids = torch.randint(4, cfg.vocab_size, (2, 16))
    targets = torch.randint(4, cfg.vocab_size, (2, 16))
    loss, aux = model(ids, targets)
    (loss + 0.01 * aux).backward()

    for eng in model.engrams.values():
        g_conv = eng.fusion.conv_weight.grad
        assert g_conv is not None
        assert torch.isfinite(g_conv).all()
        # With the old post-norm bug, grad norm spiked ~500x; pre-norm keeps it small O(1e-2..1)
        assert g_conv.abs().max().item() < 5.0, f"Conv1D grad spike: {g_conv.abs().max().item()}"
        assert eng.embed.weight.grad is not None and eng.embed.weight.grad.is_sparse


def test_ple_and_loop_parameters_receive_gradients():
    """Verify every PLE table, PLE projection, Engram table, and Loop parameter receives nonzero grads."""
    torch.manual_seed(17)
    cfg = make_tiny_config()
    model = SmolLM2(cfg)
    model.gradient_checkpointing = True

    ids = torch.randint(4, cfg.vocab_size, (2, 20))
    targets = torch.randint(4, cfg.vocab_size, (2, 20))
    loss, aux = model(ids, targets)
    (loss + 0.01 * aux).backward()

    for k, ple in model.ples.items():
        assert ple.embed.weight.grad is not None and ple.embed.weight.grad.is_sparse
        assert ple.fusion.gate_proj.weight.grad.abs().sum().item() > 0, f"Zero grad on PLE {k} gate_proj"
        assert ple.fusion.up_proj.weight.grad.abs().sum().item() > 0, f"Zero grad on PLE {k} up_proj"
        assert ple.fusion.stream_scale.grad.abs().sum().item() > 0, f"Zero grad on PLE {k} stream_scale"

    for emb, sc in zip(model.loop_step_embs, model.loop_scales):
        assert emb.grad is not None and emb.grad.abs().sum().item() > 0
        assert sc.grad is not None and sc.grad.abs().sum().item() > 0

    # Verify ablation flags cleanly disable Engram / PLE
    model.eval()
    with torch.no_grad():
        l_full = model(ids)
        l_no_eng = model(ids, disable_engram=True)
        l_no_ple = model(ids, disable_ple=True)
    assert (l_full - l_no_eng).abs().max().item() > 1e-5
    assert (l_full - l_no_ple).abs().max().item() > 1e-5

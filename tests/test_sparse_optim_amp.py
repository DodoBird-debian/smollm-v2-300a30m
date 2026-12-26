"""Test SparseInt8AdamW (FP32 scales, uint8 sqrt(v), per-row step) and DualOptimizerStepper AMP safety."""
import torch
from smollm2 import SmolLM2
from smollm2.optim import DualOptimizerStepper, SparseInt8AdamW, build_optimizers
from test_budget_and_shapes import make_tiny_config


def test_sparse_int8_adamw_tiny_grad_no_underflow():
    """Tiny sparse grads (~1e-4 => v ~ 1e-8) must NOT underflow scale_s to 0 or explode weights."""
    torch.manual_seed(0)
    emb = torch.nn.Embedding(64, 32, sparse=True)
    w_init = emb.weight.detach().clone()
    opt = SparseInt8AdamW([emb.weight], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    for step_i in range(1, 6):
        opt.zero_grad()
        idx = torch.tensor([3, 7, 7, 19])
        out = emb(idx)
        # Scale loss by 1e-4 so gradients are ~1e-4 and v = E[g^2] ~ 1e-8 (would underflow FP16!)
        loss = (out.sum() * 1e-4)
        loss.backward()
        opt.step()

        assert torch.isfinite(emb.weight).all()
        st = opt.state[emb.weight]
        assert st["scale_m"].dtype == torch.float32
        assert st["scale_s"].dtype == torch.float32
        assert st["m_q"].dtype == torch.int8
        assert st["s_q"].dtype == torch.uint8
        assert st["step"].dtype == torch.int32
        # Touched rows have exact step count, untouched row 0 still has step 0 and unchanged weight
        assert int(st["step"][3].item()) == step_i
        assert int(st["step"][0].item()) == 0
        assert float(st["scale_s"][3].item()) > 0.0
        assert torch.equal(emb.weight[0], w_init[0])
        # Weight change is bounded by ~lr per step (no 1/eps explosion!)
        max_delta = (emb.weight - w_init).abs().max().item()
        assert max_delta < 0.05, f"Exploding update detected: max_delta={max_delta}"

    # Verify state_dict round-trip preserves exact int8/uint8/int32/fp32 dtypes (no 4x fp32 cast bloat!)
    sd = opt.state_dict()
    opt2 = SparseInt8AdamW([emb.weight], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    opt2.load_state_dict(sd)
    st2 = opt2.state[emb.weight]
    assert st2["m_q"].dtype == torch.int8
    assert st2["s_q"].dtype == torch.uint8
    assert st2["scale_m"].dtype == torch.float32
    assert st2["scale_s"].dtype == torch.float32
    assert st2["step"].dtype == torch.int32
    assert int(st2["step"][3].item()) == 5


def test_dual_optimizer_stepper_atomic_overflow_skip_and_floor():
    """Injecting NaN/Inf into sparse OR dense grads must skip BOTH optimizers atomically and clamp scale >= 1.0."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    torch.manual_seed(11)
    cfg = make_tiny_config()
    model = SmolLM2(cfg).to(device)
    model.gradient_checkpointing = False
    dense_opt, table_opt = build_optimizers(model, lr=1e-3, table_lr_multiplier=5.0)
    stepper = DualOptimizerStepper(
        dense_opt, table_opt, amp_enabled=amp, device_type=device, init_scale=4.0, min_scale=1.0
    )

    ids = torch.randint(4, cfg.vocab_size, (2, 16), device=device)
    targets = torch.randint(4, cfg.vocab_size, (2, 16), device=device)

    # 1. Normal clean step updates both dense and sparse weights
    dense_before = model.embed.weight.detach().clone()
    sparse_param = next(iter(model.ples.values())).embed.weight
    sparse_before = sparse_param.detach().clone()

    stepper.zero_grad()
    with torch.amp.autocast(device, dtype=torch.float16, enabled=amp):
        loss, aux = model(ids, targets)
        total = loss + 0.01 * aux
    stepper.scale_loss(total).backward()
    info = stepper.step()
    assert info["stepped"] is True
    assert not torch.equal(model.embed.weight, dense_before)
    assert not torch.equal(sparse_param, sparse_before)

    # 2. Inject Inf into a SPARSE table grad -> BOTH dense and sparse must skip atomically!
    dense_snap = model.embed.weight.detach().clone()
    sparse_snap = sparse_param.detach().clone()

    stepper.zero_grad()
    with torch.amp.autocast(device, dtype=torch.float16, enabled=amp):
        loss, aux = model(ids, targets)
        total = loss + 0.01 * aux
    stepper.scale_loss(total).backward()
    # Corrupt sparse grad with Inf
    cg = sparse_param.grad.coalesce()
    cg.values()[0, 0] = float("inf")
    sparse_param.grad = cg

    info2 = stepper.step()
    assert info2["stepped"] is False
    assert info2["sparse_finite"] is False
    assert torch.equal(model.embed.weight, dense_snap), "Dense weights stepped despite sparse Inf!"
    assert torch.equal(sparse_param, sparse_snap), "Sparse weights stepped despite sparse Inf!"
    if amp:
        assert info2["scale"] == 2.0

    # 3. Repeated overflows must clamp scale at min_scale = 1.0 (never reach 0.0)
    if amp:
        for _ in range(5):
            stepper.zero_grad()
            with torch.amp.autocast(device, dtype=torch.float16, enabled=True):
                loss, aux = model(ids, targets)
                total = loss + 0.01 * aux
            stepper.scale_loss(total).backward()
            cg = sparse_param.grad.coalesce()
            cg.values()[0, 0] = float("nan")
            sparse_param.grad = cg
            out_info = stepper.step()
            assert out_info["stepped"] is False
            assert out_info["scale"] >= 1.0

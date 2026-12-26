"""Live hardware audit of all 4 core SmolLM v2 mechanisms on real FineWeb-Edu data:
1. All 640 routed experts (40 layers x 16) + adaptive balance health
2. All 26 Gemma-4 Unigram PLE injections + sparse updates + ablation
3. Both Engram N-gram modules (L1 & L14) + Conv1D wake-up + sparse updates + ablation
4. Looped Decoder execution counts (48 eff. layers), Pass-0 vs Pass-1 state/index divergence, and loop param updates
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import torch

from smollm2 import SmolLM2, SmolLM2Config
from smollm2.optim import DualOptimizerStepper, build_optimizers


def main() -> None:
    cfg = SmolLM2Config.load_json("configs/smollm2_300m.json")
    manifest = json.loads(Path("data/fineweb_edu_16k/manifest.json").read_text())
    train_arr = np.memmap(Path("data/fineweb_edu_16k") / manifest["train_path"], dtype="<u2", mode="r")
    val_arr = np.memmap(Path("data/fineweb_edu_16k") / manifest["val_path"], dtype="<u2", mode="r")

    torch.manual_seed(42)
    model = SmolLM2(cfg).cuda()
    model.gradient_checkpointing = True
    dense_opt, table_opt = build_optimizers(model, lr=3e-4, table_lr_multiplier=5.0)
    stepper = DualOptimizerStepper(dense_opt, table_opt, amp_enabled=False, device_type="cuda")

    # Snapshot initial weights to prove real learned updates on every mechanism
    init_loop_embs = [p.detach().clone() for p in model.loop_step_embs]
    init_loop_scales = [p.detach().clone() for p in model.loop_scales]
    init_eng_conv = {k: m.fusion.conv_weight.detach().clone() for k, m in model.engrams.items()}
    init_ple_gate = {k: m.fusion.gate_proj.weight.detach().clone() for k, m in model.ples.items()}

    # Run 20 real Pure-FP32 updates (8 seq x 1024 = 8,192 tok/update, 5-step linear warmup)
    steps = 20
    mb = 4
    accum = 2
    seq = 1024
    cursor = 0
    print(f"Running {steps} real FineWeb-Edu FP32 updates ({steps * mb * accum * seq:,} tokens)...")
    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        lr_now = 3e-4 * min(1.0, s / 5.0)
        stepper.set_lr(lr_now, table_lr_multiplier=5.0)
        stepper.zero_grad()
        model.train()
        model.set_collect_load(True)
        step_loss = 0.0
        for _ in range(accum):
            b_ids = np.empty((mb, seq), dtype=np.int64)
            b_tgt = np.empty((mb, seq), dtype=np.int64)
            for j in range(mb):
                ch = train_arr[cursor : cursor + seq + 1]
                b_ids[j] = ch[:-1]
                b_tgt[j] = ch[1:]
                cursor += seq
            ids_t = torch.from_numpy(b_ids).cuda()
            tgt_t = torch.from_numpy(b_tgt).cuda()
            tgt_t = tgt_t.masked_fill(ids_t == cfg.eos_token_id, -100)
            loss, aux = model(ids_t, tgt_t)
            ((loss + 0.01 * aux) / accum).backward()
            stepper.coalesce_sparse_grads()
            step_loss += float(loss.detach().item()) / accum
        model.set_collect_load(False)
        info = stepper.step()
        bal = model.update_router_balance(rate=0.01)
        if s in (1, 5, 10, 15, 20):
            print(
                f"  step={s:2d} lr={lr_now:.1e} nll={step_loss:.4f} norm={info['grad_norm']:.2f} "
                f"worst_load={bal['worst_max_mean_load']:.2f}x zero_experts={bal['zero_load_experts']}/640",
                flush=True,
            )
    torch.cuda.synchronize()
    print(f"20 updates finished in {time.perf_counter() - t0:.1f}s.\n")

    # =========================================================================
    # INSTRUMENTED FORWARD AUDIT ON HELD-OUT VAL DATA
    # =========================================================================
    model.eval()
    val_chunk = np.asarray(val_arr[: 4 * seq + 1], dtype=np.int64)
    v_ids = torch.from_numpy(np.stack([val_chunk[i * seq : (i + 1) * seq] for i in range(4)])).cuda()
    v_tgt = torch.from_numpy(np.stack([val_chunk[i * seq + 1 : (i + 1) * seq + 1] for i in range(4)])).cuda()
    v_tgt = v_tgt.masked_fill(v_ids == cfg.eos_token_id, -100)

    # Counters & capture hooks
    layer_calls = [0] * cfg.n_layers
    expert_counts = [torch.zeros(cfg.n_routed_experts, dtype=torch.long) for _ in range(cfg.n_layers)]
    routed_rms_sum = [0.0] * cfg.n_layers
    shared_rms_sum = [0.0] * cfg.n_layers

    ple_calls = {}
    ple_rel_rms = {}

    eng_calls = {}
    eng_rel_rms = {}
    eng_gates = {}

    loop_pass_outputs: dict[int, list[torch.Tensor]] = {l: [] for grp in cfg.loop_groups for l in grp}
    loop_indexer_picks: dict[int, list[torch.Tensor]] = {21: [], 29: []}

    hooks = []

    for i, layer in enumerate(model.layers):
        def make_block_hook(idx):
            def hook(_mod, _inp, out):
                layer_calls[idx] += 1
                if idx in loop_pass_outputs:
                    loop_pass_outputs[idx].append(out[0].detach().float().cpu())
            return hook
        hooks.append(layer.register_forward_hook(make_block_hook(i)))

        def make_moe_hook(idx, moe_mod):
            def hook(_mod, inp, out):
                flat = inp[0].detach().reshape(-1, cfg.dim)
                indices, _ = moe_mod.route(flat)
                expert_counts[idx] += torch.bincount(indices.reshape(-1).cpu(), minlength=cfg.n_routed_experts)
                sh = moe_mod.shared(flat).float()
                rt = out.detach().reshape(-1, cfg.dim).float() - sh
                shared_rms_sum[idx] += float(sh.square().mean().sqrt().item())
                routed_rms_sum[idx] += float(rt.square().mean().sqrt().item())
            return hook
        hooks.append(layer.moe.register_forward_hook(make_moe_hook(i, layer.moe)))

        if i in loop_indexer_picks:
            def make_attn_hook(idx):
                def hook(_mod, _inp, out):
                    # out = (y, new_state, aux); new_state[4] = sel_indices [B, T, K]
                    loop_indexer_picks[idx].append(out[1][4].detach().cpu())
                return hook
            hooks.append(layer.attention.register_forward_hook(make_attn_hook(i)))

    for k, ple in model.ples.items():
        def make_ple_hook(key):
            def hook(_mod, inp, out):
                x_in = inp[0].detach().float()
                delta = out.detach().float() - x_in
                ple_calls[key] = ple_calls.get(key, 0) + 1
                ple_rel_rms[key] = float(delta.square().mean().sqrt().item() / max(1e-8, x_in.square().mean().sqrt().item()))
            return hook
        hooks.append(ple.fusion.register_forward_hook(make_ple_hook(k)))

    for k, eng in model.engrams.items():
        def make_eng_hook(key, ef):
            def hook(_mod, inp, out):
                x_in, vec = inp[0].detach().float(), inp[1].detach()
                delta = out.detach().float() - x_in
                eng_calls[key] = eng_calls.get(key, 0) + 1
                eng_rel_rms[key] = float(delta.square().mean().sqrt().item() / max(1e-8, x_in.square().mean().sqrt().item()))
                # Recompute gate distribution for inspection
                kv = ef.wkv(vec)
                k_e, _ = kv.split([ef.streams * ef.dim, ef.dim], dim=-1)
                k_e = k_e.float().unflatten(-1, (ef.streams, ef.dim))
                rstd = torch.rsqrt(x_in.square().mean(-1) + ef.eps) * torch.rsqrt(k_e.square().mean(-1) + ef.eps)
                dot = (x_in * ef.q_weight.float() * ef.k_weight.float() * k_e).sum(-1) * rstd * (ef.dim ** -0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
                eng_gates[key] = (float(gate.mean().item()), float(gate.quantile(0.05).item()), float(gate.quantile(0.95).item()))
            return hook
        hooks.append(eng.fusion.register_forward_hook(make_eng_hook(k, eng.fusion)))

    with torch.no_grad():
        val_loss_full, _ = model(v_ids, v_tgt)
    for h in hooks:
        h.remove()

    # Run clean ablations (no hooks)
    with torch.no_grad():
        val_loss_no_ple, _ = model(v_ids, v_tgt, disable_ple=True)
        val_loss_no_eng, _ = model(v_ids, v_tgt, disable_engram=True)
        # Also test loop_repeats=1 vs 2 on logits
        logits_loop2 = model(v_ids[:1, :128])
        orig_repeats = model.config.loop_repeats
        model.config.loop_repeats = 1
        logits_loop1 = model(v_ids[:1, :128])
        model.config.loop_repeats = orig_repeats

    # =========================================================================
    # PRINT VERDICT FOR ALL 4 QUESTIONS
    # =========================================================================
    print("=" * 72)
    print("1. ROUTED EXPERTS (40 layers x 16 experts = 640 total)")
    print("=" * 72)
    total_active_experts = sum(int((c > 0).sum().item()) for c in expert_counts)
    ratios = [float(c.max().item() / max(1e-6, c.float().mean().item())) for c in expert_counts]
    routed_vs_shared = [r / max(1e-8, s) for r, s in zip(routed_rms_sum, shared_rms_sum)]
    min_share = min(float(c.min().item() / max(1, c.sum().item())) * 100 for c in expert_counts)
    max_share = max(float(c.max().item() / max(1, c.sum().item())) * 100 for c in expert_counts)
    print(f"  Experts used on 4,096 val tokens: {total_active_experts} / {cfg.n_layers * cfg.n_routed_experts}")
    print(f"  Per-layer max/mean load ratio:    median={np.median(ratios):.2f}x | worst={max(ratios):.2f}x")
    print(f"  Single-expert token share range:  {min_share:.2f}% .. {max_share:.2f}% (ideal uniform = {100/16:.2f}%)")
    print(f"  Routed / Shared output RMS ratio: min={min(routed_vs_shared):.2f}x | median={np.median(routed_vs_shared):.2f}x | max={max(routed_vs_shared):.2f}x")

    print("\n" + "=" * 72)
    print("2. UNIGRAM PLE (26 Gemma-4 context-gated layers)")
    print("=" * 72)
    ple_rows_updated = [int((table_opt.state[m.embed.weight]["step"] > 0).sum().item()) for m in model.ples.values()]
    ple_gate_deltas = [float((m.fusion.gate_proj.weight.detach() - init_ple_gate[k]).abs().max().item()) for k, m in model.ples.items()]
    print(f"  PLE layers fired:                 {len(ple_calls)} / {len(cfg.ple_layer_ids)} (all 1x/forward)")
    print(f"  PLE injection / residual RMS:     min={min(ple_rel_rms.values())*100:.2f}% | median={np.median(list(ple_rel_rms.values()))*100:.2f}% | max={max(ple_rel_rms.values())*100:.2f}%")
    print(f"  SparseInt8AdamW rows updated/L:   {min(ple_rows_updated):,} .. {max(ple_rows_updated):,} / 16,384 (after 163K tok)")
    print(f"  gate_proj max weight delta:       min={min(ple_gate_deltas):.5f} | max={max(ple_gate_deltas):.5f}")
    print(f"  Val NLL ablation (full -> noPLE): {float(val_loss_full):.4f} -> {float(val_loss_no_ple):.4f} (delta={float(val_loss_no_ple - val_loss_full):+.4f} nats)")

    print("\n" + "=" * 72)
    print("3. ENGRAM N-GRAM (Layers 1 & 14, 2/3/4-gram + Pre-normed Conv1D)")
    print("=" * 72)
    for k, m in model.engrams.items():
        st = table_opt.state[m.embed.weight]
        touched = int((st["step"] > 0).sum().item())
        total_r = m.embed.weight.shape[0]
        conv_delta = float((m.fusion.conv_weight.detach() - init_eng_conv[k]).abs().max().item())
        g_mean, g_p05, g_p95 = eng_gates[k]
        print(
            f"  Layer {k:>2s}: fired={eng_calls[k]}x | inj/res RMS={eng_rel_rms[k]*100:.2f}% | "
            f"gate mean={g_mean:.3f} (p05={g_p05:.3f}, p95={g_p95:.3f}) | "
            f"rows updated={touched:,}/{total_r:,} | Conv1D max delta={conv_delta:.5f}"
        )
    print(f"  Val NLL ablation (full -> noEng): {float(val_loss_full):.4f} -> {float(val_loss_no_eng):.4f} (delta={float(val_loss_no_eng - val_loss_full):+.4f} nats)")

    print("\n" + "=" * 72)
    print("4. LOOPED DECODER (Groups L21-24 & L29-32, R=2)")
    print("=" * 72)
    loop_set = {l for grp in cfg.loop_groups for l in grp}
    single_ok = all(layer_calls[i] == 1 for i in range(cfg.n_layers) if i not in loop_set)
    loop_ok = all(layer_calls[i] == 2 for i in loop_set)
    print(f"  Total block executions/forward:   {sum(layer_calls)} (expected 48) | non-loop=1x: {single_ok} | loop=2x: {loop_ok}")
    for l in (21, 24, 29, 32):
        p0, p1 = loop_pass_outputs[l][0], loop_pass_outputs[l][1]
        rel_diff = float((p1 - p0).square().mean().sqrt().item() / max(1e-8, p0.square().mean().sqrt().item()))
        print(f"  Layer {l}: Pass-0 vs Pass-1 output relative RMS diff = {rel_diff*100:.2f}%")
    for l in (21, 29):
        i0, i1 = loop_indexer_picks[l][0], loop_indexer_picks[l][1]  # [B, T, K]
        # Measure fraction of query positions where Pass 1 retrieves a DIFFERENT top-64 set than Pass 0!
        # Sort along K to compare sets
        s0, _ = i0.sort(dim=-1)
        s1, _ = i1.sort(dim=-1)
        changed_frac = float((s0 != s1).any(dim=-1).float().mean().item()) * 100.0
        print(f"  Layer {l} Re-Indexer multi-hop:    {changed_frac:.1f}% of tokens retrieved different Global KV blocks on Pass 2 vs Pass 1")
    for g_idx in range(len(cfg.loop_groups)):
        e_d = float((model.loop_step_embs[g_idx].detach() - init_loop_embs[g_idx]).abs().max().item())
        s_d = float((model.loop_scales[g_idx].detach() - init_loop_scales[g_idx]).abs().item())
        print(f"  Loop Group {g_idx} learned updates:    loop_step_emb max_delta={e_d:.5f} | loop_scale={float(model.loop_scales[g_idx].item()):.5f} (delta={s_d:.5f})")
    print(f"  Logit diff (R=2 vs R=1):          max={float((logits_loop2 - logits_loop1).abs().max().item()):.4f} | mean={float((logits_loop2 - logits_loop1).abs().mean().item()):.4f}")


if __name__ == "__main__":
    main()

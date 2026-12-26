"""Complete 50M milestone evaluation, inference speed benchmark, mechanism audit, and chart generator."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tokenizers import Tokenizer

from smollm2 import SmolLM2, SmolLM2Config
from smollm2.fast_inference import FastInferenceEngine


PROBES = [
    ("capital_france", "The capital of France is"),
    ("sunrise", "The sun rises in the"),
    ("water_formula", "The chemical formula for water is"),
    ("gravity", "Isaac Newton is famous for describing the law of"),
    ("photosynthesis", "Plants convert sunlight into chemical energy through a process called"),
    ("continents", "The largest continent on Earth is"),
    ("dna", "In biology, genetic information is stored in molecules called"),
    ("boiling_point", "At standard atmospheric pressure, pure water boils at"),
    ("earth_orbit", "The Earth revolves around the Sun because"),
    ("democracy", "In a democracy, citizens participate in government by"),
]


def main() -> None:
    ckpt_path = Path("runs/smollm2_300m/milestone-50000000.pt")
    metrics_path = Path("runs/smollm2_300m/metrics.jsonl")
    data_dir = Path("data/fineweb_edu_16k")
    out_dir = Path("runs/smollm2_300m/report_50m")
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    manifest = json.loads((data_dir / "manifest.json").read_text())
    val_arr = np.memmap(data_dir / manifest["val_path"], dtype="<u2", mode="r")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SmolLM2Config.from_dict(ckpt["config"])
    model = SmolLM2(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()

    # 1. Held-out validation (32 windows = 32,768 tokens) + Full Ablations (Engram, PLE, Looping R=1 vs R=2)
    seq = 1024
    eval_batches = 32
    tot_full = tot_no_eng = tot_no_ple = tot_loop1 = 0.0
    n_valid_tok = 0

    with torch.no_grad():
        for b in range(eval_batches):
            st = b * seq
            ch = np.asarray(val_arr[st : st + seq + 1], dtype=np.int64)
            ids = torch.from_numpy(ch[:-1]).unsqueeze(0).cuda()
            tgt = torch.from_numpy(ch[1:]).unsqueeze(0).cuda()
            tgt = tgt.masked_fill(ids == cfg.eos_token_id, -100)
            vn = int((tgt != -100).sum().item())

            l_full, _ = model(ids, tgt)
            l_no_eng, _ = model(ids, tgt, disable_engram=True)
            l_no_ple, _ = model(ids, tgt, disable_ple=True)
            model.config.loop_repeats = 1
            l_loop1, _ = model(ids, tgt)
            model.config.loop_repeats = 2

            tot_full += float(l_full.item()) * vn
            tot_no_eng += float(l_no_eng.item()) * vn
            tot_no_ple += float(l_no_ple.item()) * vn
            tot_loop1 += float(l_loop1.item()) * vn
            n_valid_tok += vn

    val_full = tot_full / n_valid_tok
    val_no_eng = tot_no_eng / n_valid_tok
    val_no_ple = tot_no_ple / n_valid_tok
    val_loop1 = tot_loop1 / n_valid_tok

    print(f"=== 32K Held-Out Validation & Ablations (n={n_valid_tok:,} valid targets) ===")
    print(f"  Full model:  NLL={val_full:.4f}  PPL={math.exp(val_full):.2f}")
    print(f"  No Engram:   NLL={val_no_eng:.4f}  PPL={math.exp(val_no_eng):.2f}  (delta={val_no_eng - val_full:+.4f} nats)")
    print(f"  No PLE:      NLL={val_no_ple:.4f}  PPL={math.exp(val_no_ple):.2f}  (delta={val_no_ple - val_full:+.4f} nats)")
    print(f"  Loop R=1:    NLL={val_loop1:.4f}  PPL={math.exp(val_loop1):.2f}  (delta={val_loop1 - val_full:+.4f} nats)")

    # 2. Full Mechanism Telemetry Audit on 16,384 held-out tokens (4 x 4 x 1024)
    layer_calls = [0] * cfg.n_layers
    expert_counts = [torch.zeros(cfg.n_routed_experts, dtype=torch.long) for _ in range(cfg.n_layers)]
    routed_rms_sum = [0.0] * cfg.n_layers
    shared_rms_sum = [0.0] * cfg.n_layers
    ple_rel_rms: dict[str, list[float]] = {k: [] for k in model.ples}
    eng_rel_rms: dict[str, list[float]] = {k: [] for k in model.engrams}
    eng_gates_all: dict[str, list[torch.Tensor]] = {k: [] for k in model.engrams}
    loop_pass_diffs: dict[int, list[float]] = {l: [] for l in (21, 24, 29, 32)}
    loop_multihop: dict[int, list[float]] = {21: [], 29: []}

    cur_loop_out: dict[int, list[torch.Tensor]] = {}
    cur_loop_idx: dict[int, list[torch.Tensor]] = {}

    hooks = []
    for i, layer in enumerate(model.layers):
        def make_bh(idx):
            def hook(_m, _inp, out):
                layer_calls[idx] += 1
                if idx in cur_loop_out:
                    cur_loop_out[idx].append(out[0].detach().float().cpu())
            return hook
        hooks.append(layer.register_forward_hook(make_bh(i)))

        def make_mh(idx, moe_mod):
            def hook(_m, inp, out):
                flat = inp[0].detach().reshape(-1, cfg.dim)
                indices, _ = moe_mod.route(flat)
                expert_counts[idx] += torch.bincount(indices.reshape(-1).cpu(), minlength=cfg.n_routed_experts)
                sh = moe_mod.shared(flat).float()
                rt = out.detach().reshape(-1, cfg.dim).float() - sh
                shared_rms_sum[idx] += float(sh.square().mean().sqrt().item())
                routed_rms_sum[idx] += float(rt.square().mean().sqrt().item())
            return hook
        hooks.append(layer.moe.register_forward_hook(make_mh(i, layer.moe)))

        if i in (21, 29):
            def make_ah(idx):
                def hook(_m, _inp, out):
                    cur_loop_idx[idx].append(out[1][4].detach().cpu())
                return hook
            hooks.append(layer.attention.register_forward_hook(make_ah(i)))

    for k, ple in model.ples.items():
        def make_ph(key):
            def hook(_m, inp, out):
                x_in = inp[0].detach().float()
                delta = out.detach().float() - x_in
                ple_rel_rms[key].append(float(delta.square().mean().sqrt().item() / max(1e-8, x_in.square().mean().sqrt().item())))
            return hook
        hooks.append(ple.fusion.register_forward_hook(make_ph(k)))

    for k, eng in model.engrams.items():
        def make_eh(key, ef):
            def hook(_m, inp, out):
                x_in, vec = inp[0].detach().float(), inp[1].detach()
                delta = out.detach().float() - x_in
                eng_rel_rms[key].append(float(delta.square().mean().sqrt().item() / max(1e-8, x_in.square().mean().sqrt().item())))
                kv = ef.wkv(vec)
                k_e, _ = kv.split([ef.streams * ef.dim, ef.dim], dim=-1)
                k_e = k_e.float().unflatten(-1, (ef.streams, ef.dim))
                rstd = torch.rsqrt(x_in.square().mean(-1) + ef.eps) * torch.rsqrt(k_e.square().mean(-1) + ef.eps)
                dot = (x_in * ef.q_weight.float() * ef.k_weight.float() * k_e).sum(-1) * rstd * (ef.dim ** -0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
                eng_gates_all[key].append(gate.detach().cpu())
            return hook
        hooks.append(eng.fusion.register_forward_hook(make_eh(k, eng.fusion)))

    with torch.no_grad():
        for batch_i in range(4):
            cur_loop_out = {l: [] for l in (21, 24, 29, 32)}
            cur_loop_idx = {21: [], 29: []}
            ch = np.asarray(val_arr[batch_i * 4 * seq : (batch_i + 1) * 4 * seq], dtype=np.int64).reshape(4, seq)
            ids = torch.from_numpy(ch).cuda()
            _ = model(ids)
            for l in (21, 24, 29, 32):
                p0, p1 = cur_loop_out[l][0], cur_loop_out[l][1]
                loop_pass_diffs[l].append(float((p1 - p0).square().mean().sqrt().item() / max(1e-8, p0.square().mean().sqrt().item())))
            for l in (21, 29):
                s0, _ = cur_loop_idx[l][0].sort(dim=-1)
                s1, _ = cur_loop_idx[l][1].sort(dim=-1)
                loop_multihop[l].append(float((s0 != s1).any(dim=-1).float().mean().item()) * 100.0)
    for h in hooks:
        h.remove()

    # Check sparse optimizer coverage from saved checkpoint state
    table_state = ckpt["stepper"]["table_opt"]["state"]
    ple_coverage = {}
    engram_coverage = {}
    # Order matches dense_and_sparse_parameters(): ples first, then engrams
    sparse_keys = [f"ple.{k}" for k in model.ples.keys()] + [f"engram.{k}" for k in model.engrams.keys()]
    for idx_s, name_s in enumerate(sparse_keys):
        st = table_state.get(idx_s)
        if st is not None:
            step_t = st["step"]
            touched = int((step_t > 0).sum().item())
            tot_r = int(step_t.numel())
            med_step = float(step_t[step_t > 0].float().median().item()) if touched > 0 else 0.0
            entry = {"touched": touched, "total": tot_r, "pct": 100.0 * touched / tot_r, "median_updates": med_step}
            if name_s.startswith("ple."):
                ple_coverage[name_s] = entry
            else:
                engram_coverage[name_s] = entry

    # 3. Fast Inference Speed, Parity & Probe Generations
    engine = FastInferenceEngine(model, max_seq_len=1024, use_compile=True)
    t_cap = time.perf_counter()
    engine.capture_decode_graph()
    torch.cuda.synchronize()
    cap_ms = (time.perf_counter() - t_cap) * 1000.0
    inf_vram_gib = torch.cuda.memory_allocated() / (1024**3)

    # Parity check
    test_ids = torch.from_numpy(np.asarray(val_arr[:40], dtype=np.int64)).unsqueeze(0).cuda()
    with torch.no_grad():
        ref_l = model(test_ids)
        out_p = engine.prefill(test_ids[:, :21])
        out_d = [engine.decode_token(test_ids[:, t : t + 1]).unsqueeze(1).clone() for t in range(21, 40)]
        fast_l = torch.cat([out_p] + out_d, dim=1)
    parity_max_diff = float((ref_l - fast_l).abs().max().item())
    parity_greedy = bool(torch.equal(ref_l.argmax(-1), fast_l.argmax(-1)))

    # Prefill benchmark
    prefill_results = {}
    for plen in (128, 512, 960):
        pr = torch.randint(4, cfg.vocab_size, (1, plen), device="cuda")
        for _ in range(2):
            _ = engine.prefill(pr)
        torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = engine.prefill(pr)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        med = sorted(ts)[2]
        prefill_results[str(plen)] = {"median_ms": med * 1000.0, "tok_per_s": plen / med}

    # Decode benchmark (64 tokens @ prompt=128)
    pr = torch.randint(4, cfg.vocab_size, (1, 128), device="cuda")
    lg = engine.prefill(pr)
    nt = lg[:, -1:].argmax(-1)
    for _ in range(8):
        nt = engine.decode_token(nt).argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    dec_rates = []
    for _ in range(5):
        lg = engine.prefill(pr)
        nt = lg[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(64):
            nt = engine.decode_token(nt).argmax(-1, keepdim=True)
        torch.cuda.synchronize()
        dec_rates.append(64.0 / (time.perf_counter() - t0))
    decode_med = sorted(dec_rates)[2]

    # Greedy English probes (with <bos> framing!)
    probe_outputs = []
    print("\n=== 50M Greedy English Probes (with <bos> framing) ===")
    for name, prompt in PROBES:
        p_ids = torch.tensor([[cfg.bos_token_id] + tok.encode(prompt).ids], dtype=torch.long, device="cuda")
        lg = engine.prefill(p_ids)
        nt = lg[:, -1:].argmax(-1)
        gen = [int(nt.item())]
        for _ in range(47):
            if gen[-1] == cfg.eos_token_id:
                break
            nt = engine.decode_token(nt).argmax(-1, keepdim=True)
            gen.append(int(nt.item()))
        cont = tok.decode([x for x in gen if x != cfg.eos_token_id])
        probe_outputs.append({"name": name, "prompt": prompt, "completion": cont, "ended_eos": gen[-1] == cfg.eos_token_id})
        print(f"  [{name:15s}] {prompt} -> {cont.replace(chr(10), ' ')}")

    # 4. Save structured CSVs & JSON summary
    rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
    with (out_dir / "loss_curve.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "tokens", "lr", "train_nll", "index_kl", "tok_per_s", "grad_norm", "worst_load", "zero_experts", "val_nll", "val_ppl"])
        for r in rows:
            w.writerow([
                r["step"], r["tokens"], r["lr"], r["train_nll"], r["index_kl"],
                r["tok_per_s"], r["grad_norm"], r["worst_load"], r["zero_experts"],
                r.get("val_nll", ""), r.get("val_ppl", ""),
            ])

    # Layer metrics CSV
    total_active_experts = sum(int((c > 0).sum().item()) for c in expert_counts)
    layer_ratios = []
    with (out_dir / "layer_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "experts_used", "max_mean_load", "min_share_pct", "max_share_pct", "routed_shared_rms", "ple_rel_rms_pct"])
        for i in range(cfg.n_layers):
            cnt = expert_counts[i]
            used = int((cnt > 0).sum().item())
            ratio = float(cnt.max().item() / max(1e-6, cnt.float().mean().item()))
            layer_ratios.append(ratio)
            tot_c = max(1, int(cnt.sum().item()))
            min_p = 100.0 * float(cnt.min().item()) / tot_c
            max_p = 100.0 * float(cnt.max().item()) / tot_c
            rs = routed_rms_sum[i] / max(1e-8, shared_rms_sum[i])
            ple_r = (np.mean(ple_rel_rms[str(i)]) * 100.0) if str(i) in ple_rel_rms else ""
            w.writerow([i, used, f"{ratio:.4f}", f"{min_p:.2f}", f"{max_p:.2f}", f"{rs:.4f}", f"{ple_r:.2f}" if ple_r != "" else ""])

    engram_summary = {}
    for k, m in model.engrams.items():
        g_cat = torch.cat(eng_gates_all[k])
        engram_summary[k] = {
            "rel_rms_pct": float(np.mean(eng_rel_rms[k]) * 100.0),
            "gate_mean": float(g_cat.mean().item()),
            "gate_p05": float(g_cat.quantile(0.05).item()),
            "gate_p95": float(g_cat.quantile(0.95).item()),
            "stream_scale": [float(x) for x in m.fusion.stream_scale.detach().cpu().tolist()],
            "conv_weight_rms": float(m.fusion.conv_weight.detach().float().square().mean().sqrt().item()),
            "coverage": engram_coverage.get(f"engram.{k}", {}),
        }

    summary = {
        "tokens": int(ckpt["tokens"]),
        "step": int(ckpt["step"]),
        "compute_hours": float(ckpt["compute_seconds"]) / 3600.0,
        "avg_tok_per_s": float(ckpt["tokens"]) / max(1.0, float(ckpt["compute_seconds"])),
        "val_32k": {
            "valid_tokens": n_valid_tok,
            "full_nll": val_full, "full_ppl": math.exp(val_full),
            "no_engram_nll": val_no_eng, "no_engram_ppl": math.exp(val_no_eng), "engram_delta_nats": val_no_eng - val_full,
            "no_ple_nll": val_no_ple, "no_ple_ppl": math.exp(val_no_ple), "ple_delta_nats": val_no_ple - val_full,
            "loop1_nll": val_loop1, "loop1_ppl": math.exp(val_loop1), "loop_delta_nats": val_loop1 - val_full,
        },
        "inference": {
            "capture_ms": cap_ms,
            "vram_alloc_gib": inf_vram_gib,
            "parity_max_diff": parity_max_diff,
            "parity_greedy_exact": parity_greedy,
            "prefill": prefill_results,
            "decode_64_tok_per_s_median": decode_med,
            "decode_64_tok_per_s_range": [min(dec_rates), max(dec_rates)],
        },
        "routing": {
            "active_experts": total_active_experts,
            "total_experts": cfg.n_layers * cfg.n_routed_experts,
            "median_max_mean_load": float(np.median(layer_ratios)),
            "worst_max_mean_load": float(max(layer_ratios)),
            "median_routed_shared_rms": float(np.median([r / max(1e-8, s) for r, s in zip(routed_rms_sum, shared_rms_sum)])),
        },
        "ple": {
            "layers": len(ple_rel_rms),
            "median_rel_rms_pct": float(np.median([np.mean(v) * 100.0 for v in ple_rel_rms.values()])),
            "min_rel_rms_pct": float(min(np.mean(v) * 100.0 for v in ple_rel_rms.values())),
            "max_rel_rms_pct": float(max(np.mean(v) * 100.0 for v in ple_rel_rms.values())),
            "row_coverage_pct": float(np.mean([v["pct"] for v in ple_coverage.values()])) if ple_coverage else 0.0,
            "median_row_updates": float(np.median([v["median_updates"] for v in ple_coverage.values()])) if ple_coverage else 0.0,
        },
        "engram": engram_summary,
        "looping": {
            "block_calls_per_forward": sum(layer_calls) // 4,
            "pass_rel_rms_diff_pct": {str(l): float(np.mean(v) * 100.0) for l, v in loop_pass_diffs.items()},
            "multihop_reindex_changed_pct": {str(l): float(np.mean(v)) for l, v in loop_multihop.items()},
            "loop_scales": [float(s.item()) for s in model.loop_scales],
        },
        "probes": probe_outputs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    # 5. Generate 3 crisp multi-panel charts
    toks_m = np.array([r["tokens"] / 1e6 for r in rows])
    tr_nll = np.array([r["train_nll"] for r in rows])
    val_pts = [(r["tokens"] / 1e6, r["val_nll"], r["val_ppl"]) for r in rows if "val_nll" in r]
    tps = np.array([r["tok_per_s"] for r in rows])
    gnorm = np.array([r["grad_norm"] for r in rows])
    wload = np.array([r["worst_load"] for r in rows])
    zexp = np.array([r["zero_experts"] for r in rows])

    # Rolling mean helper
    def smooth(arr, w=15):
        if len(arr) < w:
            return arr
        return np.convolve(arr, np.ones(w) / w, mode="valid")

    # Chart 1: Training & Validation Loss + Perplexity + Throughput + Grad Norm
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)
    fig.suptitle("SmolLM v2 (299.2M / 27.6M Active) — 50M-Token Pilot Training Dynamics (GTX 1660 Ti, FP32)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(toks_m, tr_nll, alpha=0.25, color="#3b82f6", label="Train NLL (raw)")
    if len(tr_nll) >= 15:
        ax.plot(toks_m[14:], smooth(tr_nll, 15), color="#1d4ed8", lw=2, label="Train NLL (15-step MA)")
    if val_pts:
        ax.plot([p[0] for p in val_pts], [p[1] for p in val_pts], "o-", color="#dc2626", lw=2, ms=5, label="Held-out Val NLL")
    ax.set_xlabel("Tokens (M)")
    ax.set_ylabel("Cross-Entropy NLL (nats)")
    ax.set_title("Loss Curve (0 → 50M Tokens)")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    if val_pts:
        ax.plot([p[0] for p in val_pts], [p[2] for p in val_pts], "o-", color="#7c3aed", lw=2, ms=6)
        for xm, _, yp in val_pts:
            ax.annotate(f"{yp:.1f}", (xm, yp), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("Tokens (M)")
    ax.set_ylabel("Held-out Perplexity (log scale)")
    ax.set_title("Held-out Perplexity Trajectory")
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 0]
    ax.plot(toks_m, tps, alpha=0.3, color="#10b981")
    if len(tps) >= 15:
        ax.plot(toks_m[14:], smooth(tps, 15), color="#047857", lw=2, label=f"Mean: {summary['avg_tok_per_s']:.0f} tok/s")
    ax.set_xlabel("Tokens (M)")
    ax.set_ylabel("Training Throughput (tok/s)")
    ax.set_title("Pure-FP32 Throughput on GTX 1660 Ti")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(toks_m, wload, color="#ea580c", alpha=0.7, lw=1.2, label="Worst-layer max/mean load")
    ax.axhline(1.5, color="#64748b", ls="--", lw=1, label="1.5x balance target")
    ax2 = ax.twinx()
    ax2.plot(toks_m, zexp, color="#dc2626", alpha=0.6, lw=1.2, label="Zero-load experts (/640)")
    ax.set_xlabel("Tokens (M)")
    ax.set_ylabel("Worst-Layer Max/Mean Load", color="#ea580c")
    ax2.set_ylabel("Zero-Load Experts", color="#dc2626")
    ax.set_title("MoE Load Balancing & Expert Recovery")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = out_dir / "training_dynamics_50m.png"
    fig.savefig(p1)
    plt.close(fig)

    # Chart 2: Mechanism Ablations + Per-Layer Routing & PLE Signal Strength
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    fig.suptitle("SmolLM v2 @ 50M Tokens — Mechanism Ablations, Expert Balance & PLE/Routed Signal Strength", fontsize=12, fontweight="bold")

    ax = axes[0]
    labels = ["Full\n(R=2)", "No Loop\n(R=1)", "No\nEngram", "No\nPLE"]
    ppls = [math.exp(val_full), math.exp(val_loop1), math.exp(val_no_eng), math.exp(val_no_ple)]
    colors = ["#2563eb", "#0891b2", "#d97706", "#dc2626"]
    bars = ax.bar(labels, ppls, color=colors, width=0.58)
    for bar, val in zip(bars, ppls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 8, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("32K Held-out Perplexity (lower is better)")
    ax.set_title("Ablation Impact on Held-out PPL")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    layers_x = np.arange(cfg.n_layers)
    rs_vals = [r / max(1e-8, s) for r, s in zip(routed_rms_sum, shared_rms_sum)]
    ax.bar(layers_x, layer_ratios, color="#f97316", alpha=0.8, label="Max/Mean load")
    ax.axhline(1.0, color="#16a34a", ls="--", lw=1, label="Ideal 1.0x")
    ax.set_xlabel("Layer (0-19 Enc | 20-39 Dec)")
    ax.set_ylabel("Max / Mean Expert Load")
    ax.set_title(f"Per-Layer Routing ({total_active_experts}/640 Active)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(layers_x, rs_vals, "o-", color="#2563eb", ms=4, lw=1.6, label="Routed / Shared RMS (x)")
    ple_x = sorted(int(k) for k in ple_rel_rms)
    ple_y = [np.mean(ple_rel_rms[str(k)]) * 100.0 for k in ple_x]
    ax2 = ax.twinx()
    ax2.bar(ple_x, ple_y, color="#7c3aed", alpha=0.35, label="PLE Inj / Res RMS (%)")
    ax.set_xlabel("Layer (0-19 Enc | 20-39 Dec)")
    ax.set_ylabel("Routed / Shared RMS Ratio", color="#2563eb")
    ax2.set_ylabel("PLE Injection / Residual RMS (%)", color="#7c3aed")
    ax.set_title("Routed/Shared Balance & PLE Injection")
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = out_dir / "mechanisms_50m.png"
    fig.savefig(p2)
    plt.close(fig)

    print("\n=== Inference Benchmark @ 50M ===")
    print(f"  Parity: max_diff={parity_max_diff:.6f} | greedy_exact={parity_greedy} | VRAM={inf_vram_gib:.2f} GiB")
    for plen, pr_info in prefill_results.items():
        print(f"  Prefill len={plen:>4s}: {pr_info['tok_per_s']:7.1f} tok/s ({pr_info['median_ms']:.1f} ms)")
    print(f"  Decode 64 tok:      {decode_med:7.1f} tok/s (range {min(dec_rates):.1f}-{max(dec_rates):.1f})")
    print(f"\n=== Mechanism Summary @ 50M ===")
    print(f"  Routing: {total_active_experts}/640 active | median load={summary['routing']['median_max_mean_load']:.2f}x | worst={summary['routing']['worst_max_mean_load']:.2f}x | routed/shared={summary['routing']['median_routed_shared_rms']:.2f}x")
    print(f"  PLE:     {summary['ple']['layers']}/26 layers | inj/res={summary['ple']['median_rel_rms_pct']:.2f}% | row cov={summary['ple']['row_coverage_pct']:.1f}% | med updates={summary['ple']['median_row_updates']:.0f}")
    for k, info in engram_summary.items():
        print(f"  Engram L{k:>2s}: inj/res={info['rel_rms_pct']:.2f}% | gate={info['gate_mean']:.3f} ({info['gate_p05']:.3f}-{info['gate_p95']:.3f}) | scale={info['stream_scale']} | conv_rms={info['conv_weight_rms']:.4f} | cov={info['coverage'].get('pct',0):.1f}%")
    print(f"  Looping: {summary['looping']['block_calls_per_forward']} eff layers | pass diff={summary['looping']['pass_rel_rms_diff_pct']} | multihop={summary['looping']['multihop_reindex_changed_pct']} | scales={summary['looping']['loop_scales']}")
    print(f"\nReport data & charts written to {out_dir}")


if __name__ == "__main__":
    main()

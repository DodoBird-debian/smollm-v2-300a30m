"""Compare two 100-question evaluation JSONs side-by-side and generate a markdown report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def clean(s: str | None) -> str:
    if s is None:
        return ""
    return s.replace("\n", " ↵ ").replace("|", "\\|")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--new", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    d1 = json.loads(args.old.read_text())
    d2 = json.loads(args.new.read_text())

    r1, r2 = d1["results"], d2["results"]
    assert len(r1) == len(r2) == 100, f"Expected 100 results each, got {len(r1)} and {len(r2)}"
    for a, b in zip(r1, r2):
        assert a["prompt"] == b["prompt"], f"Prompt mismatch at Q{a['q_num']}: {a['prompt']!r} != {b['prompt']!r}"

    t1_m = d1["checkpoint"]["tokens"] / 1e6
    t2_m = d2["checkpoint"]["tokens"] / 1e6
    v1, v2 = d1["val_32k"], d2["val_32k"]
    i1, i2 = d1["inference"], d2["inference"]
    b1, b2 = d1["batch_100q"], d2["batch_100q"]

    lines: list[str] = []
    lines.append(f"# SmolLM v2 (299.2M / 27.6M Active) — 100-Question Head-to-Head: `{t1_m:.2f}M` vs. `{t2_m:.2f}M` Tokens\n")
    lines.append(
        f"Exact same **100 prompts** (`25` unseen `val.bin` + `25` seen `train.bin` + `50` general knowledge/Q&A), "
        f"identical sampling settings (`T=0.65, top_k=40, rep_penalty=1.15, seed=42, max_new=48`), "
        f"evaluated on the paused checkpoints at **`step {d1['checkpoint']['step']:,}` (`{t1_m:.2f}M`)** vs. "
        f"**`step {d2['checkpoint']['step']:,}` (`{t2_m:.2f}M`)** (`+{t2_m - t1_m:.2f}M` fresh FineWeb-Edu tokens).\n"
    )

    lines.append("## 1. 32K Held-Out Validation & 3-Way Causal Ablation Delta\n")
    lines.append(f"| Metric | `{t1_m:.2f}M` (`step {d1['checkpoint']['step']:,}`) | `{t2_m:.2f}M` (`step {d2['checkpoint']['step']:,}`) | Delta (`{t1_m:.0f}M → {t2_m:.0f}M`) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| **Full Model Val NLL (32K)** | `{v1['full_nll']:.4f}` | **`{v2['full_nll']:.4f}`** | **`{v2['full_nll'] - v1['full_nll']:+.4f}` nats** |")
    lines.append(f"| **Full Model Val PPL (32K)** | `{v1['full_ppl']:.2f}` | **`{v2['full_ppl']:.2f}`** | **`{v2['full_ppl'] - v1['full_ppl']:+.2f}` PPL** |")
    lines.append(f"| **Looping (`R=2`) Δ NLL** | `+{v1['loop_delta_nats']:.4f}` | **`+{v2['loop_delta_nats']:.4f}`** | `{v2['loop_delta_nats'] - v1['loop_delta_nats']:+.4f}` |")
    lines.append(f"| **Engram N-gram Δ NLL** | `+{v1['engram_delta_nats']:.4f}` | **`+{v2['engram_delta_nats']:.4f}`** | `{v2['engram_delta_nats'] - v1['engram_delta_nats']:+.4f}` |")
    lines.append(f"| **Unigram PLE Δ NLL** | `+{v1['ple_delta_nats']:.4f}` | **`+{v2['ple_delta_nats']:.4f}`** | `{v2['ple_delta_nats'] - v1['ple_delta_nats']:+.4f}` |\n")

    lines.append("## 2. FastInferenceEngine Verification\n")
    lines.append(f"| Check | `{t1_m:.2f}M` | `{t2_m:.2f}M` |")
    lines.append("|---|---|---|")
    lines.append(f"| Eager vs. Cached Prefill Parity (`len=64`) | `{i1['max_prefill_diff']:.2e}` | **`{i2['max_prefill_diff']:.2e}`** |")
    lines.append(f"| Eager vs. CUDA-Graphed Decode Parity (`32` steps) | `{i1['max_decode_diff']:.2e}` | **`{i2['max_decode_diff']:.2e}`** |")
    lines.append(f"| Prefill Throughput (`len=512` / `len=960`) | `{i1['prefill']['512']['tok_per_s']:,.1f}` / `{i1['prefill']['960']['tok_per_s']:,.1f}` tok/s | **`{i2['prefill']['512']['tok_per_s']:,.1f}` / `{i2['prefill']['960']['tok_per_s']:,.1f}` tok/s** |")
    lines.append(f"| CUDA-Graphed Decode (`128` tok) | `{i1['decode_128_tok_per_s_median']:.1f}` tok/s | **`{i2['decode_128_tok_per_s_median']:.1f}` tok/s** (`{i2['decode_ms_per_tok']:.2f}` ms/tok) |")
    lines.append(f"| 100-Question Batch Avg Decode | `{b1['avg_decode_tok_per_s']:.1f}` tok/s (`{b1['total_wall_s']:.1f}s`) | **`{b2['avg_decode_tok_per_s']:.1f}` tok/s (`{b2['total_wall_s']:.1f}s`)** |")
    lines.append(f"| Peak Inference VRAM | `{i1['peak_vram_gib']:.3f}` GiB | **`{i2['peak_vram_gib']:.3f}` GiB** |\n")

    for split_key, heading in [
        ("data_val_unseen", "3. Part A — 25 Unseen Validation Data Prompts (`val.bin`)"),
        ("data_train_seen", "4. Part B — 25 Seen Training Data Prompts (`train.bin`, `0 → 185M`)"),
        ("general", "5. Part C — 50 General Knowledge, Reasoning & Q&A Prompts"),
    ]:
        lines.append(f"## {heading}\n")
        if split_key == "general":
            lines.append(f"| # | Category | Prompt | `{t1_m:.1f}M` Response | `{t2_m:.1f}M` Response |")
            lines.append("|---:|---|---|---|---|")
            for a, b in zip(r1, r2):
                if a["split"] == split_key:
                    lines.append(
                        f"| {a['q_num']} | {a['category']} | {clean(a['prompt'])} | "
                        f"{clean(a['response'])} | {clean(b['response'])} |"
                    )
        else:
            lines.append(f"| # | Source | Prompt | `{t1_m:.1f}M` Response | `{t2_m:.1f}M` Response | Ground Truth |")
            lines.append("|---:|---|---|---|---|---|")
            for a, b in zip(r1, r2):
                if a["split"] == split_key:
                    lines.append(
                        f"| {a['q_num']} | {a['category']} | {clean(a['prompt'])} | "
                        f"{clean(a['response'])} | {clean(b['response'])} | {clean(a['ground_truth'])} |"
                    )
        lines.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"Verified 100/100 identical prompts and wrote {args.out} ({args.out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

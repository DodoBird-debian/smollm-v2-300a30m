<div align="center">

# SmolLM-v2-300A30M

**299.2M Total / 27.6M Active Non-Embedding Parameters — Trained 100% In-VRAM on a Single 6 GiB GTX 1660 Ti**

*DeepSeek V4.1 Flash (40L Causal Encoder–Decoder + CSA2 + Analytical Sinkhorn mHC + 16E MoE)*  
*+ **100M Engram N-gram Memory** + **98M Gemma-4 Context-Gated Unigram PLE** + **Looped Decoder (`R=2` → 48 Effective Layers)***

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6%20%2B%20Triton-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Hardware](https://img.shields.io/badge/GPU-GTX%201660%20Ti%20(6%20GiB)-76B900?logo=nvidia&logoColor=white)](#gtx-1660-ti-systems-engineering)
[![Training](https://img.shields.io/badge/Live%20Pretraining-188.6M%20%2F%201B%20Tokens-0ea5e9)](#live-pretraining-progress)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Highlights

- **10.8× Parameter Sparsity (`299.17M` Total → `27.58M` Active Non-Emb / Token):** Combines a `99.91M` DeepSeek V4.1 Flash Causal Encoder–Decoder backbone with `98.41M` Gemma-4 style per-layer unigram embeddings (PLE) and `100.86M` DeepSeek Engram hashed 2/3/4-gram memory tables.
- **48 Effective Layers at Zero Extra Global KV Cost:** Decoder Groups 1 & 3 (`L21–24`, `L29–32`) execute `R=2` recurrent passes over Layer 20's frozen Global KV cache with learned `loop_step_emb` and `1/sqrt(R)` residual scaling — Pass 2 dynamically re-indexes **79.5% (L21)** and **71.0% (L29)** of tokens to new global blocks, and its held-out loss gain **nearly doubled** from `50M → 188.6M` (`+0.0225 → +0.0425 nats`).
- **100% In-VRAM Pure FP32 Training Inside 6 GiB (Zero CPU Offload):** Uses a custom GPU `SparseInt8AdamW` (`int8` `m` + `uint8` `sqrt(v)` + FP32 per-row scales + `int32` per-row step counters) to fit all 299.2M weights, optimizer states, and activations in **`~4.95–5.04 GiB`** at **`~1,685 tok/s`** with **0 NaNs** and **0 skipped steps** across `5,760+` updates.
- **Fast Triton + CUDA-Graphed Inference:** [`FastInferenceEngine`](src/smollm2/fast_inference.py) achieves **`119.0 tok/s`** single-stream decode (`8.40 ms/tok`), **`5,270 tok/s`** prefill (`len=960`), **`1.65 GiB`** VRAM, and **`1.62e-5`** FP32 numerical parity against eager forward.
- **Pause & Resume Anytime:** Clean signal/`PAUSE`-file handler saves full model weights, dense AdamW, `SparseInt8AdamW`, linear data cursor, eval cadence, and RNG states atomically to `latest.pt`, plus full checkpoints every `25M` tokens through `1B`.

> **Training Status (Work in Progress — Live Updates Incoming):** Currently pretraining single-epoch on **1B fresh English FineWeb-Edu tokens** (`sample-10BT`, `16,384` BPE). Passed **`188.6M`** tokens (`val_nll = 3.7791`, `val_ppl = 43.77`), with milestone checkpoints every `25M` tokens up to `1B`. See [docs/IMPROVEMENTS_REPORT.md](docs/IMPROVEMENTS_REPORT.md) and [docs/EVAL_188M_100Q.md](docs/EVAL_188M_100Q.md).

---

## Architecture Overview

```mermaid
flowchart LR
    T["Input Tokens<br/>(16,384 BPE, &lt;bos&gt; doc &lt;eos&gt;)"] --> E["Tied Token Emb<br/>d=256 (4.19M)"]
    E --> ENC0["Encoder Prelude (L0–L1)<br/>SWA-128 + Engram #1 (L1, 50.4M)"]
    ENC0 --> ENC1["Causal Encoder (L2–L19)<br/>3×6 Ratio-2 CSA2 Groups<br/>18× Unigram PLE + Engram #2 (L14, 50.4M)"]
    ENC1 --> BR["Decoder Bridge (L20)<br/>Writes Single Shared Global KV Cache"]
    BR --> DG1["Decoder Group 1 (L21–L24)<br/>Looped R=2 • Reindex L20 KV"]
    DG1 --> DG2["Decoder Group 2 (L25–L28)<br/>1× • Unigram PLE Refresh"]
    DG2 --> DG3["Decoder Group 3 (L29–L32)<br/>Looped R=2 • Reindex L20 KV"]
    DG3 --> DG4["Decoder Group 4 (L33–L36)<br/>1× • Unigram PLE Refresh"]
    DG4 --> CODA["Decoder Coda (L37–L39)<br/>Settle-down → RMSNorm → Tied lm_head"]
```

### Exact Parameter & Compute Budget

| Component | Total Parameters | Active / Token | Architectural Details |
|---|---:|---:|---|
| **CED Backbone (40 Layers)** | `99,905,530` | `23,993,888` *(+ `4.19M` head)* | `d=256`, `4` heads (`d_h=64`), full-rank `wo`, SWA-128 + CSA2 (`rank=64`, `top_k=64`), 2-stream closed-form Sinkhorn mHC, `16` routed SwiGLU experts (`w=176`, top-2) + `1` shared (`w=128`), `R=2` on L21–24 & L29–32 |
| **Unigram PLE (26 Layers)** | `98,408,448` | `2,994,176` | Gemma-4 context-gated per-layer embeddings (`16,384 × 224`) at L2–19, L25–28, L33–36 with fresh post-FFN `x.mean(-2)` gating |
| **Engram N-gram (2 Tables)** | `100,857,712` | `591,224` | 2/3/4-gram × 8 disjoint prime heads (`130,303..130,817`, `d=16`) at L1 & L14 + pre-normed zero-init causal depthwise `Conv1D (k=4)` + depth-aware `stream_scale` |
| **Total** | **`299,171,690`** | **`27,579,288` non-emb** | **300M capacity at ~28M active FLOPs (48 effective layers)** |

<p align="center">
  <img src="assets/03_architecture_parameter_sparsity.png" alt="Parameter Sparsity and 6 GiB VRAM Budget" width="100%"/>
</p>

<p align="center">
  <img src="assets/08_layer_anatomy_heatmap.png" alt="40-Layer Architecture Anatomy and Signal Map" width="100%"/>
</p>

---

## Live Pretraining Progress

Training single-epoch on **1,000,000,000 fresh English FineWeb-Edu tokens** (`sample-10BT`, strict `<bos> doc <eos>` framing, `targets[ids == eos] = -100`, strict EOS document-boundary masking across SWA, ratio-2/ratio-1 Global KV, Engram hashing, and Engram Conv1D).

| Checkpoint | Step | Val NLL (nats) | Val PPL | Engram Δ NLL | PLE Δ NLL | Loop `R=2` Δ NLL | Starved Experts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `50M` Pilot (32K val) | `1,526` | `4.5084` | `90.77` | `+0.5106` | `+1.6102` | `+0.0225` | `0 / 640` |
| `100M` Milestone (16K val) | `3,052` | `4.1118` | `61.05` | `+0.5160` | `+1.7259` | — | `0 / 640` |
| `150M` Milestone (16K val) | `4,578` | `3.8893` | `48.88` | `+0.4768` | `+1.7938` | — | `0 / 640` |
| `175M` Milestone (16K val) | `5,341` | `3.8243` | `45.80` | `+0.4739` | **`+1.8494`** | — | `0 / 640` |
| **`188.6M` Audit (32K val)** | **`5,755`** | **`3.7791`** | **`43.77`** | **`+0.4629`** | **`+1.7577`** | **`+0.0425`** | **`0 / 640`** |

Power-law fit across 37 held-out validation checkpoints (`5M → 185M`):  
$L(D) = 2.89 + 8.57 \cdot D^{-0.43}$ — projecting **PPL `~38` @ `300M`**, **`~33` @ `500M`**, and **`~28` @ `1B`**.

<p align="center">
  <img src="assets/01_loss_and_scaling_law.png" alt="Live Loss Curve and Power-Law Scaling Fit" width="100%"/>
</p>

<p align="center">
  <img src="assets/02_v1_vs_v2_head_to_head.png" alt="SmolLM v1 vs SmolLM v2 Head-to-Head" width="100%"/>
</p>

<p align="center">
  <img src="assets/04_ablation_waterfall.png" alt="Causal Mechanism Ablations and Evolution" width="100%"/>
</p>

<p align="center">
  <img src="assets/05_moe_routing_and_recovery.png" alt="640 Routed Experts Balance and Self-Healing" width="100%"/>
</p>

---

## GTX 1660 Ti Systems Engineering

1. **Pure FP32 is `5.0–5.8×` Faster Than FP16 on TU116:** Because GTX 1660 Ti has no hardware Tensor Cores, cuBLAS 12.4 FP16 GEMM runs at `0.48 TFLOPS` vs `2.94 TFLOPS` for FP32 `sgemm`. Training in pure FP32 jumped throughput from `588 → ~1,685 tok/s` with **0 NaNs**.
2. **Custom GPU `SparseInt8AdamW`:** Quantizes the `195.7M` sparse embedding table moments to `int8` `m` + unsigned `uint8` `sqrt(v)` with FP32 per-row scales and `int32` per-row step counters (`0.44 GiB` vs `2.19 GiB` naive FP32 AdamW), with a custom dtype-preserving `load_state_dict()`.
3. **Exact Closed-Form 2×2 Sinkhorn mHC:** Replaces 20 Sinkhorn iterations per sublayer (1,920 loops/forward) with the exact analytical fixed point $p = \sigma\!\left(\tfrac{1}{2}(M_{00}+M_{11}-M_{01}-M_{10})\right)$.
4. **Triton + CUDA-Graphed `FastInferenceEngine`:** Pre-fused SwiGLU `w13`, reusable `@torch.compile` Triton micro-kernels, deterministic top-k tie-break buffers, and single CUDA Graph decode capture.

<p align="center">
  <img src="assets/06_gradient_lr_and_indexer_kl.png" alt="Optimization Stability Across Updates" width="100%"/>
</p>

<p align="center">
  <img src="assets/07_throughput_and_inference_speed.png" alt="Training Throughput and FastInferenceEngine Speed" width="100%"/>
</p>

### Verified Inference Benchmarks (`188.6M` Checkpoint, GTX 1660 Ti)

| Benchmark | Measured Result |
|---|---|
| Eager vs. Cached Prefill Parity (`len=64`) | `max_diff = 1.14e-5` |
| Eager vs. CUDA-Graphed Decode Parity (`32` steps) | `max_diff = 1.62e-5` |
| Prefill Throughput (`len=512` / `len=960`) | **`2,957` / `5,270 tok/s`** |
| Single-Stream CUDA-Graphed Decode (`128` tok) | **`119.0 tok/s`** (`8.40 ms/tok`) |
| 100-Prompt Real-World Batch (`4,676` decoded tok) | **`114.3 tok/s`** (`57.5s` total) |
| Peak Inference VRAM | **`1.65 GiB`** |

---

## Repository Structure

```text
smollm-v2-300a30m/
├── configs/
│   └── smollm2_300m.json          # Frozen 299,171,690-param architecture & Engram token map
├── src/smollm2/
│   ├── config.py                  # SmolLM2Config + exact integer parameter budget calculator
│   ├── model.py                   # 40L CED Backbone, CSA2, analytical 2×2 mHC, MoE, R=2 looping
│   ├── engram.py                  # Hashed 2/3/4-gram memory + pre-normed causal Conv1D
│   ├── ple.py                     # Gemma-4 context-gated per-layer unigram embeddings
│   ├── optim.py                   # SparseInt8AdamW + DualOptimizerStepper
│   ├── train.py                   # Resumable pure-FP32/AMP trainer with graceful pause & milestones
│   ├── inference.py               # Reference cached prefill/decode engine (2-slot looped SWA)
│   └── fast_inference.py          # Triton micro-kernels + fused w13 + single CUDA Graph engine
├── scripts/
│   ├── prepare_data.py            # 500MB random-sample 16k BPE + FineWeb-Edu <bos>..doc..<eos> packer
│   ├── extend_data_1b.py          # Deterministic zero-overlap stream extension to 1B tokens
│   ├── run_train.py               # Lockfile-protected launcher with signal forwarding
│   ├── pause_train.sh             # One-command clean pause (saves full model + optimizer + RNG state)
│   ├── resume_train.sh            # One-command resume to 1B tokens (25M checkpoints)
│   ├── sample.py                  # Fast CUDA-graphed CLI text generation
│   ├── eval_100q_inference.py     # Parity, throughput, 32K ablations, and 100-question benchmark
│   ├── audit_mechanisms.py        # Deep routing, PLE, Engram, and Pass-2 re-indexing audit
│   └── generate_larp_graphs.py    # CPU-only dark-mode training dashboard generator
├── tests/                         # 12 unit & integration tests (budget, EOS isolation, looping, cache, pause/resume)
├── docs/
│   ├── IMPROVEMENTS_REPORT.md     # Detailed v1 → v2 & 50M → 188.6M engineering/scaling report
│   └── EVAL_188M_100Q.md          # Complete 100-question benchmark transcript @ 188.6M tokens
└── assets/                        # High-DPI showcase charts
```

---

## Quickstart

### 1. Environment Setup (Python 3.12 + PyTorch CUDA 12.4)
```bash
uv sync --python 3.12
.venv/bin/pytest -v
```

### 2. Prepare Data & 16,384 English BPE Tokenizer
```bash
# Train 16,384 English BPE on 500 MB random FineWeb-Edu sample + pack initial 150M train / 2M val
.venv/bin/python scripts/prepare_data.py --train-tokens 150000000 --val-tokens 2000000

# (Optional) Deterministically extend train.bin to 1B fresh tokens with zero overlap
.venv/bin/python scripts/extend_data_1b.py --target-tokens 1000000000
```

### 3. Train, Pause & Resume Anytime
```bash
# Start or resume 1B-token training with 25M checkpoints (pure FP32, 100% in-VRAM on 6 GiB)
./scripts/resume_train.sh

# Cleanly pause anytime (finishes current ~19s step, atomically saves weights + optimizers + cursor + RNG)
./scripts/pause_train.sh
```

### 4. Fast CUDA-Graphed Inference
```bash
.venv/bin/python scripts/sample.py \
  --checkpoint runs/smollm2_300m/latest.pt \
  --prompt "Photosynthesis is the biological process by which plants" \
  --new-tokens 96 --temperature 0.65 --top-k 40
```

---

## Roadmap

- [x] Architecture & exact 299.2M / 27.6M active parameter verification (`12/12` tests)
- [x] 500 MB random-sample 16k BPE tokenizer + 1B fresh FineWeb-Edu tokens
- [x] `50M`, `100M`, `150M`, `175M` milestones + `188.6M` full inference & 100-question audit
- [x] Any-time pause/resume with full dense + `SparseInt8AdamW` optimizer state persistence
- [ ] `250M` / `500M` / `1B` milestone updates, scaling charts & qualitative benchmarks *(in progress)*
- [ ] Post-1B instruction tuning (SFT) & HuggingFace weight release

---

## Reports & Logs

- [Engineering & Scaling Improvements Report (`v1 → v2`, `50M → 188.6M`)](docs/IMPROVEMENTS_REPORT.md)
- [Full 100-Question Benchmark Transcript & Ablations @ `188.6M`](docs/EVAL_188M_100Q.md)

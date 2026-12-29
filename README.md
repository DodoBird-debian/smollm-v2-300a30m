<div align="center">

# SmolLM-v2-300A30M

**299.2M Total / 27.6M Active Non-Embedding Parameters — Trained 100% In-VRAM on a Single 6 GiB GTX 1660 Ti**

*DeepSeek V4.1 Flash (40L Causal Encoder–Decoder + CSA2 + Analytical Sinkhorn mHC + 16E MoE)*  
*+ **100M Engram N-gram Memory** + **98M Gemma-4 Context-Gated Unigram PLE** + **Looped Decoder (`R=2` → 48 Effective Layers)***

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6%20%2B%20Triton-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Hardware](https://img.shields.io/badge/GPU-GTX%201660%20Ti%20(6%20GiB)-76B900?logo=nvidia&logoColor=white)](#gtx-1660-ti-systems-engineering)
[![Checkpoint](https://img.shields.io/badge/Release-v0.3--450m%20(PPL%2030.67)-0ea5e9)](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/v0.3-450m)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Highlights

- **10.8× Parameter Sparsity (`299.17M` Total → `27.58M` Active Non-Emb / Token):** Combines a `99.91M` DeepSeek V4.1 Flash Causal Encoder–Decoder backbone with `98.41M` Gemma-4 style per-layer unigram embeddings (PLE) and `100.86M` DeepSeek Engram hashed 2/3/4-gram memory tables.
- **48 Effective Layers at Zero Extra Global KV Cost:** Decoder Groups 1 & 3 (`L21–24`, `L29–32`) execute `R=2` recurrent passes over Layer 20's frozen Global KV cache with learned `loop_step_emb` and `1/sqrt(R)` residual scaling — Pass 2 dynamically re-indexes **87.0% (L21)** and **87.4% (L29)** of tokens to new global blocks, and its held-out loss gain **nearly tripled** from `50M → 450M` (`+0.0225 → +0.0647 nats` / `+2.05 PPL`).
- **100% In-VRAM Pure FP32 Training Inside 6 GiB (Zero CPU Offload):** Uses a custom GPU `SparseInt8AdamW` (`int8` `m` + `uint8` `sqrt(v)` + FP32 per-row scales + `int32` per-row step counters) to fit all 299.2M weights, optimizer states, and activations in **`~5.0 GiB`** at **`~1,665–1,718 tok/s`** with **0 NaNs** and **0 skipped steps** across `13,734` updates (`80.34` compute hours).
- **Fast Triton + CUDA-Graphed Inference:** [`FastInferenceEngine`](src/smollm2/fast_inference.py) achieves **`100–119 tok/s`** single-stream decode, **`4,192–5,270 tok/s`** prefill (`len=960`), **`1.67–1.69 GiB`** VRAM, and **`2.10e-5`** FP32 parity against eager forward.
- **Fully Reproducible Checkpoint & One-Command Pause/Resume:** Download either the standalone `1.20 GB` FP32 inference weights or the full `2.50 GB` resumable training checkpoint (weights + dense AdamW + `SparseInt8AdamW` + cursor + RNG) from [Release `v0.3-450m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/v0.3-450m) via [`scripts/download_checkpoint.sh`](scripts/download_checkpoint.sh).

> **Current Checkpoint (`v0.3-450m`):** Cleanly paused at **`step 13,734`** (**exact `450,000,000` / `1B` tokens**, `80.34` compute hours, **Held-Out Val NLL `3.4233` / PPL `30.67`**). See [docs/IMPROVEMENTS_REPORT.md](docs/IMPROVEMENTS_REPORT.md) and the exact 100-question head-to-head comparisons [docs/EVAL_450M_VS_300M_100Q.md](docs/EVAL_450M_VS_300M_100Q.md) & [docs/EVAL_375M_VS_200M_100Q.md](docs/EVAL_375M_VS_200M_100Q.md).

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

## Pretraining Progression (`0 → 450M / 1B` Tokens)

Single-epoch pretraining on **1,000,000,000 fresh English FineWeb-Edu tokens** (`sample-10BT`, strict `<bos> doc <eos>` framing, `targets[ids == eos] = -100`, strict EOS document-boundary masking across SWA, ratio-2/ratio-1 Global KV, Engram hashing, and Engram Conv1D).

| Checkpoint | Step | Val NLL (nats) | Val PPL | Engram Δ NLL | PLE Δ NLL | Loop `R=2` Δ NLL | Starved Experts |
|---|---:|---:|---:|---:|---:|---:|---:|
| `50M` Pilot (32K val) | `1,526` | `4.5084` | `90.77` | `+0.5106` | `+1.6102` | `+0.0225` | `0 / 640` |
| `100M` Milestone (16K val) | `3,052` | `4.1118` | `61.05` | `+0.5160` | `+1.7259` | — | `0 / 640` |
| `150M` Milestone (16K val) | `4,578` | `3.8893` | `48.88` | `+0.4768` | `+1.7938` | — | `0 / 640` |
| `188.6M` Audit (32K val) | `5,755` | `3.7791` | `43.77` | `+0.4629` | `+1.7577` | `+0.0425` | `0 / 640` |
| `200M` Milestone (32K val) | `6,104` | `3.7552` | `42.74` | `+0.4635` | `+1.7945` | `+0.0439` | `0 / 640` |
| `232.5M` Release (32K val) | `7,097` | `3.6656` | `39.08` | `+0.4388` | `+1.6890` | `+0.0448` | `0 / 640` |
| `250M` Milestone (16K val) | `7,630` | `3.6418` | `38.16` | — | — | — | `0 / 640` |
| `275M` Milestone (16K val) | `8,393` | `3.5929` | `36.34` | — | — | — | `0 / 640` |
| `300M` Milestone (32K val) | `9,156` | `3.5620` | `35.23` | `+0.4326` | `+1.6021` | `+0.0509` | `0 / 640` |
| `325M` Milestone (16K val) | `9,919` | `3.5448` | `34.63` | — | — | — | `0 / 640` |
| `350M` Milestone (16K val) | `10,682` | `3.5088` | `33.41` | — | — | — | `0 / 640` |
| `375M` Milestone (32K val) | `11,445` | `3.4753` | `32.31` | `+0.4610` | `+1.5230` | `+0.0561` | `0 / 640` |
| `400M` Milestone (16K val) | `12,208` | `3.4678` | `32.07` | — | — | — | `0 / 640` |
| `425M` Milestone (16K val) | `12,971` | `3.4497` | `31.49` | — | — | — | `0 / 640` |
| **`450M` Release (32K / 16K val)** | **`13,734`** | **`3.4234` / `3.4233`** | **`30.67`** | **`+0.4394`** | **`+1.5136`** | **`+0.0647`** | **`0 / 640`** |

Power-law fit across 90 held-out validation checkpoints (`5M → 450M`):  
$L(D) = 2.55 + 8.28 \cdot D^{-0.37}$ — projecting **PPL `30.0` @ `500M`** and **PPL `24.8` @ `1B`**.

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

1. **Pure FP32 is `5.0–5.8×` Faster Than FP16 on TU116:** Because GTX 1660 Ti has no hardware Tensor Cores, cuBLAS 12.4 FP16 GEMM runs at `0.48 TFLOPS` vs `2.94 TFLOPS` for FP32 `sgemm`. Training in pure FP32 jumped throughput from `588 → ~1,680 tok/s` with **0 NaNs**.
2. **Custom GPU `SparseInt8AdamW`:** Quantizes the `195.7M` sparse embedding table moments to `int8` `m` + unsigned `uint8` `sqrt(v)` with FP32 per-row scales and `int32` per-row step counters (`0.44 GiB` vs `2.19 GiB` naive FP32 AdamW), with a custom dtype-preserving `load_state_dict()`.
3. **Exact Closed-Form 2×2 Sinkhorn mHC:** Replaces 20 Sinkhorn iterations per sublayer (1,920 loops/forward) with the exact analytical fixed point $p = \sigma\!\left(\tfrac{1}{2}(M_{00}+M_{11}-M_{01}-M_{10})\right)$.
4. **Triton + CUDA-Graphed `FastInferenceEngine`:** Pre-fused SwiGLU `w13`, reusable `@torch.compile` Triton micro-kernels, deterministic top-k tie-break buffers, and single CUDA Graph decode capture.

<p align="center">
  <img src="assets/06_gradient_lr_and_indexer_kl.png" alt="Optimization Stability Across Updates" width="100%"/>
</p>

<p align="center">
  <img src="assets/07_throughput_and_inference_speed.png" alt="Training Throughput and FastInferenceEngine Speed" width="100%"/>
</p>

---

## Reproduce & Run Locally

### 1. Environment Setup (Python 3.12 + PyTorch CUDA 12.4)
```bash
git clone https://github.com/DodoBird-debian/smollm-v2-300a30m.git
cd smollm-v2-300a30m
uv sync --python 3.12
.venv/bin/pytest -v
```

### 2. Download the `450M` Checkpoint (`v0.3-450m`) & Run Inference
```bash
# Download 1.20 GB standalone FP32 weights + verify SHA256
./scripts/download_checkpoint.sh --weights

# Generate text at 100–119 tok/s (CUDA Graph, ~1.68 GiB VRAM)
.venv/bin/python scripts/sample.py \
  --checkpoint runs/smollm2_300m/smollm2_300m_450m_weights_fp32.pt \
  --tokenizer tokenizer/tokenizer.json \
  --prompt "Vaccines protect the human body against infectious diseases by" \
  --new-tokens 64 --temperature 0.65 --top-k 40
```

### 3. Reproduce Dataset & Resume Training From Exact `step 13,734` (`450M → 1B`)
```bash
# Step A: Copy frozen tokenizer & pack the exact deterministic FineWeb-Edu seed=1337 1B dataset
mkdir -p data/fineweb_edu_16k
cp tokenizer/tokenizer.json data/fineweb_edu_16k/tokenizer.json
.venv/bin/python scripts/prepare_data.py --train-tokens 150000000 --val-tokens 2000000
.venv/bin/python scripts/extend_data_1b.py --target-tokens 1000000000

# Step B: Download & verify the full 2.50 GB resumable checkpoint (weights + optimizers + RNG + cursor)
./scripts/download_checkpoint.sh --full

# Step C: Resume training seamlessly to 1B tokens (25M milestones) and pause anytime
./scripts/resume_train.sh
./scripts/pause_train.sh
```

---

## Separate 50M Dense Comparison (`0 → 100M` Tokens)

To benchmark **`SmolLM-v2-300A30M`** against an ordinary dense Transformer under identical data, depth (`40L`), width (`d=256`), and hardware (`GTX 1660 Ti` FP32), this repository also includes a **completely independent, conventional 50M dense Llama-3 baseline** in [`llama3_50m_baseline/`](llama3_50m_baseline/) (zero imports from `smollm2`; zero MoE, PLE, Engram, looping, mHC, SWA, or KV compression).

| Model | Total / Active Non-Emb Params | Val @ `50M` tok | Val @ `100M` tok (`16K / 32K`) | Prefill (`960`) / TG | Checkpoint Release |
|---|---:|---:|---:|---:|---|
| **SmolLM-v2-300A30M (Main)** | `299.2M` / **`27.6M`** | **`4.5043` (`90.41`)** | **`4.1118` (`61.05`)** / — | `4,368` / **`104.1 tok/s`** *(CUDA Graph)* | [`v0.3-450m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/v0.3-450m) |
| **Separate 50M Dense 40L** | `50.35M` / `42.0M` | `4.7673` (`117.60`) | `4.2924` (`73.14`) / `4.2819` (`72.38`) | **`13,648`** / `38.9 tok/s` *(Eager)* | [`baseline-50m-100m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/baseline-50m-100m) |

<p align="center">
  <img src="assets/09_dense_50m_vs_smollm2_100m.png" alt="Separate 50M Dense 40L Comparison vs SmolLM-v2-300A30M" width="100%"/>
</p>

- **Full comparison & replication guide:** [docs/DENSE_50M_COMPARISON.md](docs/DENSE_50M_COMPARISON.md) | [llama3_50m_baseline/README.md](llama3_50m_baseline/README.md)
- **Download the `100M` comparison checkpoint:** `./llama3_50m_baseline/download_checkpoint.sh --weights` (`192 MB`) or `--full` (`577 MB`)
- **100-question evaluation @ `100M`:** [docs/EVAL_DENSE_50M_100M_100Q.md](docs/EVAL_DENSE_50M_100M_100Q.md) | [docs/results_dense_50m_100m.json](docs/results_dense_50m_100m.json)

---

## Reports, Evaluations & Artifacts

- [Engineering & Scaling Improvements Report (`v1 → v2`, `50M → 450M`)](docs/IMPROVEMENTS_REPORT.md)
- [Separate 50M Dense Comparison (`Llama-3 40L` vs. `SmolLM-v2-300A30M`, `0 → 100M`)](docs/DENSE_50M_COMPARISON.md)
- **100-Question Head-to-Head Comparisons:**
  - [`300M` vs. `450M`](docs/EVAL_450M_VS_300M_100Q.md)
  - [`200M` vs. `375M`](docs/EVAL_375M_VS_200M_100Q.md)
  - [`188.6M` vs. `232.5M`](docs/EVAL_233M_VS_188M_100Q.md)
  - [`188.6M` Baseline](docs/EVAL_188M_100Q.md) | [50M Dense @ `100M`](docs/EVAL_DENSE_50M_100M_100Q.md)
- **Machine-readable JSON results:** [188M](docs/results_188m.json) | [200M](docs/results_200m.json) | [233M](docs/results_233m.json) | [300M](docs/results_300m.json) | [375M](docs/results_375m.json) | [450M](docs/results_450m.json) | [50M Dense @ 100M](docs/results_dense_50m_100m.json)
- Frozen `16,384` English BPE tokenizer: [tokenizer/tokenizer.json](tokenizer/tokenizer.json)
- Frozen model configs: [configs/smollm2_300m.json](configs/smollm2_300m.json) | [llama3_50m_baseline/config_50m.json](llama3_50m_baseline/config_50m.json)
- Pretrained checkpoints & training logs: [Release `v0.3-450m` (Latest)](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/v0.3-450m) | [Release `v0.2-233m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/v0.2-233m) | [Release `baseline-50m-100m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/baseline-50m-100m)

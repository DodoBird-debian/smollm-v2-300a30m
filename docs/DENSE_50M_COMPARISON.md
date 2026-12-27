# Separate 50M Dense Comparison (`Llama-3 40L` vs. `SmolLM-v2-300A30M`, `0 → 100M` Tokens)

> **Purpose:** This is a **completely independent, conventional 50M dense decoder-only Transformer baseline** trained on the exact same `0 → 100M` FineWeb-Edu token stream and evaluated on the exact same held-out `val.bin` split and 100-prompt suite as `SmolLM-v2-300A30M`.
>
> It lives self-contained under [`llama3_50m_baseline/`](../llama3_50m_baseline/) with **zero imports from `smollm2`** and **zero experimental components** (no MoE, no PLE, no Engram, no looping, no mHC, no SWA, no KV compression, and no sparse attention). Only the `100M` checkpoint is archived and published for clean comparison & replication.

<p align="center">
  <img src="../assets/09_dense_50m_vs_smollm2_100m.png" alt="50M Dense 40L vs SmolLM-v2-300A30M (0 to 100M Tokens)" width="100%"/>
</p>

---

## 1. Architecture & Exact Parameter Breakdown

Both models share the exact same **40-layer depth**, **`dim = 256`**, **`4` heads (`head_dim = 64`)**, **`16,384` BPE vocabulary**, and **FineWeb-Edu token order** (`seed=1337`, strict `<bos> doc <eos>` framing):

| Component | Separate 50M Dense 40L Baseline | SmolLM-v2-300A30M (Main Model) |
|---|---:|---:|
| **Architecture Type** | Conventional dense Llama-3 decoder-only | DeepSeek V4.1 Flash CED + Engram + PLE + Looped (`R=2`) |
| **Layers (Effective Depth)** | `40` (`40`) | `40` (`48` via `R=2` on L21–24, L29–32) |
| **Attention** | Full causal MHA every layer + standard KV cache | SWA-128 + CSA2 shared compressed Global KV + Sparse Indexer |
| **FFN** | Dense SwiGLU (`256 → 1024 → 256`) every layer | `16` routed SwiGLU (`w=176`, top-2) + `1` shared (`w=128`) |
| **External Memory Tables** | None | `100.86M` Engram (L1, L14) + `98.41M` Unigram PLE (26L) |
| **Token Embeddings + Head** | `8,388,608` (untied `tok_embeddings` + `lm_head`) | `4,194,304` (tied) |
| **Non-Embedding Params (Total)** | `41,963,776` (`40 × 1,049,088 + 256`) | `294,977,386` |
| **Active Non-Emb Params / Token** | **`41,963,776` (`100%` dense)** | **`27,579,288` (`9.3%` active)** |
| **Total Parameters** | **`50,352,384`** (`50.35M`) | **`299,171,690`** (`299.17M`) |

Per-layer dense breakdown (`40` identical `TransformerBlock`s):
- Attention (`wq, wk, wv, wo`: `4 × 256 × 256`): `262,144` / layer → `10,485,760`
- Dense SwiGLU FFN (`w_gate, w_up, w_down`: `3 × 256 × 1024`): `786,432` / layer → `31,457,280`
- Pre-RMSNorm (`attn_norm + ffn_norm`: `2 × 256`): `512` / layer → `20,480` (+ final `norm`: `256`)
- Untied `tok_embeddings` + `lm_head`: `2 × 16,384 × 256` = `8,388,608`
- **Exact total:** **`50,352,384`**

---

## 2. Held-Out Validation Loss Curve (`0 → 100M` Tokens, Exact Same `val.bin`)

Both runs trained in pure FP32 on a single **NVIDIA GTX 1660 Ti (6 GiB)** with identical `32,768` tokens/update (`32 × 1024`), `lr = 3e-4` cosine schedule, `weight_decay = 0.1`, `grad_clip = 1.0`, and strict `<eos>` target masking:

| Tokens | Step | 50M Dense 40L Val NLL (PPL) | SmolLM-v2-300A30M Val NLL (PPL) | SmolLM-v2 Advantage (`50M − 300M`) |
|---:|---:|---:|---:|---:|
| `10.0M` | `306` | `6.0753` (`435.00`) | `6.0654` (`430.69`) | `+0.0099 nats` (`+4.31 PPL`) |
| `20.1M` | `612` | `5.4474` (`232.15`) | `5.2528` (`191.10`) | `+0.1946 nats` (`+41.05 PPL`) |
| `30.1M` | `918` | `5.1220` (`167.67`) | `4.8731` (`130.72`) | `+0.2489 nats` (`+36.95 PPL`) |
| `40.1M` | `1,224` | `4.9157` (`136.41`) | `4.6538` (`104.99`) | `+0.2619 nats` (`+31.42 PPL`) |
| **`50.0M`** | **`1,526`** | **`4.7673` (`117.60`)** | **`4.5043` (`90.41`)** | **`+0.2630 nats` (`+27.19 PPL`)** |
| `60.0M` | `1,832` | `4.6612` (`105.77`) | `4.3999` (`81.44`) | `+0.2613 nats` (`+24.33 PPL`) |
| `70.1M` | `2,138` | `4.5346` (`93.18`) | `4.2978` (`73.54`) | `+0.2368 nats` (`+19.64 PPL`) |
| `80.1M` | `2,444` | `4.4394` (`84.72`) | `4.2258` (`68.43`) | `+0.2136 nats` (`+16.29 PPL`) |
| `90.1M` | `2,750` | `4.3614` (`78.37`) | `4.1616` (`64.17`) | `+0.1998 nats` (`+14.20 PPL`) |
| **`100.0M`** | **`3,052`** | **`4.2924` (`73.14`)** | **`4.1118` (`61.05`)** | **`+0.1806 nats` (`+12.09 PPL`)** |

**Key takeaway:**
- At exact **`100,000,000` tokens**, the `50M` dense baseline reaches **16K val `4.2924` (`PPL 73.14`)** and **32K held-out val `4.2819` (`PPL 72.38`)**.
- **`SmolLM-v2-300A30M` reaches that exact same validation loss (`4.2978 / PPL 73.54`) 30M tokens earlier (at `70M` tokens)** — roughly **`1.43×` better sample efficiency** while using **34% fewer active non-embedding parameters per token** (`27.6M` vs. `42.0M`).
- Conversely, the dense baseline trains **`3.6×` faster in wall-clock time** on GTX 1660 Ti (`6,010–6,495 tok/s` with `--compile` + `fused=True` AdamW vs. `~1,680 tok/s` for SmolLM-v2, reaching `100M` in **`5.23` compute hours**).

---

## 3. Inference Benchmark & Systems Profile (`@ 100M` Snapshot, GTX 1660 Ti FP32)

| Metric | Separate 50M Dense 40L (`@ 100M`, Eager PyTorch) | SmolLM-v2-300A30M (`FastInferenceEngine`, CUDA Graphs) |
|---|---:|---:|
| **32K Held-Out Val (`100M` ckpt)** | `4.2819` (`PPL 72.38`) | `4.1118` (`PPL 61.05`, 16K val @ 100M) |
| **Prefill `128` tok** | **`4,774.7 tok/s`** (`26.81 ms`) | `697.4 tok/s` (`183.55 ms`) |
| **Prefill `512` tok** | **`13,800.3 tok/s`** (`37.10 ms`) | `2,778.5 tok/s` (`184.27 ms`) |
| **Prefill `960` tok** | **`13,647.5 tok/s`** (`70.34 ms`) | `4,367.7 tok/s` (`219.80 ms`) |
| **Token Gen (`TG`, `128` tok median)** | `38.9 tok/s` (`25.70 ms/tok`) | **`104.1 tok/s`** (`9.60 ms/tok`) |
| **KV-Cache Parity (`prefill / decode`)** | `1.24e-5` / `1.14e-5` | `1.34e-5` / `1.81e-5` |
| **Peak Inference VRAM** | **`0.439 GiB`** | `1.660 GiB` |
| **Training Speed (`mb=2`, FP32, `compile`)** | **`6,010–6,495 tok/s`** (`~3.36 GiB` total VRAM) | `~1,680 tok/s` (`~5.0 GiB` total VRAM) |

*Note on Decode (`TG`) Speed:* `llama3_50m_baseline/inference.py` intentionally stays simple eager PyTorch (no CUDA Graphs) across 40 narrow `dim=256` layers, so single-token decode is Python kernel-launch overhead bound (`~25.7 ms/tok`), whereas dense prefill saturates FP32 compute at `~13.8k tok/s`.

---

## 4. Published `100M` Checkpoint & Exact Replication

Only the **`100M` checkpoint** (`step 3,052`, exact `100,000,000` tokens) is published in GitHub Release [`baseline-50m-100m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/baseline-50m-100m):
- `llama3_50m_100m_weights_fp32.pt` (`192.2 MB`): standalone FP32 weights + config for instant inference
- `llama3_50m_100m_full_resumable.pt` (`576.7 MB`): full resumable snapshot (weights + AdamW moments + RNG + exact `cursor = 100,000,000`)
- `llama3_50m_metrics_100m.jsonl` (`0.6 MB`): step-by-step training & validation logs (`steps 1..3,052`)
- `SHA256SUMS.txt`: cryptographic checksums for all files

### Quickstart: Download & Run Inference (No Dataset Required)
```bash
# 1. Verify architecture, exact 50,352,384 param count, KV-cache parity, and pause/resume
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest llama3_50m_baseline/test_baseline.py -v

# 2. Download the 192 MB FP32 weights & verify SHA256
./llama3_50m_baseline/download_checkpoint.sh --weights

# 3. Generate text with standard KV caching
.venv/bin/python -m llama3_50m_baseline.inference \
  --checkpoint llama3_50m_baseline/runs/llama3_50m_300m/llama3_50m_100m_weights_fp32.pt \
  --tokenizer tokenizer/tokenizer.json \
  --prompt "Photosynthesis is the biological process by which plants" \
  --new-tokens 64 --temperature 0.65 --top-k 40
```

### Reproduce From Scratch (`0 → 100M` Tokens) or Resume Beyond `100M`
```bash
# Step A: Prepare the exact FineWeb-Edu seed=1337 shards using the frozen tokenizer
mkdir -p data/fineweb_edu_16k
cp tokenizer/tokenizer.json data/fineweb_edu_16k/tokenizer.json
.venv/bin/python scripts/prepare_data.py --train-tokens 150000000 --val-tokens 2000000

# Step B (Option 1): Train from scratch to exact 100M tokens (~4.6 hrs on GTX 1660 Ti with --compile)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m llama3_50m_baseline.train \
  --config llama3_50m_baseline/config_50m.json \
  --data data/fineweb_edu_16k \
  --run llama3_50m_baseline/runs/llama3_50m_repro \
  --tokens 100000000 --lr-horizon-tokens 300000000 \
  --snapshot-every 50000000 --eval-every 5000000 --save-every-steps 50 \
  --microbatch 2 --sequences-per-update 32 --sequence 1024 --lr 3e-4 --precision fp32 --compile

# Step B (Option 2): Download full 577 MB resumable 100M checkpoint & evaluate the exact 100 prompts
./llama3_50m_baseline/download_checkpoint.sh --full
.venv/bin/python -m llama3_50m_baseline.eval_100q \
  --checkpoint llama3_50m_baseline/runs/llama3_50m_300m/snapshot-100000000.pt \
  --out-dir llama3_50m_baseline/runs/llama3_50m_300m/eval_100m --new-tokens 48
```

### Committed Evaluation Artifacts
- Full 100-question evaluation @ `100M` tokens: [docs/EVAL_DENSE_50M_100M_100Q.md](EVAL_DENSE_50M_100M_100Q.md)
- Machine-readable `100M` JSON results: [docs/results_dense_50m_100m.json](results_dense_50m_100m.json)
- Frozen model configuration: [llama3_50m_baseline/config_50m.json](../llama3_50m_baseline/config_50m.json)

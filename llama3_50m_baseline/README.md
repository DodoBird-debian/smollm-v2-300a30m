# Separate 50M Dense 40-Layer Comparison Baseline (`llama3_50m_baseline`)

Completely self-contained, conventional, dense decoder-only Transformer baseline (Llama-3 style) built strictly for apples-to-apples comparison against **`SmolLM-v2-300A30M`** on the exact same FineWeb-Edu token stream and validation split (`0 → 100M` tokens).

See the full comparison report & loss curve in [`docs/DENSE_50M_COMPARISON.md`](../docs/DENSE_50M_COMPARISON.md) and the published `100M` checkpoint in [Release `baseline-50m-100m`](https://github.com/DodoBird-debian/smollm-v2-300a30m/releases/tag/baseline-50m-100m).

## Architecture (Intentionally Conventional — Zero Experimental Components)
- **Type:** Standard dense decoder-only Transformer (Llama-3 style)
- **Layers:** Exactly **40** Transformer layers (`1×` execution, no looping)
- **Attention:** Ordinary full multi-head causal self-attention in every layer (`4` heads × `64` head_dim = `256`), RoPE (`theta = 500,000`), standard contiguous KV cache during autoregressive inference
- **FFN:** Dense SwiGLU (`256 → 1024 → 256`, `bias=False`) in every layer
- **Norms & Residuals:** Pre-RMSNorm (`eps=1e-5`) + standard single-stream residual connections
- **Embeddings:** Untied `tok_embeddings` (`16,384 × 256`) + `lm_head` (`16,384 × 256`, `bias=False`)
- **Exact Parameters:** **`50,352,384`** (`50.35M`, `100%` active every token; `41,963,776` non-embedding)
- **Frozen Config:** [`config_50m.json`](config_50m.json)

## Verified `100M` Comparison Snapshot (`step 3,052`, `100,000,000` tokens)
- **16K Periodic Val / 32K Held-Out Val:** `4.2924` (`PPL 73.14`) / **`4.2819` (`PPL 72.38`)** *(vs. SmolLM-v2 `4.1118` / `PPL 61.05` @ `100M`)*
- **Prefill (`128 / 512 / 960`):** `4,774.7` / `13,800.3` / `13,647.5 tok/s` (GTX 1660 Ti, FP32)
- **Token Gen (`TG`, eager PyTorch):** `38.9 tok/s` (`25.7 ms/tok`), KV parity `1.14e-5`, Peak VRAM `0.439 GiB`
- **Training Speed (GTX 1660 Ti, FP32):** `~4,900 tok/s` eager → **`6,010–6,495 tok/s`** with `--compile` + `fused=True` AdamW (`~3.36 GiB` total VRAM)

## Documented Reused Generic Assets
- **Zero code imported from `smollm2`.**
- Reads the FineWeb-Edu binary shards (`data/fineweb_edu_16k/train.bin`, `val.bin`, `manifest.json`) and frozen `16,384` BPE tokenizer (`tokenizer/tokenizer.json`) read-only via standard `numpy.memmap` and HuggingFace `tokenizers.Tokenizer` ([`data.py`](data.py)) so both models see the exact same token stream and validation split.

## Reproduce & Run
```bash
# 1. Verify architecture, exact 50,352,384 param count, causality, KV-cache parity, and pause/resume
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest llama3_50m_baseline/test_baseline.py -v

# 2. Download the published 100M checkpoint (192 MB weights or 577 MB full resumable)
./llama3_50m_baseline/download_checkpoint.sh --weights
# ./llama3_50m_baseline/download_checkpoint.sh --full

# 3. Generate text with standard KV caching
.venv/bin/python -m llama3_50m_baseline.inference \
  --checkpoint llama3_50m_baseline/runs/llama3_50m_300m/llama3_50m_100m_weights_fp32.pt \
  --tokenizer tokenizer/tokenizer.json

# 4. Re-train from scratch to 100M tokens (pure FP32 + torch.compile + fused AdamW)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m llama3_50m_baseline.train \
  --config llama3_50m_baseline/config_50m.json \
  --data data/fineweb_edu_16k \
  --run llama3_50m_baseline/runs/llama3_50m_repro \
  --tokens 100000000 --lr-horizon-tokens 300000000 \
  --snapshot-every 50000000 --eval-every 5000000 --save-every-steps 50 \
  --microbatch 2 --sequences-per-update 32 --sequence 1024 --lr 3e-4 --precision fp32 --compile

# 5. Pause cleanly anytime & evaluate 32K val + 100 prompts + prefill/TG speed
touch llama3_50m_baseline/runs/llama3_50m_repro/PAUSE
.venv/bin/python -m llama3_50m_baseline.eval_100q \
  --checkpoint llama3_50m_baseline/runs/llama3_50m_300m/snapshot-100000000.pt \
  --out-dir llama3_50m_baseline/runs/llama3_50m_300m/eval_100m --new-tokens 48
```

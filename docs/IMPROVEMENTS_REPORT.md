# SmolLM v2 (`300M / 27.6M Active`) — Engineering & Scaling Improvements Report

**Status:** Live pretraining on a single **NVIDIA GTX 1660 Ti (6 GiB)** — currently past **188.7M / 1B tokens** (`step 5,760+`, pure FP32, `~1,680–1,700 tok/s`, **0 NaNs**, **0 skipped steps**).

This report documents every architectural, numerical, systems, and scaling improvement achieved moving from **SmolLM v1 (`150M`)** to **SmolLM v2 (`299.2M / 27.6M Active`)** and across pretraining milestones **`50M → 100M → 150M → 175M → 188.6M`**.

---

## 1. SmolLM v1 (`150M`) → SmolLM v2 (`299.2M / 27.6M Active`) Leap

| Dimension | SmolLM v1 (Previous Try) | SmolLM v2 (`smollm-v2-300a30m`) | Improvement |
|---|---|---|---|
| **Total Parameters** | `150M` | **`299,171,690` (`299.2M`)** | **1.99× capacity** inside the same 6 GiB GPU |
| **Active Non-Emb Params / Tok** | Dense / MoE baseline | **`27,579,288` (`27.6M`)** | **10.8× parameter sparsity** |
| **Effective Depth** | 40 layers (1×) | **40 unique → 48 effective layers** (`R=2` Looped Decoder) | `+20%` compute depth, **`0` extra Global KV bytes** |
| **Memory Subsystems** | Engram only (`+0.113 nats`) | **100.9M Engram (`+0.463–0.516 nats`) + 98.4M Gemma-4 PLE (`+1.758–1.849 nats`)** | **4.2×–4.6× stronger Engram** + massive per-layer unigram memory |
| **Training Corpus & Vocab** | 60% Eng / 40% Python, 32k | **100% English FineWeb-Edu (1B fresh tokens), 16,384 BPE (500 MB random sample)** | Cleaner English density + 2× tighter embedding footprint |
| **Held-Out Val NLL / PPL** | `4.0716 / 58.65` @ `129.6M` (final) | **`4.0647 / 58.25` @ `110M`** → **`3.7791 / 43.77` @ `188.6M`** | **Beat v1's 130M final score at 110M**; now **`-0.293 nats` (`-14.9 PPL`)** ahead |
| **Training Speed (GTX 1660 Ti)** | `1,152 tok/s` | **`~1,685 tok/s` (Pure FP32, 100% in-VRAM)** | **1.46× faster** with 2× parameters & 48 effective layers |
| **MoE Health (`640` Experts)** | Weak routed signal (`0.38×` RMS) | **`640 / 640` active (`0` starved), `2.28×` Routed/Shared RMS, `1.32×` median load** | **6.0× stronger routed specialization**, zero collapse |
| **Inference Engine** | Eager PyTorch | **Triton micro-kernels + fused `w13` + single CUDA Graph (`119.0 tok/s` decode, `5,270 tok/s` prefill, `1.65 GiB` VRAM)** | Production-grade single-stream speed at **`1.62e-5` FP32 parity** |

---

## 2. Scaling & Mechanism Progression (`50M → 188.6M` Tokens)

### Held-Out Validation Trajectory & Causal Ablations

| Checkpoint | Step | Val NLL (nats) | Val PPL | Engram Δ NLL | Unigram PLE Δ NLL | Loop (`R=2`) Δ NLL | Starved Experts |
|---|---:|---:|---:|---:|---:|---:|---:|
| **50M Pilot** (32K eval) | `1,526` | `4.5084` | `90.77` | `+0.5106` | `+1.6102` | `+0.0225` | `0 / 640` |
| **100M Milestone** (16K eval) | `3,052` | `4.1118` | `61.05` | `+0.5160` | `+1.7259` | — | `0 / 640` |
| **150M Milestone** (16K eval) | `4,578` | `3.8893` | `48.88` | `+0.4768` | `+1.7938` | — | `0 / 640` |
| **175M Milestone** (16K eval) | `5,341` | `3.8243` | `45.80` | `+0.4739` | **`+1.8494`** | — | `0 / 640` |
| **188.6M Paused Check** (32K eval) | `5,755` | **`3.7791`** | **`43.77`** | **`+0.4629`** | **`+1.7577`** | **`+0.0425`** | **`0 / 640`** |

### Key Empirical Findings
1. **Looped Decoder (`R=2`) Benefit Nearly Doubled With Scale:** On identical 32K held-out tokens, disabling the second pass (`R=2 → R=1`) jumped from **`+0.0225 nats`** at `50M` to **`+0.0425 nats`** at `188.6M` (`PPL 43.77 → 45.68`). Pass 2 actively re-indexes **79.5% (L21)** and **71.0% (L29)** of tokens to fresh Global KV blocks over Layer 20's frozen cache, paying off *more* as representations mature.
2. **Unigram PLE Grows Monotonically Every Milestone:** Held-out PLE ablation climbed steadily from `+1.610 → +1.726 → +1.794 → +1.849 nats` (a **`-82.8%` to `-84.3%` PPL reduction**), reaching **`99.67%` row coverage** and **`1,457` median updates/row** by `175M`.
3. **Engram N-gram Memory Saturates Cleanly & Deepens Conv1D Filtering:** Both Layer 1 and Layer 14 tables reached **`100.0%` coverage** (`1,017` / `1,015` median updates/row @ `175M`), while the zero-initialized pre-normed causal depthwise `Conv1D (k=4)` steadily grew in RMS (`0.0042 → 0.0058 → 0.0075` at L1; `0.0028 → 0.0036 → 0.0046` at L14), consistently saving **`~0.46–0.52 nats`** (`-37% to -40%` PPL).
4. **Power-Law Fit Keeps Beating Earlier Projections:**
   - Fitted at `70M`: $L(D) = 3.15 + 8.81 \cdot D^{-0.48}$ (predicted `PPL ~62` @ 100M, `~52` @ 150M)
   - Fitted at `114M`: $L(D) = 3.12 + 8.79 \cdot D^{-0.47}$ (predicted `PPL ~51.4` @ 150M, `~40.8` @ 300M)
   - Fitted at `186M` (37 val points): **$L(D) = 2.89 + 8.57 \cdot D^{-0.43}$** — actual `150M` (`48.88`) beat the `114M` forecast by `2.5 PPL`, shifting projections down to **PPL `~38.2` @ 300M**, **PPL `~33.0` @ 500M**, and **PPL `~28.3` @ 1B**.

---

## 3. Systems & Numerical Engineering Breakthroughs

### A. Pure FP32 Beats FP16 by `5.0–5.8×` on GTX 1660 Ti (TU116)
- Unlike RTX 2060+, the **GTX 1660 Ti (TU116 / `sm_75`) lacks hardware Tensor Cores**. Benchmarking cuBLAS 12.4 revealed `volta_fp16_s884gemm` runs at only **`0.48 TFLOPS`**, while native FP32 `sgemm` delivers **`2.82–2.94 TFLOPS`**.
- Switching the default training loop to **Pure FP32** boosted end-to-end throughput from `588 tok/s` (FP16 AMP) to **`~1,685–1,700 tok/s`**, while completely eliminating FP16 gradient underflow/NaNs (**0 NaNs, 0 skipped steps across 5,760+ updates**).

### B. 100% In-VRAM 300M Training Inside 6 GiB (`SparseInt8AdamW`)
- Naive FP32 AdamW on 300M parameters requires **`6.86 GiB`** (instant OOM on 6 GiB).
- Our pure-PyTorch GPU `SparseInt8AdamW` stores the `195.7M` sparse table optimizer states as signed **`int8` `m`** + unsigned **`uint8` `sqrt(v)`** with **FP32 per-row scales** (preventing FP16 `v = E[g^2]` underflow-to-zero explosions) and **per-row `int32` step counters** (accurate Adam bias correction for rare n-gram rows), shrinking sparse optimizer VRAM from `2.19 GiB → 0.44 GiB`.
- Fixed PyTorch's base `Optimizer.load_state_dict()` upcasting `int8`/`uint8` state tensors to `float32` on resume (`+1.12 GiB` OOM bug at 50M), keeping live resumed VRAM flat at **`4.94–5.04 GiB / 6.00 GiB`** (`4.54 GiB` PyTorch peak).

### C. Architecture & Training Stability Fixes
- **Exact Analytical 2×2 Sinkhorn mHC:** Replaced 20 sequential Sinkhorn iterations (1,920 loops/forward across 48 effective layers) with the exact closed form $p = \sigma\!\left(\tfrac{1}{2}(M_{00}+M_{11}-M_{01}-M_{10})\right)$, cutting kernel overhead and activation memory to zero.
- **Full-Rank `wo: Linear(256, 256)`:** Replaced low-rank `wo_a (256→128) + wo_b (128→256)` — identical `65,536` params, double the rank, half the GEMM launches.
- **Pre-Normed Zero-Init Engram Conv1D + Depth-Aware `stream_scale`:** Moved `conv_norm` *before* zero-initialized `causal_dwconv1d` (eliminating the `500×` step-1 `1/sqrt(eps)` RMSNorm gradient spike) and initialized `stream_scale = 0.005` (Layer 1) / `0.1` (Layer 14) with unit `v_norm` so both layers inject cleanly in the target residual scale range.
- **Capped Aux-Loss-Free MoE Balancing:** `router.weight` init `std=0.005` + balance step cap `0.01` (decaying to `0.001` once `max/mean <= 1.5`), sustaining **`0 / 640` starved experts** continuously from `25M` through `188.6M+`.
- **O(T×W) Unfolded SWA + Strict `<eos>` Document Isolation:** Replaced dense `[B, 4, T, T]` attention with unfolded `W=128` sliding windows + 64-block sparse global gathers, with hard document-ID boundaries across SWA, ratio-2/ratio-1 Global KV pairs, Engram hashing, and Engram Conv1D.
- **Zero-Overlap 1B Data Continuation & Any-Time Pause/Resume:** Extended `train.bin` from `150M → 1B` tokens (`2.00 GB`) with verified doc #0 stream match (`0.000%` overlap), added `--milestone-every 25000000`, atomic `latest.pt` saves every 15 steps, and instant clean pause/resume via `./scripts/pause_train.sh` (`PAUSE` sentinel / `SIGTERM` / `SIGINT`), verified live at `step 5,755 → 5,756`.

### D. FastInferenceEngine (Triton + Single CUDA Graph)
- Pre-fused SwiGLU `w13`, reusable `@torch.compile` Triton micro-kernels, pre-allocated GPU decode buffers, ascending `-1e-7 * arange` ReLU top-k tie-breakers, and full-step single CUDA Graph capture.
- Verified at `188.6M`: **`max_prefill_diff = 1.14e-5`**, **`max_decode_diff = 1.62e-5`**, **`5,270 tok/s` prefill (`len=960`)**, **`119.0 tok/s` decode (`8.40 ms/tok`)**, **`114.3 tok/s` real-world average across 100 prompts (`57.5s` total)**, **`1.65 GiB` peak VRAM**.

---

## 4. Honest 100-Question Evaluation Snapshot (`188.6M`) & Roadmap to `1B`
Full transcript in [EVAL_188M_100Q.md](EVAL_188M_100Q.md):
- **Already strong at `0.19B` tokens:** Clean grammar, encyclopedic/scientific register, markdown/table formatting, exact subword/acronym completions (`Domain` → `Name System (DNS)... DNSSEC`), core world associations (`Earth revolves around the Sun` → `of its gravity`, `Amazon Rainforest` → `large-scale biodiversity... WWF`, `Pacific Ocean` → `nearly two-thirds of its surface`), and **zero train-set memorization** (seen `train.bin` and unseen `val.bin` behave identically).
- **What `188M → 1B` unlocks:** Crystallizing sharp entity facts (`capital of France`, `speed of light`), basic arithmetic/symbolic formulas, and deeper multi-hop reasoning as held-out PPL descends from `43.8` toward our projected `~28` at `1B` tokens.

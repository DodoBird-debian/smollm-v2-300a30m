# SmolLM v2 (`300M / 27.6M Active`) — Engineering & Scaling Improvements Report

**Checkpoint Status:** Cleanly paused at **`step 7,097`** (**`232,536,640` tokens = `232.54M / 1B`**, **`38.58` compute hours**) on a single **NVIDIA GTX 1660 Ti (6 GiB)** — pure FP32, `~1,665–1,700 tok/s`, **0 NaNs**, **0 skipped steps**, **`0 / 640` starved experts**.

---

## 1. SmolLM v1 (`150M`) → SmolLM v2 (`299.2M / 27.6M Active`) Leap

| Dimension | SmolLM v1 (Previous Try) | SmolLM v2 (`smollm-v2-300a30m`) | Improvement |
|---|---|---|---|
| **Total Parameters** | `150M` | **`299,171,690` (`299.2M`)** | **1.99× capacity** inside the same 6 GiB GPU |
| **Active Non-Emb Params / Tok** | Dense / MoE baseline | **`27,579,288` (`27.6M`)** | **10.8× parameter sparsity** |
| **Effective Depth** | 40 layers (1×) | **40 unique → 48 effective layers** (`R=2` Looped Decoder) | `+20%` compute depth, **`0` extra Global KV bytes** |
| **Memory Subsystems** | Engram only (`+0.113 nats`) | **100.9M Engram (`+0.439–0.516 nats`) + 98.4M Gemma-4 PLE (`+1.689–1.849 nats`)** | **3.9×–4.6× stronger Engram** + massive per-layer unigram memory |
| **Held-Out Val NLL / PPL** | `4.0716 / 58.65` @ `129.6M` (final) | **`4.0647 / 58.25` @ `110M`** → **`3.6656 / 39.08` @ `232.5M` (32K val)** | **Beat v1's 130M final score at 110M**; now **`-0.406 nats` (`-19.6 PPL`)** ahead |
| **Training Speed (GTX 1660 Ti)** | `1,152 tok/s` | **`~1,665–1,695 tok/s` (Pure FP32, 100% in-VRAM)** | **1.46× faster** with 2× parameters & 48 effective layers |
| **MoE Health (`640` Experts)** | Weak routed signal (`0.38×` RMS) | **`640 / 640` active (`0` starved), `2.28×` Routed/Shared RMS, `1.32×` median load** | **6.0× stronger routed specialization**, zero collapse |
| **Inference Engine** | Eager PyTorch | **Triton micro-kernels + fused `w13` + single CUDA Graph (`104–119 tok/s` decode, `4,368–5,270 tok/s` prefill, `1.66 GiB` VRAM)** | Production-grade speed at **`1.81e-5` FP32 parity** |

---

## 2. Scaling & Mechanism Progression (`50M → 232.5M` Tokens)

| Checkpoint | Step | Val NLL (nats) | Val PPL | Engram Δ NLL | Unigram PLE Δ NLL | Loop (`R=2`) Δ NLL | Starved Experts |
|---|---:|---:|---:|---:|---:|---:|---:|
| **50M Pilot** (32K val) | `1,526` | `4.5084` | `90.77` | `+0.5106` | `+1.6102` | `+0.0225` | `0 / 640` |
| **100M Milestone** (16K val) | `3,052` | `4.1118` | `61.05` | `+0.5160` | `+1.7259` | — | `0 / 640` |
| **150M Milestone** (16K val) | `4,578` | `3.8893` | `48.88` | `+0.4768` | `+1.7938` | — | `0 / 640` |
| **175M Milestone** (16K val) | `5,341` | `3.8243` | `45.80` | `+0.4739` | `+1.8494` | — | `0 / 640` |
| **188.6M Audit** (32K val) | `5,755` | `3.7791` | `43.77` | `+0.4629` | `+1.7577` | `+0.0425` | `0 / 640` |
| **200M Milestone** (16K val) | `6,104` | `3.7592` | `42.91` | `+0.4459` | `+1.8027` | — | `0 / 640` |
| **225M Milestone** (16K val) | `6,867` | `3.6832` | `39.77` | `+0.4278` | `+1.6908` | — | `0 / 640` |
| **232.5M Paused** (32K val) | **`7,097`** | **`3.6656`** | **`39.08`** | **`+0.4388`** | **`+1.6890`** | **`+0.0448`** | **`0 / 640`** |

### Key Empirical Findings Through `232.5M`
1. **Looped Decoder (`R=2`) Benefit Doubled With Scale:** On identical 32K held-out validation tokens, the looping gain climbed monotonically **`+0.0225` (@ 50M) → `+0.0425` (@ 188.6M) → `+0.0448 nats` (@ 232.5M)** (`PPL 39.08 → 40.87` when looping is turned off).
2. **Power-Law Asymptote Dropped 5 Consecutive Reports:**
   - `70M`: $3.15 + 8.81 D^{-0.48}$ → `114M`: $3.12 + 8.79 D^{-0.47}$ → `186M`: $2.89 + 8.57 D^{-0.43}$ → `200M`: $2.85 + 8.53 D^{-0.42}$ → `215M`: $2.81 + 8.51 D^{-0.41}$ → **`232.5M` (46 val points): $L(D) = 2.77 + 8.46 \cdot D^{-0.40}$**
   - Updated projections: **PPL `~37.0` @ 300M**, **PPL `~31.6` @ 500M**, **PPL `~26.7` @ 1B**.
3. **Engram Conv1D & Sparse Table Depth:** At `225M`, Engram tables are `100.0%` saturated (`1,308` / `1,305` median updates/row) and pre-normed depthwise `Conv1D (k=4)` RMS has **more than doubled** since 50M (`0.0042 → 0.0085` at L1; `0.0028 → 0.0050` at L14); Unigram PLE stands at `99.67%` coverage (`1,873` median updates/row).
4. **Qualitative Progress on Identical 100 Prompts (`188.6M → 232.5M`):**
   - See full side-by-side comparison in [EVAL_233M_VS_188M_100Q.md](EVAL_233M_VS_188M_100Q.md).
   - Clear leaps on biomedical/scientific/commonsense grounding (`Q60` vaccines → *immune system + human antibodies to fight infections and viruses*; `Q91` ice cube on hot day → *melting*; `Q95` hand washing → *protect from harmful toxins + hand sanitizer*; `Q63` plate tectonics → *Earth's crust + rocky surface*; `Q58` heart → *lungs*), while sharp world-fact lookup (`capital of France`, `speed of light`), exact arithmetic, and concise Q&A still await the remaining `233M → 1B` pretraining budget.

---

## 3. Systems & Numerical Breakthroughs (GTX 1660 Ti 6 GiB)
- **Pure FP32 Beats FP16 by `5.0–5.8×` on TU116:** GTX 1660 Ti lacks hardware Tensor Cores (`0.48 TFLOPS` FP16 vs `2.94 TFLOPS` FP32 `sgemm`). Pure FP32 boosted speed from `588 → ~1,680 tok/s` with **0 NaNs** across `7,097` updates.
- **100% In-VRAM `SparseInt8AdamW`:** Signed `int8` `m` + unsigned `uint8` `sqrt(v)` + FP32 per-row scales + `int32` per-row step counts + dtype-preserving `load_state_dict()` shrinks sparse optimizer VRAM from `2.19 GiB → 0.44 GiB` (`~5.0 GiB / 6.0 GiB` live, zero CPU offload).
- **Exact Analytical 2×2 Sinkhorn mHC + Full-Rank `wo` + Pre-Normed Zero-Init Conv1D + Capped Aux-Loss-Free MoE Balancing + Strict `<eos>` Isolation + Any-Time Pause/Resume.**

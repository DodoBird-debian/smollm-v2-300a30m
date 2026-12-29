# SmolLM v2 (`300M / 27.6M Active`) — Engineering & Scaling Improvements Report

**Checkpoint Status:** Cleanly paused at **`step 13,734`** (**exact `450,000,000` tokens = `45.0%` of `1B`**, **`80.34` compute hours**) on a single **NVIDIA GTX 1660 Ti (6 GiB)** — pure FP32, `~1,650–1,718 tok/s` (desktop idle), **0 NaNs**, **0 skipped steps**, **`0 / 640` starved experts**.

---

## 1. SmolLM v1 (`150M`) → SmolLM v2 (`299.2M / 27.6M Active`) Leap

| Dimension | SmolLM v1 (Previous Try) | SmolLM v2 (`smollm-v2-300a30m`) | Improvement |
|---|---|---|---|
| **Total Parameters** | `150M` | **`299,171,690` (`299.2M`)** | **1.99× capacity** inside the same 6 GiB GPU |
| **Active Non-Emb Params / Tok** | Dense / MoE baseline | **`27,579,288` (`27.6M`)** | **10.8× parameter sparsity** |
| **Effective Depth** | 40 layers (1×) | **40 unique → 48 effective layers** (`R=2` Looped Decoder) | `+20%` compute depth, **`0` extra Global KV bytes** |
| **Memory Subsystems** | Engram only (`+0.113 nats`) | **100.9M Engram (`+0.439 nats`) + 98.4M Gemma-4 PLE (`+1.514 nats`)** | **3.9× stronger Engram** + massive per-layer unigram memory |
| **Held-Out Val NLL / PPL** | `4.0716 / 58.65` @ `129.6M` (final) | **`4.0647 / 58.25` @ `110M`** → **`3.4233 / 30.67` @ `450M`** | **Beat v1's 130M final score at 110M**; now **`-0.648 nats` (`-28.0 PPL`)** ahead |
| **Training Speed (GTX 1660 Ti)** | `1,152 tok/s` | **`~1,665–1,718 tok/s` (Pure FP32, 100% in-VRAM)** | **1.46× faster** with 2× parameters & 48 effective layers |
| **MoE Health (`640` Experts)** | Weak routed signal (`0.38×` RMS) | **`640 / 640` active (`0` starved), `1.54×` median load** | **Zero collapse across `13,734` steps** |
| **Inference Engine** | Eager PyTorch | **Triton micro-kernels + fused `w13` + single CUDA Graph (`100–119 tok/s` decode, `4,192–5,270 tok/s` prefill, `1.68 GiB` VRAM)** | Production-grade speed at **`2.10e-5` FP32 parity** |

---

## 2. Scaling & Mechanism Progression (`50M → 450M` Tokens)

| Checkpoint | Step | Val NLL (nats) | Val PPL | Engram Δ NLL | Unigram PLE Δ NLL | Loop (`R=2`) Δ NLL | Starved Experts |
|---|---:|---:|---:|---:|---:|---:|---:|
| **50M Pilot** (32K val) | `1,526` | `4.5084` | `90.77` | `+0.5106` | `+1.6102` | `+0.0225` | `0 / 640` |
| **100M Milestone** (16K val) | `3,052` | `4.1118` | `61.05` | `+0.5160` | `+1.7259` | — | `0 / 640` |
| **150M Milestone** (16K val) | `4,578` | `3.8893` | `48.88` | `+0.4768` | `+1.7938` | — | `0 / 640` |
| **188.6M Audit** (32K val) | `5,755` | `3.7791` | `43.77` | `+0.4629` | `+1.7577` | `+0.0425` | `0 / 640` |
| **200M Milestone** (32K val) | `6,104` | `3.7552` | `42.74` | `+0.4635` | `+1.7945` | `+0.0439` | `0 / 640` |
| **232.5M Release** (32K val) | `7,097` | `3.6656` | `39.08` | `+0.4388` | `+1.6890` | `+0.0448` | `0 / 640` |
| **250M Milestone** (16K val) | `7,630` | `3.6418` | `38.16` | — | — | — | `0 / 640` |
| **275M Milestone** (16K val) | `8,393` | `3.5929` | `36.34` | — | — | — | `0 / 640` |
| **300M Milestone** (32K val) | `9,156` | `3.5620` | `35.23` | `+0.4326` | `+1.6021` | `+0.0509` | `0 / 640` |
| **325M Milestone** (16K val) | `9,919` | `3.5448` | `34.63` | — | — | — | `0 / 640` |
| **350M Milestone** (16K val) | `10,682` | `3.5088` | `33.41` | — | — | — | `0 / 640` |
| **375M Milestone** (32K val) | `11,445` | `3.4753` | `32.31` | `+0.4610` | `+1.5230` | `+0.0561` | `0 / 640` |
| **400M Milestone** (16K val) | `12,208` | `3.4678` | `32.07` | — | — | — | `0 / 640` |
| **425M Milestone** (16K val) | `12,971` | `3.4497` | `31.49` | — | — | — | `0 / 640` |
| **450M Release** (32K / 16K val) | **`13,734`** | **`3.4234` / `3.4233`** | **`30.67`** | **`+0.4394`** | **`+1.5136`** | **`+0.0647`** | **`0 / 640`** |

### Key Empirical Findings Through `450M`
1. **Looped Decoder (`R=2`) Benefit Nearly Tripled With Scale:** On identical 32K held-out validation tokens, the looping gain climbed monotonically across every single checkpoint: **`+0.0225` (@ `50M`) → `+0.0439` (@ `200M`) → `+0.0509` (@ `300M`) → `+0.0561` (@ `375M`) → `+0.0647 nats` (`+2.05 PPL`) @ `450M`**. On Pass 2, **`87.0%` (L21)** and **`87.4%` (L29)** of tokens dynamically re-index to different Global KV blocks.
2. **Engram N-gram Grew Again From `300M → 450M`:** Engram Δ NLL rose from `+0.4326` (`300M`) to **`+0.4394 nats` (`+16.93 PPL`)** at `450M`, with **`100.0%` row coverage** (`2,618` / `2,612` median updates/row) and steadily growing `Conv1D (k=4)` RMS (`0.0042 → 0.0085 → 0.0108` at L1; `0.0028 → 0.0050 → 0.0060` at L14).
3. **Combined Synergy (`14.7×` Perplexity Reduction):** Disabling Loop + Engram + PLE simultaneously leaves the pure backbone at `6.1131` (`PPL 451.72` @ `450M`, improved from `6.3046 / PPL 547.07` @ `300M`), while enabling all three cuts perplexity **`14.7×`** down to **`30.67`**.
4. **Power-Law Asymptote Dropped to `2.55`:** Fitted across all 90 held-out validation checkpoints (`5M → 450M`), $L(D) = 2.55 + 8.28 \cdot D^{-0.37}$ — projecting **`3.400` (`PPL 30.0`) @ `500M`** and **`3.209` (`PPL 24.8`) @ `1B`**.
5. **Independent 50M Dense 40L Comparison (`0 → 100M`):** On the exact same token stream and `val.bin`, `SmolLM-v2-300A30M` hits `4.1118` (`PPL 61.05`) at `100M` vs. `4.2924` (`PPL 73.14`) for a conventional 40L dense Llama-3 baseline with `52%` more active non-embedding params (`42.0M` vs. `27.6M`) — reaching the dense baseline's `100M` loss **`30M` tokens earlier (`@ 70M`)**. See [DENSE_50M_COMPARISON.md](DENSE_50M_COMPARISON.md).
6. **100-Prompt Head-to-Head Evaluations:**
   - [EVAL_450M_VS_300M_100Q.md](EVAL_450M_VS_300M_100Q.md) (`300M` vs. `450M`)
   - [EVAL_375M_VS_200M_100Q.md](EVAL_375M_VS_200M_100Q.md) (`200M` vs. `375M`)
   - [EVAL_233M_VS_188M_100Q.md](EVAL_233M_VS_188M_100Q.md) (`188.6M` vs. `232.5M`)

---

## 3. Systems & Numerical Breakthroughs (GTX 1660 Ti 6 GiB)
- **Pure FP32 Beats FP16 by `5.0–5.8×` on TU116:** GTX 1660 Ti lacks hardware Tensor Cores (`0.48 TFLOPS` FP16 vs `2.94 TFLOPS` FP32 `sgemm`). Pure FP32 boosted speed from `588 → ~1,680 tok/s` with **0 NaNs** across `13,734` updates.
- **100% In-VRAM `SparseInt8AdamW`:** Signed `int8` `m` + unsigned `uint8` `sqrt(v)` + FP32 per-row scales + `int32` per-row step counts + dtype-preserving `load_state_dict()` shrinks sparse optimizer VRAM from `2.19 GiB → 0.44 GiB` (`~5.0 GiB / 6.0 GiB` live, zero CPU offload).
- **Exact Analytical 2×2 Sinkhorn mHC + Full-Rank `wo` + Pre-Normed Zero-Init Conv1D + Capped Aux-Loss-Free MoE Balancing + Strict `<eos>` Isolation + Any-Time Pause/Resume.**

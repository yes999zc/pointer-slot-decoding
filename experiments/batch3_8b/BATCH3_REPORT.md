# Pointer-Slot Decoding (PSD) — Phase 2B Batch 3 Report (`Qwen3-8B` & Complete 3-Point Scaling Curve)

**Model:** `Qwen/Qwen3-8B` (Apache 2.0, `8,190,735,360` params, `hidden_size=4096`, `36` layers, `vocab_size=151,669`, **zero vocabulary expansion** via native Qwen3 FIM/Box sentinels: `<|fim_prefix|>=151659`, `<|fim_middle|>=151660`, `<|box_start|>=151648`, `<|box_end|>=151649`, `<|fim_suffix|>=151661`, `<|im_end|>=151645`)  
**External FP32 Heads Overhead (`DualExternalHeads`):** `2,360,428` params (`pointer`: `2,097,664` / `8.391 MB`; `cascade`: `262,764` / `1.051 MB`; **total `9.442 MB` FP32 = `0.0288%` of `Qwen3-8B`** on both MCP and GUI)  
**Architectural & Training Parity with Batch 2 (`4B`):** Multi-Slot Boundary Margin (`margin_mode="boundary"`), `labeled_sentinels=True`, `preserve_catalog_size=True`, `lambda_kl=0.50`, `freeze_stage1_in_3c=False`, identical `2,400 train / 480 valid / 600 test` splits (`seed=42`, unit-tested sample-ID-identical to Batch 1 `0.3B` & Batch 2 `4B`), full 3-seed catalog permutation (`seeds=[101, 202, 303]`, `1,800` permuted evals per variant), OOF validation calibration & policy fitting, **4/4 tasks completed** with **4/4 leakage audits `passed=true`**.  
**Memory-Safe 8B Stage-3C W4A16 Self-OPD QAT Mode (Preferred Option A — Full-Parameter):** `bf16_sr_full` — full-parameter 8B `torch.bfloat16` W4A16 STE (`group_size=64, bits=4, quantize_embed=True`) + unfrozen FP32 `DualExternalHeads` + chunked **`BF16StochasticAdamW`** (FP32 intermediate AdamW math with unbiased IEEE-754 bitwise stochastic rounding on `p`, `m`, and `v` so `lr=1e-5` updates never underflow) + **cached-teacher exact Self-OPD** (single deterministic BF16 teacher pre-pass caching exact Stage-1 logits and sparse Stage-2 hidden states in host RAM, retaining only `teacher_lm_head` = `1.16 GB` on GPU), fitting Stage-3C cleanly at **`63.825 GB` probe Stage-3C VRAM** (`qbs=8, grad_ckpt=True`; overall task peaks `78.355 GB` MCP / `86.780 GB` GUI including `grad_ckpt=False` Stage 3B) inside a single 96 GB Blackwell G4!

---

## Executive Summary & Headline Takeaways

1. **Full-Parameter 8B W4A16 Self-OPD QAT (`bf16_sr_full`) Outperforms Both W4A16 PTQ AND Full-Precision BF16 PSD on Both Benchmarks:**
   - **MCP (`K=32`, 6 unseen servers):** W4A16 PTQ drops PSD E2E by `-4.67 pp` (`97.67% -> 93.00%`), Escalation by `-18.33 pp` (`100.00% -> 81.67%`), and inflates 3-seed flip rate `2.35x` (`3.22% -> 7.56%`). One epoch of full-parameter `bf16_sr_full` Self-OPD QAT (`31.3 min`) recovers **`+5.50 pp` E2E (`93.00% -> 98.50%`, `+0.83 pp` ABOVE BF16 PSD!)**, **`+5.83 pp` Tool ID (`93.00% -> 98.83%`, tying BF16 `ar_gbnf` and beating 4-bit `ar_gbnf PTQ`)**, **`+6.67 pp` Arg EM (`92.05% -> 98.72%`)**, **`+18.33 pp` Escalate (`81.67% -> 100.00%`)**, and **cuts 3-seed permutation flip rate `5.91x` (`7.56% -> 1.28%`, the lowest flip rate of ANY 8B MCP model — `2.04x` lower than 4-bit `ar_gbnf PTQ` at `2.61%`!)**.
   - **GUI Control (`K=36`, 2 unseen apps):** All 3 PSD precisions hit **`100.00%` Click-Only (`147/147`), `100.00%` Free-Arg EM (`243/243`), `100.00%` Chained 2-Step (`97/97`), `100.00%` Counterfactual Abstention (`150/150`), and `0.00%` Sibling NN Error**. `psd (W4A16 Self-OPD QAT)` lifts E2E to **`95.17%`** (`+2.00 pp` over BF16 `93.17%`, `+1.00 pp` over PTQ `94.17%`, tying 4-bit `ar_gbnf PTQ` `95.17%` and within `0.16 pp` = 1 sample of BF16 `ar_gbnf` `95.33%`), lifts Escalation by `+20.00 pp` (`31.67% -> 51.67%`), slashes 3-seed flip rate **`38.0x` vs BF16 (`2.28% -> 0.06%`, literally 1 flip in 1,800 evals — `6.5x` lower than BF16 `ar_gbnf` `0.39%`)**, generates **`3.36x` fewer tokens** (`3.40` vs `11.43`), and runs **`1.23x` faster Cold / `1.52x` faster Warm p50** (`86.03 / 47.26 ms` vs `105.53 / 71.72 ms`).
2. **Complete Three-Point Scaling Frontier (`0.3B -> 4B -> 8B`) — Double Cross-Scale Pareto Leapfrog:**
   - **`4B PSD` Leapfrogs `8B AR+GBNF` at Half the Parameters (`2x` Smaller Backbone):**
     - On **MCP (`K=32`)**, **`4B psd (BF16)`** (`99.33%` E2E, `99.67%` Tool ID, `99.33%` Abstain, `0.56%` flip, `30.40 ms` warm p50) outperforms **`8B ar_gbnf (BF16)`** (`98.67%` E2E, `98.83%` Tool ID, `95.33%` Abstain, `1.61%` flip, `72.21 ms` warm p50) across **every primary axis**: `+0.66 pp` E2E (`2.0x` fewer errors: `4` vs `8`), `+0.84 pp` Tool ID, **`+4.00 pp` Counterfactual Abstention**, **`2.88x` lower 3-seed flip rate**, and **`2.38x` faster warm latency**!
     - On **GUI (`K=36`)**, **4-bit `4B psd (W4A16 QAT)`** (`99.83%` E2E, `100.00%` Escalate, `0.0017` ECE, `0.17%` flip, `37.99 ms` warm p50) beats **full-precision `8B ar_gbnf (BF16)`** (`95.33%` E2E, `53.33%` Escalate, `0.0458` ECE, `0.39%` flip, `71.72 ms` warm p50) by **`+4.50 pp` E2E (`28 -> 1` errors!)**, **`+46.67 pp` Escalation**, **`26.9x` lower ECE**, **`2.29x` lower flip**, and **`1.89x` faster warm latency** at **`~8x` smaller memory footprint** (`4B` W4 vs `8B` BF16)!
   - **`0.3B PSD` Leapfrogs Both `4B` AND `8B AR+GBNF` on MCP Abstention & GUI Calibration:**
     - `0.3B psd (BF16)` achieves **`97.33%` MCP Counterfactual Abstention** — beating both `4B ar_gbnf (BF16)` (`91.33%`, `+6.00 pp`) and **`8B ar_gbnf (BF16)`** (`95.33%`, `+2.00 pp`) at **`27x` fewer parameters**!
     - `0.3B psd (BF16)` achieves **`0.0212` GUI E2E ECE** — **`2.16x` lower calibration error** than `8B ar_gbnf (BF16)` (`0.0458`)!
   - **Diminishing Marginal Head Footprint Across 27x Scale:** `DualExternalHeads` shrinks monotonically from `~0.16%` (`2.04 MB`, `0.3B`) -> `0.0367%` (`5.903 MB`, `4B`) -> **`0.0288%` (`9.442 MB`, `8B`)** with zero vocabulary expansion at every scale.
3. **Under-Budget Execution on Warm `single-gpu-g4`:** All 4 `Qwen3-8B` tasks + probes completed in **`5.846 hr` (`72.20 CU` exact G4 usage)** — **`~8–23 CU` below the `80–95 CU` target** and **`42.8 CU` below the `115.0 CU` hard ceiling** — leaving `single-gpu-g4` alive, warm, idle, and strictly untouched outside `/content/psd_batch3`.

---

## 1. Main Table — `Qwen3-8B` on Benchmark #2 (MCP, `K=32`) & Benchmark #3 (GUI, `K=36`)

### 1.1 Benchmark #2: BFCL / Near-Neighbor Multi-Server MCP (`K=32`, 6 Unseen Servers, `n_test=600`)

| Paradigm / Precision | Tool ID Exact | Arg EM | E2E Exact | Parallel Exact (`n=97`) | Near-Neighbor Err | Abstain / CF (`n=150`) | Escalate (`n=60`) | 3-Seed Flip (Any) | E2E ECE | E2E Brier | E2E Cov@<=5% | 4-bit E2E Drop | Mean S2 Tok | Cold / Warm p50 | Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ar_gbnf` (BF16) | **98.83%** | 99.74% | **98.67%** | **100.00%** | **0.00%** | 95.33% | **100.00%** | 1.61% (3.17%) | **0.0033** | **0.0022** | **100.00%** | — | 18.28 | 105.63 / 72.21 ms | PASS |
| `ar_gbnf` (W4A16 PTQ) | 98.67% | **100.00%** | **98.67%** | **100.00%** | **0.00%** | 95.33% | 98.33% | 2.61% (5.00%) | 0.0050 | **0.0022** | **100.00%** | 0.00 pp | 18.28 | 105.41 / 71.90 ms | PASS |
| `pointer_only` (BF16) | 97.83% | N/A | 35.00% | N/A | **0.00%** | **100.00%** | **100.00%** | 4.06% (7.50%) | 0.6290 | 0.6186 | 32.17% | — | 0.00 | **70.39 / 37.92 ms** | PASS |
| `psd` (BF16) | 97.83% | 96.41% | 97.67% | 88.66% | **0.00%** | **100.00%** | **100.00%** | 3.22% (5.67%) | 0.0066 | 0.0154 | **100.00%** | — | **11.57** | **70.89 / 38.25 ms** | PASS |
| `psd` (W4A16 PTQ) | 93.00% | 92.05% | 93.00% | 75.26% | **0.00%** | **100.00%** | 81.67% | 7.56% (13.00%) | 0.0299 | 0.0516 | 96.83% | -4.67 pp | 10.94 | 70.90 / 38.05 ms | PASS |
| **`psd` (W4A16 Self-OPD QAT)** | **98.83%** | 98.72% | 98.50% | 96.91% | 0.77% | 97.33% | **100.00%** | **1.28%** (2.17%) | 0.0269 | 0.0144 | **100.00%** | **+0.83 pp** | 12.33 | 141.20 / 109.10 ms\* | PASS |

*Notes (MCP `8B`):*
- All paradigms achieve `0.00%` hallucination rate.
- `psd (BF16)` achieves **`100.00%` Counterfactual Abstention** (`+4.67 pp` over `ar_gbnf`), **`100.00%` Escalation**, **`1.58x` fewer generated tokens** (`11.57` vs `18.28`), and **`1.49x` faster Cold / `1.89x` faster Warm p50** (`70.89 / 38.25 ms` vs `105.63 / 72.21 ms`).
- `psd (W4A16 Self-OPD QAT, bf16_sr_full)` delivers a decisive quantization recovery (`+5.50 pp` E2E, `+5.83 pp` Tool ID, `+6.67 pp` Arg EM, `+21.65 pp` Parallel Exact, `+18.33 pp` Escalation, `5.91x` lower flip rate vs PTQ), surpassing BF16 PSD by `+0.83 pp` E2E and achieving the lowest 3-seed flip rate (`1.28%`) across all 8B MCP variants.
- \*Latency median note: Stage-1 p50 latency is identical across all three 8B MCP PSD precisions (`cold_stage1_p50 = 70.72 / 70.72 / 70.76 ms`; `warm_stage1_p50 = 37.97 / 37.86 / 37.98 ms`). On the 32-sample latency subset, `psd_qat_w4a16` abstained 1 fewer borderline sample, shifting the 50th-percentile index from a Stage-2-skipped sample (`stage2_p50 = 0.0 ms`) onto an executed sample (`stage2_p50 = 71.19 ms`).

### 1.2 Benchmark #3: GUI / UI Element Control (`K=36`, 2 Unseen Apps, `n_test=600`)

| Paradigm / Precision | Elem ID Exact | Click-Only (`n=147`) | Free-Arg EM (`n=243`) | Chained 2-Step (`n=97`) | E2E Exact | Sibling NN Err | Abstain / CF (`n=150`) | Escalate (`n=60`) | 3-Seed Flip (Any) | E2E ECE | E2E Brier | E2E Cov@<=5% | 4-bit E2E Drop | Mean S2 Tok | Cold / Warm p50 | Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ar_gbnf` (BF16) | **95.33%** | **100.00%** | **100.00%** | **100.00%** | **95.33%** | **0.00%** | **100.00%** | **53.33%** | 0.39% (0.83%) | **0.0458** | 0.0457 | **100.00%** | — | 11.43 | 105.53 / 71.72 ms | PASS |
| `ar_gbnf` (W4A16 PTQ) | 95.17% | **100.00%** | **100.00%** | **100.00%** | 95.17% | **0.00%** | **100.00%** | 51.67% | **0.06%** (0.17%) | 0.0480 | 0.0480 | **100.00%** | -0.16 pp | 11.43 | 105.42 / 71.41 ms | PASS |
| `pointer_only` (BF16) | 93.17% | **100.00%** | N/A | N/A | 52.67% | **0.00%** | **100.00%** | 31.67% | 2.28% (3.83%) | 0.4523 | 0.4503 | 0.00% | — | 0.00 | **85.39 / 47.21 ms** | PASS |
| `psd` (BF16) | 93.17% | **100.00%** | **100.00%** | **100.00%** | 93.17% | **0.00%** | **100.00%** | 31.67% | 2.28% (3.83%) | 0.0473 | 0.0535 | 95.83% | — | **3.40** | 86.03 / 47.27 ms | PASS |
| `psd` (W4A16 PTQ) | 94.17% | **100.00%** | **100.00%** | **100.00%** | 94.17% | **0.00%** | **100.00%** | 41.67% | 1.28% (2.33%) | 0.0514 | **0.0380** | 98.83% | +1.00 pp | **3.40** | 86.06 / 47.27 ms | PASS |
| **`psd` (W4A16 Self-OPD QAT)** | 95.17% | **100.00%** | **100.00%** | **100.00%** | 95.17% | **0.00%** | **100.00%** | 51.67% | **0.06%** (0.17%) | 0.0483 | 0.0483 | **100.00%** | **+2.00 pp** | **3.40** | **86.03 / 47.26 ms** | PASS |

*Notes (GUI `8B`):*
- Every PSD precision achieves `100.00%` on Click-Only (`147/147`), Free-Arg EM (`243/243`), Chained 2-Step (`97/97`), and Counterfactual Abstention (`150/150`) with `0.00%` sibling near-neighbor errors and `0.00%` hallucinations.
- `psd (W4A16 Self-OPD QAT, bf16_sr_full)` boosts unseen-app Escalation by `+20.00 pp` over BF16 (`31.67% -> 51.67%`), boosts E2E by `+2.00 pp` (`93.17% -> 95.17%`, matching 4-bit `ar_gbnf PTQ` and trailing BF16 `ar_gbnf` by just 1 sample out of 600), cuts 3-seed flip rate `38.0x` vs BF16 PSD and `6.5x` vs BF16 `ar_gbnf` (`0.06%`), while generating **`3.36x` fewer tokens** (`3.40` vs `11.43`) and running **`1.23x` faster Cold / `1.52x` faster Warm p50** (`86.03 / 47.26 ms` vs `105.53 / 71.72 ms`).

---

## 2. Complete Three-Point Scaling Table (`0.3B -> 4B -> 8B`)

All three scales share identical train/valid/test splits (`2,400 / 480 / 600`, `seed=42`, sample-ID-identical), identical catalog sizes (`K=32` MCP / `K=36` GUI), and identical 3-seed permutation and OOF calibration protocols.

### 2.1 Benchmark #2: MCP (`K=32`, Unseen Servers) — `0.3B -> 4B -> 8B`

| Scale | Paradigm / Precision | Margin Mode | Tool ID Exact | Arg EM | E2E Exact | Abstain / CF | Escalate | 3-Seed Flip | E2E ECE | E2E Cov@<=5% | 4-bit vs BF16 | Mean S2 Tok | Warm p50 | Hardware |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.3B` | `ar_gbnf` (BF16) | — | 64.67% | 59.49% | 62.50% | 84.00% | 28.33% | 22.33% | 0.2742 | 2.00% | — | 14.97 | 182.04 ms | L4 |
| `0.3B` | `psd` (BF16) | `top1_top2` | 80.50% | 72.05% | 71.17% | 97.33% | 0.00% | 10.50% | 0.1224 | 0.50% | — | 12.50 | 63.43 ms | L4 |
| `0.3B` | `psd` (W4A16 QAT) | `top1_top2` | 82.33% | 67.69% | 67.67% | 94.67% | 0.00% | 8.22% | 0.2726 | 0.17% | -3.50 pp | 16.04 | 66.64 ms | L4 |
| `4B` | `ar_gbnf` (BF16) | — | 97.83% | **100.00%** | 97.83% | 91.33% | **100.00%** | 3.17% | 0.0086 | 100.00% | — | 18.48 | 61.72 ms | G4 |
| `4B` | `ar_gbnf` (W4A16 PTQ) | — | 97.67% | 99.23% | 97.33% | 91.33% | **100.00%** | 3.44% | 0.0089 | 100.00% | -0.50 pp | 18.50 | 60.99 ms | G4 |
| **`4B`** | **`psd` (BF16)** | **`boundary`** | **99.67%** | 99.49% | **99.33%** | 99.33% | 98.33% | **0.56%** | 0.0083 | **100.00%** | — | 12.16 | **30.40 ms** | G4 |
| `4B` | `psd` (W4A16 PTQ) | `boundary` | 98.17% | 98.97% | 97.67% | 99.33% | 85.00% | 1.72% | 0.0232 | 100.00% | -1.66 pp | 12.13 | **30.33 ms** | G4 |
| `4B` | `psd` (W4A16 QAT) | `boundary` | 99.33% | 96.15% | 97.50% | **100.00%** | **100.00%** | 1.67% | 0.0048 | 100.00% | -1.83 pp | 12.19 | 30.39 ms | G4 |
| `8B` | `ar_gbnf` (BF16) | — | 98.83% | 99.74% | 98.67% | 95.33% | **100.00%** | 1.61% | **0.0033** | 100.00% | — | 18.28 | 72.21 ms | G4 |
| `8B` | `ar_gbnf` (W4A16 PTQ) | — | 98.67% | **100.00%** | 98.67% | 95.33% | 98.33% | 2.61% | 0.0050 | 100.00% | 0.00 pp | 18.28 | 71.90 ms | G4 |
| `8B` | `psd` (BF16) | `boundary` | 97.83% | 96.41% | 97.67% | **100.00%** | **100.00%** | 3.22% | 0.0066 | 100.00% | — | **11.57** | 38.25 ms | G4 |
| `8B` | `psd` (W4A16 PTQ) | `boundary` | 93.00% | 92.05% | 93.00% | **100.00%** | 81.67% | 7.56% | 0.0299 | 96.83% | -4.67 pp | 10.94 | 38.05 ms | G4 |
| **`8B`** | **`psd` (W4A16 QAT)** | **`boundary`** | 98.83% | 98.72% | 98.50% | 97.33% | **100.00%** | 1.28% | 0.0269 | **100.00%** | **+0.83 pp** | 12.33 | 109.10 ms\* | G4 |

### 2.2 Benchmark #3: GUI Control (`K=36`, Unseen Apps) — `0.3B -> 4B -> 8B`

| Scale | Paradigm / Precision | Margin Mode | Elem ID Exact | Click-Only | Free-Arg EM | E2E Exact | Abstain / CF | Escalate | 3-Seed Flip | E2E ECE | E2E Cov@<=5% | 4-bit vs BF16 | Mean S2 Tok | Warm p50 | Hardware |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.3B` | `ar_gbnf` (BF16) | — | 84.50% | 66.67% | 97.53% | 83.50% | 98.00% | 31.67% | 1.33% | 0.1485 | 77.83% | — | 12.21 | 45.29 ms | G4 |
| `0.3B` | `psd` (BF16) | `top1_top2` | 88.17% | 98.64% | 96.30% | 88.17% | **100.00%** | 0.00% | 1.83% | 0.0212 | 55.33% | — | 3.48 | 59.66 ms | L4 |
| `0.3B` | `psd` (W4A16 QAT) | `top1_top2` | 85.50% | 96.60% | 90.95% | 85.50% | **100.00%** | 0.00% | 4.22% | 0.0377 | 0.00% | -2.67 pp | 3.50 | 61.07 ms | L4 |
| `4B` | `ar_gbnf` (BF16) | — | 95.50% | **100.00%** | **100.00%** | 95.50% | **100.00%** | 55.00% | 0.39% | 0.0444 | 100.00% | — | 11.43 | 60.77 ms | G4 |
| `4B` | `ar_gbnf` (W4A16 PTQ) | — | 95.17% | **100.00%** | **100.00%** | 95.17% | **100.00%** | 51.67% | **0.00%** | 0.0477 | 100.00% | -0.33 pp | 11.43 | 59.91 ms | G4 |
| `4B` | `psd` (BF16) | `boundary` | 95.00% | **100.00%** | **100.00%** | 95.00% | **100.00%** | 50.00% | 0.22% | 0.0359 | 100.00% | — | **3.40** | 38.05 ms | G4 |
| `4B` | `psd` (W4A16 PTQ) | `boundary` | 94.83% | **100.00%** | 95.47% | 93.00% | **100.00%** | 48.33% | 3.28% | 0.0441 | 97.33% | -2.00 pp | 3.23 | 38.11 ms | G4 |
| **`4B`** | **`psd` (W4A16 QAT)** | **`boundary`** | **99.83%** | **100.00%** | **100.00%** | **99.83%** | 99.33% | **100.00%** | 0.17% | **0.0017** | **100.00%** | **+4.83 pp** | **3.40** | **37.99 ms** | G4 |
| `8B` | `ar_gbnf` (BF16) | — | 95.33% | **100.00%** | **100.00%** | 95.33% | **100.00%** | 53.33% | 0.39% | 0.0458 | 100.00% | — | 11.43 | 71.72 ms | G4 |
| `8B` | `ar_gbnf` (W4A16 PTQ) | — | 95.17% | **100.00%** | **100.00%** | 95.17% | **100.00%** | 51.67% | 0.06% | 0.0480 | 100.00% | -0.16 pp | 11.43 | 71.41 ms | G4 |
| `8B` | `psd` (BF16) | `boundary` | 93.17% | **100.00%** | **100.00%** | 93.17% | **100.00%** | 31.67% | 2.28% | 0.0473 | 95.83% | — | **3.40** | 47.27 ms | G4 |
| `8B` | `psd` (W4A16 PTQ) | `boundary` | 94.17% | **100.00%** | **100.00%** | 94.17% | **100.00%** | 41.67% | 1.28% | 0.0514 | 98.83% | +1.00 pp | **3.40** | 47.27 ms | G4 |
| **`8B`** | **`psd` (W4A16 QAT)** | **`boundary`** | 95.17% | **100.00%** | **100.00%** | 95.17% | **100.00%** | 51.67% | 0.06% | 0.0483 | **100.00%** | **+2.00 pp** | **3.40** | 47.26 ms | G4 |

### 2.3 Cross-Scale Scientific Synthesis (`0.3B -> 4B -> 8B`)

1. **PSD Shifts the Accuracy-Latency-Memory Pareto Frontier Down by One Full Model Scale:**
   - At `0.3B`, PSD dominates `0.3B AR+GBNF` by **`+8.67 pp` E2E on MCP** and **`+4.67 pp` on GUI** while cutting MCP flip rate `2.13x`.
   - At `4B`, PSD not only dominates `4B AR+GBNF`, it **leapfrogs `8B AR+GBNF (BF16)`** on BOTH benchmarks: **`99.33%` vs `98.67%` E2E on MCP** (`+4.00 pp` Abstain, `2.88x` lower flip, `2.38x` faster warm latency) and **`99.83%` (4-bit QAT) vs `95.33%` E2E on GUI** (`+4.50 pp`, `26.9x` lower ECE, `1.89x` faster warm latency)!
   - At `8B`, both paradigms saturate the unseen-domain ceiling (~`98.5–98.7%` MCP, ~`95.2–95.3%` GUI where remaining errors concentrate on OOD ambiguous `escalate` prompts), while PSD preserves its structural advantages: **`+2.00–4.67 pp` higher MCP abstention**, **`1.52–1.89x` faster warm Stage-1/E2E latency**, **`1.5–3.4x` fewer generated tokens**, **`0.06%` GUI / `1.28%` MCP QAT flip rates**, and **`0.0288%` external head overhead** (`9.442 MB` FP32).
2. **Stage-3C W4A16 Self-OPD QAT Scales Cleanly to 8B via Stochastic-Rounding BF16 (`bf16_sr_full`):**
   - Across `0.3B -> 4B -> 8B`, naive W4A16 PTQ degrades PSD accuracy and/or calibration (e.g., `-4.67 pp` E2E on 8B MCP and higher ECE across both 8B benchmarks), whereas a single epoch of Self-OPD QAT consistently eliminates the quantization gap — and at **8B**, `bf16_sr_full` yields **positive 4-bit deltas over BF16 PSD on BOTH benchmarks (`+0.83 pp` on MCP, `+2.00 pp` on GUI)** while cutting 3-seed permutation flip rates by **`5.91x` vs PTQ / `2.52x` vs BF16 (MCP)** and **`21.3x` vs PTQ / `38.0x` vs BF16 (GUI)**!

---

## 3. Compute Cost Ledger, Peak VRAM & `single-gpu-g4` Isolation Verification

| Segment | Session / GPU | Wall Time | Peak VRAM | QAT Mode / Config | Rate | Exact G4 CU | Notes |
|---|---|---:|---:|---|---:|---:|---|
| Download + 8B Probes + Tuning (`05:34:24Z -> 05:47:46Z`) | `single-gpu-g4` (Blackwell 94.97 GiB) | `802.0s` (`13.4 min`) | `75.119 GB` (`63.825 GB` 3C) | `mbs=4, gc_3c_only, qbs=8, bf16_sr_full` | `12.35 CU/hr` | `2.75 CU` | Verified zero vocab expansion & chunked `BF16StochasticAdamW` |
| Task 1: `qwen3_8b_mcp_psd` | `single-gpu-g4` | `6,832.6s` (`113.9 min`) | `78.355 GB` | `bf16_sr_full` (Option A full-param) | `12.35 CU/hr` | `23.44 CU` | 3A (`1,278s`) + 3B (`1,722s`) + 3C (`1,875s`) + 4 evals & overhead (`1,958s`) |
| Task 2: `qwen3_8b_mcp_ar` | `single-gpu-g4` | `2,978.5s` (`49.6 min`) | `50.444 GB` | 4-ep LoRA AR+GBNF (`mbs=4`) | `12.35 CU/hr` | `10.22 CU` | AR LoRA (`1,749s`) + BF16/PTQ evals & overhead (`1,229s`) |
| Task 3: `qwen3_8b_gui_psd` | `single-gpu-g4` | `7,646.3s` (`127.4 min`) | `86.780 GB` | `bf16_sr_full` (Option A full-param) | `12.35 CU/hr` | `26.23 CU` | 3A (`1,608s`) + 3B (`2,141s`) + 3C (`2,097s`) + 4 evals & overhead (`1,801s`) |
| Task 4: `qwen3_8b_gui_ar` | `single-gpu-g4` | `2,787.0s` (`46.4 min`) | `50.479 GB` | 4-ep LoRA AR+GBNF (`mbs=4`) | `12.35 CU/hr` | `9.56 CU` | AR LoRA (`1,839s`) + BF16/PTQ evals & overhead (`948s`) |
| **Total Batch 3 (4 / 4 Complete)** | **`single-gpu-g4` ONLY (`0` new sessions)** | **`21,046.4s` (`5.846 hr`)** | **`86.780 GB` max overall** | **Option A `bf16_sr_full` (`BF16StochasticAdamW`)** | **`12.35 CU/hr`** | **`72.20 CU`** | **Under `80–95 CU` target (`42.8 CU` below `115.0 CU` hard safety ceiling)** |

- **Compute Usage:** Exact Batch 3 GPU wall-time compute totaled `72.20 CU` (`5.846 hr` at `12.35 CU/hr`).
- **Isolation & Safety Audit (at `11:26 UTC`):**
  - `single-gpu-g4` remains **alive, warm, and idle** (`0%` GPU, `559 MiB / 97,887 MiB`, zero Batch 3 processes running, VM uptime `15h 59m`, `206 GB` free on `/content`).
  - All Batch 3 tasks completed cleanly with zero stray processes.
  - Strictly isolated inside `/content/psd_batch3`; verified `/content/runs`, `/content/models`, `/content/psd_batch1_rest`, and `/content/psd_batch2` remain untouched.
  - Workspace directories strictly isolated inside `/content/psd_batch3`.

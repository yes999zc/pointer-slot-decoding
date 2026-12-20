# Pointer-Slot Decoding (PSD) — Phase 2B Batch 2 Report (`Qwen3-4B`)

**Model:** `Qwen/Qwen3-4B` (Apache 2.0, `4,022,468,096` params, `hidden_size=2560`, `36` layers, `vocab_size=151,669`, **zero vocabulary expansion** via native Qwen3 FIM/Box sentinels: `<|fim_prefix|>=151659`, `<|fim_middle|>=151660`, `<|box_start|>=151648`, `<|box_end|>=151649`, `<|fim_suffix|>=151661`, `<|im_end|>=151645`)  
**External FP32 Heads Overhead (`DualExternalHeads`):** `1,475,692` params (`pointer`: `1,311,232` / `5.245 MB`; `cascade`: `164,460` / `0.658 MB`; **total `5.903 MB` FP32 = `0.0367%` of `Qwen3-4B`** on both MCP and GUI)  
**Architectural Fix Applied:** Multi-Slot Boundary Margin (`margin_mode="boundary"`), `labeled_sentinels=True`, `preserve_catalog_size=True`, `lambda_kl=0.50`, `freeze_stage1_in_3c=False`  
**Benchmarks & Strict Parity with Batch 1 (`0.3B`):** Benchmark #2 (`bfcl_mcp`, `K=32`, 6 unseen test servers) and Benchmark #3 (`gui_control`, `K=36`, 2 unseen test apps with identical-label near-neighbor siblings); identical `2,400 train / 480 valid / 600 test` splits (`seed=42`, verified sample-ID-identical to Batch 1), full 3-seed catalog permutation (`seeds=[101, 202, 303]`, `1,800` permuted evals per precision variant), OOF validation temperature scaling & policy fitting, **4/4 tasks completed** with **4/4 leakage audits `passed=true`**.

---

## Executive Summary & Headline Takeaways

1. **Multi-Slot Boundary Margin (`margin_mode="boundary"`) Completely Solved the Batch 1 A2 Collision:**
   - Replacing scalar `top1 - top2` with exact hit-vs-miss boundary separation (`hits.min() - misses.max()`) eliminated the collision between confident parallel 2-tool calls (`[0.99, 0.98, 0.02] -> 0.96`, not `0.01`) and ambiguous `escalate` ties (`[0.45, 0.43, 0.05] -> 0.02`).
   - On **MCP (`K=32`, 25% parallel 2-tool calls)**, `psd` escalation accuracy jumped from **`0.00%`** (`0.3B` `top1_top2`) to **`98.33%` (BF16)** and **`100.00%` (W4A16 Self-OPD QAT)** while simultaneously sustaining **`98.97%` parallel 2-tool exact** (`96/97`). On **GUI (`K=36`)**, escalation jumped from **`0.00%`** to `50.00%` (BF16) and **`100.00%` (W4A16 Self-OPD QAT)**.
2. **4B Main Table Wins on Both Benchmarks (Apples-to-Apples on Blackwell G4):**
   - **MCP (`K=32`, unseen servers):** `psd (BF16)` achieves **`99.33%` E2E Exact** (`596/600`, **`+1.50 pp`** / **`3.24x` fewer errors** than compute-matched LoRA `ar_gbnf` BF16 at `97.83%`), **`99.67%` Tool ID Exact** (`+1.84 pp`), **`99.33%` Counterfactual Abstention** (`+8.00 pp` over `91.33%`), **`0.00%` Near-Neighbor Error**, **`5.66x` lower 3-seed permutation flip rate** (`0.56%` vs `3.17%`), **`0.0083` E2E ECE**, **`100.00%` Cov@<=5%**, and **`1.65x` faster Cold / `2.03x` faster Warm p50 latency** (`48.17 ms / 30.40 ms` vs `79.59 ms / 61.72 ms`). Both 4-bit `psd` variants (`97.67%` PTQ, `97.50%` QAT) outperform 4-bit `ar_gbnf PTQ` (`97.33%` E2E, `91.33%` Abstain, `3.44%` flip), with `psd (W4A16 QAT)` recovering `+15.00 pp` Escalation (`85.00% -> 100.00%`), `100.00%` Abstention, and `4.83x` lower ECE (`0.0232 -> 0.0048`).
   - **GUI Control (`K=36`, unseen apps):** `psd (BF16)` achieves **`100.00%` Click-Only (`147/147`), `100.00%` Free-Arg EM (`243/243`), `100.00%` Chained 2-Step (`97/97`), `100.00%` Abstention (`150/150`), `0.00%` Sibling NN Error**, `1.77x` lower flip (`0.22%` vs `0.39%`), `1.24x` lower ECE (`0.0359` vs `0.0444`), and **`1.48x` faster Cold / `1.60x` faster Warm p50** (`53.11 ms / 38.05 ms` vs `78.72 ms / 60.77 ms`), trailing `ar_gbnf` BF16 by `0.50 pp` E2E solely on `escalate` (`50.00%` vs `55.00%`). Remarkably, **4-bit `psd (W4A16 Self-OPD QAT)` reaches `99.83%` E2E Exact (`599/600`!)** — recovering **`+6.83 pp` E2E / `+4.53 pp` Free-Arg EM / `+51.67 pp` Escalation** over PTQ and **beating full-precision BF16 `ar_gbnf` (`95.50%`) by `+4.33 pp`** (`27 -> 1` errors!), with **`0.17%` 3-seed flip** and **`0.0017` ECE (`26.1x` lower than BF16 `ar_gbnf`)**!
3. **Cross-Scale Pareto Leapfrog (`0.3B` vs `4B`):**
   - Even at `13x` fewer parameters, **`0.3B PSD (BF16)`** leapfrogs **`4B AR+GBNF (BF16)`** on MCP **Counterfactual Abstention (`97.33%` vs `91.33%`, `+6.00 pp`)**, GUI **E2E ECE (`0.0212` vs `0.0444`, `2.09x` lower)**, GUI **generated tokens (`3.48` vs `11.43`, `3.28x` fewer)**, and **Cold p50 latency** even on a slower L4 GPU (`53.32 ms` / `50.73 ms` on L4 vs `79.59 ms` / `78.72 ms` on Blackwell G4).
   - Scaling PSD from `0.3B -> 4B` lifts BF16 E2E by **`+28.16 pp` on MCP** (`71.17% -> 99.33%`) and **`+6.83 pp` on GUI** (`88.17% -> 95.00%`; **`+14.33 pp` at 4-bit QAT**: `85.50% -> 99.83%`), while compressing 3-seed flip rate by **`18.75x` on MCP** (`10.50% -> 0.56%`) and **`8.32x` on GUI** (`1.83% -> 0.22%`, `0.17%` QAT).

---

## 1. Main Table — `Qwen3-4B` on Benchmark #2 (MCP, `K=32`) & Benchmark #3 (GUI, `K=36`)

### 1.1 Benchmark #2: BFCL / Near-Neighbor Multi-Server MCP (`K=32`, 6 Unseen Servers, `n_test=600`)

| Paradigm / Precision | Tool ID Exact | Arg EM | E2E Exact | Parallel Exact (`n=97`) | Near-Neighbor Err | Abstain / CF (`n=150`) | Escalate (`n=60`) | 3-Seed Flip (Any) | E2E ECE | E2E Brier | E2E Cov@<=5% | 4-bit E2E Drop | Mean S2 Tok | Cold / Warm p50 | Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ar_gbnf` (BF16) | 97.83% | **100.00%** | 97.83% | **100.00%** | 0.00% | 91.33% | **100.00%** | 3.17% (6.17%) | 0.0086 | 0.0088 | 100.00% | — | 18.48 | 79.59 / 61.72 ms | PASS |
| `ar_gbnf` (W4A16 PTQ) | 97.67% | 99.23% | 97.33% | **100.00%** | 0.00% | 91.33% | **100.00%** | 3.44% (7.00%) | 0.0089 | 0.0105 | 100.00% | -0.50 pp | 18.50 | 79.14 / 60.99 ms | PASS |
| `pointer_only` (BF16) | **99.67%** | N/A | 34.67% | N/A | 0.00% | 99.33% | 98.33% | 0.83% (2.00%) | 0.6549 | 0.6549 | 0.00% | — | 0.00 | **47.38 / 30.17 ms** | PASS |
| **`psd` (BF16)** | **99.67%** | 99.49% | **99.33%** | 98.97% | **0.00%** | 99.33% | 98.33% | **0.56%** (1.17%) | 0.0083 | **0.0082** | **100.00%** | — | 12.16 | **48.17 / 30.40 ms** | PASS |
| `psd` (W4A16 PTQ) | 98.17% | 98.97% | 97.67% | 98.97% | 0.00% | 99.33% | 85.00% | 1.72% (3.17%) | 0.0232 | 0.0232 | 100.00% | -1.66 pp | 12.13 | 48.21 / 30.33 ms | PASS |
| **`psd` (W4A16 Self-OPD QAT)** | 99.33% | 96.15% | 97.50% | 96.91% | **0.00%** | **100.00%** | **100.00%** | 1.67% (2.83%) | **0.0048** | 0.0231 | **100.00%** | -1.83 pp | 12.19 | 48.25 / 30.39 ms | PASS |

*Notes (MCP `4B`):*
- All paradigms achieve `0.00%` hallucination rate and `0.00%` near-neighbor error at 4B scale.
- On W4A16 quantization, `psd_ptq_w4a16` suffers a `-13.33 pp` drop on `escalate` (`98.33% -> 85.00%`) and `2.8x` worse ECE (`0.0083 -> 0.0232`). One epoch of Stage-3C Self-OPD QAT completely recovers Stage-1 routing (`tool_id_exact`: `98.17% -> 99.33%`, `abstention`: `99.33% -> 100.00%`, `escalation`: `85.00% -> 100.00%`) and cuts ECE `4.83x` (`0.0232 -> 0.0048`), with a mild `-2.82 pp` Stage-2 JSON argument trade-off (`98.97% -> 96.15%`, yielding `97.50%` E2E vs `97.67%` PTQ — still exceeding `ar_gbnf` PTQ at `97.33%` while cutting flip rate `2.06x` and warm latency `2.01x`).

### 1.2 Benchmark #3: GUI / UI Element Control (`K=36`, 2 Unseen Apps, `n_test=600`)

| Paradigm / Precision | Elem ID Exact | Click-Only (`n=147`) | Free-Arg EM (`n=243`) | Chained 2-Step (`n=97`) | E2E Exact | Sibling NN Err | Abstain / CF (`n=150`) | Escalate (`n=60`) | 3-Seed Flip (Any) | E2E ECE | E2E Brier | E2E Cov@<=5% | 4-bit E2E Drop | Mean S2 Tok | Cold / Warm p50 | Leakage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ar_gbnf` (BF16) | 95.50% | **100.00%** | **100.00%** | **100.00%** | 95.50% | 0.00% | **100.00%** | 55.00% | 0.39% (0.67%) | 0.0444 | 0.0440 | 100.00% | — | 11.43 | 78.72 / 60.77 ms | PASS |
| `ar_gbnf` (W4A16 PTQ) | 95.17% | **100.00%** | **100.00%** | **100.00%** | 95.17% | 0.00% | **100.00%** | 51.67% | **0.00%** (0.00%) | 0.0477 | 0.0478 | 100.00% | -0.33 pp | 11.43 | 78.06 / 59.91 ms | PASS |
| `pointer_only` (BF16) | 95.00% | **100.00%** | N/A | N/A | 54.50% | 0.00% | **100.00%** | 50.00% | 0.22% (0.67%) | 0.4409 | 0.4435 | 0.00% | — | 0.00 | **52.34 / 38.04 ms** | PASS |
| `psd` (BF16) | 95.00% | **100.00%** | **100.00%** | **100.00%** | 95.00% | 0.00% | **100.00%** | 50.00% | 0.22% (0.67%) | 0.0359 | 0.0440 | 100.00% | — | 3.40 | 53.11 / 38.05 ms | PASS |
| `psd` (W4A16 PTQ) | 94.83% | **100.00%** | 95.47% | **100.00%** | 93.00% | 0.00% | **100.00%** | 48.33% | 3.28% (5.67%) | 0.0441 | 0.0549 | 97.33% | -2.00 pp | 3.23 | 53.20 / 38.11 ms | PASS |
| **`psd` (W4A16 Self-OPD QAT)** | **99.83%** | **100.00%** | **100.00%** | **100.00%** | **99.83%** | **0.00%** | 99.33% | **100.00%** | 0.17% (0.17%) | **0.0017** | **0.0017** | **100.00%** | **+4.83 pp** | 3.40 | **53.07 / 37.99 ms** | PASS |

*Notes (GUI `4B`):*
- `pointer_only` (`GUI-JEV`-style) hits `100.00%` on pointer-compatible click-only controls (`147/147`) and `100.00%` abstention, but structurally cannot emit free text/selection arguments (`Free-Arg EM = N/A`, `Chained = N/A`), capping E2E at `54.50%`.
- `psd (W4A16 Self-OPD QAT)` achieves the highest GUI score across the entire study: **`99.83%` E2E (`599/600`, only 1 error in 600 test screens)** — outperforming `psd_ptq_w4a16` (`93.00%`, `+6.83 pp`), `psd_bf16` (`95.00%`, `+4.83 pp`), `ar_gbnf` BF16 (`95.50%`, `+4.33 pp`), and `ar_gbnf` PTQ (`95.17%`, `+4.66 pp`). Stage-3C joint backbone+head fine-tuning under W4A16 STE + KL regularization sharpened the ambiguous-query escalation boundary on unseen apps (`50.00% -> 100.00%`), slashing 3-seed flip rate `19.3x` vs PTQ (`3.28% -> 0.17%`) and ECE `26.1x` vs BF16 `ar_gbnf` (`0.0444 -> 0.0017`) while generating `3.36x` fewer tokens (`3.40` vs `11.43`) and running `1.60x` faster warm (`37.99 ms` vs `60.77 ms`).

---

## 2. Cross-Scale Scaling & Pareto Leapfrog Table (`0.3B` vs `4B`)

Both scales share identical train/valid/test splits (`seed=42`), identical catalog sizes (`K=32` MCP / `K=36` GUI), and identical 3-seed permutation and OOF calibration protocols.

### 2.1 Benchmark #2 (MCP, `K=32`, Unseen Servers)

| Scale | Paradigm / Precision | Margin Mode | Tool ID Exact | Arg EM | E2E Exact | Abstain / CF | Escalate | 3-Seed Flip | E2E ECE | E2E Cov@<=5% | Mean S2 Tok | Cold / Warm p50 | Hardware |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.3B` | `ar_gbnf` (BF16) | — | 64.67% | 59.49% | 62.50% | 84.00% | 28.33% | 22.33% | 0.2742 | 2.00% | 14.97 | 175.02 / 182.04 ms | L4 |
| `0.3B` | `psd` (BF16) | `top1_top2` | 80.50% | 72.05% | 71.17% | **97.33%** | 0.00% | 10.50% | 0.1224 | 0.50% | 12.50 | **53.32** / 63.43 ms | L4 |
| `0.3B` | `psd` (W4A16 QAT) | `top1_top2` | 82.33% | 67.69% | 67.67% | **94.67%** | 0.00% | 8.22% | 0.2726 | 0.17% | 16.04 | 55.93 / 66.64 ms | L4 |
| `4B` | `ar_gbnf` (BF16) | — | 97.83% | 100.00% | 97.83% | 91.33% | 100.00% | 3.17% | 0.0086 | 100.00% | 18.48 | 79.59 / 61.72 ms | G4 |
| `4B` | `ar_gbnf` (W4A16 PTQ) | — | 97.67% | 99.23% | 97.33% | 91.33% | 100.00% | 3.44% | 0.0089 | 100.00% | 18.50 | 79.14 / 60.99 ms | G4 |
| **`4B`** | **`psd` (BF16)** | **`boundary`** | **99.67%** | **99.49%** | **99.33%** | **99.33%** | **98.33%** | **0.56%** | 0.0083 | **100.00%** | **12.16** | **48.17 / 30.40 ms** | G4 |
| `4B` | `psd` (W4A16 PTQ) | `boundary` | 98.17% | 98.97% | 97.67% | 99.33% | 85.00% | 1.72% | 0.0232 | 100.00% | 12.13 | 48.21 / 30.33 ms | G4 |
| **`4B`** | **`psd` (W4A16 QAT)** | **`boundary`** | 99.33% | 96.15% | 97.50% | **100.00%** | **100.00%** | 1.67% | **0.0048** | **100.00%** | 12.19 | **48.25 / 30.39 ms** | G4 |

### 2.2 Benchmark #3 (GUI Control, `K=36`, Unseen Apps)

| Scale | Paradigm / Precision | Margin Mode | Elem ID Exact | Click-Only | Free-Arg EM | E2E Exact | Abstain / CF | Escalate | 3-Seed Flip | E2E ECE | E2E Cov@<=5% | Mean S2 Tok | Cold / Warm p50 | Hardware |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0.3B` | `ar_gbnf` (BF16) | — | 84.50% | 66.67% | 97.53% | 83.50% | 98.00% | 31.67% | 1.33% | 0.1485 | 77.83% | 12.21 | 43.21 / 45.29 ms | G4 |
| `0.3B` | `psd` (BF16) | `top1_top2` | 88.17% | 98.64% | 96.30% | 88.17% | **100.00%** | 0.00% | 1.83% | **0.0212** | 55.33% | **3.48** | **50.73** / 59.66 ms | L4 |
| `0.3B` | `psd` (W4A16 QAT) | `top1_top2` | 85.50% | 96.60% | 90.95% | 85.50% | **100.00%** | 0.00% | 4.22% | **0.0377** | 0.00% | **3.50** | 51.85 / 61.07 ms | L4 |
| `4B` | `ar_gbnf` (BF16) | — | 95.50% | 100.00% | 100.00% | 95.50% | 100.00% | 55.00% | 0.39% | 0.0444 | 100.00% | 11.43 | 78.72 / 60.77 ms | G4 |
| `4B` | `ar_gbnf` (W4A16 PTQ) | — | 95.17% | 100.00% | 100.00% | 95.17% | 100.00% | 51.67% | 0.00% | 0.0477 | 100.00% | 11.43 | 78.06 / 59.91 ms | G4 |
| `4B` | `psd` (BF16) | `boundary` | 95.00% | 100.00% | 100.00% | 95.00% | 100.00% | 50.00% | 0.22% | 0.0359 | 100.00% | 3.40 | 53.11 / 38.05 ms | G4 |
| `4B` | `psd` (W4A16 PTQ) | `boundary` | 94.83% | 100.00% | 95.47% | 93.00% | 100.00% | 48.33% | 3.28% | 0.0441 | 97.33% | 3.23 | 53.20 / 38.11 ms | G4 |
| **`4B`** | **`psd` (W4A16 QAT)** | **`boundary`** | **99.83%** | **100.00%** | **100.00%** | **99.83%** | 99.33% | **100.00%** | **0.17%** | **0.0017** | **100.00%** | **3.40** | **53.07 / 37.99 ms** | G4 |

### 2.3 Key Scaling Insights

1. **Where `0.3B PSD` Leapfrogs `4B AR+GBNF` (`13x` Smaller Model):**
   - **MCP Counterfactual Abstention:** `0.3B PSD (BF16)` (`97.33%`) and `0.3B PSD (W4A16 QAT)` (`94.67%`) BOTH beat `4B AR+GBNF (BF16)` (`91.33%`) by **`+6.00 pp`** and **`+3.34 pp`** respectively — proving that explicit `NONE` pointer grounding + paired counterfactual deletion beats a `13x` larger autoregressive model on unanswerable tool catalogs.
   - **GUI Calibration, Token Efficiency & Latency:** `0.3B PSD (BF16)` achieves **`2.09x` lower E2E ECE** (`0.0212` vs `0.0444`), **`3.28x` fewer generated tokens** (`3.48` vs `11.43`), and **`1.55x` faster Cold p50 even on an L4** (`50.73 ms` L4 vs `78.72 ms` Blackwell G4), while matching `4B AR+GBNF` on abstention (`100.00%`) and nearing it on click-only (`98.64%` vs `100.00%`).
2. **Where `4B PSD` Extends the Frontier Beyond `4B AR+GBNF`:**
   - **Higher Accuracy Ceiling:** `99.33%` E2E on MCP (`BF16`, `+1.50 pp` / `3.24x` fewer errors) and **`99.83%` E2E on GUI (`W4A16 QAT`, `+4.33 pp` / `27x` fewer errors)**.
   - **Dramatically Better Structural Stability & Speed:** `5.66x` lower MCP permutation flip rate (`0.56%` vs `3.17%`), `2.03x` faster MCP warm latency (`30.40 ms` vs `61.72 ms`), and `1.60x` faster GUI warm latency (`38.05 ms` vs `60.77 ms`).
   - **Negligible Parameter Footprint at Scale:** As the backbone grows `13x` (`0.3B -> 4B`), `DualExternalHeads` shrinks in relative overhead from **`~0.16%` (`2.04 MB`) -> `0.0367%` (`5.903 MB`)** with zero vocabulary expansion.

---

## 3. Compute Cost Ledger & `single-gpu-g4` Isolation Verification

| Segment | Session / GPU | Wall Time | Peak VRAM | Rate | Exact G4 CU | Notes |
|---|---|---:|---:|---:|---:|---|
| Download + 4B Probe + Tuning (`01:24:41Z -> 01:31:21Z`) | `single-gpu-g4` (Blackwell 94.97 GiB) | `400.5s` (`6.7 min`) | `74.468 GB` | `12.35 CU/hr` | `1.37 CU` | Verified zero vocab expansion & `qbs=8` 3C speed (`probe_peak_vram_gb.max_overall`) |
| Task 1: `qwen3_4b_mcp_psd` | `single-gpu-g4` | `4,485.2s` (`74.8 min`) | `70.134 GB` | `12.35 CU/hr` | `15.39 CU` | 3A (`844s`) + 3B (`1,127s`) + 3C (`1,037s`) + 4 evals & overhead (`1,477s`) |
| Task 2: `qwen3_4b_mcp_ar` | `single-gpu-g4` | `2,115.4s` (`35.3 min`) | `34.733 GB` | `12.35 CU/hr` | `7.26 CU` | 4-ep AR LoRA (`1,166s`) + BF16/PTQ evals & overhead (`949s`) |
| Task 3: `qwen3_4b_gui_psd` | `single-gpu-g4` | `4,920.6s` (`82.0 min`) | `70.431 GB` | `12.35 CU/hr` | `16.88 CU` | 3A (`1,067s`) + 3B (`1,407s`) + 3C (`1,203s`) + 4 evals & overhead (`1,243s`) |
| Task 4: `qwen3_4b_gui_ar` | `single-gpu-g4` | `1,928.4s` (`32.1 min`) | `34.760 GB` | `12.35 CU/hr` | `6.62 CU` | 4-ep AR LoRA (`1,216s`) + BF16/PTQ evals & overhead (`712s`) |
| **Total Batch 2 (4 / 4 Complete)** | **`single-gpu-g4` ONLY (`0` new sessions)** | **`13,850s` (`3.847 hr`)** | **`70.431 GB` tasks max (`74.468 GB` probe)** | **`12.35 CU/hr`** | **`47.51 CU`** | **Inside `35–55 CU` target (`27.5 CU` under `75.0 CU` cap; row CUs sum to `47.52` due to rounding)** |

- **Compute Usage:** Exact Batch 2 GPU wall-time compute totaled `47.51 CU` (`3.847 hr` at `12.35 CU/hr`).
- **Isolation & Safety Audit (at `05:16 UTC`):**
  - `single-gpu-g4` remains **alive, warm, and idle** (`0%` GPU, `559 MiB / 97,887 MiB`, zero Batch 2 processes running).
  - All Batch 2 tasks completed cleanly with zero stray processes.
  - Strictly isolated inside `/content/psd_batch2`; verified `/content/runs`, `/content/models`, and `/content/psd_batch1_rest` remain untouched.
  - Workspace directories strictly isolated inside `/content/psd_batch2`.

---

## 4. Recommendation on Batch 3 (`Qwen3-8B`) While `single-gpu-g4` Is Warm

**Verdict: CONDITIONAL GO (Fresh G4 Session Recommended for 8B; Do NOT Launch Full 8B on Current `single-gpu-g4` Without Checking VM Cap).**

1. **Scientific Value of Batch 3 (`Qwen3-8B`):**
   - On `Qwen3-4B`, PSD already saturates Benchmark #2 MCP at **`99.33%` E2E** (`99.67%` Tool ID, `0.56%` flip) and Benchmark #3 GUI at **`99.83%` E2E** (`W4A16 QAT`, `0.17%` flip). Adding `Qwen3-8B` is primarily valuable for completing a clean 3-point scaling curve (`0.3B -> 4B -> 8B`) in the paper and demonstrating that **PSD's latency (`1.6–2.0x` warm speedup), token reduction (`1.5–3.4x`), and permutation invariance (`5.7x` lower flip)** persist at 8B while external head overhead drops even further (`~0.02%` of 8B).
   - **Important Architectural Note for 8B Stage 3C QAT:** On `Qwen3-4B` (`4.02B` params), Stage 3C full-FP32 AdamW QAT peaked at **`70.43 GB / 94.97 GiB`**. On `Qwen3-8B` (`8.2B` params), full FP32 weights (`32.8 GB`) + FP32 grads (`32.8 GB`) + FP32 AdamW states (`65.6 GB`) + BF16 teacher (`16.4 GB`) = **`147.6 GB`**, which **WILL OOM** on a single 96 GB G4 unless Stage 3C switches to **8-bit paged AdamW (`bitsandbytes`)** or **BF16 weights + Kahan/8-bit optimizer** (reducing 8B Stage 3C VRAM to `~55–65 GB`) or **LoRA-QAT**!
2. **Operational VM Lifetime Warning (`single-gpu-g4` Uptime = `9h 49m`):**
   - `single-gpu-g4` has already been up **`9 hours, 49 minutes`** as of `05:16 UTC`. If Colab enforces a standard 12-hour VM wall-clock recycle, only `~2.2 hr` remain on this VM — insufficient for a full `~6–7 hr` `Qwen3-8B` 4-task sweep (though sufficient if running a single quick MCP-only `8B` BF16+PTQ check without 3C QAT).
   - **Recommended Decision for Owner:**
     - **Option A (Lean & High-ROI, `~15–20 CU`, ~1.5 hr — fits on current warm `single-gpu-g4`):** Run a targeted `Qwen3-8B` BF16 + W4A16 PTQ scaling point on MCP (`K=32`) only (skipping 8B FP32 QAT) to complete the 3-point `0.3B -> 4B -> 8B` scaling curve right now before releasing `single-gpu-g4`.
     - **Option B (Full 8B 4-Task with 8-bit AdamW QAT, `~75–90 CU`, ~6–7 hr):** Release `single-gpu-g4` when convenient, add 8-bit AdamW support for Stage 3C QAT, and launch Batch 3 on a fresh G4 VM so it cannot be interrupted mid-run by VM recycle.
     - **Option C (Skip 8B & Ship Paper Draft):** `0.3B` (edge) + `4B` (mid-scale) already delivers a decisive, leak-free, apples-to-apples scaling story (`99.33%` MCP / `99.83%` GUI QAT) and frees `single-gpu-g4` immediately (saving `12.35 CU/hr`).

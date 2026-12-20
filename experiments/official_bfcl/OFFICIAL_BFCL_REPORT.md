# Pointer-Slot Decoding (PSD) — Phase 2D Official BFCL v4 Grand Slam Report (`0.3B` / `4B` / `8B`)

**Dataset:** Genuine official Berkeley Function Calling Leaderboard **BFCL v4** (`ShishirPatil/gorilla`, native dynamic catalog `K`, zero distractor padding, zero synthetic fallback) covering all 5 canonical categories: `multiple` (`n=96`), `live_multiple` (`n=181`), `parallel` (`n=72`), `parallel_multiple` (`n=67`), and `irrelevance` (`n=60`).
**Zero-Leakage Split (`schema_disjoint`, `seed=42`):** `train=1177` / `valid=240` / `test=476` (**0** normalized-schema fingerprint overlaps across train/valid/test; **0** query/near-duplicate overlaps; unique schemas: `train=715`, `valid=291`, `test=618`; **3/3 scales `passed=true`**).
**Hardware & Compute (`single-gpu-g4`):** Single `NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GB VRAM), total wall clock **`12365.25s` (`206.09 min`)**, total compute **`42.419 G4 CU`** (`12.35 CU/hr`).

---

## 1. Headline Findings

- **`MNN-Pocket-0.3B` (`0.3B`):** PSD BF16 **`33.19%`** -> W4A16 PTQ **`26.47%`** (`-6.72 pp`) -> W4A16 Self-OPD QAT **`28.99%`** (**`+2.52 pp`** recovery vs PTQ, `-4.20 pp` vs BF16); AR+GBNF BF16 **`36.76%`** -> PTQ **`35.29%`** (`-1.47 pp`). Tool-ID Exact: PSD QAT `75.00%` vs AR+GBNF PTQ `75.00%`; Hallucinations **`0.00%`** across all 6 paradigms; p50 latency speedup **`3.63x` Cold / `3.12x` Warm** (`11.79 / 14.58 ms` vs `42.85 / 45.46 ms`).
- **`Qwen3-4B` (`4B`):** PSD BF16 **`58.82%`** -> W4A16 PTQ **`54.83%`** (`-3.99 pp`) -> W4A16 Self-OPD QAT **`57.98%`** (**`+3.15 pp`** recovery vs PTQ, `-0.84 pp` vs BF16); AR+GBNF BF16 **`62.39%`** -> PTQ **`59.24%`** (`-3.15 pp`). Tool-ID Exact: PSD QAT `94.54%` vs AR+GBNF PTQ `93.70%`; Hallucinations **`0.00%`** across all 6 paradigms; p50 latency speedup **`3.36x` Cold / `3.17x` Warm** (`17.03 / 18.73 ms` vs `57.18 / 59.32 ms`).
- **`Qwen3-8B` (`8B`):** PSD BF16 **`58.82%`** -> W4A16 PTQ **`57.77%`** (`-1.05 pp`) -> W4A16 Self-OPD QAT **`62.82%`** (**`+5.05 pp`** recovery vs PTQ, `+4.00 pp` vs BF16); AR+GBNF BF16 **`66.39%`** -> PTQ **`67.65%`** (`+1.26 pp`). Tool-ID Exact: PSD QAT `95.80%` vs AR+GBNF PTQ `93.49%`; Hallucinations **`0.00%`** across all 6 paradigms; p50 latency speedup **`2.95x` Cold / `3.00x` Warm** (`23.69 / 23.04 ms` vs `69.95 / 69.06 ms`).

---

## 2. Complete Official BFCL v4 AST & Paper Metrics Table (`0.3B` -> `4B` -> `8B`)

| Scale | Paradigm / Precision | Overall AST | `multiple` (n=96) | `live_multiple` (n=181) | `parallel` (n=72) | `parallel_multiple` (n=67) | `irrelevance` (n=60) | Tool-ID Exact | Halluc. | 3-Seed Flip (Any) | E2E ECE | Cold / Warm p50 | Mean S2 Tok |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.3B` | `ar_gbnf` (BF16) | **36.76%** | 39.58% | 19.34% | 45.83% | 13.43% | 100.00% | 73.32% | 0.00% | 29.97% (43.28%) | 0.5891 | 42.85 / 45.46 ms | 42.28 |
| `0.3B` | `ar_gbnf` (W4A16 PTQ) | **35.29%** | 41.67% | 17.68% | 41.67% | 8.96% | 100.00% | 75.00% | 0.00% | 33.40% (46.01%) | 0.5911 | 42.34 / 45.23 ms | 42.04 |
| `0.3B` | `pointer_only` (BF16) | **12.61%** | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 89.50% | 0.00% | 5.88% (10.29%) | 0.7191 | 11.09 / 14.51 ms | 0.00 |
| `0.3B` | `psd` (BF16) | **33.19%** | 37.50% | 17.13% | 34.72% | 8.96% | 100.00% | 80.25% | 0.00% | 37.96% (52.31%) | 0.5133 | 11.76 / 14.51 ms | 35.79 |
| `0.3B` | `psd` (W4A16 PTQ) | **26.47%** | 27.08% | 11.05% | 26.39% | 1.49% | 100.00% | 78.78% | 0.00% | 38.38% (53.15%) | 0.5522 | 11.68 / 14.40 ms | 36.96 |
| `0.3B` | `psd` (W4A16 Self-OPD QAT) | **28.99%** | 33.33% | 16.57% | 20.83% | 1.49% | 100.00% | 75.00% | 0.00% | 38.31% (52.73%) | 0.5997 | 11.79 / 14.58 ms | 47.21 |
| `4B` | `ar_gbnf` (BF16) | **62.39%** | 65.62% | 39.78% | 84.72% | 61.19% | 100.00% | 94.54% | 0.00% | 15.13% (23.32%) | 0.3620 | 57.18 / 59.32 ms | 39.76 |
| `4B` | `ar_gbnf` (W4A16 PTQ) | **59.24%** | 63.54% | 34.25% | 81.94% | 59.70% | 100.00% | 93.70% | 0.00% | 18.84% (27.10%) | 0.3935 | 57.04 / 58.87 ms | 42.14 |
| `4B` | `pointer_only` (BF16) | **12.61%** | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 95.59% | 0.00% | 2.73% (4.20%) | 0.8089 | 16.59 / 18.47 ms | 0.00 |
| `4B` | `psd` (BF16) | **58.82%** | 67.71% | 37.57% | 76.39% | 47.76% | 100.00% | 93.28% | 0.00% | 18.28% (26.47%) | 0.3468 | 17.03 / 18.47 ms | 32.76 |
| `4B` | `psd` (W4A16 PTQ) | **54.83%** | 62.50% | 33.15% | 70.83% | 44.78% | 100.00% | 92.65% | 0.00% | 22.48% (32.35%) | 0.3676 | 17.05 / 18.55 ms | 32.17 |
| `4B` | `psd` (W4A16 Self-OPD QAT) | **57.98%** | 60.42% | 35.36% | 79.17% | 55.22% | 100.00% | 94.54% | 0.00% | 14.85% (23.32%) | 0.3503 | 17.03 / 18.73 ms | 32.93 |
| `8B` | `ar_gbnf` (BF16) | **66.39%** | 67.71% | 46.96% | 86.11% | 65.67% | 100.00% | 94.33% | 0.00% | 13.59% (21.22%) | 0.3170 | 69.95 / 69.06 ms | 40.25 |
| `8B` | `ar_gbnf` (W4A16 PTQ) | **67.65%** | 66.67% | 53.04% | 80.56% | 65.67% | 100.00% | 93.49% | 0.00% | 14.08% (21.85%) | 0.3020 | 69.43 / 68.69 ms | 40.00 |
| `8B` | `pointer_only` (BF16) | **12.61%** | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% | 96.01% | 0.00% | 1.68% (2.73%) | 0.8012 | 23.37 / 22.99 ms | 0.00 |
| `8B` | `psd` (BF16) | **58.82%** | 62.50% | 37.57% | 79.17% | 52.24% | 100.00% | 94.33% | 0.00% | 20.80% (30.25%) | 0.3390 | 23.71 / 23.06 ms | 31.72 |
| `8B` | `psd` (W4A16 PTQ) | **57.77%** | 63.54% | 40.88% | 72.22% | 41.79% | 100.00% | 92.86% | 0.00% | 23.25% (35.08%) | 0.3397 | 23.70 / 23.04 ms | 31.47 |
| `8B` | `psd` (W4A16 Self-OPD QAT) | **62.82%** | 63.54% | 44.75% | 80.56% | 58.21% | 100.00% | 95.80% | 0.00% | 13.45% (20.38%) | 0.3118 | 23.69 / 23.04 ms | 31.76 |

> **Latency Measurement Note:** Shared-prefix latency (`n=32`) pairs BFCL test queries against a single anchor catalog (`cached_prefix_tokens=154`). Because domain-mismatched queries trigger Stage-1 early abstention under PSD (`cold_stage2_p50_ms=0.00 ms`) while AR+GBNF still decodes `ABSTAIN<eos>`, p50 speedups (`2.95x`–`3.63x`) measure early-abstention latency advantage, whereas p95 reflects full Stage-2 execution (e.g., `8B` Cold E2E p95: `375.25 ms` PSD QAT vs `405.94 ms` AR+GBNF BF16, `1.08x`).

---

## 3. 4-Bit W4A16 Quantization Drop & Self-OPD QAT Recovery Audit

| Scale | Family | BF16 AST | W4A16 PTQ AST | PTQ Drop vs BF16 | W4A16 QAT AST | QAT vs BF16 | QAT Recovery vs PTQ | Stage-3C QAT Mode |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `0.3B` | `psd` | 33.19% | 26.47% | -6.72 pp | 28.99% | -4.20 pp | **+2.52 pp** | `standard` |
| `0.3B` | `ar_gbnf` | 36.76% | 35.29% | -1.47 pp | N/A | N/A | N/A | — |
| `4B` | `psd` | 58.82% | 54.83% | -3.99 pp | 57.98% | -0.84 pp | **+3.15 pp** | `standard` |
| `4B` | `ar_gbnf` | 62.39% | 59.24% | -3.15 pp | N/A | N/A | N/A | — |
| `8B` | `psd` | 58.82% | 57.77% | -1.05 pp | 62.82% | +4.00 pp | **+5.05 pp** | `bf16_sr_full` |
| `8B` | `ar_gbnf` | 66.39% | 67.65% | +1.26 pp | N/A | N/A | N/A | — |

---

## 4. Parallel & Repeated-Tool Execution Breakdown

| Scale | Paradigm / Precision | Parallel AST (`>=2` calls) | Repeated-Tool AST (same fn `>=2x`) | Exec Arg Exact | Abstention Acc |
|---|---|---:|---:|---:|---:|
| `0.3B` | `ar_gbnf` (BF16) | 30.22% | 38.64% | 27.64% | 100.00% |
| `0.3B` | `ar_gbnf` (W4A16 PTQ) | 25.90% | 35.23% | 25.96% | 100.00% |
| `0.3B` | `pointer_only` (BF16) | N/A | N/A | N/A | 100.00% |
| `0.3B` | `psd` (BF16) | 22.30% | 28.41% | 23.56% | 100.00% |
| `0.3B` | `psd` (W4A16 PTQ) | 14.39% | 21.59% | 15.87% | 100.00% |
| `0.3B` | `psd` (W4A16 Self-OPD QAT) | 11.51% | 18.18% | 18.75% | 100.00% |
| `4B` | `ar_gbnf` (BF16) | 73.38% | 82.95% | 56.97% | 100.00% |
| `4B` | `ar_gbnf` (W4A16 PTQ) | 71.22% | 78.41% | 53.37% | 100.00% |
| `4B` | `pointer_only` (BF16) | N/A | N/A | N/A | 100.00% |
| `4B` | `psd` (BF16) | 62.59% | 72.73% | 52.88% | 100.00% |
| `4B` | `psd` (W4A16 PTQ) | 58.27% | 67.05% | 48.32% | 100.00% |
| `4B` | `psd` (W4A16 Self-OPD QAT) | 67.63% | 71.59% | 51.92% | 100.00% |
| `8B` | `ar_gbnf` (BF16) | 76.26% | 81.82% | 61.54% | 100.00% |
| `8B` | `ar_gbnf` (W4A16 PTQ) | 73.38% | 79.55% | 62.98% | 100.00% |
| `8B` | `pointer_only` (BF16) | N/A | N/A | N/A | 100.00% |
| `8B` | `psd` (BF16) | 66.19% | 75.00% | 52.88% | 100.00% |
| `8B` | `psd` (W4A16 PTQ) | 57.55% | 64.77% | 51.68% | 100.00% |
| `8B` | `psd` (W4A16 Self-OPD QAT) | 69.78% | 76.14% | 57.45% | 100.00% |

---

## 5. Runtime, G4 CU Budget, VRAM, Leakage & External Head Overhead Audit

### 5.1 Runtime & Compute (`single-gpu-g4`, `12.35 CU/hr`)

| Scale | Model | QAT Mode | `gc_3c_only` | Wall Clock | G4 CU | Peak VRAM | Source JSON |
|---|---|---|---|---:|---:|---:|---|
| `0.3B` | `taobao-mnn/MNN-Pocket-0.3B` | `standard` | `False` | 2408.16s (40.14 min) | 8.261 | 11.119 GB | `experiments/official_bfcl/mnn_03b/results_summary.json` |
| `4B` | `Qwen/Qwen3-4B` | `standard` | `True` | 3698.86s (61.65 min) | 12.689 | 72.513 GB | `experiments/official_bfcl/qwen3_4b/results_summary.json` |
| `8B` | `Qwen/Qwen3-8B` | `bf16_sr_full` | `True` | 6258.23s (104.30 min) | 21.469 | 69.685 GB | `experiments/official_bfcl/qwen3_8b/results_summary.json` |
| **Total** | **3 scales** | — | — | **12365.25s (206.09 min)** | **42.419** | — | `experiments/official_bfcl/official_bfcl_consolidated.json` |

### 5.2 Leakage & External Head Footprint Audit

| Scale | Backbone Params | Hidden Size | External Heads Params | Heads FP32 Size | Heads % of Backbone | Zero Vocab Expansion | Margin Mode | Schema Overlap (TV vs Test / Tr vs Va) | Leakage Audit |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| `0.3B` | 302,830,976 | 896 | 509,810 | 2.039 MB | 0.1683% | `True` | `boundary` | 0 / 0 | **PASS** |
| `4B` | 4,022,468,096 | 2560 | 1,475,494 | 5.902 MB | 0.0367% | `True` | `boundary` | 0 / 0 | **PASS** |
| `8B` | 8,190,735,360 | 4096 | 2,360,230 | 9.441 MB | 0.0288% | `True` | `boundary` | 0 / 0 | **PASS** |


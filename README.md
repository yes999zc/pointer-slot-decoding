<div align="center">

# Pointer-Slot Decoding (PSD)

### *Unified Single-Backbone, Single-KV Structured Execution for LLM Agents*

**[English](README.md) | [简体中文](README_zh.md)**

<p>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="#arxiv-status"><img src="https://img.shields.io/badge/arXiv-In_Progress-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv In Progress"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf"><img src="https://img.shields.io/badge/Paper_PDF-v1.1.0-0D9488.svg?logo=adobeacrobatreader&logoColor=white" alt="Paper PDF v1.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Verified_Scales-0.3B_%26_4B-4F46E5.svg" alt="Verified Scales 0.3B & 4B"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-105_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 105 Passed"></a>
  <a href="#news-roadmap"><img src="https://img.shields.io/badge/Open_Weights-0.3B_MCP_(Coming_Soon)-D97706.svg?logo=huggingface&logoColor=white" alt="Open Weights Coming Soon"></a>
</p>

**[Paper PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf) · [Highlights](#key-highlights) · [Results](#main-results) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Citation](#citation) · [中文文档](README_zh.md)**

<br/>

<img src="docs/assets/fig1_architecture.png" alt="Pointer-Slot Decoding (PSD) Single-Backbone, Single-KV Architecture" width="96%"/>

<p><em><strong>Pointer-Slot Decoding (PSD)</strong> bridges prefill-only decision models and grammar-constrained decoding inside a single causal backbone and a single shared KV cache — with zero custom 2D masks, zero vocabulary expansion, and 0-token early exit on abstention/escalation.</em></p>

<br/>

<img src="docs/assets/psd_how_it_works_en.png" alt="How Pointer-Slot Decoding (PSD) Works — 4 Blocks, 1 Cache" width="96%"/>

<p><em><strong>At a Glance (Plain-Language Overview):</strong> 1 base LLM reads your query + tool list once, saves memory in 1 shared KV cache, asks a tiny 2–6 MB pointer + intent add-on to pick the tool or stop early (0 tokens generated), and reuses that same KV cache to fill in a short JSON call.</em></p>

</div>

---

<a id="news-roadmap"></a>
## News & Roadmap

- **`2026-12-20` · Zenodo Archival DOI Minted:** Concept DOI [`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807) (always latest) and Version `v1.1.0` DOI [`10.5281/zenodo.25436808`](https://doi.org/10.5281/zenodo.25436808) are live.
- **`2026-12-20` · Release `v1.1.0` (`PubFigs`) Published:** Native LaTeX TikZ architecture diagram, publication-grade vector figures, compiled [Paper PDF (`v1.1.0`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf), and [Chinese Reading Edition](paper/zh/Pointer-Slot-Decoding_中文精读版_v1.1.md).
- **`In Progress` · arXiv Preprint (`cs.CL` / `cs.LG`):** Clean `pdflatex` submission bundle is finalized; endorsement is warmly welcomed (see [arXiv Status](#arxiv-status)).
- **`In Progress` · Open-Source Weights (`0.3B MCP + PSD`):** Training and packaging verified `MNN-Pocket-0.3B` PSD checkpoints (BF16 + W4A16 QAT + FP32 heads) for Hugging Face release.

---

<a id="key-highlights"></a>
## Why PSD? Key Highlights

Structured execution in LLM agents is split between **prefill-only decision models** (zero output tokens, but cannot emit free-form JSON arguments or repeated multi-tool chains) and **autoregressive constrained decoding** (grammatically valid, but suffers near-neighbor prefix confusion, catalog-order flips, and low-bit fragility on compact models). **PSD unifies both paradigms in one KV cache:**

- **Large Gains on Near-Neighbor Catalogs (`K = 32–36`):** At `0.3B`, PSD beats fair full-parameter `AR+GBNF` at every precision — **`+10.50 pp`** on `0.3B` MCP W4A16 QAT (`75.50%` vs. `65.00%`) and **`+7.00 pp`** on `0.3B` GUI QAT (`88.00%` vs. `81.00%`). At `4B`, `PSD QAT` beats fair `AR+GBNF QAT` by **`+6.17 pp`** on MCP (`97.17%` vs. `91.00%`, 3-seed flip `2.17%` vs. `7.78%`) and reaches **`100.00%` (`540/540`)** non-escalation accuracy, **`0.00%`** 3-seed flips, and **`0.0065`** OOF ECE on GUI.
- **Faster Warm Execution & Zero-Token Early Exit:** **`2.36×–2.58×`** faster warm GUI execution under W4A16 QAT (`2.97` vs. `11.88` Stage-2 tokens at `4B`; `3.19` vs. `12.66` at `0.3B`), and **`3.05×–3.42×`** faster warm `abstain_early_exit` across every `0.3B–4B` benchmark by exiting in **0 decoded tokens**.
- **Real Packed 4-Bit Edge Runtime (`169 MB`):** Validated on real packed 4-bit Apple MLX (`169.14 MB` disk, `395.69 MB` peak RSS, `51.55 ms` warm p50, **`95.00%` raw / `98.33%` fixed E2E**, `100.00%` entity exactness, `0.00%` flips on `eval_120`) and real 4-bit C++ MNN CPU (`99.2%` on `eval_500`, `25/25` on heterogeneous 3–4 device control).
- **Zero Hallucination & Quantization Asymmetry Mitigation:** **`0.00%`** out-of-catalog hallucination across all PSD rows; avoids the **`3.0×`** unconstrained AR hallucination surge (`3.33% → 10.00%`) and `84.6%` near-neighbor sibling confusion under 4-bit PTQ while keeping FP32 external heads tiny (`2.04 MB` at `0.3B`; `5.90 MB` / `0.0367%` at `4B`).

<p align="center">
  <img src="docs/assets/fig_diagnosis.png" alt="Empirical Diagnosis: Quantization Asymmetry and Trie Near-Neighbor Prefix Collapse" width="92%"/>
</p>
<p align="center"><em><strong>Empirical Diagnosis (Benchmark #1, <code>eval_120</code>, real 4-bit Apple MLX):</strong> 4-bit PTQ triples unconstrained 0.3B AR hallucination (<code>3.33% → 10.00%</code>) and spikes 3-seed flips to <code>45.0%</code>, whereas a bilinear pointer head holds <code>96.7%</code> (<code>0.0%</code> hallucination). Trie masking removes hallucination but collapses <code>84.6%</code> (<code>11/13</code>) of residual Qwen3-0.6B errors into near-neighbor siblings.</em></p>

---

<a id="architecture"></a>
## Architecture

PSD runs on a standard causal decoder (`MNN-Pocket-0.3B` or `Qwen3-4B`) with **zero custom 2D masks** and **zero vocabulary expansion** (reusing existing reserved control tokens with deterministic escaping to block sentinel injection):

1. **Stage 1A — Cacheable Catalog Prefix + Labeled Option Sentinels:** Encodes a bit-identical reusable catalog prefix (`STATE + Header + #0..#(K-1)`), appends the escaped user query and **labeled option sentinels** (`<|box_start|>#i id [label]<|box_end|>`), and scores `NONE` + `K` candidates via a lightweight FP32 **unit-RMSNorm multi-label pointer head** (`2.04 MB` at `0.3B`; `5.90 MB` / `0.0367%` at `4B`).
2. **Stage 1B — Boundary-Margin ($\Delta_{\text{bnd}}$) Cascade Gate:** In strict causal `entity_first` order, a compact FP32 cascade MLP consumes `RMS(h_rt)`, pointer probabilities, active-slot count, and the multi-slot boundary margin $\Delta_{\text{bnd}} = \min(\mathcal{H}) - \max(\mathcal{M})$ to route into `exec`, `abstain`, or `escalate`. On `abstain`/`escalate`, inference terminates with **0 decoded tokens**.
3. **Stage 2 — Single-KV Executor-Pinned Slot Decoding:** On `exec`, PSD reuses the exact Stage-1 KV cache without re-prefilling, deterministically pins chosen slot IDs (`#05={...}`, parallel multi-tool, or repeated-tool array `#05=[{...},{...}]`), and decodes only short grammar-constrained arguments (`BPE-safe Trie` or `BalancedJSON`).
4. **Training & Asymmetric QAT Stabilization:** Combines `25%` length-preserving candidate-deletion counterfactuals, dynamic catalog permutation, Pointer-KL Anchored Joint Finetuning (Stage 3B), and W4A16 STE Reverse-KL Self-OPD QAT with unfrozen FP32 Stage-1 heads (Stage 3C). See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the complete mathematical specification.

---

<a id="main-results"></a>
## Main Results

All numbers below have **100% parity** with [`paper/tables/*.tex`](paper/tables/) and [`paper/tables/generated_macros.tex`](paper/tables/generated_macros.tex) (`v1.0_Clean_03B_4B` verified scope: zero `8B` rows, zero prompt leakage, `0.00%` hallucination across all constrained/PSD rows).

### 1. Clean Single-GPU Cross-Domain Benchmarks (`NVIDIA A100-SXM4-40GB`)

Head-to-head comparison across `MNN-Pocket-0.3B` (Plan-A `r2_fixed`) and `Qwen3-4B` (`bf16_sr_full` QAT) with matched full-parameter W4A16 QAT budgets and synchronized 3-slice latency (`torch.cuda.synchronize()`).

| Benchmark & Scale | Paradigm & Precision | E2E (600) | Non-Esc (540) | 3-Seed Flip | OOF ECE | Exec w.p50 (ms) | Abst. w.p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MCP ($K=32$) · 0.3B** | `AR+GBNF (BF16)` | 71.67% | 78.89% | 17.72% | 0.1981 | 1265.6 | 211.8 |
| | `AR+GBNF (W4A16 PTQ†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1262.7 | 207.6 |
| | `AR+GBNF (W4A16 QAT†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1267.5 | 207.5 |
| | `Pointer-Only (BF16)` | 24.83% | 27.59% | 7.17% | 0.6718 | 69.3 | 69.0 |
| | `PSD (BF16)` | **78.67%** | **87.41%** | 8.89% | 0.1338 | 981.0 | 63.7 |
| | `PSD (W4A16 PTQ†)` | 72.67% | 80.74% | 9.39% | 0.1743 | 1200.5 | 64.9 |
| | `PSD (W4A16 QAT†)` | **75.50%** | 81.48% | 11.22% | 0.1655 | 1312.5 | **68.0** (`3.05×`) |
| **MCP ($K=32$) · 4B** | `AR+GBNF (BF16)` | **97.67%** | 97.41% | 3.06% | 0.0138 | 1469.7 | 238.5 |
| | `AR+GBNF (W4A16 PTQ†)` | 96.83% | 96.48% | 3.61% | 0.0204 | 1452.8 | 236.8 |
| | `AR+GBNF (W4A16 QAT†)` | 91.00% | 90.00% | 7.78% | 0.0124 | 1454.7 | 239.3 |
| | `Pointer-Only (BF16)` | 32.00% | 27.78% | 3.67% | 0.6624 | 72.7 | 73.8 |
| | `PSD (BF16)` | 95.83% | **98.70%** | 3.17% | 0.0251 | 1257.0 | 72.7 |
| | `PSD (W4A16 PTQ†)` | 96.17% | 98.33% | 3.78% | 0.0283 | 1273.2 | 74.5 |
| | `PSD (W4A16 QAT†)` | **97.17%** | 96.85% | **2.17%** | 0.0283 | 1291.4 | **74.3** (`3.22×`) |
| **GUI ($K=36$) · 0.3B** | `AR+GBNF (BF16)` | 80.50% | 89.44% | 2.06% | 0.1743 | 604.6 | 206.1 |
| | `AR+GBNF (W4A16 PTQ†)` | 81.00% | 90.00% | 2.17% | 0.1503 | 627.1 | 207.9 |
| | `AR+GBNF (W4A16 QAT†)` | 81.00% | 90.00% | 2.50% | 0.1689 | 611.0 | 209.0 |
| | `Pointer-Only (BF16)` | 48.50% | 53.89% | 0.89% | 0.3905 | 63.2 | 62.8 |
| | `PSD (BF16)` | **88.67%** | **98.52%** | 1.00% | 0.0588 | 228.7 | 63.2 |
| | `PSD (W4A16 PTQ†)` | 87.50% | 97.22% | 1.89% | 0.0687 | 236.8 | 64.9 |
| | `PSD (W4A16 QAT†)` | **88.00%** | 97.78% | 1.61% | 0.0775 | **237.1** (`2.58×`) | **64.4** (`3.25×`) |
| **GUI ($K=36$) · 4B** | `AR+GBNF (BF16)` | 94.33% | 99.44% | 2.06% | 0.0495 | 617.6 | 230.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 90.00% | 99.07% | 2.89% | 0.0909 | 611.7 | 225.2 |
| | `AR+GBNF (W4A16 QAT†)` | **98.50%** | 98.33% | 1.00% | 0.0219 | 614.3 | 228.7 |
| | `Pointer-Only (BF16)` | 53.17% | 55.00% | 1.56% | 0.4275 | 71.7 | 72.7 |
| | `PSD (BF16)` | 93.50% | 99.81% | 1.17% | 0.0242 | 258.0 | 71.4 |
| | `PSD (W4A16 PTQ†)` | 91.67% | 98.52% | 1.11% | 0.0394 | 256.6 | 72.8 |
| | `PSD (W4A16 QAT†)` | 95.17% | **100.00%** | **0.00%** | **0.0065** | **259.9** (`2.36×`) | **71.6** (`3.20×`) |

> **† Transparency & Slice Footnotes:**
> - **CUDA Quantization Fidelity:** All CUDA W4A16 PTQ/QAT rows above use **`simulated_bf16_fake_quant`** (group-64 affine fake quantization in BF16 compute, `is_real_int4_kernel=False`) with pure-Python reference grammar masking. Real packed 4-bit hardware kernels (`is_real_int4_kernel=True`) are validated separately on Apple MLX and C++ MNN below.
> - **Non-Escalation (`N=540`) Slice Transparency:** Excludes the 60-sample 2-template synthetic `escalate` subset. On `4B` GUI, `AR+GBNF QAT` leads overall (`98.50%`) via `100.00%` template memorization on those 60 escalations, whereas `PSD QAT` achieves **`100.00%` (`540/540`)** on actual execution + abstention queries, **`0.00%`** 3-seed flips, **`0.0065`** OOF ECE, and **`2.36×`** faster warm execution (`2.97` vs. `11.88` Stage-2 tokens).

<p align="center">
  <img src="docs/assets/fig2_cross_domain_03b_4b.png" alt="0.3B to 4B Accuracy-Latency Scaling on Unseen MCP and GUI Benchmarks" width="95%"/>
</p>
<p align="center"><em><strong>Figure 2 — Cross-Domain Accuracy–Latency Pareto Frontier (<code>0.3B → 4B</code>, A100-40GB):</strong> PSD consistently shifts toward the top-left frontier (higher non-escalation accuracy and lower warm execution latency) across both unseen MCP servers (<code>K=32</code>) and unseen GUI apps (<code>K=36</code>).</em></p>

<p align="center">
  <img src="docs/assets/fig3_latency_3slice.png" alt="Synchronized 3-Slice Warm Latency Breakdown on A100-40GB" width="95%"/>
</p>
<p align="center"><em><strong>Figure 3 — Synchronized 3-Slice Latency Breakdown (A100-40GB, W4A16 QAT):</strong> Strictly separating <code>exec_matched_catalog</code> from <code>abstain_early_exit</code> exposes <code>2.36×–2.58×</code> warm GUI execution speedup (4× fewer Stage-2 tokens) and consistent <code>3.05×–3.42×</code> zero-token abstention early exit across every task and scale.</em></p>

### 2. Real Packed 4-Bit Edge Smart-Home Control (`is_real_int4_kernel=True`, Apple MLX)

Strictly read-only anonymized edge aggregates on `MNN-Pocket-0.3B` (`2.04 MB` FP32 heads, real packed 4-bit `real_int4_mlx`):

| Benchmark Snapshot | Variant (Real MLX Runtime) | E2E Raw | E2E Fixed | Entity / M1 | Halluc. | 3-Seed Flip | OOF ECE | Disk (MB) | Peak RSS | Warm p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 3 `eval_120`** *(10 tools)* | `PSD BF16` | 91.67% | 95.00% | 96.67% | 0.00% | 4.17% | 0.0379 | 584.13 | 824.92 MB | 61.93 ms |
| | `PSD 4-bit PTQ` | 90.83% | 94.17% | 95.83% | 0.00% | 6.67% | 0.0480 | 169.14 | 397.84 MB | 52.62 ms |
| | `PSD 4-bit Self-OPD QAT` | **95.00%** | **98.33%** | **100.00%** | 0.00% | **0.00%** | **0.0183** | 169.14 | 395.69 MB | **51.55 ms** |
| **Provisional `v3.8_clean` `eval_500`*** *(17 tools)* | `PSD BF16` | — | 97.8% | 98.75% | 0.00% | 0.0% | 0.0114 | 584.14 | 851.14 MB | 62.29 ms |
| | `PSD 4-bit PTQ` | — | 96.6% | 96.25% | 0.00% | 0.0% | 0.0117 | 169.15 | 400.05 MB | 47.29 ms |
| | `PSD 4-bit QAT + Policy` | — | **98.4%** | **98.75%** | 0.00% | **0.0%** | **0.0054** | 169.15 | **382.22 MB** | **50.53 ms** |

> *\*`v3.8_clean` Transparency:* Flagged `all_redlines_passed=false` due to M8 safety wording (`85.0%`) and V3-5 high-confidence error (`0.6% > 0.5%`). Round 3 `PSD 4-bit Self-OPD QAT` also achieves `100.0%` on anonymized real-home test cases.

---

<a id="honest-scientific-boundaries"></a>
## Honest Scientific Boundaries & Diagnostics

We explicitly publish our negative results, scope limits, and pre-fix diagnostic regressions alongside positive benchmarks.

### 1. Official BFCL v4 Scope Boundary (`N_test=476`, `100.00%` Official Evaluator Parity)

Zero `bfcl_category=` prompt leakage, `schema_disjoint` splits (`1,177` train / `240` valid / `476` test), and **`100.00%` parity (0 disagreements)** against official Berkeley `bfcl-eval==2026.3.23` across all `1,893` samples (oracle AST ceiling `99.89%`).

| Scale | Paradigm & Precision | AST Acc | Irrel. | S1 Raw ID | 3-Seed Flip | Exec w.p50 (ms) | Abst. w.p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3B** | `AR+GBNF (BF16)` | **37.18%** | 100.00% | 77.52% | 28.29% | 1154.7 | 182.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 37.18% | 98.33% | 80.46% | 31.02% | 1051.6 | 181.5 |
| | `AR+GBNF (W4A16 QAT†)` | 35.71% | 100.00% | 77.10% | 27.38% | 1161.8 | 182.9 |
| | `Pointer-Only (BF16)` | 12.61% | 100.00% | 88.24% | 7.42% | 58.0 | 53.5 |
| | `PSD (BF16)` | 29.83% | 100.00% | 88.24% | 38.66% | 848.6 | 53.9 |
| | `PSD (W4A16 PTQ†)` | 23.53% | 100.00% | 86.55% | 41.39% | 756.0 | 55.3 |
| | `PSD (W4A16 QAT†)` | 34.87% (`+11.34 pp` vs. PTQ) | 100.00% | **91.18%** | 36.48% | 961.7 | **55.5** (`3.30×`) |
| **4B** | `AR+GBNF (BF16)` | 64.92% | 96.67% | 95.59% | 15.41% | 1463.4 | 233.2 |
| | `AR+GBNF (W4A16 PTQ†)` | **65.55%** | 98.33% | 96.22% | 15.34% | 1518.7 | 232.8 |
| | `AR+GBNF (W4A16 QAT†)` | 57.56% | 100.00% | 89.50% | 15.27% | 1459.1 | 235.8 |
| | `Pointer-Only (BF16)` | 12.39% | 98.33% | 95.59% | 2.45% | 70.0 | 67.8 |
| | `PSD (BF16)` | 57.98% | 98.33% | 95.59% | 20.17% | 1426.9 | 68.5 |
| | `PSD (W4A16 PTQ†)` | 56.09% | 98.33% | 95.80% | 21.22% | 1489.1 | 69.4 |
| | `PSD (W4A16 QAT†)` | 58.61% (`+2.52 pp` vs. PTQ) | 100.00% | **95.80%** | 17.02% | 1417.0 | **68.9** (`3.42×`) |

> **Why PSD Trails `AR+GBNF PTQ` on BFCL v4 Overall AST:** PSD matches or beats `AR+GBNF` on Stage-1 Tool-ID grounding (`91.18%` vs. `77.52%` at `0.3B`; `95.80%` vs. `95.59%` BF16 at `4B`), recovers strongly under Self-OPD QAT (`+11.34 pp` at `0.3B`; `+2.52 pp` at `4B`, outperforming fair `AR+GBNF QAT` by `+1.05 pp` at `4B`), and achieves `3.30×–3.42×` faster warm abstention. However, it trails `AR+GBNF PTQ` on overall AST (`-2.31 pp` at `0.3B`; `-6.94 pp` at `4B`) because BFCL v4 exposes small catalogs (`K=2–4`) with deep nested JSON arguments where PSD allocates roughly **`~1/8` the Stage-2 argument gradient budget** (`epochs_3b=2`, $\lambda_{\text{ar}}=0.25$) while adapting to compact array-slot wire syntax (`#05=[{...},{...}]`).

<p align="center">
  <img src="docs/assets/fig4_official_bfcl.png" alt="Clean Official BFCL v4 Precision Trajectory and Subset Breakdown" width="95%"/>
</p>

### 2. $O(N)$ Suffix vs. $O(1)$ Prefix-Key Phase Transition (Negative Result, 4-Bit C++ MNN)

Real 4-bit C++ MNN edge experiments (`MNN-Pocket-0.3B`, Apple Silicon CPU, `--threads 8 --warm-prefix`, `N=60` active catalog entities) expose a fundamental architectural phase transition:

| Architecture (4-bit C++ MNN) | Fwd Tok ($N=60$) | S1 p50 ($N=60$) | E2E p50 ($N=60$) | S1 Speedup | `eval_500` | `M2/multi_hetero` | Same-Room FP | Forensic Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3.9_clean` ($O(N)$ Suffix) | 334 | 239.18 ms | 278.89 ms | 1.00× | **99.2%** | **25/25 (100%)** | 0% | Query-conditioned keys $h_k$ |
| `v3.10` ($O(1)$ Bilinear) | **30** | 24.91 ms | 44.94 ms | 9.60× | 94.6% | 9/25 (36%) | 100% | Single-query Cartesian superposition |
| `v3.11` ($O(1)$ CA, unnorm.) | **30** | 25.62 ms | 44.94 ms | 9.34× | 95.8% | 14/25 (56%) | 12/12 (100%) | Dead-GELU collapse ($s_{\max}=+140.5$) |
| `v3.11b` ($O(1)$ QK-RMSNorm CA) | **30** | **24.56 ms** | **43.71 ms** | **9.74×** (`6.38×` E2E) | 95.6% | 14/25 (56%) | 9/9 (100%) | $s_{\max}=3.47$, $\text{pre\_gelu\_pos}=1.8\%$ |

> **Key Takeaway:** Moving pointer keys into the cached prefix drops warm Stage-1 tokens to a constant `30` (`9.74×` Stage-1 / `6.38×` E2E speedup at `N=60`, `0%` hallucination), yet causes a **Cartesian-product superposition collapse** on heterogeneous 3–4 device commands (`M2/multi_hetero`: `100% → 36% → 56%`, where `100%` of false positives are same-room diagonal mis-bindings). Use $O(N)$ query-conditioned suffix keys whenever multi-target compositional binding is required.

<p align="center">
  <img src="docs/assets/fig5_prefix_key_transition.png" alt="O(N) Suffix vs O(1) Prefix-Key Phase Transition and Cartesian Superposition Mechanism" width="95%"/>
</p>

### 3. Counterfactual Ablation (`A4`) & Plan-A Anti-Overfit Diagnostic

| Panel / Variant | Setup | E2E (600) | Non-Esc (540) | Abstain | 3-Seed Flip | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A4 · Full PSD (`r2_fixed`)** | `cf=0.25`, `shuffle=On` (GUI 0.3B BF16) | 88.67% | 98.52% | 100.00% | 1.00% | Balanced calibrated abstention & order invariance |
| **A4 · `a4_cf000_shuffle_on`** | `cf=0.00`, `shuffle=On` | 73.33% | 71.11% | **0.00%** | 2.33% | Removing counterfactuals collapses abstention (`-15.34 pp` E2E) |
| **A4 · `a4_cf025_shuffle_off`** | `cf=0.25`, `shuffle=Off` | **95.17%** | **100.00%** | 100.00% | **0.33%** | Fixed-order ceiling (`+6.50 pp` vs. shuffled) |
| **Plan-A · `PSD W4A16 QAT`** | MCP 0.3B: Pre-Fix `64.00%` → Plan-A | **75.50%** | 81.48% | 97.33% | 11.22% | **`+11.50 pp`** via `epoch_1_mid`, `lr=5e-6`, $T=2.0$, unified `boundary` |
| **Plan-A · `AR+GBNF W4A16 QAT`** | MCP 0.3B: Pre-Fix `33.33%` → Plan-A | **65.00%** | 72.22% | 84.00% | 15.06% | **`+31.67 pp`** via PTQ validation floor preventing 2-ep QAT overfit |

> *Deferred Ablations Disclosure:* 7 remaining `0.3B` ablation reruns (`a4_cf000_shuffle_off`, `4× A2`, `2× A3`) were deferred upon hitting the A100 24h session cap and are intentionally excluded rather than mixing unmatched pre-fix `top1_top2` runs.

<p align="center">
  <img src="docs/assets/fig6_ablations_plana.png" alt="Clean 0.3B A4 Counterfactual Ablation and Plan-A Anti-Overfit Diagnostic" width="95%"/>
</p>

---

<a id="quickstart"></a>
## Quickstart

### Installation

```bash
git clone https://github.com/yes999zc/pointer-slot-decoding.git
cd pointer-slot-decoding
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,paper]"
```

### Zero-GPU Verification & Asset Pipeline

All unit tests, static lint checks, 5-gate anti-leakage / invariant audits, byte-exact LaTeX table & vector figure verification, and repository hygiene checks run locally on CPU:

```bash
# 1. Unit & integration test suite
pytest

# 2. Static lint check
ruff check src tests scripts

# 3. 5-gate pre-flight anti-leakage, STE, grammar, & official BFCL parity audit
python3 scripts/preflight_experiment_audit.py

# 4. Byte-exact verification of all 9 LaTeX tables/macros and 7 vector PDF figures
python3 experiments/scripts/generate_paper_assets.py --verify

# 5. Repository hygiene audit (size cap, forbidden binaries, zero private/secret leaks)
python3 scripts/check_repo_hygiene.py
```

---

<a id="repository-structure"></a>
## Repository Structure

```text
pointer-slot-decoding/
├── README.md                                # English storefront (this file)
├── README_zh.md                             # Simplified Chinese storefront (简体中文)
├── LICENSE                                  # Apache License 2.0
├── CITATION.cff                             # CFF 1.2.0 metadata (GitHub & Zenodo DOI)
├── pyproject.toml                           # Package definition & tooling config
├── configs/
│   ├── ablations/                           # A1-A4 ablation YAML configs
│   ├── official_bfcl/                       # Official BFCL v4 experiment configs
│   └── scales/                              # Multi-scale MCP & GUI experiment configs
├── docs/
│   ├── assets/                              # 7 high-DPI PNG figures for GitHub rendering
│   ├── METHODOLOGY.md                       # Mathematical & architectural specification
│   ├── ARXIV_OUTLINE.md                     # Paper structure & ablation matrix
│   └── MILESTONES.md                        # Phase roadmap
├── experiments/
│   ├── benchmark1_home_control/             # Read-only anonymized 4-bit MLX & C++ MNN aggregates
│   ├── phase4b_clean/                       # Canonical A100-40GB 4B MCP/GUI + 0.3B/4B Official BFCL v4 JSONs
│   ├── phase4b_clean_r2/                    # Canonical A100-40GB 0.3B Plan-A r2_fixed MCP/GUI/A4 JSONs
│   └── scripts/generate_paper_assets.py     # Deterministic LaTeX table, macro & figure generator
├── paper/
│   ├── main.tex                             # English arXiv LaTeX manuscript (v1.1.0)
│   ├── references.bib                       # Audited bibliography (see paper/CITATION_AUDIT.md)
│   ├── sections/                            # Modular manuscript sections (01-08)
│   ├── tables/                              # Auto-generated LaTeX tables & generated_macros.tex
│   ├── figures/                             # Auto-generated vector PDFs + native TikZ fig1
│   └── zh/                                  # Chinese reading edition (LaTeX + Markdown)
├── scripts/
│   ├── check_repo_hygiene.py                # Automated size/binary/privacy guardrail
│   ├── preflight_experiment_audit.py        # 5-gate zero-GPU invariant & anti-leakage audit
│   └── remote_run_*.py                      # Single-GPU training & evaluation runners
├── src/ptrslot/
│   ├── core/                                # Causal schema, pointer/cascade heads, slot decoder, STE/Self-OPD QAT
│   ├── backends/                            # Optional PyTorch <-> MLX numerical parity checks
│   ├── benchmarks/                          # MCP, GUI, Official BFCL v4 AST eval, read-only home importer
│   └── eval/                                # Calibration (ECE/Brier), permutation flip rate, leakage audit, latency
└── tests/                                   # Unit & end-to-end verification suite
```

---

<a id="arxiv-status"></a>
## arXiv Status & Endorsement

The `v1.1.0` preprint manuscript — complete with Zenodo archival DOI ([`10.5281/zenodo.25436808`](https://doi.org/10.5281/zenodo.25436808)), [compiled PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.1.0/Pointer-Slot-Decoding_arXiv_v1.1.0_PubFigs.pdf), and a clean `pdflatex` submission tarball — is ready for arXiv submission under **`cs.CL` / `cs.LG`**.  
If you are an eligible arXiv endorser and find this work valuable, an endorsement would be warmly appreciated — please reach out to **CONG ZHANG** at `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com`.

---

<a id="citation"></a>
## Citation

If you build upon Pointer-Slot Decoding (PSD), its benchmark suite, or the verified experiment pipeline, please cite:

```bibtex
@misc{zhang2026pointer,
  title         = {Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution},
  author        = {Zhang, Cong},
  year          = {2026},
  month         = dec,
  version       = {v1.1.0},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25436808},
  url           = {https://doi.org/10.5281/zenodo.25436808},
  note          = {Concept DOI: 10.5281/zenodo.25436807. Code and verified artifacts: https://github.com/yes999zc/pointer-slot-decoding}
}
```

**Author & Contact:** CONG ZHANG · Independent Researcher · `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com`  
Machine-readable metadata is also provided in [`CITATION.cff`](CITATION.cff).

---

## License & Responsible Disclosure

- **License:** Released under the [Apache License 2.0](LICENSE).
- **Privacy & Data Boundary:** This repository contains **zero private household datasets, zero real entity IDs, and zero raw user utterances**. All Benchmark #1 smart-home metrics in [`experiments/benchmark1_home_control/`](experiments/benchmark1_home_control/) are strictly read-only anonymized aggregate summaries, enforced automatically by [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py). All synthetic email addresses and IP ranges in [`src/ptrslot/benchmarks/`](src/ptrslot/benchmarks/) use reserved `.example` domains and synthetic RFC-1918 placeholders.

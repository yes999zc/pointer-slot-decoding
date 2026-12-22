<div align="center">

# Pointer-Slot Decoding (PSD)

### *Unified Single-Backbone, Single-KV Structured Execution for LLM Agents*

**[English](README.md) · [简体中文](README_zh.md)**

<p>
  <a href="https://psd.bakeyzhang.dev"><img src="https://img.shields.io/badge/Project_Page-psd.bakeyzhang.dev-0F766E.svg?logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://doi.org/10.5281/zenodo.25436807"><img src="https://zenodo.org/badge/github/1503899180.svg" alt="Zenodo DOI"></a>
  <a href="https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf"><img src="https://img.shields.io/badge/Paper_PDF-v1.2.1-0072B2.svg?logo=adobeacrobatreader&logoColor=white" alt="Paper PDF v1.2.1"></a>
  <a href="#arxiv-status"><img src="https://img.shields.io/badge/arXiv-In_Progress-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv In Progress"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563EB.svg" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Verified_Scales-0.3B_%26_4B-4F46E5.svg" alt="Verified Scales 0.3B & 4B"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Pytest-128_Passed-16A34A.svg?logo=pytest&logoColor=white" alt="Pytest 128 Passed"></a>
  <a href="https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/Hugging_Face-0.3B_MCP_Live-16A34A.svg?logo=huggingface&logoColor=white" alt="Hugging Face 0.3B MCP Live"></a>
  <a href="https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp"><img src="https://img.shields.io/badge/ModelScope-0.3B_MCP_Live-0F766E.svg" alt="ModelScope 0.3B MCP Live"></a>
</p>

**[Project Page](https://psd.bakeyzhang.dev) · [Paper PDF (`v1.2.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf) · [中文 PDF (`v1.2.1`)](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_zh.pdf) · [Release `v1.2.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1) · [HF Weights](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [HF MLX 4-bit](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [Why PSD?](#why-psd) · [Results](#main-results) · [Boundaries](#honest-scientific-boundaries) · [Quickstart](#quickstart) · [Citation](#citation)**

<br/>

<img src="docs/assets/psd_how_it_works_en.png" alt="How Pointer-Slot Decoding (PSD) Works — 4 Blocks, 1 Cache" width="96%"/>

<p><em><strong>TL;DR:</strong> One base LLM reads the query and tool catalog once into a single shared KV cache; a tiny 2–6 MB FP32 pointer + intent add-on either exits early in <strong>0 decoded tokens</strong> (3× faster) or locks the tool slot in-place so the same LLM fills only a short JSON call — with <strong>0%</strong> out-of-catalog hallucinations.</em></p>

</div>

---

<a id="news"></a>
## News & Roadmap

- **`2026-12-22` · Release `v1.2.1` — Camera-Ready Preprint (42 Live-Verified Citations), Phase 13 Top-Venue Controls & Phase 14 Pure-MLX 4-Bit Edge Bundle ([Release `v1.2.1`](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1)):**
  - **Phase 13 Hardening (`0` deferred ablations) & `v1.2.1` Literature Anchors:** Completed all 15 same-GPU A100/L4 ablations, 3-seed `0.3B` MCP variance study (`71.78±6.02%` vs. `72.00±6.44%` E2E tie; PSD leads Non-Esc `78.95% vs. 75.68%` & cuts 3-seed flips `1.49×`), matched Plan-A `4B` AR QAT control (`95.17%` vs. `97.17%` PSD QAT, `3.18×` lower flips), compiled C++ `xgrammar==0.2.9` latency control (`1.21×` MCP / `2.03×` GUI / `3.52×` abstain; `2.31–2.33`-tok eager A100 break-even), budget-aligned `0.3B`/`4B` Official BFCL v4 (`37.61%` / `60.08%`), zero-CU Stage-2 sequence-likelihood calibration (`7.46×` within-PSD ECE drop `0.3431 → 0.0460`), and 15 live-verified 2023–Dec 2026 anchor citations (42 total in `CITATION_AUDIT.md`). Download [English `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf), [Chinese `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_zh.pdf), and [Chinese Reading Edition (`v1.2.1`)](paper/zh/Pointer-Slot-Decoding_中文精读版_v1.2.md) (`12` auto-generated tables, `8` vector PDF figures).
  - **Phase 14 Standalone Pure-MLX 4-Bit Edge Bundle Live:** Published turnkey zero-PyTorch packed 4-bit MLX weights on **[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit)** and **[ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit)** ([`mlx_runtime.py`](src/ptrslot/backends/mlx_runtime.py), [`export_mlx_4bit.py`](scripts/export_mlx_4bit.py), [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py), [`EDGE_MLX_BENCH_REPORT.md`](docs/EDGE_MLX_BENCH_REPORT.md)) — **`169.15 MiB`** bundle (`428.4 MiB` RSS + `1,166.6 MiB` Metal peak on `N=600`), **`68.83%`** PTQ-floor E2E (`80.50%` Tool-ID, `100.00%` abstain, `0.00%` halluc., `96.88%` MPS parity), and M2 Ultra same-hardware 4-bit AR vs. PSD break-even (`~5–6` saved tokens; `1.10×` parallel 2-tool speedup).
- **`2026-12-20` · Open-Source Weights Live (`0.3B MCP + PSD`, Apache-2.0) & Release `v1.1.1`:** Verified `MNN-Pocket-0.3B` checkpoints (`BF16` + `W4A16` + `2.04 MB` FP32 heads) are **LIVE** on **[Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp)** and **[ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)**, alongside Concept DOI [`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807) and bilingual project page **[psd.bakeyzhang.dev](https://psd.bakeyzhang.dev)**.
- **`In Progress` · arXiv Preprint (`cs.CL` / `cs.LG`):** Clean `v1.2` `pdflatex` submission bundle verified; endorsement warmly welcomed ([details](#arxiv-status)).

---

<a id="why-psd"></a>
## Why PSD? At a Glance

Structured execution in LLM agents is split between **prefill-only decision models** (fast, zero output tokens, but cannot emit free-form JSON arguments or repeated tool chains) and **autoregressive constrained decoding** (`AR+GBNF` / Trie — grammatically valid, but suffers near-neighbor prefix confusion, catalog-order flips, and 4-bit fragility on compact models). **PSD unifies both inside one standard causal backbone and one KV cache:**

| Dimension | PSD Highlight (`v1.2` Verified) | Verified Scope |
| :--- | :--- | :--- |
| **Near-Neighbor Catalogs (`K = 32–36`)** | **4B MCP QAT `97.17%`** vs. matched Plan-A 4B AR QAT `95.17%` (`+2.00 pp`, `p=0.0712`; **`3.18×` lower flips** `2.17% vs. 6.89%`) · **0.3B MCP 3-seed QAT** ties overall E2E (`71.78±6.02% vs. 72.00±6.44%`) while leading Non-Esc (`78.95% vs. 75.68%`), Tool-ID (`82.67% vs. 77.78%`), Abstain (`98.44% vs. 79.11%`), and **`1.49×` lower flips** (`-33.1%`) · **4B GUI QAT `100.00%`** (`540/540`) Non-Esc & **`0.00%`** flip | `MNN-Pocket-0.3B` & `Qwen3-4B`, `A100-40GB` |
| **Compiled C++ XGrammar & 0-Token Exit** | **`1.21×`** MCP · **`2.03×`** GUI · **`3.52×`** abstain vs. compiled C++ `xgrammar==0.2.9` (`2.31–2.33`-tok A100 break-even) · **`2.36×–2.58×`** GUI & **`3.05×–3.42×`** abstain vs. Python GBNF | Synchronized A100 3-slice + `xgrammar==0.2.9` |
| **Zero-CU Stage-2 Calibration** | **`7.46×` within-PSD ECE drop** on 4B BFCL (`0.3431 → 0.0460`, `Err@0.9 37.24% → 5.63%`, `Cov@≤5% 0.00% → 27.10%` via `seq_prod`); `geom_mean` leads strict `Cov@≤1%` tail (`7.77% > 4.41%` @ 4B; `11.00% > 2.83%` @ 0.3B) | Zero-retrain Stage-2 log-prob calibration |
| **Real Packed 4-Bit Edge Runtime** | **Standalone Pure-MLX MCP (`K=32`, zero PyTorch):** **`169.15 MiB`** bundle · `428.4 MiB` RSS + `1,166.6 MiB` Metal peak · `68.83%` PTQ-floor E2E · M2 Ultra `~5–6`-tok break-even (`1.10×` parallel) · **Smart-Home MLX `98.33%`** (`0.00%` Entity Flip / `2.50%` E2E Flip) · **C++ MNN `99.2%`** (`25/25` hetero) | Real packed 4-bit Apple MLX & C++ MNN CPU |
| **Safety & Overhead** | **`0.00%`** out-of-catalog hallucination across all PSD rows · zero custom 2D masks · zero vocab expansion · tiny FP32 heads (**`2.04 MB`** @ `0.3B`; **`5.90 MB`** / `0.0367%` @ `4B`) | All 4 domains (`0.3B` & `4B`) |

<details>
<summary><strong>Empirical Diagnosis: Why Unconstrained 4-Bit AR & Trie Masking Break Down (Figure)</strong></summary>

<br/>

<p align="center">
  <img src="docs/assets/fig_diagnosis.png" alt="Empirical Diagnosis: Quantization Asymmetry and Trie Near-Neighbor Prefix Collapse" width="92%"/>
</p>

On Benchmark #1 (`eval_120`, real 4-bit Apple MLX), 4-bit PTQ triples unconstrained `0.3B` AR hallucination (`3.33% → 10.00%`) and spikes 3-seed permutation flips to `45.0%`, whereas a bilinear pointer head holds `96.7%` (`0.0%` hallucination). Adding Trie masking eliminates hallucination but collapses `84.6%` (`11/13`) of residual `Qwen3-0.6B` errors into near-neighbor sibling tools.

</details>

---

<a id="architecture"></a>
## Architecture

<p align="center">
  <img src="docs/assets/fig1_architecture.png" alt="Pointer-Slot Decoding (PSD) Single-Backbone, Single-KV Architecture" width="96%"/>
</p>

PSD runs on any standard causal decoder (`MNN-Pocket-0.3B`, `Qwen3-4B`) with **zero custom 2D masks** and **zero vocabulary expansion** (reusing existing reserved control tokens with deterministic input escaping):

| Stage | What Happens | Guarantee |
| :--- | :--- | :--- |
| **Stage 1A · Cacheable Prefix + Sentinels** | Reuses bit-identical catalog prefix KV (`STATE + #0..#(K-1)`), appends escaped query & labeled option sentinels (`<\|box_start\|>#i id [label]<\|box_end\|>`), and scores `NONE` + `K` slots with a lightweight FP32 unit-RMSNorm pointer head. | Constant warm prefix reuse; `2.04 MB` (`0.3B`) / `5.90 MB` (`4B`) FP32 add-on |
| **Stage 1B · Boundary-Margin Gate (`Δ_bnd`)** | In strict causal `entity_first` order, a compact FP32 cascade MLP reads `RMS(h_rt)`, pointer probabilities, active-slot count, and `Δ_bnd = min(H) - max(M)` to route `exec` / `abstain` / `escalate`. | **0 decoded tokens** on `abstain` / `escalate` (`3.05×–3.42×` faster) |
| **Stage 2 · Single-KV Pinned Slot Decode** | Reuses the exact Stage-1 KV cache without re-prefilling, deterministically pins chosen slot IDs (`#05={...}`, multi-tool, or repeated `#05=[{...},{...}]`), and decodes only short grammar-constrained JSON arguments. | **0.00%** out-of-catalog hallucination; 4× fewer Stage-2 tokens on GUI |

Training stabilizes low-bit execution via `25%` length-preserving candidate-deletion counterfactuals, dynamic catalog permutation, Pointer-KL Anchored Joint Finetuning (Stage 3B), and W4A16 STE Reverse-KL Self-OPD QAT with unfrozen FP32 Stage-1 heads (Stage 3C). See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for the full mathematical specification.

---

<a id="main-results"></a>
## Main Results

All numbers match [`paper/tables/*.tex`](paper/tables/) (`12` generated `.tex` files) and [`paper/tables/generated_macros.tex`](paper/tables/generated_macros.tex) **byte-for-byte** (`v1.2_Hardened_03B_4B` verified scope: Phase 4B + Phase 13 Route A/B + Phase 14 MLX; zero `8B` rows, zero prompt leakage, `0.00%` hallucination across all constrained/PSD rows).

### Headline Comparison (`v1.2` W4A16 QAT & Real Packed 4-Bit Edge)

| Benchmark & Scale | Hardware / Quant | `PSD` E2E (Non-Esc) | `AR+GBNF` E2E (Non-Esc) | `PSD` vs. `AR` Δ | 3-Seed Flip (`PSD` / `AR`) | Warm Speedup (`Exec` / `Abst.`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MCP (`K=32`) · 0.3B (3-Seed)** | A100 · W4A16 QAT† (`{42,43,44}`) | 71.78±6.02% (**`78.95±6.06%`**) | 72.00±6.44% (`75.68±3.34%`) | Tie E2E / **`+3.27 pp`** Non-Esc | **10.59%** / 15.84% (**`1.49×`**) | `0.97×` / **`3.05×`** (`s=42`) |
| **MCP (`K=32`) · 4B (Plan-A)** | A100 · W4A16 QAT† (Track 3) | **97.17%** (`96.85%`) | 95.17%§ (`94.63%`) | **`+2.00 pp`** (`p=0.0712`)§ | **2.17%** / 6.89% (**`3.18×`**) | **`1.21×`** XGr / **`3.52×`** XGr |
| **GUI (`K=36`) · 0.3B** | A100 · W4A16 QAT† | **88.00%** (`97.78%`) | 81.00% (`90.00%`) | **`+7.00 pp`** | **1.61%** / 2.50% | **`2.58×`** / **`3.25×`** |
| **GUI (`K=36`) · 4B** | A100 · W4A16 QAT† | 95.17% (**`100.00%`**) | **98.50%**‡ (`98.33%`) | **`+1.67 pp`** Non-Esc | **0.00%** / 1.00% | **`2.03×`** XGr / **`3.52×`** XGr |
| **MCP (`K=32`) · 0.3B Edge** | **Pure-MLX 4-bit (M2 Ultra)** | **68.83%** (PTQ-floor*, `80.50%` ID) | Same-HW 4-bit AR control | `96.88%` MPS parity | `100.0%` Abst. / `0.00%` Halluc. | **`1.10×`** par. (`~5–6` tok break-even) |
| **Smart-Home `eval_120` · 0.3B** | **Real 4-bit MLX** | **98.33%** fixed (`95.00%` raw) | — | **`100.00%`** entity | **0.00%** Entity (`2.50%` E2E) | **`51.55 ms`** (`169.14 MB` disk) |
| **Smart-Home `eval_500` · 0.3B** | **Real 4-bit C++ MNN** | **99.2%** (`25/25` hetero) | — | **`0.00%`** halluc. | **0.0%** same-room FP | `278.89 ms` @ `N=60` CPU |

> **† Quantization & Compiled Grammar Control:** CUDA W4A16 rows use `simulated_bf16_fake_quant` (group-64 affine fake quant, `is_real_int4_kernel=False`). Track 4 verifies latency against compiled C++ **`xgrammar==0.2.9`** on `Qwen3-4B` (canonical token-matched projections **`1.21×`** MCP, **`2.03×`** GUI, **`3.52×`** Abstain; break-even `2.31–2.33` saved tokens on A100; we explicitly do not headline the untrained-model `{}` `4.82×` artifact). Real packed 4-bit kernels (`is_real_int4_kernel=True`) are validated on standalone pure-MLX (`169.15 MiB`, zero PyTorch) and C++ MNN.  
> **§ 4B MCP Track 3 Matched Plan-A Control:** Adding matched Plan-A guards (`epochs_3c=1`, `lr=5e-6`, `T=2.0`, `ptq_valid_floor`) lifts 4B `AR+GBNF QAT` from unfloored `91.00%` to **`95.17%`** (`94.63%` Non-Esc, `98.72%` Arg-EM). Against this matched control, 4B `PSD QAT` (`97.17%`) retains `+2.00 pp` E2E (paired McNemar `p=0.0712`), **`3.18×` lower 3-seed flips** (`2.17%` vs. `6.89%`), and `100.00%` vs. `84.00%` abstention, while 4B AR QAT leads Arg-EM (`98.72%` vs. `95.64%`, `p=0.0095`).  
> **‡ Non-Escalation Slice (`N=540`) & 0.3B 3-Seed Note:** On `0.3B` MCP, 3-seed `{42,43,44}` QAT is an overall E2E tie (`71.78±6.02%` vs. `72.00±6.44%`) due to 0.3B synthetic `escalate` variance, while PSD leads Non-Esc (`78.95±6.06% vs. 75.68±3.34%`, McNemar `p=0.0005` on `{43,44}`), Tool-ID (`82.67% vs. 77.78%`), Abstain (`98.44% vs. 79.11%`), and cuts flips by **`1.49×`** (`-33.1%`, `10.59% vs. 15.84%`). At `4B` scale, PSD eliminates 0.3B escalate collapse on MCP (`100.00%`) and reaches **`100.00%` (`540/540`)** Non-Esc & **`0.00%`** flips on 4B GUI.  
> **\* Phase 14 Pure-MLX Bundle:** `169.15 MiB` (`162.60 MiB` packed `uint32` backbone + `1.95 MiB` FP32 heads + `4.60 MiB` tokenizer/meta), `428.4 MiB` RSS + `1,166.6 MiB` Metal peak on `N=600` (`402.9 MiB` RSS + `415.7 MiB` Metal in demo), `PTQ-floor` provenance exported from HF 0.3B MCP (`abstain 30.46 ms AR vs. 39.49 ms PSD [0.77×]`, `natural 94.99 ms AR vs. 96.84 ms matched / 84.96 ms live PSD [0.98×/1.12×]`, `parallel 243.48 ms AR vs. 221.54 ms PSD [1.10×]`).

<p align="center">
  <img src="docs/assets/fig2_cross_domain_03b_4b.png" alt="0.3B to 4B Accuracy-Latency Scaling on Unseen MCP and GUI Benchmarks" width="95%"/>
</p>
<p align="center"><em><strong>Figure 2 — Cross-Domain Accuracy–Latency Pareto Frontier (0.3B → 4B, A100-40GB):</strong> Includes the Track 3 matched Plan-A 4B AR QAT control (<code>95.17%</code> star) alongside the 0.3B seed=42 trajectory (3-seed E2E tie; PSD leads Non-Esc &amp; flip stability).</em></p>

<p align="center">
  <img src="docs/assets/fig7_v12_calibration_and_breakeven.png" alt="v1.2 Stage-2 Sequence-Likelihood Calibration and Compiled C++ XGrammar plus M2 Ultra 4-Bit MLX Break-Even" width="95%"/>
</p>
<p align="center"><em><strong>Figure 7 (New in <code>v1.2</code>) — Stage-2 Calibration &amp; Compiled C++ XGrammar / Real 4-Bit MLX Break-Even:</strong> Left: zero-CU Stage-2 <code>seq_prod</code> cuts within-PSD 4B BFCL ECE by <code>7.46×</code> (<code>0.3431 → 0.0460</code>) and lifts <code>Cov@≤5%</code> from <code>0.00% → 27.10%</code>, while <code>geom_mean</code> preserves strict <code>Cov@≤1%</code> tail coverage (<code>7.77% &gt; 4.41%</code>). Right: compiled C++ <code>xgrammar==0.2.9</code> (<code>1.21×</code> MCP / <code>2.03×</code> GUI / <code>3.52×</code> Abstain; <code>2.31–2.33</code>-tok break-even) alongside real 4-bit M2 Ultra MLX (<code>~5–6</code>-tok break-even, <code>1.10×</code> parallel).</em></p>

<details>
<summary><strong>Full 28-Row A100-40GB Cross-Domain Table (BF16 / W4A16 PTQ / W4A16 QAT / Pointer-Only)</strong></summary>

<br/>

Matched full-parameter W4A16 QAT budgets (`MNN-Pocket-0.3B` Plan-A `r2_fixed`; `Qwen3-4B` `bf16_sr_full`) with synchronized 3-slice latency (`torch.cuda.synchronize()`):

| Benchmark & Scale | Paradigm & Precision | E2E (600) | Non-Esc (540) | 3-Seed Flip | OOF ECE | Exec w.p50 (ms) | Abst. w.p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MCP (`K=32`) · 0.3B** | `AR+GBNF (BF16)` | 71.67% | 78.89% | 17.72% | 0.1981 | 1265.6 | 211.8 |
| | `AR+GBNF (W4A16 PTQ†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1262.7 | 207.6 |
| | `AR+GBNF (W4A16 QAT†)` | 65.00% | 72.22% | 15.06% | 0.2637 | 1267.5 | 207.5 |
| | `Pointer-Only (BF16)` | 24.83% | 27.59% | 7.17% | 0.6718 | 69.3 | 69.0 |
| | `PSD (BF16)` | **78.67%** | **87.41%** | 8.89% | 0.1338 | 981.0 | 63.7 |
| | `PSD (W4A16 PTQ†)` | 72.67% | 80.74% | 9.39% | 0.1743 | 1200.5 | 64.9 |
| | `PSD (W4A16 QAT†)` | **75.50%** | 81.48% | 11.22% | 0.1655 | 1312.5 | **68.0** (`3.05×`) |
| **MCP (`K=32`) · 4B** | `AR+GBNF (BF16)` | **97.67%** | 97.41% | 3.06% | 0.0138 | 1469.7 | 238.5 |
| | `AR+GBNF (W4A16 PTQ†)` | 96.83% | 96.48% | 3.61% | 0.0204 | 1452.8 | 236.8 |
| | `AR+GBNF (W4A16 QAT unfloored†)` | 91.00% | 90.00% | 7.78% | 0.0124 | 1454.7 | 239.3 |
| | `AR+GBNF (W4A16 QAT Plan-A†, Track 3)` | 95.17% | 94.63% | 6.89% | 0.0119 | 1445.6 | 235.5 |
| | `Pointer-Only (BF16)` | 32.00% | 27.78% | 3.67% | 0.6624 | 72.7 | 73.8 |
| | `PSD (BF16)` | 95.83% | **98.70%** | 3.17% | 0.0251 | 1257.0 | 72.7 |
| | `PSD (W4A16 PTQ†)` | 96.17% | 98.33% | 3.78% | 0.0283 | 1273.2 | 74.5 |
| | `PSD (W4A16 QAT†)` | **97.17%** | 96.85% | **2.17%** | 0.0283 | 1291.4 | **74.3** (`3.22×`) |
| **GUI (`K=36`) · 0.3B** | `AR+GBNF (BF16)` | 80.50% | 89.44% | 2.06% | 0.1743 | 604.6 | 206.1 |
| | `AR+GBNF (W4A16 PTQ†)` | 81.00% | 90.00% | 2.17% | 0.1503 | 627.1 | 207.9 |
| | `AR+GBNF (W4A16 QAT†)` | 81.00% | 90.00% | 2.50% | 0.1689 | 611.0 | 209.0 |
| | `Pointer-Only (BF16)` | 48.50% | 53.89% | 0.89% | 0.3905 | 63.2 | 62.8 |
| | `PSD (BF16)` | **88.67%** | **98.52%** | 1.00% | 0.0588 | 228.7 | 63.2 |
| | `PSD (W4A16 PTQ†)` | 87.50% | 97.22% | 1.89% | 0.0687 | 236.8 | 64.9 |
| | `PSD (W4A16 QAT†)` | **88.00%** | 97.78% | 1.61% | 0.0775 | **237.1** (`2.58×`) | **64.4** (`3.25×`) |
| **GUI (`K=36`) · 4B** | `AR+GBNF (BF16)` | 94.33% | 99.44% | 2.06% | 0.0495 | 617.6 | 230.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 90.00% | 99.07% | 2.89% | 0.0909 | 611.7 | 225.2 |
| | `AR+GBNF (W4A16 QAT†)` | **98.50%** | 98.33% | 1.00% | 0.0219 | 614.3 | 228.7 |
| | `Pointer-Only (BF16)` | 53.17% | 55.00% | 1.56% | 0.4275 | 71.7 | 72.7 |
| | `PSD (BF16)` | 93.50% | 99.81% | 1.17% | 0.0242 | 258.0 | 71.4 |
| | `PSD (W4A16 PTQ†)` | 91.67% | 98.52% | 1.11% | 0.0394 | 256.6 | 72.8 |
| | `PSD (W4A16 QAT†)` | 95.17% | **100.00%** | **0.00%** | **0.0065** | **259.9** (`2.36×`) | **71.6** (`3.20×`) |

</details>

<details>
<summary><strong>Synchronized 3-Slice Warm Latency Breakdown (Figure 3)</strong></summary>

<br/>

<p align="center">
  <img src="docs/assets/fig3_latency_3slice.png" alt="Synchronized 3-Slice Warm Latency Breakdown on A100-40GB" width="95%"/>
</p>

Strictly separating `exec_matched_catalog` from `abstain_early_exit` exposes **`2.36×–2.58×`** warm GUI execution speedup (4× fewer Stage-2 tokens: `2.97` vs. `11.88` at `4B`; `3.19` vs. `12.66` at `0.3B`) and consistent **`3.05×–3.42×`** zero-token abstention early exit across every task and scale.

</details>

<details>
<summary><strong>Full Real Packed 4-Bit Apple MLX Smart-Home Table (Round 3 <code>eval_120</code> &amp; Provisional <code>v3.8_clean</code>)</strong></summary>

<br/>

Strictly read-only anonymized edge aggregates on `MNN-Pocket-0.3B` (`2.04 MB` FP32 heads, real packed 4-bit `real_int4_mlx`, `is_real_int4_kernel=True`):

| Benchmark Snapshot | Variant (Real MLX Runtime) | E2E Raw | E2E Fixed | Entity / M1 | Halluc. | 3-Seed Flip | OOF ECE | Disk (MB) | Peak RSS | Warm p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 3 `eval_120`** *(10 tools)* | `PSD BF16` | 91.67% | 95.00% | 96.67% | 0.00% | 4.17% | 0.0379 | 584.13 | 824.92 MB | 61.93 ms |
| | `PSD 4-bit PTQ` | 90.83% | 94.17% | 95.83% | 0.00% | 6.67% | 0.0480 | 169.14 | 397.84 MB | 52.62 ms |
| | `PSD 4-bit Self-OPD QAT` | **95.00%** | **98.33%** | **100.00%** | 0.00% | **0.00%** | **0.0183** | 169.14 | 395.69 MB | **51.55 ms** |
| **Provisional `v3.8_clean` `eval_500`*** *(17 tools)* | `PSD BF16` | — | 97.8% | 98.75% | 0.00% | 0.0% | 0.0114 | 584.14 | 851.14 MB | 62.29 ms |
| | `PSD 4-bit PTQ` | — | 96.6% | 96.25% | 0.00% | 0.0% | 0.0117 | 169.15 | 400.05 MB | 47.29 ms |
| | `PSD 4-bit QAT + Policy` | — | **98.4%** | **98.75%** | 0.00% | **0.0%** | **0.0054** | 169.15 | **382.22 MB** | **50.53 ms** |

> *\*`v3.8_clean` Transparency:* Flagged `all_redlines_passed=false` due to a safety-refusal phrasing sub-slice (`85.0%` exact wording, `0` prompt-injection penetrations) and a strict `0.5%` commercial release high-confidence error gate (`0.6% > 0.5%`). Round 3 `PSD 4-bit Self-OPD QAT` also achieves `100.0%` on anonymized real-home test cases.

</details>

---

<a id="honest-scientific-boundaries"></a>
## Honest Scientific Boundaries & Diagnostics

We report negative results, scope limits, and pre-fix diagnostic regressions alongside positive wins:

| Boundary / Negative Result | Headline Finding | Root Cause & Engineering Guidance |
| :--- | :--- | :--- |
| **1. Official BFCL v4 (`N=476`) & Calibration** | Budget alignment lifts `0.3B` PSD QAT to **`37.61%`** (parity with canonical 5-ep AR `37.18%` and B-3a 8-ep AR QAT `38.66%`, paired McNemar `p=0.6353`; `0.00 pp` 4-bit drop) and `4B` PSD QAT to **`60.08%`**, yet 4B still trails canonical 4-ep AR (`64.92%`/`65.55%`) by **`-4.84 / -5.47 pp`** (while 6-ep AR overfits to `61.76%`/`59.87%`). Zero-CU Stage-2 `seq_prod` cuts within-PSD 4B ECE by **`7.46×`** (`0.3431 → 0.0460`). | Small catalogs (`K=2–4`) with deep nested JSON gain little from pointer disambiguation over pretrained JSON priors. Use `seq_prod` for overall ECE & `Cov@≤5%` (`0% → 27.10%`), and `geom_mean` for strict `Cov@≤1%` (`7.77% > 4.41%` @ 4B; `11.00% > 2.83%` @ 0.3B). `100.00%` parity with `bfcl-eval==2026.3.23`. |
| **2. `O(N)` Suffix vs. `O(1)` Prefix-Key & Edge Break-Even** | Moving pointer keys into cached prefix cuts warm Stage-1 tokens to `30` (`9.74×` S1 / `6.38×` E2E speedup @ `N=60`), but collapses multi-target binding (`M2/multi_hetero`: `100% → 36% → 56%`). On real 4-bit M2 Ultra MLX, PSD breaks even at `~5–6` saved tokens (`1.10×` parallel) vs. `2.31–2.33` tokens on A100 C++ XGrammar. | **Cartesian-product superposition** + `Dead-GELU` (`100%` of FPs are same-room diagonal mis-bindings). Keep `O(N)` query-conditioned suffix keys for compositional multi-target control. |
| **3. Complete Ablations (`0` Deferred) & 0.3B Variance** | All 15 A100/L4 ablations are now complete. Removing counterfactuals (`cf=0`) drops GUI abstention `100% → 0%` (`-15.34 pp`), and freezing Stage-1 heads in QAT (`a3_freeze_stage1`) consistently hurts across GPUs (A100 `65.67%` QAT vs. Full QAT `75.50%`, `-9.83 pp` PTQ-floor fallback; L4 `69.17%` QAT / `64.67%` PTQ vs. `70.67%` BF16). | Single-seed 0.3B E2E variance is `±7.56 pp`, so single-seed `margin`/`RMSNorm`/`KL` E2E deltas are inconclusive without multi-seed sweeps (note A100 `a3_no_kl_anchor` QAT Non-Esc `80.19%` trails Full QAT `81.48%`). |
| **4. `0.3B` Template Scope vs. Open Colloquial Inputs (`BFCL v3 live` OOD)** | The released `0.3B` MCP checkpoints are trained only on `2,400` synthetic **English** templated queries (`3` rigid `server + op + k=v` templates/split; zero Chinese, zero natural colloquial corpora, flat args). In a zero-training OOD check on public **`BFCL v3 live`** (`n=2,190`, `mean K=2.93`, `TEST` split `n=1,122`), default exec coverage collapses to **`0.6%`**, single-score `AUROC` drops to **`0.32–0.54`** (`0.317–0.539`), and validation-fitted recalibration cannot rescue it (`p_exec@FPR≤5%`: `3.7%` coverage / `51.2%` risk; `AURC 0.57–0.62` vs. accept-all `0.61`), even though ungated pointer top-1 retains **`66.3%`** vs. `42.1%` random. | **Do not treat a `0.3B` templated checkpoint as a zero-shot general-purpose assistant.** Stage-1 `NONE`/abstain saturates under distribution shift, so threshold tuning without retraining fails. Practical `0.3B` deployment requires closed/vertical **domain-specialized training data** (as in Benchmark #1 smart-home control: `98.33%` / `98.4%` in **text-only** real 4-bit MLX, without ASR semantic rewriting) using PSD's built-in **LoRA (`r=32, alpha=64` on `q/k/v/o/gate/up/down`) + unfrozen FP32 Stage-1 heads (`2.04 MB`)** recipe in Stage 3A/3B (keep Stage-1 heads unfrozen in Stage-3C QAT; heads-only is for quick probes only). Always enforce destructive-action, path, and permission limits in an **external policy layer**. |

<details>
<summary><strong>1. Full Official BFCL v4 Table &amp; Figure 4 (<code>N_test=476</code>, 100.00% Official Parity)</strong></summary>

<br/>

Zero `bfcl_category=` prompt leakage, `schema_disjoint` splits (`1,177` train / `240` valid / `476` test), oracle AST ceiling `99.89%`, `0/1,893` evaluator disagreements:

| Scale | Paradigm & Precision | AST Acc | Irrel. | S1 Raw ID | 3-Seed Flip | Exec w.p50 (ms) | Abst. w.p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3B** | `AR+GBNF (BF16)` | **37.18%** | 100.00% | 77.52% | 28.29% | 1154.7 | 182.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 37.18% | 98.33% | 80.46% | 31.02% | 1051.6 | 181.5 |
| | `AR+GBNF (W4A16 QAT†)` | 35.71% | 100.00% | 77.10% | 27.38% | 1161.8 | 182.9 |
| | `Pointer-Only (BF16)` | 12.61% | 100.00% | 88.24% | 7.42% | 58.0 | 53.5 |
| | `PSD (BF16)` | 29.83% | 100.00% | 88.24% | 38.66% | 848.6 | 53.9 |
| | `PSD (W4A16 PTQ†)` | 23.53% | 100.00% | 86.55% | 41.39% | 756.0 | 55.3 |
| | `PSD (W4A16 QAT†)` | 34.87% (`+11.34 pp` vs. PTQ) | 100.00% | **91.18%** | 36.48% | 961.7 | **55.5** (`3.30×`) |
| | `AR+GBNF (8-ep BF16 / QAT, B-3a)` | **39.50%** / 38.66% | 100.00% / 100.00% | 78.57% / 77.31% | 27.66% / 25.91% | — | — |
| | `PSD (Aligned 5-ep BF16 / QAT, Track 2)` | 37.61% / 37.61% | 100.00% / 100.00% | 88.24% / 90.55% | 35.99% / 31.86% | — | — |
| **4B** | `AR+GBNF (Canonical 4-ep BF16)` | 64.92% | 96.67% | 95.59% | 15.41% | 1463.4 | 233.2 |
| | `AR+GBNF (Canonical 4-ep W4A16 PTQ†)` | **65.55%** | 98.33% | 96.22% | 15.34% | 1518.7 | 232.8 |
| | `AR+GBNF (Canonical 4-ep W4A16 QAT†)` | 57.56% | 100.00% | 89.50% | 15.27% | 1459.1 | 235.8 |
| | `Pointer-Only (BF16)` | 12.39% | 98.33% | 95.59% | 2.45% | 70.0 | 67.8 |
| | `PSD (Canonical 2-ep BF16)` | 57.98% | 98.33% | 95.59% | 20.17% | 1426.9 | 68.5 |
| | `PSD (Canonical 2-ep W4A16 PTQ†)` | 56.09% | 98.33% | 95.80% | 21.22% | 1489.1 | 69.4 |
| | `PSD (Canonical 2-ep W4A16 QAT†)` | 58.61% (`+2.52 pp` vs. PTQ) | 100.00% | 95.80% | 17.02% | 1417.0 | **68.9** (`3.42×`) |
| | `AR+GBNF (6-ep BF16 / QAT, B-3b)` | 61.76% / 59.87% | 100.00% / 100.00% | 92.02% / 91.39% | 16.04% / 18.00% | — | — |
| | `PSD (Aligned 4-ep BF16 / QAT, B-3b)` | 59.24% / **60.08%** | 100.00% / 100.00% | **97.69%** / **96.43%** | 18.14% / 16.53% | — | — |

<p align="center">
  <img src="docs/assets/fig4_official_bfcl.png" alt="Clean Official BFCL v4 Precision Trajectory and Subset Breakdown" width="95%"/>
</p>

</details>

<details>
<summary><strong>2. Full <code>O(N)</code> vs. <code>O(1)</code> Prefix-Key Phase Transition Table &amp; Figure 5 (Real 4-Bit C++ MNN)</strong></summary>

<br/>

Real 4-bit C++ MNN (`MNN-Pocket-0.3B`, Apple Silicon CPU, `--threads 8 --warm-prefix`, `N=60` active entities):

| Architecture (4-bit C++ MNN) | Fwd Tok (`N=60`) | S1 p50 (`N=60`) | E2E p50 (`N=60`) | S1 Speedup | `eval_500` | `M2/multi_hetero` | Same-Room FP | Forensic Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3.9_clean` (`O(N)` Suffix) | 334 | 239.18 ms | 278.89 ms | 1.00× | **99.2%** | **25/25 (100%)** | 0% | Query-conditioned keys `h_k` |
| `v3.10` (`O(1)` Bilinear) | **30** | 24.91 ms | 44.94 ms | 9.60× | 94.6% | 9/25 (36%) | 100% | Single-query Cartesian superposition |
| `v3.11` (`O(1)` CA, unnorm.) | **30** | 25.62 ms | 44.94 ms | 9.34× | 95.8% | 14/25 (56%) | 12/12 (100%) | Dead-GELU collapse (`s_max = +140.5`) |
| `v3.11b` (`O(1)` QK-RMSNorm CA) | **30** | **24.56 ms** | **43.71 ms** | **9.74×** (`6.38×` E2E) | 95.6% | 14/25 (56%) | 9/9 (100%) | `s_max = 3.47`, `pre_gelu_pos = 1.8%` |

<p align="center">
  <img src="docs/assets/fig5_prefix_key_transition.png" alt="O(N) Suffix vs O(1) Prefix-Key Phase Transition and Cartesian Superposition Mechanism" width="95%"/>
</p>

</details>

<details>
<summary><strong>3. Full Counterfactual Ablation (<code>A4</code>) &amp; Plan-A Anti-Overfit Table &amp; Figure 6</strong></summary>

<br/>

| Panel / Variant | Setup | E2E (600) | Non-Esc (540) | Abstain | 3-Seed Flip | Key Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **A4 · Full PSD (`r2_fixed`)** | `cf=0.25`, `shuffle=On` (GUI 0.3B BF16) | 88.67% | 98.52% | 100.00% | 1.00% | Balanced calibrated abstention & order invariance |
| **A4 · `a4_cf000_shuffle_on`** | `cf=0.00`, `shuffle=On` | 73.33% | 71.11% | **0.00%** | 2.33% | Removing counterfactuals collapses abstention (`-15.34 pp` E2E) |
| **A4 · `a4_cf025_shuffle_off`** | `cf=0.25`, `shuffle=Off` | **95.17%** | **100.00%** | 100.00% | **0.33%** | Fixed-order ceiling (`+6.50 pp` vs. shuffled) |
| **Plan-A · `PSD W4A16 QAT`** | MCP 0.3B: Pre-Fix `64.00%` → Plan-A | **75.50%** | 81.48% | 97.33% | 11.22% | **`+11.50 pp`** via `epoch_1_mid`, `lr=5e-6`, `T=2.0`, unified `boundary` |
| **Plan-A · `AR+GBNF W4A16 QAT`** | MCP 0.3B: Pre-Fix `33.33%` → Plan-A | **65.00%** | 72.22% | 84.00% | 15.06% | **`+31.67 pp`** via PTQ validation floor preventing 2-ep QAT overfit |

<p align="center">
  <img src="docs/assets/fig6_ablations_plana.png" alt="Clean 0.3B A4 Counterfactual Ablation and Plan-A Anti-Overfit Diagnostic" width="95%"/>
</p>

</details>

---

<a id="model-zoo"></a>
## Open-Source Model Zoo

All model binaries are hosted on **Hugging Face** and **ModelScope** (never stored in Git); runnable inference examples live in [`examples/`](examples/):

| Checkpoint | Base Backbone | External FP32 Heads | Benchmark (`K=32`) | Verified L4 Metrics (`N=600`) | Download & Demo |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **PSD-0.3B-MCP** *(Apache-2.0)* | `taobao-mnn/MNN-Pocket-0.3B` (`361.6M`) | **`2.04 MB`** (`509,984` params) | Multi-Server MCP (`bfcl_mcp`) | BF16 **`74.67%`** E2E / W4A16† `70.00%` · **`0.00%`** halluc. · **`100.00%`** abstain (`105–126 ms`, `0` tok on Mac MPS) | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp) · [`demo_mcp_03b.py`](examples/demo_mcp_03b.py) |
| **PSD-0.3B-MCP Pure-MLX 4-Bit** *(Apache-2.0)* | Packed `uint32` `MNN-Pocket-0.3B` (`162.60 MiB`) | **`1.95 MiB`** FP32 (`169.15 MiB` total) | Multi-Server MCP (`K=32`, Zero PyTorch) | `68.83%` PTQ-floor E2E · `80.50%` Tool-ID · `100.00%` abstain · `428.4 MiB` RSS + `1,166.6 MiB` Metal peak (`N=600`) | [Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [`demo_mlx_4bit.py`](examples/demo_mlx_4bit.py) |

> **Scope & Usage Warning (Read Before Downloading):** **PSD is a domain-agnostic methodology; these `0.3B` MCP checkpoints are templated-English reference weights — NOT zero-shot general-purpose Chinese/English colloquial routers.** They were trained on `2,400` synthetic English `server + op + k=v` prompts (no Chinese, no natural colloquial corpora, flat primitive arguments). Without domain-specialized retraining, open colloquial queries saturate Stage-1 abstention (`0.6%` default exec coverage and `0.32–0.54` single-score AUROC on public `BFCL v3 live`; threshold tuning alone cannot rescue it). For real-world `0.3B` deployments, fine-tune on your target closed/vertical domain data with **LoRA (`r=32, alpha=64` on `q/k/v/o/gate/up/down`) + unfrozen FP32 Stage-1 heads (`2.04 MB`)** (Stage 3A/3B; keep heads unfrozen if running Stage-3C QAT — heads-only is only for quick probes, not language/colloquial shift), as done in Benchmark #1 smart-home control, and enforce hard safety rules (destructive ops, path/permission boundaries) in an external policy layer. See [Boundary #4](#honest-scientific-boundaries) for details.

---

<a id="quickstart"></a>
## Quickstart

### 1. Install

```bash
git clone https://github.com/yes999zc/pointer-slot-decoding.git
cd pointer-slot-decoding
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,paper]"
```

### 2. Run the Open-Source `0.3B` Checkpoint Locally (CUDA / Apple MPS / CPU)

```bash
# Download from Hugging Face (or ModelScope mirror)
huggingface-cli download Bask2021/pointer-slot-decoding-0.3b-mcp --local-dir ./psd-0.3b-mcp
# ModelScope mirror:
# modelscope download --model CONG_ZHANG/pointer-slot-decoding-0.3b-mcp --local_dir ./psd-0.3b-mcp

# Run bundled K=32 exec + 0-token counterfactual abstain demo (PyTorch)
python3 examples/demo_mcp_03b.py --model-dir ./psd-0.3b-mcp --variant bf16

# Or export & run standalone pure-MLX packed 4-bit edge bundle (169.15 MiB, zero PyTorch, Apple Silicon)
python3 scripts/export_mlx_4bit.py --src-dir ./psd-0.3b-mcp --out-dir ./psd-0.3b-mcp-mlx4
python3 examples/demo_mlx_4bit.py --bundle-dir ./psd-0.3b-mcp-mlx4
```

### 3. Zero-GPU Verification & Paper Asset Pipeline

All unit tests, static lint, 5-gate anti-leakage audits, byte-exact LaTeX table & figure checks, and repo hygiene guardrails run on CPU:

```bash
env -u PYTHONPATH pytest                                                     # 128 passed (3 mlx-skipped on non-MLX)
env -u PYTHONPATH ruff check src tests scripts experiments/scripts examples  # Static lint
env -u PYTHONPATH python3 scripts/preflight_experiment_audit.py              # 5-gate anti-leakage, STE, grammar & BFCL parity
env -u PYTHONPATH python3 experiments/scripts/generate_paper_assets.py --verify  # Byte-exact check of 12 tables & 8 PDF figures
env -u PYTHONPATH python3 scripts/check_repo_hygiene.py                      # Size, binary & zero-privacy-leak guardrail
```

<details>
<summary><strong>Repository Structure</strong></summary>

```text
pointer-slot-decoding/
├── README.md / README_zh.md                 # Bilingual EN / 中文 GitHub storefronts
├── LICENSE / CITATION.cff / pyproject.toml  # Apache-2.0, CFF 1.2.0 metadata & packaging
├── configs/                                 # scales/, official_bfcl/, ablations/ (A1-A4)
├── docs/
│   ├── CNAME                                # Custom domain (psd.bakeyzhang.dev)
│   ├── index.html                           # Live bilingual GitHub Pages project site
│   ├── assets/                              # 10 high-DPI PNG figures (8 paper + 2 EN/ZH overview)
│   ├── EDGE_MLX_BENCH_REPORT.md             # Phase 14 pure-MLX 4-bit edge benchmark report
│   ├── METHODOLOGY.md                       # Mathematical & architectural specification
│   └── ARXIV_OUTLINE.md / MILESTONES.md     # Paper outline & phase roadmap
├── examples/
│   ├── demo_mcp_03b.py                      # Local K=32 MCP inference demo (CUDA / Apple MPS / CPU)
│   └── demo_mlx_4bit.py                     # Standalone pure-MLX 4-bit edge demo (zero PyTorch)
├── experiments/
│   ├── benchmark1_home_control/             # Read-only anonymized 4-bit MLX & C++ MNN aggregates
│   ├── phase4b_clean/                       # Canonical A100 4B MCP/GUI + 0.3B/4B Official BFCL v4 JSONs
│   ├── phase4b_clean_r2/                    # Canonical A100 0.3B Plan-A r2_fixed MCP/GUI/A4 JSONs
│   ├── phase13_v12/                         # Phase 13 Route A/B hardened ablations, 3-seed, XGrammar & BFCL JSONs
│   ├── phase14_mlx/                         # Phase 14 M2 Ultra pure-MLX 4-bit AR vs. PSD latency JSON
│   └── scripts/generate_paper_assets.py     # Deterministic LaTeX table (12), macro & figure (8) generator
├── paper/                                   # main.tex, sections/01-08, tables/, figures/, zh/
├── scripts/                                 # check_repo_hygiene.py, preflight_experiment_audit.py, remote runners
├── src/ptrslot/                             # core/, backends/, benchmarks/, eval/
└── tests/                                   # Unit & end-to-end verification suite
```

</details>

---

<a id="arxiv-status"></a>
## arXiv Status & Endorsement

The `v1.2.1` hardened preprint — with permanent Zenodo Concept DOI ([`10.5281/zenodo.25436807`](https://doi.org/10.5281/zenodo.25436807)), [English `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_en.pdf), [Chinese `v1.2.1` PDF](https://github.com/yes999zc/pointer-slot-decoding/releases/download/v1.2.1/paper_zh.pdf), [Release `v1.2.1` bundle](https://github.com/yes999zc/pointer-slot-decoding/releases/tag/v1.2.1), live `0.3B` open weights ([Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp)), and standalone pure-MLX 4-bit edge bundle ([Hugging Face](https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp-mlx-4bit) · [ModelScope](https://www.modelscope.ai/models/CONG_ZHANG/pointer-slot-decoding-0.3b-mcp-mlx-4bit)) — is ready for arXiv submission under **`cs.CL` / `cs.LG`**.  
If you are an eligible arXiv endorser and find this work useful, an endorsement would be warmly appreciated — please reach out to **CONG ZHANG** at `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com`.

---

<a id="citation"></a>
## Citation & License

```bibtex
@misc{zhang2026pointer,
  title         = {Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution},
  author        = {Zhang, Cong},
  year          = {2026},
  month         = dec,
  version       = {v1.2.1},
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25436807},
  url           = {https://doi.org/10.5281/zenodo.25436807},
  note          = {Concept DOI (resolves to latest version; v1.1.0 DOI: 10.5281/zenodo.25436808). Code: https://github.com/yes999zc/pointer-slot-decoding | Open 0.3B Weights: https://huggingface.co/Bask2021/pointer-slot-decoding-0.3b-mcp}
}
```

- **Author:** CONG ZHANG · Independent Researcher · `bakey.zhang@bd-ae.com` · `zhangcong1985@gmail.com` · [`CITATION.cff`](CITATION.cff)
- **License:** [Apache License 2.0](LICENSE)
- **Privacy Boundary:** Zero private household datasets, zero real entity IDs, and zero raw user utterances — automatically enforced by [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py). All synthetic benchmark emails/IPs use reserved `.example` domains and RFC-1918 placeholders.

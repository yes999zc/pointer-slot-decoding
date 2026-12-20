# Pointer-Slot Decoding (PSD)

[![DOI](https://zenodo.org/badge/github/1503899180.svg)](https://doi.org/10.5281/zenodo.25436807)

**Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Scope](https://img.shields.io/badge/verified_scope-0.3B_%2B_4B_A100_%2B_4bit_Edge-teal.svg)](#headline-results)

**Pointer-Slot Decoding (PSD)** is a single-backbone, single-KV structured-execution architecture that bridges prefill-only decision models and grammar-constrained autoregressive decoding using standard causal self-attention, zero custom 2D masks, and zero vocabulary expansion. By offloading candidate grounding and calibrated routing (`exec` / `abstain` / `escalate`) to lightweight FP32 prefill heads (`2.04 MB` at `0.3B`; `5.90 MB` / `0.0367%` at `4B`) and deterministically pinning chosen slot IDs inside the exact same KV cache, PSD eliminates autoregressive entity-ID confusion, exits `abstain`/`escalate` queries in zero decoded tokens, and stabilizes low-bit execution.

---

## Architecture Overview

1. **Stage 1 — Causal Prefill Pointer & Boundary-Margin Cascade Gate:** Appends *labeled option sentinels* ahead of a routing token over a cacheable catalog prefix, scoring `0..N` targets via a unit-RMSNorm multi-label pointer head and routing via a boundary-margin ($\Delta_{\text{bnd}}$) cascade head. On `abstain` or `escalate`, execution terminates immediately with **0 decoded tokens** (`3.05x–3.42x` faster warm latency across all `0.3B–4B` benchmarks).
2. **Stage 2 — Single-KV Slot-Bound Short Constrained Decoding:** On `exec`, the runtime reuses the exact Stage-1 KV cache without re-prefilling, deterministically pins the selected slot IDs (supporting single, parallel, repeated-tool `#05=[{...},{...}]`, and chained actions), and decodes only compact grammar-constrained arguments (`2.97` vs. `11.88` Stage-2 tokens on `4B` GUI).
3. **Asymmetric Quantization Stabilization:** Pairs Pointer-KL Anchored Joint Finetuning with Stage-2 Reverse-KL Self-OPD W4A16 QAT to prevent the `3x` unconstrained entity-hallucination surge (`3.33% -> 10.00%`) and permutation instability observed under 4-bit PTQ at `0.3B`.
4. **Counterfactual & Permutation-Invariant Protocol:** Combines `25%` length-preserving candidate-deletion counterfactuals with dynamic candidate shuffling during training to enforce calibrated abstention and catalog-order invariance.

---

## Headline Results

All numbers below match the canonical verified paper assets on `main @ 7c3253d` (`v1.0_Clean_03B_4B`, zero `8B` rows, zero prompt leakage, `0.00%` hallucination across all constrained/PSD rows).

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
| | `PSD (W4A16 QAT†)` | **75.50%** | 81.48% | 11.22% | 0.1655 | 1312.5 | **68.0** |
| **MCP ($K=32$) · 4B** | `AR+GBNF (BF16)` | **97.67%** | 97.41% | 3.06% | 0.0138 | 1469.7 | 238.5 |
| | `AR+GBNF (W4A16 PTQ†)` | 96.83% | 96.48% | 3.61% | 0.0204 | 1452.8 | 236.8 |
| | `AR+GBNF (W4A16 QAT†)` | 91.00% | 90.00% | 7.78% | 0.0124 | 1454.7 | 239.3 |
| | `Pointer-Only (BF16)` | 32.00% | 27.78% | 3.67% | 0.6624 | 72.7 | 73.8 |
| | `PSD (BF16)` | 95.83% | **98.70%** | 3.17% | 0.0251 | 1257.0 | 72.7 |
| | `PSD (W4A16 PTQ†)` | 96.17% | 98.33% | 3.78% | 0.0283 | 1273.2 | 74.5 |
| | `PSD (W4A16 QAT†)` | **97.17%** | 96.85% | **2.17%** | 0.0283 | 1291.4 | **74.3** (`3.22x`) |
| **GUI ($K=36$) · 0.3B** | `AR+GBNF (BF16)` | 80.50% | 89.44% | 2.06% | 0.1743 | 604.6 | 206.1 |
| | `AR+GBNF (W4A16 PTQ†)` | 81.00% | 90.00% | 2.17% | 0.1503 | 627.1 | 207.9 |
| | `AR+GBNF (W4A16 QAT†)` | 81.00% | 90.00% | 2.50% | 0.1689 | 611.0 | 209.0 |
| | `Pointer-Only (BF16)` | 48.50% | 53.89% | 0.89% | 0.3905 | 63.2 | 62.8 |
| | `PSD (BF16)` | **88.67%** | **98.52%** | 1.00% | 0.0588 | 228.7 | 63.2 |
| | `PSD (W4A16 PTQ†)` | 87.50% | 97.22% | 1.89% | 0.0687 | 236.8 | 64.9 |
| | `PSD (W4A16 QAT†)` | **88.00%** | 97.78% | 1.61% | 0.0775 | **237.1** (`2.58x`) | **64.4** (`3.25x`) |
| **GUI ($K=36$) · 4B** | `AR+GBNF (BF16)` | 94.33% | 99.44% | 2.06% | 0.0495 | 617.6 | 230.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 90.00% | 99.07% | 2.89% | 0.0909 | 611.7 | 225.2 |
| | `AR+GBNF (W4A16 QAT†)` | **98.50%** | 98.33% | 1.00% | 0.0219 | 614.3 | 228.7 |
| | `Pointer-Only (BF16)` | 53.17% | 55.00% | 1.56% | 0.4275 | 71.7 | 72.7 |
| | `PSD (BF16)` | 93.50% | 99.81% | 1.17% | 0.0242 | 258.0 | 71.4 |
| | `PSD (W4A16 PTQ†)` | 91.67% | 98.52% | 1.11% | 0.0394 | 256.6 | 72.8 |
| | `PSD (W4A16 QAT†)` | 95.17% | **100.00%** | **0.00%** | **0.0065** | **259.9** (`2.36x`) | **71.6** (`3.20x`) |

> **† Quantization & Slice Notes:**
> - All CUDA W4A16 PTQ/QAT rows above use **`simulated_bf16_fake_quant`** (group-64 affine fake quantization in BF16 compute, `is_real_int4_kernel=False`) with pure-Python reference grammar masking.
> - **Non-Escalation (`N=540`) Slice:** Excludes the 60-sample 2-template synthetic `escalate` subset. On `4B` GUI, `AR+GBNF QAT` leads overall (`98.50%`) via `100.00%` template memorization on those 60 escalations, whereas `PSD QAT` achieves **`100.00%` (`540/540`)** on actual execution + abstention queries, **`0.00%`** 3-seed flips, **`0.0065`** ECE, and **`2.36x`** faster warm execution (`2.97` vs. `11.88` Stage-2 tokens).

### 2. Clean Leak-Free Official BFCL v4 (`N_test=476`, Honest Scope Boundary)

Zero `bfcl_category=` prompt leakage, `schema_disjoint` splits (`1,177` train / `240` valid / `476` test), and **`100.00%` parity (0 disagreements)** against official Berkeley `bfcl-eval==2026.3.23` across all `1,893` samples (oracle ceiling `99.89%`).

| Scale | Paradigm & Precision | AST Acc | Irrel. | S1 Raw ID | 3-Seed Flip | Exec w.p50 (ms) | Abst. w.p50 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3B** | `AR+GBNF (BF16)` | **37.18%** | 100.00% | 77.52% | 28.29% | 1154.7 | 182.6 |
| | `AR+GBNF (W4A16 PTQ†)` | 37.18% | 98.33% | 80.46% | 31.02% | 1051.6 | 181.5 |
| | `AR+GBNF (W4A16 QAT†)` | 35.71% | 100.00% | 77.10% | 27.38% | 1161.8 | 182.9 |
| | `Pointer-Only (BF16)` | 12.61% | 100.00% | 88.24% | 7.42% | 58.0 | 53.5 |
| | `PSD (BF16)` | 29.83% | 100.00% | 88.24% | 38.66% | 848.6 | 53.9 |
| | `PSD (W4A16 PTQ†)` | 23.53% | 100.00% | 86.55% | 41.39% | 756.0 | 55.3 |
| | `PSD (W4A16 QAT†)` | 34.87% (`+11.34 pp` vs. PTQ) | 100.00% | **91.18%** | 36.48% | 961.7 | **55.5** (`3.30x`) |
| **4B** | `AR+GBNF (BF16)` | 64.92% | 96.67% | 95.59% | 15.41% | 1463.4 | 233.2 |
| | `AR+GBNF (W4A16 PTQ†)` | **65.55%** | 98.33% | 96.22% | 15.34% | 1518.7 | 232.8 |
| | `AR+GBNF (W4A16 QAT†)` | 57.56% | 100.00% | 89.50% | 15.27% | 1459.1 | 235.8 |
| | `Pointer-Only (BF16)` | 12.39% | 98.33% | 95.59% | 2.45% | 70.0 | 67.8 |
| | `PSD (BF16)` | 57.98% | 98.33% | 95.59% | 20.17% | 1426.9 | 68.5 |
| | `PSD (W4A16 PTQ†)` | 56.09% | 98.33% | 95.80% | 21.22% | 1489.1 | 69.4 |
| | `PSD (W4A16 QAT†)` | 58.61% (`+2.52 pp` vs. PTQ) | 100.00% | **95.80%** | 17.02% | 1417.0 | **68.9** (`3.42x`) |

> **Honest BFCL v4 Scope Boundary:** PSD matches or surpasses `AR+GBNF` on Stage-1 Tool-ID grounding (`91.18%` vs. `77.52%` at `0.3B`; `95.80%` vs. `95.59%` BF16 at `4B`), delivers strong Self-OPD QAT recovery (`+11.34 pp` at `0.3B`; `+2.52 pp` at `4B`, outperforming fair `AR+GBNF QAT` by `+1.05 pp` at `4B`), and achieves `3.30x–3.42x` faster warm abstention. However, it candidly trails `AR+GBNF PTQ` on overall AST (`-2.31 pp` at `0.3B`; `-6.94 pp` at `4B`) because standard BFCL v4 exposes small tool catalogs (`K=2–4`) and PSD allocates roughly **`1/8` the Stage-2 argument gradient budget** (`epochs_3b=2`, $\lambda_{\text{ar}}=0.25$) while adapting to a compact array-slot wire format (`#05=[{...},{...}]`).

### 3. Real Packed 4-Bit Edge Smart-Home Control & $O(N)$-vs.-$O(1)$ Prefix-Key Phase Transition

Strictly read-only anonymized edge aggregates on **`MNN-Pocket-0.3B`** (`is_real_int4_kernel=True`, `2.04 MB` FP32 heads):

- **Real 4-bit Apple MLX (`real_int4_mlx`):**
  - *Finalized Round 3 (`eval_120`):* `PSD 4-bit Self-OPD QAT` reaches **`95.00%` raw / `98.33%` fixed E2E** (vs. `91.67%` / `95.00%` BF16 and `90.83%` / `94.17%` PTQ), **`100.00%`** entity exactness, **`100.0%`** on anonymized real-home test cases, **`0.00%`** 3-seed flip rate, **`0.0183`** ECE, **`169.14 MB`** disk, **`395.69 MB`** peak RSS, and **`51.55 ms`** warm p50 latency.
  - *Provisional `v3.8_clean` (`eval_500`, 17 tools):* `PSD 4-bit QAT + Policy` reaches **`98.4%`** E2E (`0.0%` flips, `0.0054` ECE, `382.22 MB` RSS, `50.53 ms` warm p50; transparently flagged `all_redlines_passed=false` due to M8 safety wording `85.0%` and V3-5 high-confidence error `0.6% > 0.5%`).
- **Real 4-bit C++ MNN $O(N)$ Suffix vs. $O(1)$ Prefix-Key Phase Transition (Apple Silicon CPU, `--threads 8 --warm-prefix`, `N=60`):**

| Architecture (4-bit C++ MNN) | Fwd Tok ($N=60$) | S1 p50 ($N=60$) | E2E p50 ($N=60$) | S1 Speedup | `eval_500` | `M2/multi_hetero` | Same-Room FP | Forensic Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3.9_clean` ($O(N)$ Suffix) | 334 | 239.18 ms | 278.89 ms | 1.00x | **99.2%** | **25/25 (100%)** | 0% | Query-conditioned keys $h_k$ |
| `v3.10` ($O(1)$ Bilinear) | **30** | 24.91 ms | 44.94 ms | 9.60x | 94.6% | 9/25 (36%) | 100% | Single-query Cartesian superposition |
| `v3.11` ($O(1)$ CA, unnorm.) | **30** | 25.62 ms | 44.94 ms | 9.34x | 95.8% | 14/25 (56%) | 12/12 (100%) | Dead-GELU collapse ($s_{\max}=+140.5$) |
| `v3.11b` ($O(1)$ QK-RMSNorm CA) | **30** | **24.56 ms** | **43.71 ms** | **9.74x** (`6.38x` E2E) | 95.6% | 14/25 (56%) | 9/9 (100%) | $s_{\max}=3.47$, $\text{pre\_gelu\_pos}=1.8\%$ |

---

## Quickstart & Reproducibility

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,paper]"
```

### Verification & Asset Pipeline (Zero GPU Required)

All unit tests, linter checks, 5-gate anti-leakage / invariant audits, byte-exact LaTeX table + vector figure verification, and repository hygiene checks run locally on CPU:

```bash
# 1. Unit & integration test suite
pytest

# 2. Static lint check
ruff check src tests scripts

# 3. 5-gate pre-flight anti-leakage, STE, grammar, & parity audit
python3 scripts/preflight_experiment_audit.py

# 4. Verify all 9 LaTeX tables/macros and 7 vector PDF figures against canonical JSONs
python3 experiments/scripts/generate_paper_assets.py --verify

# 5. Repository hygiene check (size cap, forbidden binaries, zero private/secret leaks)
python3 scripts/check_repo_hygiene.py
```

---

## Repository Layout

```text
pointer-slot-decoding/
├── LICENSE                                  # Apache License 2.0
├── CITATION.cff                             # CFF 1.2.0 citation metadata (GitHub & Zenodo)
├── pyproject.toml                           # Package definition & tooling config
├── configs/
│   ├── ablations/                           # A1-A4 ablation YAML configs
│   ├── official_bfcl/                       # Official BFCL v4 experiment configs
│   └── scales/                              # Multi-scale MCP & GUI experiment configs
├── docs/
│   ├── METHODOLOGY.md                       # Mathematical & architectural specification
│   ├── ARXIV_OUTLINE.md                     # Paper structure & ablation matrix
│   └── MILESTONES.md                        # Phase roadmap
├── experiments/
│   ├── benchmark1_home_control/             # Read-only anonymized 4-bit MLX & C++ MNN aggregates
│   ├── phase4b_clean/                       # Canonical A100-40GB 4B MCP/GUI + 0.3B/4B Official BFCL v4 JSONs
│   ├── phase4b_clean_r2/                    # Canonical A100-40GB 0.3B Plan-A r2_fixed MCP/GUI/A4 JSONs
│   └── scripts/generate_paper_assets.py     # Deterministic LaTeX table, macro & figure generator
├── paper/
│   ├── main.tex                             # English arXiv LaTeX manuscript (v1.1)
│   ├── references.bib                       # Audited bibliography (see paper/CITATION_AUDIT.md)
│   ├── sections/                            # Modular manuscript sections (01-08)
│   ├── tables/                              # Auto-generated LaTeX tables & generated_macros.tex
│   ├── figures/                             # Auto-generated publication-grade vector PDFs (7 figures)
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

## Citation

If you build upon Pointer-Slot Decoding (PSD), its benchmark suite, or the verified experiment pipeline, please cite:

```bibtex
@article{zhang2026pointer,
  title   = {Pointer-Then-Slot: Bridging Decision Models and Constrained Decoding via Single-KV Causal Execution},
  author  = {Zhang, Cong},
  year    = {2026},
  note    = {Preprint (v1.1.0). Code and verified artifacts: https://github.com/yes999zc/pointer-slot-decoding}
}
```

**Author & Contact:** CONG ZHANG, Independent Researcher (`zhangcong1985@gmail.com`).  
Machine-readable metadata is also provided in [`CITATION.cff`](CITATION.cff).

---

## License & Responsible Disclosure

- **License:** Released under the [Apache License 2.0](LICENSE).
- **Privacy & Data Boundary:** This repository contains **zero private household datasets, zero real entity IDs, and zero raw user utterances**. All Benchmark #1 smart-home metrics in [`experiments/benchmark1_home_control/`](experiments/benchmark1_home_control/) are strictly read-only anonymized aggregate summaries, enforced automatically by [`scripts/check_repo_hygiene.py`](scripts/check_repo_hygiene.py). All synthetic email addresses and IP ranges in [`src/ptrslot/benchmarks/`](src/ptrslot/benchmarks/) use reserved `.example` domains and synthetic RFC-1918 placeholders.
